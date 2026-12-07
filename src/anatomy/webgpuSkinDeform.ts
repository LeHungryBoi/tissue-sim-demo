/*
 * Purpose: WebGPU mesh deformer for skin & fascia (DQS, fat/muscle blend, stretch PBD, creases, self-collision, normals).
 * Inputs: Shared GPUDevice, UnifiedSkinMeshData or FasciaMeshData, GPU fat/muscle buffers, bone DQs, self-collision.
 * Outputs: Deformed vertex pos+norm GPU buffer and optional GPU skinPullForce buffer for the fat solver.
 * To change the WGSL compute kernels or vertex packing, edit webgpuSkinDeformShader.ts; not this file.
 */
import { WEBGPU_SELF_COLLISION_FLOATS } from './webgpuDevice';
import {
  packSkinOrFasciaMesh,
  WEBGPU_SKIN_DEFORM_SHADER,
} from './webgpuSkinDeformShader';
import type { FasciaMeshData, UnifiedSkinMeshData } from './types';

const WORKGROUP_SIZE = 64;

// Cached shared ShaderModule & BindGroupLayout per GPUDevice so skin + fascia share compilation.
const _shaderCache = new WeakMap<
  any,
  { module: any; layout: any; pipelines: Record<string, any> }
>();

function getMeshDeformPipelines(device: any) {
  let cached = _shaderCache.get(device);
  if (cached) return cached;

  const shaderStage = (globalThis as any).GPUShaderStage;
  const module = device.createShaderModule({ code: WEBGPU_SKIN_DEFORM_SHADER });
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 3, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 6, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 7, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 8, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 9, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const mk = (entryPoint: string) =>
    device.createComputePipeline({ layout, compute: { module, entryPoint } });

  cached = {
    module,
    layout: bgl,
    pipelines: {
      skinCouplingPose: mk('skinCouplingPose'),
      skinCouplingStrain: mk('skinCouplingStrain'),
      skinCouplingScatter: mk('skinCouplingScatter'),
      meshDeformInit: mk('meshDeformInit'),
      meshSmoothFatDisp: mk('meshSmoothFatDisp'),
      stretchMarkActive: mk('stretchMarkActive'),
      stretchExpandAB: mk('stretchExpandAB'),
      stretchExpandBA: mk('stretchExpandBA'),
      stretchJacobiAB: mk('stretchJacobiAB'),
      stretchJacobiBA: mk('stretchJacobiBA'),
      stretchHaloAB: mk('stretchHaloAB'),
      stretchHaloBA: mk('stretchHaloBA'),
      creaseDetect: mk('creaseDetect'),
      creaseRelax0AB: mk('creaseRelax0AB'),
      creaseRelaxNAB: mk('creaseRelaxNAB'),
      creaseRelaxNBA: mk('creaseRelaxNBA'),
      capsuleSelfCollisionAndCleft: mk('capsuleSelfCollisionAndCleft'),
      computeMeshNormals: mk('computeMeshNormals'),
    },
  };
  _shaderCache.set(device, cached);
  return cached;
}

export class WebGpuMeshDeformer {
  readonly vCount: number;
  readonly voxelCount: number;
  readonly isFascia: boolean;
  readonly meshOutBuffer: any;
  readonly skinPullBuffer: any;
  readonly readbackBytes: number;

  private readonly paramsBuffer: any;
  private readonly couplingParamsBuffer: any;
  private readonly selfCollisionBuffer: any;
  private readonly boneDqBuffer: any;
  private readonly vertBuffer: any;
  private readonly topoBuffer: any;
  private readonly workBuffer: any;
  private readonly dummyBuf: any;
  private readonly pipelines: Record<string, any>;
  private readonly bgl: any;
  private readonly paramsScratch = new Float32Array(12);
  private readonly couplingParamsScratch = new Float32Array(12);
  private readonly couplingBindGroup: any;
  private boundFatRef: any = null;
  private boundMuscleRef: any = null;
  private bindGroup: any = null;
  private disposed = false;

  constructor(
    private readonly device: any,
    mesh: UnifiedSkinMeshData | FasciaMeshData,
    voxelCount: number,
    isFascia: boolean,
  ) {
    this.voxelCount = voxelCount;
    this.isFascia = isFascia;
    const usage = (globalThis as any).GPUBufferUsage;
    const storageCopy = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
    const create = (size: number, flags: number) =>
      device.createBuffer({ size: Math.max(16, size), usage: flags });

    const packed = packSkinOrFasciaMesh(mesh, voxelCount, isFascia);
    this.vCount = packed.vCount;
    this.readbackBytes = Math.max(16, this.vCount * 8 * 4);

    this.paramsBuffer = create(48, usage.UNIFORM | usage.COPY_DST);
    this.couplingParamsBuffer = create(48, usage.UNIFORM | usage.COPY_DST);
    this.selfCollisionBuffer = create(WEBGPU_SELF_COLLISION_FLOATS * 4, usage.UNIFORM | usage.COPY_DST);
    this.boneDqBuffer = create(64 * 16, usage.UNIFORM | usage.COPY_DST);
    this.vertBuffer = create(packed.verts.byteLength, storageCopy);
    this.topoBuffer = create(packed.topology.byteLength, storageCopy);
    this.workBuffer = create(Math.max(1, this.vCount) * 4 * 16, storageCopy);
    this.skinPullBuffer = create(Math.max(1, voxelCount) * 16, storageCopy);
    this.meshOutBuffer = create(this.readbackBytes, storageCopy);
    this.dummyBuf = create(64, storageCopy);

    device.queue.writeBuffer(this.vertBuffer, 0, packed.verts);
    device.queue.writeBuffer(this.topoBuffer, 0, packed.topology);

    const { layout, pipelines } = getMeshDeformPipelines(device);
    this.bgl = layout;
    this.pipelines = pipelines;
    this.couplingBindGroup = device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: this.couplingParamsBuffer } },
        { binding: 1, resource: { buffer: this.selfCollisionBuffer } },
        { binding: 2, resource: { buffer: this.boneDqBuffer } },
        { binding: 3, resource: { buffer: this.vertBuffer } },
        { binding: 4, resource: { buffer: this.topoBuffer } },
        { binding: 5, resource: { buffer: this.dummyBuf } },
        { binding: 6, resource: { buffer: this.dummyBuf } },
        { binding: 7, resource: { buffer: this.workBuffer } },
        { binding: 8, resource: { buffer: this.skinPullBuffer } },
        { binding: 9, resource: { buffer: this.meshOutBuffer } },
      ],
    });
  }

  private ensureBindGroup(fatOutputBuf: any, muscleStateBuf: any): void {
    const fBuf = fatOutputBuf ?? this.dummyBuf;
    const mBuf = muscleStateBuf ?? this.dummyBuf;
    if (this.bindGroup && this.boundFatRef === fBuf && this.boundMuscleRef === mBuf) return;
    this.boundFatRef = fBuf;
    this.boundMuscleRef = mBuf;
    this.bindGroup = this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: this.selfCollisionBuffer } },
        { binding: 2, resource: { buffer: this.boneDqBuffer } },
        { binding: 3, resource: { buffer: this.vertBuffer } },
        { binding: 4, resource: { buffer: this.topoBuffer } },
        { binding: 5, resource: { buffer: fBuf } },
        { binding: 6, resource: { buffer: mBuf } },
        { binding: 7, resource: { buffer: this.workBuffer } },
        { binding: 8, resource: { buffer: this.skinPullBuffer } },
        { binding: 9, resource: { buffer: this.meshOutBuffer } },
      ],
    });
  }

  private writeParams(
    muscleCount: number,
    active: boolean,
    hasFatDisp: boolean,
    fatOutputVec4Stride: number,
    fatDispVec4Offset: number,
    hasSelfCollision: boolean,
    boneDualQuats: Float32Array,
    selfCollisionUniform?: Float32Array,
  ): void {
    const p = this.paramsScratch;
    p[0] = this.vCount;
    p[1] = this.voxelCount;
    p[2] = muscleCount;
    p[3] = this.isFascia ? 1 : 0;
    p[4] = active ? 1 : 0;
    p[5] = hasFatDisp ? 1 : 0;
    p[6] = fatOutputVec4Stride;
    p[7] = fatDispVec4Offset;
    p[8] = hasSelfCollision ? 1 : 0;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, p);
    this.device.queue.writeBuffer(this.boneDqBuffer, 0, boneDualQuats);
    if (selfCollisionUniform) {
      this.device.queue.writeBuffer(this.selfCollisionBuffer, 0, selfCollisionUniform);
    }
  }

  private dispatch(encoder: any, pipeline: any, itemCount: number, bindGroup = this.bindGroup): void {
    if (itemCount <= 0) return;
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(itemCount / WORKGROUP_SIZE));
    pass.end();
  }

  /**
   * Encodes GPU skin-to-fat coupling (writes `this.skinPullBuffer` for the fat solver).
   */
  encodeSkinToFatCoupling(
    encoder: any,
    boneDualQuats: Float32Array,
    active: boolean,
  ): void {
    if (this.disposed || this.isFascia || this.voxelCount === 0) return;
    const p = this.couplingParamsScratch;
    p[0] = this.vCount;
    p[1] = this.voxelCount;
    p[2] = 0;
    p[3] = 0;
    p[4] = active ? 1 : 0;
    p[5] = 0;
    p[6] = 3;
    p[7] = 1;
    p[8] = 0;
    this.device.queue.writeBuffer(this.couplingParamsBuffer, 0, p);
    this.device.queue.writeBuffer(this.boneDqBuffer, 0, boneDualQuats);
    if (active) {
      this.dispatch(encoder, this.pipelines.skinCouplingPose, this.vCount, this.couplingBindGroup);
      this.dispatch(encoder, this.pipelines.skinCouplingStrain, this.vCount, this.couplingBindGroup);
    }
    this.dispatch(encoder, this.pipelines.skinCouplingScatter, this.voxelCount, this.couplingBindGroup);
  }

  /**
   * Encodes full skin or fascia deformation (DQS, fat/muscle blend, stretch PBD, creases, self-collision, normals).
   */
  encodeDeform(
    encoder: any,
    boneDualQuats: Float32Array,
    selfCollisionUniform: Float32Array | null,
    fatOutputBuf: any,
    muscleStateBuf: any,
    muscleCount: number,
    active: boolean,
    hasFatDisp: boolean,
    fatOutputVec4Stride: number,
    fatDispVec4Offset: number,
  ): void {
    if (this.disposed || this.vCount === 0) return;
    this.ensureBindGroup(fatOutputBuf, muscleStateBuf);
    this.writeParams(
      muscleCount,
      active,
      hasFatDisp,
      fatOutputVec4Stride,
      fatDispVec4Offset,
      Boolean(selfCollisionUniform),
      boneDualQuats,
      selfCollisionUniform ?? undefined,
    );

    this.dispatch(encoder, this.pipelines.meshDeformInit, this.vCount);
    if (!active) return;

    if (!this.isFascia && hasFatDisp) {
      this.dispatch(encoder, this.pipelines.meshSmoothFatDisp, this.vCount);
    }

    // Pass 1 stretch coupling (16 Jacobi iterations -> even -> result in posA) + 2 halo smooth passes
    this.dispatch(encoder, this.pipelines.stretchMarkActive, this.vCount);
    this.dispatch(encoder, this.pipelines.stretchExpandAB, this.vCount);
    this.dispatch(encoder, this.pipelines.stretchExpandBA, this.vCount);
    for (let it = 0; it < 8; it++) {
      this.dispatch(encoder, this.pipelines.stretchJacobiAB, this.vCount);
      this.dispatch(encoder, this.pipelines.stretchJacobiBA, this.vCount);
    }
    this.dispatch(encoder, this.pipelines.stretchHaloAB, this.vCount);
    this.dispatch(encoder, this.pipelines.stretchHaloBA, this.vCount);

    // Crease relaxation (8 passes: 0 AB + 7 alternating -> ends in posA)
    this.dispatch(encoder, this.pipelines.creaseDetect, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelax0AB, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNBA, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNAB, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNBA, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNAB, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNBA, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNAB, this.vCount);
    this.dispatch(encoder, this.pipelines.creaseRelaxNBA, this.vCount);

    // Self-collision capsules & gluteal cleft clamp (in-place on posA)
    if (selfCollisionUniform) {
      this.dispatch(encoder, this.pipelines.capsuleSelfCollisionAndCleft, this.vCount);
    }

    // Pass 2 stretch coupling (10 Jacobi iterations + 2 halo smooth passes -> ends in posA)
    this.dispatch(encoder, this.pipelines.stretchMarkActive, this.vCount);
    this.dispatch(encoder, this.pipelines.stretchExpandAB, this.vCount);
    this.dispatch(encoder, this.pipelines.stretchExpandBA, this.vCount);
    for (let it = 0; it < 5; it++) {
      this.dispatch(encoder, this.pipelines.stretchJacobiAB, this.vCount);
      this.dispatch(encoder, this.pipelines.stretchJacobiBA, this.vCount);
    }
    this.dispatch(encoder, this.pipelines.stretchHaloAB, this.vCount);
    this.dispatch(encoder, this.pipelines.stretchHaloBA, this.vCount);

    this.dispatch(encoder, this.pipelines.computeMeshNormals, this.vCount);
  }

  unpackReadback(
    mapped: Float32Array,
    floatOffset: number,
    outPos: Float32Array,
    outNorm: Float32Array,
  ): void {
    const vc = this.vCount;
    for (let v = 0; v < vc; v++) {
      const s = floatOffset + v * 8;
      const d = v * 3;
      outPos[d] = mapped[s];
      outPos[d + 1] = mapped[s + 1];
      outPos[d + 2] = mapped[s + 2];
      outNorm[d] = mapped[s + 4];
      outNorm[d + 1] = mapped[s + 5];
      outNorm[d + 2] = mapped[s + 6];
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buf of [
      this.paramsBuffer,
      this.couplingParamsBuffer,
      this.selfCollisionBuffer,
      this.boneDqBuffer,
      this.vertBuffer,
      this.topoBuffer,
      this.workBuffer,
      this.skinPullBuffer,
      this.meshOutBuffer,
      this.dummyBuf,
    ]) {
      try {
        buf.destroy();
      } catch {
        /* Ignore already-lost device */
      }
    }
  }
}
