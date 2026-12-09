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
      stretchHaloAB: mk('stretchHaloAB'),
      stretchHaloBA: mk('stretchHaloBA'),
      stretchJacobiAB: mk('stretchJacobiAB'),
      stretchJacobiBA: mk('stretchJacobiBA'),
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
  private dqUploadedForFrame = false;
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
    if (!this.dqUploadedForFrame) {
      this.device.queue.writeBuffer(this.boneDqBuffer, 0, boneDualQuats);
    }
    this.dqUploadedForFrame = false;
    if (selfCollisionUniform) {
      this.device.queue.writeBuffer(this.selfCollisionBuffer, 0, selfCollisionUniform);
    }
  }

  /**
   * Resets per-frame DQ upload flag after a simulation reset.
   */
  resetCouplingThrottle(): void {
    this.dqUploadedForFrame = false;
  }

  /**
   * Encodes GPU skin-to-fat coupling every frame (writes `this.skinPullBuffer` for the fat solver)
   * so membrane strain vectors stay strictly in phase with the live pose at all run speeds.
   */
  encodeSkinToFatCoupling(
    encoder: any,
    boneDualQuats: Float32Array,
    active: boolean,
  ): void {
    this.dqUploadedForFrame = false;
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
    this.dqUploadedForFrame = true;

    const vGroups = Math.ceil(this.vCount / WORKGROUP_SIZE);
    const voxGroups = Math.ceil(this.voxelCount / WORKGROUP_SIZE);
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.couplingBindGroup);
    if (active && vGroups > 0) {
      pass.setPipeline(this.pipelines.skinCouplingPose);
      pass.dispatchWorkgroups(vGroups);
      pass.setPipeline(this.pipelines.skinCouplingStrain);
      pass.dispatchWorkgroups(vGroups);
    }
    if (voxGroups > 0) {
      pass.setPipeline(this.pipelines.skinCouplingScatter);
      pass.dispatchWorkgroups(voxGroups);
    }
    pass.end();
  }

  /**
   * Encodes full skin or fascia deformation (DQS, smoothed fat blend, 16-step stretch PBD + halo,
   * 8-pass crease relax, self-collision & cleft clamp, 10-step stretch PBD + halo, smooth normals).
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

    const wg = Math.ceil(this.vCount / WORKGROUP_SIZE);
    const pl = this.pipelines;
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.bindGroup);
    const run = (computePipeline: any) => {
      pass.setPipeline(computePipeline);
      pass.dispatchWorkgroups(wg);
    };

    run(pl.meshDeformInit);
    if (!active) {
      pass.end();
      return;
    }

    if (!this.isFascia && hasFatDisp) {
      run(pl.meshSmoothFatDisp);
    }

    // Pass 1 stretch: 16 Jacobi steps + 2-ring active halo Taubin smooth (ends in posA)
    run(pl.stretchMarkActive);
    run(pl.stretchExpandAB);
    run(pl.stretchExpandBA);
    for (let it = 0; it < 8; it++) {
      run(pl.stretchJacobiAB);
      run(pl.stretchJacobiBA);
    }
    run(pl.stretchHaloAB);
    run(pl.stretchHaloBA);

    // Crease relaxation (8 passes -> ends in posA)
    run(pl.creaseDetect);
    run(pl.creaseRelax0AB);
    run(pl.creaseRelaxNBA);
    for (let it = 0; it < 3; it++) {
      run(pl.creaseRelaxNAB);
      run(pl.creaseRelaxNBA);
    }

    // Self-collision capsules & gluteal cleft clamp (in-place on posA)
    if (selfCollisionUniform) {
      run(pl.capsuleSelfCollisionAndCleft);
    }

    // Pass 2 stretch: 10 Jacobi steps + 2-ring active halo Taubin smooth (ends in posA)
    run(pl.stretchMarkActive);
    run(pl.stretchExpandAB);
    run(pl.stretchExpandBA);
    for (let it = 0; it < 5; it++) {
      run(pl.stretchJacobiAB);
      run(pl.stretchJacobiBA);
    }
    run(pl.stretchHaloAB);
    run(pl.stretchHaloBA);

    run(pl.computeMeshNormals);
    pass.end();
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
