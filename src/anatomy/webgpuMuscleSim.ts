/*
 * Purpose: WebGPU muscle simulation and batched 219-muscle mesh deformation pipeline.
 * Inputs: Shared GPUDevice, MuscleDef[], MuscleMeshData map, skeleton & osteology data.
 * Outputs: WebGpuMusclePipeline with GPU state/coupling buffers and batched mesh readback.
 * To change the WGSL kernels or packing, edit webgpuMuscleShader.ts; not this file.
 */
import type { MuscleMeshData } from './muscleGeometry';
import type { ActivePokeInput } from './pokeProbe';
import {
  packBatchedMuscleMeshes,
  packMuscleDescriptors,
  packOsteologyData,
  WEBGPU_MUSCLE_SHADER,
  type MuscleMeshRange,
} from './webgpuMuscleShader';
import type {
  MuscleDef,
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
} from './types';

const WORKGROUP_SIZE = 64;

export interface MuscleOutputTarget {
  posBuffer: Float32Array;
  normBuffer: Float32Array;
}

export class WebGpuMusclePipeline {
  readonly muscleCount: number;
  readonly totalVerts: number;
  readonly couplingBuffer: any;
  readonly stateBuffer: any;
  private readonly activationBuffer: any;
  readonly meshOutBuffer: any;
  readonly meshReadbackBytes: number;

  private readonly boneCount: number;
  private readonly capsuleCount: number;
  private readonly proxyCount: number;
  private readonly paramsBuffer: any;
  private readonly boneTransformBuffer: any;
  private readonly osteoBuffer: any;
  private readonly descBuffer: any;
  private readonly meshVertBuffer: any;
  private readonly meshTriCsrBuffer: any;
  private readonly bindGroup: any;
  private readonly stepPipeline: any;
  private readonly deformPipeline: any;
  private readonly normalPipeline: any;
  private readonly initialStates: Float32Array;
  private readonly ranges: MuscleMeshRange[];
  private readonly boneTransformScratch = new Float32Array(32 * 16 + 32 * 8);
  private readonly paramsScratch = new Float32Array(20);
  private uploadedInitialState = false;
  private disposed = false;

  constructor(
    private readonly device: any,
    muscles: MuscleDef[],
    restMeshes: Map<string, MuscleMeshData>,
    bones: SkeletonBone[],
    joints: SkeletonJoint[],
    osteoProxies: readonly OsteologyProxy[],
    boneIdxById: Map<string, number>,
  ) {
    this.muscleCount = muscles.length;
    this.boneCount = bones.length;
    const usage = (globalThis as any).GPUBufferUsage;
    const shaderStage = (globalThis as any).GPUShaderStage;
    const storageCopy = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
    const create = (size: number, flags: number) =>
      device.createBuffer({ size: Math.max(16, size), usage: flags });

    const { descriptors, initialStates } = packMuscleDescriptors(muscles, boneIdxById);
    this.initialStates = initialStates;
    const osteo = packOsteologyData(bones, joints, osteoProxies, boneIdxById);
    this.capsuleCount = osteo.capsuleCount;
    this.proxyCount = osteo.proxyCount;
    const batched = packBatchedMuscleMeshes(muscles, restMeshes);
    this.totalVerts = batched.totalVerts;
    this.ranges = batched.ranges;
    this.meshReadbackBytes = Math.max(16, this.totalVerts * 8 * 4);

    this.paramsBuffer = create(80, usage.UNIFORM | usage.COPY_DST);
    this.boneTransformBuffer = create(this.boneTransformScratch.byteLength, storageCopy);
    this.osteoBuffer = create(osteo.data.byteLength, storageCopy);
    this.descBuffer = create(descriptors.byteLength, storageCopy);
    this.stateBuffer = create(initialStates.byteLength, storageCopy);
    this.activationBuffer = create(Math.max(1, this.muscleCount) * 4, storageCopy);
    this.couplingBuffer = create(Math.max(1, 256) * 16, storageCopy);
    this.meshVertBuffer = create(batched.verts.byteLength, storageCopy);
    this.meshTriCsrBuffer = create(batched.triCsr.byteLength, storageCopy);
    this.meshOutBuffer = create(this.meshReadbackBytes, storageCopy);

    device.queue.writeBuffer(this.osteoBuffer, 0, osteo.data);
    device.queue.writeBuffer(this.descBuffer, 0, descriptors);
    device.queue.writeBuffer(this.stateBuffer, 0, initialStates);
    device.queue.writeBuffer(this.meshVertBuffer, 0, batched.verts);
    device.queue.writeBuffer(this.meshTriCsrBuffer, 0, batched.triCsr);

    const module = device.createShaderModule({ code: WEBGPU_MUSCLE_SHADER });
    const bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 8, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 9, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    this.stepPipeline = device.createComputePipeline({ layout, compute: { module, entryPoint: 'stepMuscles' } });
    this.deformPipeline = device.createComputePipeline({ layout, compute: { module, entryPoint: 'deformMuscles' } });
    this.normalPipeline = device.createComputePipeline({ layout, compute: { module, entryPoint: 'computeMuscleNormals' } });
    this.bindGroup = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: this.boneTransformBuffer } },
        { binding: 2, resource: { buffer: this.osteoBuffer } },
        { binding: 3, resource: { buffer: this.descBuffer } },
        { binding: 4, resource: { buffer: this.stateBuffer } },
        { binding: 5, resource: { buffer: this.couplingBuffer } },
        { binding: 6, resource: { buffer: this.meshVertBuffer } },
        { binding: 7, resource: { buffer: this.meshTriCsrBuffer } },
        { binding: 8, resource: { buffer: this.meshOutBuffer } },
        { binding: 9, resource: { buffer: this.activationBuffer } },
      ],
    });
  }

  resetState(): void {
    this.uploadedInitialState = false;
  }

  encode(
    encoder: any,
    boneSkinMatrices: Float32Array,
    boneDualQuats: Float32Array,
    dtRaw: number,
    jiggleScale: number,
    running: boolean,
    hasPrevFrame: boolean,
    poke: ActivePokeInput | null,
    activationLevels: Float32Array,
    deformMeshes: boolean,
    active: boolean,
  ): void {
    if (this.disposed) return;
    if (!this.uploadedInitialState || !hasPrevFrame) {
      this.device.queue.writeBuffer(this.stateBuffer, 0, this.initialStates);
      this.uploadedInitialState = true;
    }

    const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
    const p = this.paramsScratch;
    p[0] = dt;
    p[1] = 1 / dt;
    p[2] = Math.max(0, Math.min(2.5, jiggleScale));
    p[3] = running ? 1 : 0;
    p[4] = hasPrevFrame ? 0 : 1;
    p[5] = this.muscleCount;
    p[6] = this.boneCount;
    p[7] = this.capsuleCount;
    p[8] = this.proxyCount;
    p[9] = poke && poke.active && poke.depth > 0.018 ? 1 : 0;
    p[10] = poke ? poke.radius : 0.085;
    p[11] = poke?.depth ?? 0;
    p[12] = poke ? poke.worldPos[0] : 0;
    p[13] = poke ? poke.worldPos[1] : 0;
    p[14] = poke ? poke.worldPos[2] : 0;
    p[15] = 0;
    p[16] = this.totalVerts;
    p[17] = active ? 1 : 0;
    p[18] = 0;
    p[19] = 0;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, p);
    if (activationLevels.length > 0) {
      this.device.queue.writeBuffer(this.activationBuffer, 0, activationLevels);
    }

    this.boneTransformScratch.set(
      boneSkinMatrices.subarray(0, Math.min(boneSkinMatrices.length, 32 * 16)),
      0,
    );
    this.boneTransformScratch.set(
      boneDualQuats.subarray(0, Math.min(boneDualQuats.length, 32 * 8)),
      32 * 16,
    );
    this.device.queue.writeBuffer(this.boneTransformBuffer, 0, this.boneTransformScratch);

    const runStep = this.muscleCount > 0;
    const runDeform = deformMeshes && this.totalVerts > 0;
    if (runStep || runDeform) {
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, this.bindGroup);
      if (runStep) {
        pass.setPipeline(this.stepPipeline);
        pass.dispatchWorkgroups(Math.ceil(this.muscleCount / WORKGROUP_SIZE));
      }
      if (runDeform) {
        const vGroups = Math.ceil(this.totalVerts / WORKGROUP_SIZE);
        pass.setPipeline(this.deformPipeline);
        pass.dispatchWorkgroups(vGroups);
        if (active) {
          pass.setPipeline(this.normalPipeline);
          pass.dispatchWorkgroups(vGroups);
        }
      }
      pass.end();
    }
  }

  unpackReadback(
    mapped: Float32Array,
    floatOffset: number,
    targets: Map<string, MuscleOutputTarget>,
  ): void {
    for (let r = 0; r < this.ranges.length; r++) {
      const range = this.ranges[r];
      const entry = targets.get(range.muscleId);
      if (!entry) continue;
      const pos = entry.posBuffer;
      const norm = entry.normBuffer;
      const base = floatOffset + range.vertexOffset * 8;
      for (let v = 0; v < range.vertexCount; v++) {
        const s = base + v * 8;
        const d = v * 3;
        pos[d] = mapped[s];
        pos[d + 1] = mapped[s + 1];
        pos[d + 2] = mapped[s + 2];
        norm[d] = mapped[s + 4];
        norm[d + 1] = mapped[s + 5];
        norm[d + 2] = mapped[s + 6];
      }
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buf of [
      this.paramsBuffer,
      this.boneTransformBuffer,
      this.osteoBuffer,
      this.descBuffer,
      this.stateBuffer,
      this.activationBuffer,
      this.couplingBuffer,
      this.meshVertBuffer,
      this.meshTriCsrBuffer,
      this.meshOutBuffer,
    ]) {
      try {
        buf.destroy();
      } catch {
        /* Ignore already-lost device */
      }
    }
  }
}
