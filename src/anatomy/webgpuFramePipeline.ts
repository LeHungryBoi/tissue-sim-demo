/*
 * Purpose: Unified single-submit WebGPU compute pipeline orchestrating muscles, fat, skin, and fascia.
 * Inputs: Shared GPUDevice, skeleton/muscle/fat/skin/fascia runtime data, pose matrices, physics settings.
 * Outputs: Deformed positions/normals unpacked in one batched GPU->CPU readback; falls back cleanly on error.
 * To change individual compute kernels, edit webgpuMuscleShader.ts, webgpuSoftBodyShader.ts, or webgpuSkinDeformShader.ts.
 */
import type { MuscleMeshData } from './muscleGeometry';
import type { MuscleSimBuffers } from './musclePhysics';
import type { ActivePokeInput } from './pokeProbe';
import type { SelfCollisionContext } from './selfCollision';
import type { FatSimBuffers } from './softBody';
import type { LegacyFatPhysicsSettings, LegacyFatSimBuffers } from './legacySoftBody';
import {
  createLegacyWebGpuFatSimulation,
  type LegacyWebGpuFatSimulation,
} from './legacyWebGpuSoftBody';
import {
  createWebGpuFatSimulation,
  type WebGpuFatSimulation,
} from './webgpuSoftBody';
import {
  buildBoneDualQuats,
  getSharedWebGpuDevice,
  isSharedWebGpuUnavailable,
  packSelfCollisionUniform,
  WEBGPU_MAX_BONES,
  WEBGPU_SELF_COLLISION_FLOATS,
} from './webgpuDevice';
import { WebGpuMusclePipeline, type MuscleOutputTarget } from './webgpuMuscleSim';
import { WebGpuMeshDeformer } from './webgpuSkinDeform';
import type {
  FasciaMeshData,
  FatPhysicsSettings,
  FatSolverMode,
  FatVoxel,
  MuscleDef,
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
  UnifiedSkinMeshData,
} from './types';

const REDUCE_MAX_DISP_SHADER = /* wgsl */ `
struct ReduceInfo {
  count: u32,
  strideVec4: u32,
  dispVec4Offset: u32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> info: ReduceInfo;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outMax: array<f32>;
var<workgroup> sharedMax: array<f32, 256>;

@compute @workgroup_size(256)
fn reduceMaxDisp(@builtin(local_invocation_id) lidVec: vec3<u32>) {
  let lid = lidVec.x;
  var localMax: f32 = 0.0;
  var i: u32 = lid;
  loop {
    if (i >= info.count) { break; }
    let d = src[i * info.strideVec4 + info.dispVec4Offset].xyz;
    let lenSq = dot(d, d);
    if (lenSq > localMax) { localMax = lenSq; }
    i = i + 256u;
  }
  sharedMax[lid] = localMax;
  workgroupBarrier();
  var stride: u32 = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) {
      sharedMax[lid] = max(sharedMax[lid], sharedMax[lid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u) {
    outMax[0] = sqrt(sharedMax[0]);
  }
}
`;

class WebGpuMaxDispReducer {
  readonly outBuffer: any;
  private readonly infoBuffer: any;
  private readonly bgl: any;
  private readonly pipeline: any;
  private readonly infoScratch = new Uint32Array(4);
  private bindGroup: any = null;
  private boundSrc: any = null;
  private disposed = false;

  constructor(private readonly device: any) {
    const usage = (globalThis as any).GPUBufferUsage;
    const shaderStage = (globalThis as any).GPUShaderStage;
    this.infoBuffer = device.createBuffer({
      size: 16,
      usage: usage.UNIFORM | usage.COPY_DST,
    });
    this.outBuffer = device.createBuffer({
      size: 16,
      usage: usage.STORAGE | usage.COPY_SRC,
    });
    const module = device.createShaderModule({ code: REDUCE_MAX_DISP_SHADER });
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pipeline = device.createComputePipeline({
      layout,
      compute: { module, entryPoint: 'reduceMaxDisp' },
    });
  }

  encode(encoder: any, srcBuffer: any, count: number, strideVec4: number, dispVec4Offset: number): void {
    if (this.disposed || count <= 0) return;
    if (!this.bindGroup || this.boundSrc !== srcBuffer) {
      this.boundSrc = srcBuffer;
      this.bindGroup = this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.infoBuffer } },
          { binding: 1, resource: { buffer: srcBuffer } },
          { binding: 2, resource: { buffer: this.outBuffer } },
        ],
      });
    }
    this.infoScratch[0] = count;
    this.infoScratch[1] = strideVec4;
    this.infoScratch[2] = dispVec4Offset;
    this.infoScratch[3] = 0;
    this.device.queue.writeBuffer(this.infoBuffer, 0, this.infoScratch);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    try { this.infoBuffer.destroy(); } catch { /* ignore */ }
    try { this.outBuffer.destroy(); } catch { /* ignore */ }
  }
}

export interface WebGpuFrameStepInput {
  fatSolver: FatSolverMode;
  simActive: boolean;
  running: boolean;
  dt: number;
  jiggleScale: number;
  fatPhysics: FatPhysicsSettings;
  legacyBulge: number;
  poke: ActivePokeInput | null;
  bones: SkeletonBone[];
  joints: SkeletonJoint[];
  muscles: MuscleDef[];
  osteoProxies: OsteologyProxy[];
  boneIndexById: Map<string, number>;
  boneSkinMatrices: Float32Array;
  selfCollision: SelfCollisionContext;
  voxels: FatVoxel[];
  voxelStiffnessDirty: boolean;
  simBuffers: FatSimBuffers;
  legacySimBuffers: LegacyFatSimBuffers | null;
  muscleSimBuffers: MuscleSimBuffers;
  unifiedSkin: UnifiedSkinMeshData;
  unifiedFascia: FasciaMeshData | null;
  muscleTargets: Map<string, MuscleOutputTarget>;
  skinPosOut: Float32Array | null;
  skinNormOut: Float32Array | null;
  fasciaPosOut: Float32Array | null;
  fasciaNormOut: Float32Array | null;
  wantMuscles: boolean;
  wantSkin: boolean;
  wantFascia: boolean;
  wantFatVoxels: boolean;
  isStale?: () => boolean;
}

export interface WebGpuFrameStepResult {
  usedGpu: boolean;
  failed: boolean;
  aborted: boolean;
  maxDisp: number;
}

export interface WebGpuAnatomyPipeline {
  readonly isAvailable: boolean;
  resetStates(): void;
  step(input: WebGpuFrameStepInput): Promise<WebGpuFrameStepResult>;
  dispose(): void;
}

function align16(bytes: number): number {
  return (bytes + 15) & ~15;
}

class WebGpuAnatomyPipelineImpl implements WebGpuAnatomyPipeline {
  private readonly maxDispReducer: WebGpuMaxDispReducer;
  private readonly boneDqScratch = new Float32Array(WEBGPU_MAX_BONES * 8);
  private readonly selfCollisionScratch = new Float32Array(WEBGPU_SELF_COLLISION_FLOATS);
  private readonly restMeshScratch = new Map<string, MuscleMeshData>();

  private musclePipeline: WebGpuMusclePipeline | null = null;
  private lastMuscles: MuscleDef[] | null = null;
  private lastMuscleSim: MuscleSimBuffers | null = null;
  private lastBones: SkeletonBone[] | null = null;
  private lastJoints: SkeletonJoint[] | null = null;

  private xpbdFat: WebGpuFatSimulation | null = null;
  private legacyFat: LegacyWebGpuFatSimulation | null = null;
  private lastFatSolver: FatSolverMode | null = null;
  private lastVoxels: FatVoxel[] | null = null;
  private lastSimBuffers: FatSimBuffers | null = null;
  private lastLegacySimBuffers: LegacyFatSimBuffers | null = null;
  private fatRebuildPromise: Promise<void> | null = null;

  private skinDeformer: WebGpuMeshDeformer | null = null;
  private lastSkin: UnifiedSkinMeshData | null = null;
  private lastSkinVoxelCount = -1;

  private fasciaDeformer: WebGpuMeshDeformer | null = null;
  private lastFascia: FasciaMeshData | null = null;
  private lastFasciaVoxelCount = -1;

  private readbackBuffer: any = null;
  private readbackCapacity = 0;
  private disposed = false;
  private lost = false;

  constructor(private readonly device: any) {
    this.maxDispReducer = new WebGpuMaxDispReducer(device);
    device.lost?.then?.(() => {
      this.lost = true;
    });
  }

  get isAvailable(): boolean {
    return !this.disposed && !this.lost;
  }

  resetStates(): void {
    this.musclePipeline?.resetState();
    this.xpbdFat?.resetState();
    this.legacyFat?.resetState();
    this.skinDeformer?.resetCouplingThrottle();
  }

  private ensureReadbackBuffer(bytes: number): any {
    if (this.readbackBuffer && this.readbackCapacity >= bytes) {
      return this.readbackBuffer;
    }
    if (this.readbackBuffer) {
      try { this.readbackBuffer.destroy(); } catch { /* ignore */ }
    }
    const usage = (globalThis as any).GPUBufferUsage;
    const cap = align16(Math.max(256, bytes));
    this.readbackBuffer = this.device.createBuffer({
      size: cap,
      usage: usage.MAP_READ | usage.COPY_DST,
    });
    this.readbackCapacity = cap;
    return this.readbackBuffer;
  }

  private ensureMusclePipeline(input: WebGpuFrameStepInput): void {
    if (
      this.musclePipeline &&
      this.lastMuscles === input.muscles &&
      this.lastMuscleSim === input.muscleSimBuffers &&
      this.lastBones === input.bones &&
      this.lastJoints === input.joints
    ) {
      return;
    }
    this.musclePipeline?.dispose();
    this.restMeshScratch.clear();
    input.muscleTargets.forEach((entry, id) => {
      const rest = (entry as MuscleOutputTarget & { restData?: MuscleMeshData }).restData;
      if (rest) this.restMeshScratch.set(id, rest);
    });
    this.musclePipeline = new WebGpuMusclePipeline(
      this.device,
      input.muscles,
      this.restMeshScratch,
      input.bones,
      input.joints,
      input.osteoProxies,
      input.boneIndexById,
    );
    this.lastMuscles = input.muscles;
    this.lastMuscleSim = input.muscleSimBuffers;
    this.lastBones = input.bones;
    this.lastJoints = input.joints;
  }

  private async ensureFatPipeline(input: WebGpuFrameStepInput): Promise<void> {
    const needsRebuild =
      this.lastFatSolver !== input.fatSolver ||
      this.lastVoxels !== input.voxels ||
      (input.fatSolver === 'xpbd' && (!this.xpbdFat || this.lastSimBuffers !== input.simBuffers)) ||
      (input.fatSolver === 'legacy' && (!this.legacyFat || this.lastLegacySimBuffers !== input.legacySimBuffers));

    if (!needsRebuild) {
      if (input.voxelStiffnessDirty) {
        if (input.fatSolver === 'legacy') {
          this.legacyFat?.updateVoxelData(input.voxels);
        } else {
          this.xpbdFat?.updateVoxelData(input.voxels);
        }
      }
      return;
    }

    if (this.fatRebuildPromise) {
      await this.fatRebuildPromise;
      return;
    }

    const rebuild = (async () => {
      this.xpbdFat?.dispose();
      this.xpbdFat = null;
      this.legacyFat?.dispose();
      this.legacyFat = null;
      this.lastFatSolver = input.fatSolver;
      this.lastVoxels = input.voxels;
      this.lastSimBuffers = input.simBuffers;
      this.lastLegacySimBuffers = input.legacySimBuffers;

      if (input.voxels.length === 0) return;
      if (input.fatSolver === 'legacy') {
        this.legacyFat = await createLegacyWebGpuFatSimulation(
          input.voxels,
          input.bones.length,
          this.device,
        );
      } else {
        this.xpbdFat = await createWebGpuFatSimulation(
          input.voxels,
          input.bones.length,
          input.simBuffers,
          this.device,
        );
      }
    })();

    this.fatRebuildPromise = rebuild;
    try {
      await rebuild;
    } finally {
      if (this.fatRebuildPromise === rebuild) {
        this.fatRebuildPromise = null;
      }
    }
  }

  private ensureMeshDeformers(input: WebGpuFrameStepInput): void {
    const voxCount = input.voxels.length;
    if (
      !this.skinDeformer ||
      this.lastSkin !== input.unifiedSkin ||
      this.lastSkinVoxelCount !== voxCount
    ) {
      this.skinDeformer?.dispose();
      this.skinDeformer = new WebGpuMeshDeformer(
        this.device,
        input.unifiedSkin,
        voxCount,
        false,
      );
      this.lastSkin = input.unifiedSkin;
      this.lastSkinVoxelCount = voxCount;
    }

    if (input.unifiedFascia) {
      if (
        !this.fasciaDeformer ||
        this.lastFascia !== input.unifiedFascia ||
        this.lastFasciaVoxelCount !== voxCount
      ) {
        this.fasciaDeformer?.dispose();
        this.fasciaDeformer = new WebGpuMeshDeformer(
          this.device,
          input.unifiedFascia,
          voxCount,
          true,
        );
        this.lastFascia = input.unifiedFascia;
        this.lastFasciaVoxelCount = voxCount;
      }
    } else if (this.fasciaDeformer) {
      this.fasciaDeformer.dispose();
      this.fasciaDeformer = null;
      this.lastFascia = null;
      this.lastFasciaVoxelCount = -1;
    }
  }

  async step(input: WebGpuFrameStepInput): Promise<WebGpuFrameStepResult> {
    if (this.disposed || this.lost) {
      return { usedGpu: false, failed: true, aborted: false, maxDisp: 0 };
    }
    try {
      const rebuiltSync =
        !this.musclePipeline ||
        this.lastMuscles !== input.muscles ||
        this.lastMuscleSim !== input.muscleSimBuffers ||
        this.lastBones !== input.bones ||
        this.lastJoints !== input.joints ||
        !this.skinDeformer ||
        this.lastSkin !== input.unifiedSkin ||
        this.lastSkinVoxelCount !== input.voxels.length ||
        (input.unifiedFascia &&
          (!this.fasciaDeformer ||
            this.lastFascia !== input.unifiedFascia ||
            this.lastFasciaVoxelCount !== input.voxels.length));
      if (rebuiltSync) this.device.pushErrorScope?.('validation');
      this.ensureMusclePipeline(input);
      this.ensureMeshDeformers(input);
      if (rebuiltSync) {
        const valErr = await this.device.popErrorScope?.();
        if (valErr) throw valErr;
      }
      await this.ensureFatPipeline(input);
      if (this.disposed || this.lost || input.isStale?.()) {
        return { usedGpu: false, failed: false, aborted: true, maxDisp: 0 };
      }

      const fatBackend = input.fatSolver === 'legacy' ? this.legacyFat : this.xpbdFat;
      if (input.voxels.length > 0 && !fatBackend) {
        return { usedGpu: false, failed: true, aborted: false, maxDisp: 0 };
      }

      const boneDqs = buildBoneDualQuats(input.boneSkinMatrices, this.boneDqScratch);
      const scUniform = packSelfCollisionUniform(input.selfCollision, this.selfCollisionScratch);
      const encoder = this.device.createCommandEncoder();

      // 1. Muscle physics + optional batched 219-muscle mesh deformation
      const musclePipe = this.musclePipeline!;
      const doMusclesOut = input.wantMuscles && musclePipe.totalVerts > 0;
      musclePipe.encode(
        encoder,
        input.boneSkinMatrices,
        boneDqs,
        input.dt,
        input.jiggleScale,
        input.running,
        input.muscleSimBuffers.hasPrevFrame,
        input.poke,
        input.muscleSimBuffers.activationLevels,
        doMusclesOut,
        input.simActive,
      );

      // 2. Skin-to-fat membrane coupling (XPBD only)
      const skinDef = this.skinDeformer!;
      if (input.fatSolver === 'xpbd' && input.voxels.length > 0) {
        skinDef.encodeSkinToFatCoupling(encoder, boneDqs, input.simActive);
      }

      // 3. Fat voxel solver + 4-byte maxDisp reduction
      let hasFatOut = false;
      if (fatBackend && input.voxels.length > 0) {
        hasFatOut = true;
        if (input.fatSolver === 'legacy' && input.legacySimBuffers) {
          (fatBackend as LegacyWebGpuFatSimulation).encodeStep(
            encoder,
            input.legacySimBuffers,
            input.boneSkinMatrices,
            input.dt,
            input.jiggleScale,
            input.running,
            { ...input.fatPhysics, bulge: input.legacyBulge },
            input.poke,
          );
        } else {
          (fatBackend as WebGpuFatSimulation).encodeStep(
            encoder,
            input.simBuffers,
            input.boneSkinMatrices,
            input.dt,
            input.jiggleScale,
            input.running,
            input.fatPhysics,
            input.poke,
            input.muscleSimBuffers,
            scUniform,
            skinDef.skinPullBuffer,
            musclePipe.couplingBuffer,
            musclePipe.muscleCount,
          );
        }
        this.maxDispReducer.encode(
          encoder,
          fatBackend.outputBuffer,
          fatBackend.voxelCount,
          fatBackend.outputVec4Stride,
          fatBackend.dispVec4Offset,
        );
      }

      // 4. Outer skin & fascia deformation (reads fatOutput + muscleStates directly in VRAM)
      const hasFatDisp = hasFatOut && input.simActive;
      const fatStride = fatBackend ? fatBackend.outputVec4Stride : 3;
      const fatSkinOff = fatBackend ? fatBackend.skinDispVec4Offset : 1;
      const doSkinOut = Boolean(
        input.wantSkin && input.skinPosOut && input.skinNormOut && skinDef.vCount > 0,
      );
      if (doSkinOut) {
        skinDef.encodeDeform(
          encoder,
          boneDqs,
          scUniform,
          fatBackend ? fatBackend.outputBuffer : null,
          musclePipe.stateBuffer,
          musclePipe.muscleCount,
          input.simActive,
          hasFatDisp,
          fatStride,
          fatSkinOff,
        );
      }

      const fasciaDef = this.fasciaDeformer;
      const doFasciaOut = Boolean(
        fasciaDef &&
          input.wantFascia &&
          input.fasciaPosOut &&
          input.fasciaNormOut &&
          fasciaDef.vCount > 0,
      );
      if (doFasciaOut && fasciaDef) {
        fasciaDef.encodeDeform(
          encoder,
          boneDqs,
          scUniform,
          fatBackend ? fatBackend.outputBuffer : null,
          musclePipe.stateBuffer,
          musclePipe.muscleCount,
          input.simActive,
          hasFatDisp,
          fatStride,
          fatSkinOff,
        );
      }

      // 5. Pack single staging copy into one readback buffer
      let cursor = 0;
      const maxDispByteOff = cursor;
      if (hasFatOut) {
        cursor = align16(cursor + 16);
      }
      const skinByteOff = cursor;
      if (doSkinOut) {
        cursor = align16(cursor + skinDef.readbackBytes);
      }
      const fasciaByteOff = cursor;
      if (doFasciaOut && fasciaDef) {
        cursor = align16(cursor + fasciaDef.readbackBytes);
      }
      const muscleByteOff = cursor;
      if (doMusclesOut) {
        cursor = align16(cursor + musclePipe.meshReadbackBytes);
      }
      const doFatReadback = Boolean(hasFatOut && input.wantFatVoxels && fatBackend);
      const fatByteOff = cursor;
      const fatReadbackBytes = fatBackend
        ? fatBackend.voxelCount * fatBackend.outputVec4Stride * 16
        : 0;
      if (doFatReadback) {
        cursor = align16(cursor + fatReadbackBytes);
      }

      if (cursor === 0) {
        this.device.queue.submit([encoder.finish()]);
        input.muscleSimBuffers.hasPrevFrame = true;
        if (input.fatSolver === 'legacy' && input.legacySimBuffers) {
          input.legacySimBuffers.hasPrevFrame = true;
        } else {
          input.simBuffers.hasPrevFrame = true;
        }
        return { usedGpu: true, failed: false, aborted: false, maxDisp: 0 };
      }

      const readback = this.ensureReadbackBuffer(cursor);
      if (hasFatOut) {
        encoder.copyBufferToBuffer(this.maxDispReducer.outBuffer, 0, readback, maxDispByteOff, 16);
      }
      if (doSkinOut) {
        encoder.copyBufferToBuffer(skinDef.meshOutBuffer, 0, readback, skinByteOff, skinDef.readbackBytes);
      }
      if (doFasciaOut && fasciaDef) {
        encoder.copyBufferToBuffer(fasciaDef.meshOutBuffer, 0, readback, fasciaByteOff, fasciaDef.readbackBytes);
      }
      if (doMusclesOut) {
        encoder.copyBufferToBuffer(musclePipe.meshOutBuffer, 0, readback, muscleByteOff, musclePipe.meshReadbackBytes);
      }
      if (doFatReadback && fatBackend) {
        encoder.copyBufferToBuffer(fatBackend.outputBuffer, 0, readback, fatByteOff, fatReadbackBytes);
      }

      this.device.queue.submit([encoder.finish()]);
      await readback.mapAsync((globalThis as any).GPUMapMode.READ, 0, cursor);

      if (this.disposed || this.lost || input.isStale?.()) {
        try { readback.unmap(); } catch { /* ignore */ }
        return { usedGpu: false, failed: false, aborted: true, maxDisp: 0 };
      }

      const mapped = new Float32Array(readback.getMappedRange(0, cursor));
      const maxDisp = hasFatOut ? mapped[maxDispByteOff >> 2] : 0;

      if (doSkinOut && input.skinPosOut && input.skinNormOut) {
        skinDef.unpackReadback(mapped, skinByteOff >> 2, input.skinPosOut, input.skinNormOut);
      }
      if (doFasciaOut && fasciaDef && input.fasciaPosOut && input.fasciaNormOut) {
        fasciaDef.unpackReadback(mapped, fasciaByteOff >> 2, input.fasciaPosOut, input.fasciaNormOut);
      }
      if (doMusclesOut) {
        musclePipe.unpackReadback(mapped, muscleByteOff >> 2, input.muscleTargets);
      }
      if (doFatReadback && fatBackend) {
        const fBase = fatByteOff >> 2;
        const fStride = fatBackend.outputVec4Stride * 4;
        const wOff = fatBackend.worldPosVec4Offset * 4;
        const dOff = fatBackend.dispVec4Offset * 4;
        const dstBuf =
          input.fatSolver === 'legacy' && input.legacySimBuffers
            ? input.legacySimBuffers
            : input.simBuffers;
        const nVox = Math.min(fatBackend.voxelCount, dstBuf.voxelCount);
        for (let i = 0; i < nVox; i++) {
          const s = fBase + i * fStride;
          const d3 = i * 3;
          dstBuf.voxelDisp[d3] = mapped[s + dOff];
          dstBuf.voxelDisp[d3 + 1] = mapped[s + dOff + 1];
          dstBuf.voxelDisp[d3 + 2] = mapped[s + dOff + 2];
          dstBuf.voxelWorldPos[d3] = mapped[s + wOff];
          dstBuf.voxelWorldPos[d3 + 1] = mapped[s + wOff + 1];
          dstBuf.voxelWorldPos[d3 + 2] = mapped[s + wOff + 2];
        }
      }

      readback.unmap();
      input.muscleSimBuffers.hasPrevFrame = true;
      if (input.fatSolver === 'legacy' && input.legacySimBuffers) {
        input.legacySimBuffers.hasPrevFrame = true;
      } else {
        input.simBuffers.hasPrevFrame = true;
      }
      return { usedGpu: true, failed: false, aborted: false, maxDisp };
    } catch (error) {
      console.warn('Unified WebGPU compute pipeline failed; falling back to CPU.', error);
      this.lost = true;
      return { usedGpu: false, failed: true, aborted: false, maxDisp: 0 };
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.musclePipeline?.dispose();
    this.xpbdFat?.dispose();
    this.legacyFat?.dispose();
    this.skinDeformer?.dispose();
    this.fasciaDeformer?.dispose();
    this.maxDispReducer.dispose();
    if (this.readbackBuffer) {
      try { this.readbackBuffer.destroy(); } catch { /* ignore */ }
      this.readbackBuffer = null;
    }
  }
}

export async function createWebGpuAnatomyPipeline(): Promise<WebGpuAnatomyPipeline | null> {
  if (isSharedWebGpuUnavailable()) return null;
  try {
    const device = await getSharedWebGpuDevice();
    if (!device) return null;
    return new WebGpuAnatomyPipelineImpl(device);
  } catch (error) {
    console.info('Unified WebGPU compute pipeline unavailable; using CPU fallback.', error);
    return null;
  }
}
