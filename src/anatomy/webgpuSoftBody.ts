/*
 * Purpose: Current WebGPU fat simulation backend with CPU fallback.
 * Inputs: FatSimBuffers, FatVoxel[], GPU device, physics settings, poke input.
 * Outputs: WebGpuFatSimulation with step() and read-back of particle state.
 * To change the WGSL kernel or packing, edit webgpuSoftBodyShader.ts; not this file.
 */
import type { MuscleSimBuffers } from './musclePhysics';
import type { SelfCollisionContext } from './selfCollision';
import type { FatPhysicsSettings, FatVoxel } from './types';
import {
  DEFAULT_FAT_PHYSICS,
  resetFatSimBuffers,
  stepFatSimulation,
  type ActivePokeInput,
  type FatSimBuffers,
} from './softBody';
import { computeRawInnerCap, resolveFatSwingTuning } from './skinSwingHeatmap';
import {
  getSharedWebGpuDevice,
  isSharedWebGpuUnavailable,
  packSelfCollisionUniform,
  WEBGPU_SELF_COLLISION_FLOATS,
} from './webgpuDevice';
import {
  packConstraintTopology,
  packInitialAnchors,
  packInitialState,
  WEBGPU_FAT_ANCHOR_FLOATS,
  WEBGPU_FAT_OUTPUT_FLOATS,
  WEBGPU_FAT_PARTICLE_FLOATS,
  WEBGPU_FAT_SHADER,
  WEBGPU_FAT_SOLVER_ITERS,
  WEBGPU_FAT_SUBSTEPS,
} from './webgpuSoftBodyShader';

const WORKGROUP_SIZE = 64;
const PARTICLE_FLOATS = WEBGPU_FAT_PARTICLE_FLOATS;
const ANCHOR_FLOATS = WEBGPU_FAT_ANCHOR_FLOATS;
const OUTPUT_FLOATS = WEBGPU_FAT_OUTPUT_FLOATS;
const SHADER = WEBGPU_FAT_SHADER;

export interface WebGpuFatSimulation {
  readonly outputBuffer: any;
  readonly voxelCount: number;
  readonly outputVec4Stride: number;
  readonly dispVec4Offset: number;
  readonly skinDispVec4Offset: number;
  readonly worldPosVec4Offset: number;
  encodeStep(
    encoder: any,
    sim: FatSimBuffers,
    boneSkinMatrices: Float32Array,
    dtRaw: number,
    jiggleScale: number,
    running: boolean,
    fatPhysics: FatPhysicsSettings,
    poke: ActivePokeInput | null,
    muscleSim?: MuscleSimBuffers | null,
    selfCollisionUniform?: Float32Array | null,
    externalSkinPullBuf?: any,
    externalMuscleCouplingBuf?: any,
    externalMuscleCount?: number,
  ): void;
  updateVoxelData(voxels: FatVoxel[]): void;
  resetState(): void;
  markLost(): void;
  step(
    sim: FatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: FatPhysicsSettings, poke: ActivePokeInput | null,
    muscleSim?: MuscleSimBuffers | null,
    selfCollision?: SelfCollisionContext | null,
  ): Promise<number>;
  dispose(): void;
}

function packFatVoxelData(voxels: FatVoxel[], out: Float32Array): void {
  const count = voxels.length;
  for (let i = 0; i < count; i++) {
    const v = voxels[i], o = i * 16;
    const partA = Math.max(0, Math.min(255, v.compartmentId ?? 0));
    out[o] = v.x; out[o + 1] = v.y;
    out[o + 2] = v.z; out[o + 3] = v.muscleDist;
    out[o + 4] = v.muscleNormal[0];
    out[o + 5] = v.muscleNormal[1];
    out[o + 6] = v.muscleNormal[2];
    out[o + 7] = v.stiffness;
    out[o + 8] = v.boneIndex + partA * 256;
    out[o + 9] = v.secondaryBoneIndex;
    out[o + 10] = v.primaryBoneWeight;
    out[o + 11] = v.nearestMuscleIndex ?? -1;
    out[o + 12] = v.muscleInfluence ?? 0;
    out[o + 13] = v.fasciaStiffness ?? 0.30;
    out[o + 14] = v.boneDist ?? v.muscleDist;
    out[o + 15] = v.muscleAxialT ?? 0.5;
  }
}

class WebGpuFatSimulationImpl implements WebGpuFatSimulation {
  readonly outputBuffer: any;
  readonly voxelCount: number;
  readonly outputVec4Stride = 3;
  readonly dispVec4Offset = 0;
  readonly skinDispVec4Offset = 1;
  readonly worldPosVec4Offset = 2;

  private readonly count: number;
  private readonly paramsBuffer: any;
  private readonly selfCollisionBuffer: any;
  private readonly voxelBuffer: any;
  private readonly boneMatrixBuffer: any;
  private readonly topologyBuffer: any;
  private readonly anchorBuffer: any;
  private readonly particleBuffer: any;
  private readonly constraintLambdaBuffer: any;
  private readonly skinPullBuffer: any;
  private readonly readbackBuffer: any;
  private readonly bindGroupLayout: any;
  private readonly pipelines: Record<string, any>;
  private readonly boneCount: number;
  private readonly edgeCount: number;
  private readonly tetraCount: number;
  private readonly muscleUploadScratch = new Float32Array(256 * 4);
  private readonly paramsScratch = new Float32Array(40);
  private readonly selfCollisionScratch = new Float32Array(WEBGPU_SELF_COLLISION_FLOATS);
  private readonly skinPullScratch: Float32Array;
  private readonly voxelDataScratch: Float32Array;
  private bindGroup: any = null;
  private boundSkinPullRef: any = null;
  private uploadedInitialState = false;
  private disposed = false;
  private lost = false;

  constructor(
    private readonly device: any,
    voxels: FatVoxel[],
    boneCount: number,
    sim: FatSimBuffers,
  ) {
    this.count = voxels.length;
    this.voxelCount = voxels.length;
    this.boneCount = boneCount;
    const usage = (globalThis as any).GPUBufferUsage;
    const shaderStage = (globalThis as any).GPUShaderStage;
    const storageCopy = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
    const create = (size: number, flags: number) =>
      device.createBuffer({ size: Math.max(16, size), usage: flags });

    this.voxelDataScratch = new Float32Array(this.count * 16);
    packFatVoxelData(voxels, this.voxelDataScratch);
    this.skinPullScratch = new Float32Array(Math.max(1, this.count) * 4);

    const topology = packConstraintTopology(sim);
    this.edgeCount = sim.constraintEdges.length / 2;
    this.tetraCount = sim.tetrahedra.length / 4;
    const lambdaCount = this.edgeCount * 2 + this.tetraCount * 2;
    const initialLambdas = new Float32Array(Math.max(1, lambdaCount));

    this.paramsBuffer = create(160, usage.UNIFORM | usage.COPY_DST);
    this.selfCollisionBuffer = create(WEBGPU_SELF_COLLISION_FLOATS * 4, usage.UNIFORM | usage.COPY_DST);
    this.voxelBuffer = create(this.voxelDataScratch.byteLength, storageCopy);
    // Reserve space after bone matrices for up to 256 live muscle coupling vec4s (covers all 219 muscles)
    this.boneMatrixBuffer = create(Math.max(64, boneCount * 64 + 256 * 16), storageCopy);
    this.topologyBuffer = create(topology.byteLength, storageCopy);
    this.anchorBuffer = create(this.count * ANCHOR_FLOATS * 4, storageCopy);
    this.particleBuffer = create(this.count * PARTICLE_FLOATS * 4, storageCopy);
    this.constraintLambdaBuffer = create(initialLambdas.byteLength, storageCopy);
    this.outputBuffer = create(this.count * OUTPUT_FLOATS * 4, storageCopy);
    this.skinPullBuffer = create(Math.max(1, this.count) * 16, storageCopy);
    this.readbackBuffer = create(this.count * OUTPUT_FLOATS * 4, usage.MAP_READ | usage.COPY_DST);

    device.queue.writeBuffer(this.voxelBuffer, 0, this.voxelDataScratch);
    device.queue.writeBuffer(this.topologyBuffer, 0, topology);
    device.queue.writeBuffer(this.constraintLambdaBuffer, 0, initialLambdas);

    const shader = device.createShaderModule({ code: SHADER });
    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 9, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
    const pipeline = (entryPoint: string) => device.createComputePipeline({
      layout, compute: { module: shader, entryPoint },
    });
    this.pipelines = {
      prepare: pipeline('prepare'),
      integrate: pipeline('integrate'),
      couple: pipeline('couple'),
      resetConstraintLambdas: pipeline('resetConstraintLambdas'),
      solveEdges: pipeline('solveEdges'),
      solveTetrahedra: pipeline('solveTetrahedra'),
      solveConstraints: pipeline('solveConstraints'),
      applyConstraintCorrection: pipeline('applyConstraintCorrection'),
      updateConstraintVelocity: pipeline('updateConstraintVelocity'),
      finish: pipeline('finish'),
    };
    this.ensureBindGroup(this.skinPullBuffer);
  }

  private ensureBindGroup(skinPullBuf: any): void {
    const target = skinPullBuf ?? this.skinPullBuffer;
    if (this.bindGroup && this.boundSkinPullRef === target) return;
    this.boundSkinPullRef = target;
    this.bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: this.voxelBuffer } },
        { binding: 2, resource: { buffer: this.boneMatrixBuffer } },
        { binding: 3, resource: { buffer: this.topologyBuffer } },
        { binding: 4, resource: { buffer: this.anchorBuffer } },
        { binding: 5, resource: { buffer: this.particleBuffer } },
        { binding: 6, resource: { buffer: this.constraintLambdaBuffer } },
        { binding: 7, resource: { buffer: this.outputBuffer } },
        { binding: 8, resource: { buffer: target } },
        { binding: 9, resource: { buffer: this.selfCollisionBuffer } },
      ],
    });
  }

  updateVoxelData(voxels: FatVoxel[]): void {
    if (this.disposed || voxels.length !== this.count) return;
    packFatVoxelData(voxels, this.voxelDataScratch);
    this.device.queue.writeBuffer(this.voxelBuffer, 0, this.voxelDataScratch);
  }

  resetState(): void {
    this.uploadedInitialState = false;
  }

  encodeStep(
    encoder: any,
    sim: FatSimBuffers,
    boneSkinMatrices: Float32Array,
    dtRaw: number,
    jiggleScale: number,
    running: boolean,
    fatPhysics: FatPhysicsSettings = DEFAULT_FAT_PHYSICS,
    poke: ActivePokeInput | null = null,
    muscleSim: MuscleSimBuffers | null = null,
    selfCollisionUniform: Float32Array | null = null,
    externalSkinPullBuf: any = null,
    externalMuscleCouplingBuf: any = null,
    externalMuscleCount = 0,
  ): void {
    if (this.disposed || this.lost) throw new Error('WebGPU tissue simulation lost its device');
    if (this.count !== sim.voxelCount) {
      throw new Error(`WebGPU voxel count mismatch (${this.count} vs ${sim.voxelCount})`);
    }
    this.ensureBindGroup(externalSkinPullBuf);

    if (!this.uploadedInitialState || !sim.hasPrevFrame) {
      this.device.queue.writeBuffer(this.particleBuffer, 0, packInitialState(sim));
      this.device.queue.writeBuffer(this.anchorBuffer, 0, packInitialAnchors(sim));
      this.uploadedInitialState = true;
    }

    const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
    const substeps = WEBGPU_FAT_SUBSTEPS;
    const solverIterations = WEBGPU_FAT_SOLVER_ITERS;
    const mCount = externalMuscleCouplingBuf
      ? Math.min(256, externalMuscleCount)
      : muscleSim
        ? Math.min(256, muscleSim.muscleCount)
        : 0;
    const params = this.paramsScratch;
    params[0] = dt;
    params[1] = 1 / dt;
    params[2] = dt / substeps;
    const softScale = Math.max(0, Math.min(4.0, fatPhysics.softness));
    params[3] = Math.max(0, jiggleScale) * softScale;
    params[4] = softScale;
    params[5] = Math.max(0.05, Math.min(1.6, fatPhysics.damping));
    params[6] = Math.max(0, Math.min(1, fatPhysics.coupling));
    params[7] = this.boneCount;
    params[8] = poke && poke.active && poke.depth > 0.0005 ? 1 : 0;
    params[9] = poke ? Math.max(0.02, poke.radius) : 0.08;
    params[10] = params[9] * params[9];
    params[11] = poke?.depth ?? 0;
    if (poke) {
      params[12] = poke.worldPos[0]; params[13] = poke.worldPos[1]; params[14] = poke.worldPos[2];
      params[16] = poke.dir[0]; params[17] = poke.dir[1]; params[18] = poke.dir[2];
    } else {
      params[12] = 0; params[13] = 0; params[14] = 0;
      params[16] = 0; params[17] = 0; params[18] = 0;
    }
    params[20] = running ? 1 : 0;
    params[21] = sim.hasPrevFrame ? 0 : 1;
    params[22] = this.count;
    params[23] = mCount;
    const fasciaBiasScale = Math.max(
      0,
      Math.min(1.5, fatPhysics.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness),
    );
    const tuning = resolveFatSwingTuning(fatPhysics);
    params[24] = fasciaBiasScale;
    params[25] = fasciaBiasScale * 0.9;
    params[26] = selfCollisionUniform && selfCollisionUniform[0] > 0.5 ? 1 : 0;
    params[27] = tuning.couplingCapDrop;
    params[28] = tuning.inertiaXZ;
    params[29] = tuning.inertiaY;
    params[30] = tuning.accelLimitXZ;
    params[31] = tuning.accelLimitY;
    params[32] = tuning.runDamping;
    params[33] = tuning.couplingStiff;
    params[34] = tuning.skinPullScale;
    params[35] = tuning.depthSwing;
    params[36] = tuning.depthAnchorDrop;
    params[37] = computeRawInnerCap(tuning.maxSwingCap);
    params[38] = tuning.maxSwingCap;
    params[39] = tuning.tetherKnee;

    this.device.queue.writeBuffer(this.paramsBuffer, 0, params);
    this.device.queue.writeBuffer(
      this.boneMatrixBuffer,
      0,
      boneSkinMatrices.subarray(0, Math.min(boneSkinMatrices.length, this.boneCount * 16)),
    );
    if (selfCollisionUniform) {
      this.device.queue.writeBuffer(this.selfCollisionBuffer, 0, selfCollisionUniform);
    }

    if (!externalSkinPullBuf) {
      if (sim.skinPullForce.length >= this.count * 3) {
        for (let i = 0; i < this.count; i++) {
          const s = i * 3;
          const d = i * 4;
          this.skinPullScratch[d] = sim.skinPullForce[s];
          this.skinPullScratch[d + 1] = sim.skinPullForce[s + 1];
          this.skinPullScratch[d + 2] = sim.skinPullForce[s + 2];
          this.skinPullScratch[d + 3] = 0;
        }
      } else {
        this.skinPullScratch.fill(0);
      }
      this.device.queue.writeBuffer(this.skinPullBuffer, 0, this.skinPullScratch);
    }

    if (externalMuscleCouplingBuf && mCount > 0) {
      encoder.copyBufferToBuffer(
        externalMuscleCouplingBuf,
        0,
        this.boneMatrixBuffer,
        this.boneCount * 64,
        mCount * 16,
      );
    } else if (muscleSim && mCount > 0) {
      for (let m = 0; m < mCount; m++) {
        const m3 = m * 3;
        const o4 = m * 4;
        this.muscleUploadScratch[o4] = muscleSim.bellyLag[m3] + muscleSim.boneWrapPush[m3];
        this.muscleUploadScratch[o4 + 1] = muscleSim.bellyLag[m3 + 1] + muscleSim.boneWrapPush[m3 + 1];
        this.muscleUploadScratch[o4 + 2] = muscleSim.bellyLag[m3 + 2] + muscleSim.boneWrapPush[m3 + 2];
        this.muscleUploadScratch[o4 + 3] = (muscleSim.contractionBulges[m] ?? 0) * 0.024;
      }
      this.device.queue.writeBuffer(
        this.boneMatrixBuffer,
        this.boneCount * 64,
        this.muscleUploadScratch.subarray(0, mCount * 4),
      );
    }

    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.bindGroup);
    const dispatch = (computePipeline: any, itemCount = this.count) => {
      if (itemCount <= 0) return;
      pass.setPipeline(computePipeline);
      pass.dispatchWorkgroups(Math.ceil(itemCount / WORKGROUP_SIZE));
    };

    dispatch(this.pipelines.prepare);
    for (let substep = 0; substep < substeps; substep++) {
      dispatch(this.pipelines.integrate);
      dispatch(this.pipelines.couple);
      if (params[6] > 1e-4) {
        dispatch(this.pipelines.resetConstraintLambdas);
        for (let iteration = 0; iteration < solverIterations; iteration++) {
          dispatch(this.pipelines.solveEdges, this.edgeCount);
          dispatch(this.pipelines.solveTetrahedra, this.tetraCount);
          dispatch(this.pipelines.solveConstraints);
          dispatch(this.pipelines.applyConstraintCorrection);
        }
        dispatch(this.pipelines.updateConstraintVelocity);
      }
    }
    dispatch(this.pipelines.finish);
    pass.end();
  }

  async step(
    sim: FatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: FatPhysicsSettings = DEFAULT_FAT_PHYSICS,
    poke: ActivePokeInput | null = null,
    muscleSim: MuscleSimBuffers | null = null,
    selfCollision: SelfCollisionContext | null = null,
  ): Promise<number> {
    if (this.count !== voxels.length || this.count !== sim.voxelCount) {
      throw new Error(`WebGPU voxel count mismatch (${this.count} vs ${voxels.length})`);
    }
    const scUniform = selfCollision
      ? packSelfCollisionUniform(selfCollision, this.selfCollisionScratch)
      : null;
    const encoder = this.device.createCommandEncoder();
    this.encodeStep(
      encoder,
      sim,
      boneSkinMatrices,
      dtRaw,
      jiggleScale,
      running,
      fatPhysics,
      poke,
      muscleSim,
      scUniform,
    );
    encoder.copyBufferToBuffer(this.outputBuffer, 0, this.readbackBuffer, 0, this.count * OUTPUT_FLOATS * 4);
    this.device.queue.submit([encoder.finish()]);

    await this.readbackBuffer.mapAsync((globalThis as any).GPUMapMode.READ);
    const mapped = new Float32Array(this.readbackBuffer.getMappedRange());
    let maxDisp = 0;
    for (let i = 0; i < this.count; i++) {
      const source = i * OUTPUT_FLOATS, destination = i * 3;
      const dx = mapped[source], dy = mapped[source + 1], dz = mapped[source + 2];
      const sdx = mapped[source + 4], sdy = mapped[source + 5], sdz = mapped[source + 6];
      const wx = mapped[source + 8], wy = mapped[source + 9], wz = mapped[source + 10];
      sim.voxelDisp[destination] = dx;
      sim.voxelDisp[destination + 1] = dy;
      sim.voxelDisp[destination + 2] = dz;
      sim.skinDisp[destination] = sdx;
      sim.skinDisp[destination + 1] = sdy;
      sim.skinDisp[destination + 2] = sdz;
      sim.muscleOffset[destination] = sdx - dx;
      sim.muscleOffset[destination + 1] = sdy - dy;
      sim.muscleOffset[destination + 2] = sdz - dz;
      sim.anchorWorldPos[destination] = wx - dx;
      sim.anchorWorldPos[destination + 1] = wy - dy;
      sim.anchorWorldPos[destination + 2] = wz - dz;
      sim.voxelWorldPos[destination] = wx;
      sim.voxelWorldPos[destination + 1] = wy;
      sim.voxelWorldPos[destination + 2] = wz;
      const d = Math.hypot(dx, dy, dz);
      if (d > maxDisp) maxDisp = d;
    }
    this.readbackBuffer.unmap();
    sim.hasPrevFrame = true;
    return maxDisp;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buffer of [
      this.paramsBuffer, this.selfCollisionBuffer, this.voxelBuffer, this.boneMatrixBuffer,
      this.topologyBuffer, this.anchorBuffer, this.particleBuffer, this.constraintLambdaBuffer,
      this.outputBuffer, this.skinPullBuffer, this.readbackBuffer,
    ]) {
      try { buffer.destroy(); } catch { /* Device may already be lost. */ }
    }
  }

  markLost(): void { this.lost = true; }
}

export async function createWebGpuFatSimulation(
  voxels: FatVoxel[], boneCount: number, sim: FatSimBuffers,
  existingDevice?: any,
): Promise<WebGpuFatSimulation | null> {
  if (isSharedWebGpuUnavailable() || voxels.length === 0) return null;
  try {
    const device = existingDevice ?? await getSharedWebGpuDevice();
    if (!device) return null;
    device.pushErrorScope('validation');
    const simulation = new WebGpuFatSimulationImpl(device, voxels, boneCount, sim);
    const validationError = await device.popErrorScope();
    if (validationError) {
      simulation.dispose();
      throw validationError;
    }
    device.lost?.then?.(() => simulation.markLost());
    return simulation;
  } catch (error) {
    console.info('WebGPU tissue simulation unavailable; using CPU fallback.', error);
    return null;
  }
}

export async function stepFatSimulationWithFallback(
  backend: WebGpuFatSimulation | null, sim: FatSimBuffers, voxels: FatVoxel[],
  boneSkinMatrices: Float32Array, boneCenters: Float32Array, dtRaw: number,
  jiggleScale: number, running: boolean, fatPhysics: FatPhysicsSettings,
  poke: ActivePokeInput | null,
  muscleSim: MuscleSimBuffers | null = null,
  selfCollision: SelfCollisionContext | null = null,
): Promise<{ maxDisp: number; webGpuFailed: boolean }> {
  if (backend) {
    try {
      const maxDisp = await backend.step(
        sim, voxels, boneSkinMatrices, dtRaw, jiggleScale, running, fatPhysics, poke, muscleSim, selfCollision,
      );
      return { maxDisp, webGpuFailed: false };
    } catch (error) {
      console.warn('WebGPU tissue simulation failed; switching to CPU fallback.', error);
      backend.dispose();
      resetFatSimBuffers(sim);
      const maxDisp = stepFatSimulation(
        sim, voxels, boneSkinMatrices, boneCenters, dtRaw, jiggleScale, running, fatPhysics, poke, muscleSim, selfCollision,
      );
      return { maxDisp, webGpuFailed: true };
    }
  }
  return {
    maxDisp: stepFatSimulation(
      sim, voxels, boneSkinMatrices, boneCenters, dtRaw, jiggleScale, running, fatPhysics, poke, muscleSim, selfCollision,
    ),
    webGpuFailed: false,
  };
}
