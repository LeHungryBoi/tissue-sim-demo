/*
 * Purpose: Current WebGPU fat simulation backend with CPU fallback.
 * Inputs: FatSimBuffers, FatVoxel[], GPU device, physics settings, poke input.
 * Outputs: WebGpuFatSimulation with step() and read-back of particle state.
 * To change the WGSL kernel or packing, edit webgpuSoftBodyShader.ts; not this file.
 */
import type { MuscleSimBuffers } from './musclePhysics';
import {
  resolveFatVoxelSelfCollisions,
  type SelfCollisionContext,
} from './selfCollision';
import type { FatPhysicsSettings, FatVoxel } from './types';
import {
  DEFAULT_FAT_PHYSICS,
  resetFatSimBuffers,
  stepFatSimulation,
  type ActivePokeInput,
  type FatSimBuffers,
} from './softBody';
import {
  packConstraintTopology,
  packInitialAnchors,
  packInitialState,
  WEBGPU_FAT_ANCHOR_FLOATS,
  WEBGPU_FAT_OUTPUT_FLOATS,
  WEBGPU_FAT_PARTICLE_FLOATS,
  WEBGPU_FAT_SHADER,
} from './webgpuSoftBodyShader';

const WORKGROUP_SIZE = 64;
const PARTICLE_FLOATS = WEBGPU_FAT_PARTICLE_FLOATS;
const ANCHOR_FLOATS = WEBGPU_FAT_ANCHOR_FLOATS;
const OUTPUT_FLOATS = WEBGPU_FAT_OUTPUT_FLOATS;
const SHADER = WEBGPU_FAT_SHADER;

export interface WebGpuFatSimulation {
  step(
    sim: FatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: FatPhysicsSettings, poke: ActivePokeInput | null,
    muscleSim?: MuscleSimBuffers | null,
    selfCollision?: SelfCollisionContext | null,
  ): Promise<number>;
  dispose(): void;
}

class WebGpuFatSimulationImpl implements WebGpuFatSimulation {
  private readonly count: number;
  private readonly paramsBuffer: any;
  private readonly voxelBuffer: any;
  private readonly boneMatrixBuffer: any;
  private readonly topologyBuffer: any;
  private readonly anchorBuffer: any;
  private readonly particleBuffer: any;
  private readonly constraintLambdaBuffer: any;
  private readonly outputBuffer: any;
  private readonly readbackBuffer: any;
  private readonly bindGroup: any;
  private readonly pipelines: Record<string, any>;
  private readonly boneCount: number;
  private readonly muscleUploadScratch = new Float32Array(256 * 4);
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
    this.boneCount = boneCount;
    const usage = (globalThis as any).GPUBufferUsage;
    const shaderStage = (globalThis as any).GPUShaderStage;
    const storageCopy = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
    const create = (size: number, flags: number) =>
      device.createBuffer({ size: Math.max(4, size), usage: flags });

    // Interleaving voxel, material, bone, and fascia/muscle coupling data keeps
    // this shader within WebGPU's minimum guaranteed storage-buffer count (8).
    const voxelData = new Float32Array(this.count * 16);
    for (let i = 0; i < this.count; i++) {
      const v = voxels[i], o = i * 16;
      voxelData[o] = v.x; voxelData[o + 1] = v.y;
      voxelData[o + 2] = v.z; voxelData[o + 3] = v.muscleDist;
      voxelData[o + 4] = v.muscleNormal[0];
      voxelData[o + 5] = v.muscleNormal[1];
      voxelData[o + 6] = v.muscleNormal[2];
      voxelData[o + 7] = v.stiffness;
      voxelData[o + 8] = v.boneIndex;
      voxelData[o + 9] = v.secondaryBoneIndex;
      voxelData[o + 10] = v.primaryBoneWeight;
      voxelData[o + 11] = v.nearestMuscleIndex ?? -1;
      voxelData[o + 12] = v.muscleInfluence ?? 0;
      voxelData[o + 13] = v.fasciaStiffness ?? 0.30;
      voxelData[o + 14] = v.boneDist ?? v.muscleDist;
      voxelData[o + 15] = v.muscleAxialT ?? 0.5;
    }

    const topology = packConstraintTopology(sim);
    const edgeCount = sim.constraintEdges.length / 2;
    const tetraCount = sim.tetrahedra.length / 4;
    const lambdaCount = edgeCount * 2 + tetraCount * 2;
    const initialLambdas = new Float32Array(Math.max(1, lambdaCount));
    this.paramsBuffer = create(112, usage.UNIFORM | usage.COPY_DST);
    this.voxelBuffer = create(voxelData.byteLength, storageCopy);
    // Reserve space after bone matrices for up to 256 live muscle coupling vec4s (covers all 219 muscles)
    this.boneMatrixBuffer = create(Math.max(64, boneCount * 64 + 256 * 16), storageCopy);
    this.topologyBuffer = create(topology.byteLength, storageCopy);
    this.anchorBuffer = create(this.count * ANCHOR_FLOATS * 4, storageCopy);
    this.particleBuffer = create(this.count * PARTICLE_FLOATS * 4, storageCopy);
    this.constraintLambdaBuffer = create(initialLambdas.byteLength, storageCopy);
    this.outputBuffer = create(this.count * OUTPUT_FLOATS * 4, storageCopy);
    this.readbackBuffer = create(this.count * OUTPUT_FLOATS * 4, usage.MAP_READ | usage.COPY_DST);

    device.queue.writeBuffer(this.voxelBuffer, 0, voxelData);
    device.queue.writeBuffer(this.topologyBuffer, 0, topology);
    device.queue.writeBuffer(this.constraintLambdaBuffer, 0, initialLambdas);

    const shader = device.createShaderModule({ code: SHADER });
    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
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
    this.bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: this.voxelBuffer } },
        { binding: 2, resource: { buffer: this.boneMatrixBuffer } },
        { binding: 3, resource: { buffer: this.topologyBuffer } },
        { binding: 4, resource: { buffer: this.anchorBuffer } },
        { binding: 5, resource: { buffer: this.particleBuffer } },
        { binding: 6, resource: { buffer: this.constraintLambdaBuffer } },
        { binding: 7, resource: { buffer: this.outputBuffer } },
      ],
    });
  }

  async step(
    sim: FatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: FatPhysicsSettings = DEFAULT_FAT_PHYSICS,
    poke: ActivePokeInput | null = null,
    muscleSim: MuscleSimBuffers | null = null,
    selfCollision: SelfCollisionContext | null = null,
  ): Promise<number> {
    if (this.disposed || this.lost) throw new Error('WebGPU tissue simulation lost its device');
    if (this.count !== voxels.length || this.count !== sim.voxelCount) {
      throw new Error(`WebGPU voxel count mismatch (${this.count} vs ${voxels.length})`);
    }
    // resetFatSimBuffers() clears the CPU-side state and marks hasPrevFrame=false.
    // Re-upload that reset state to GPU storage; otherwise a stopped/restarted simulation
    // resumes from stale particle and anchor buffers from the previous run.
    if (!this.uploadedInitialState || !sim.hasPrevFrame) {
      this.device.queue.writeBuffer(this.particleBuffer, 0, packInitialState(sim));
      this.device.queue.writeBuffer(this.anchorBuffer, 0, packInitialAnchors(sim));
      this.uploadedInitialState = true;
    }

    const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
    const subSteps = 2;
    const solverIterations = 5;
    const mCount = muscleSim ? Math.min(256, muscleSim.muscleCount) : 0;
    const params = new Float32Array(28);
    params[0] = dt;
    params[1] = 1 / dt;
    params[2] = dt / subSteps;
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
    }
    params[20] = running ? 1 : 0;
    params[21] = sim.hasPrevFrame ? 0 : 1;
    params[22] = this.count;
    params[23] = mCount;
    const fasciaBiasScale = Math.max(
      0,
      Math.min(1.5, fatPhysics.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness),
    );
    params[24] = fasciaBiasScale;
    params[25] = fasciaBiasScale * 0.9;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, params);
    this.device.queue.writeBuffer(this.boneMatrixBuffer, 0, boneSkinMatrices);
    if (muscleSim && mCount > 0) {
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

    const encoder = this.device.createCommandEncoder();
    const dispatch = (computePipeline: any, itemCount = this.count) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(computePipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(itemCount / WORKGROUP_SIZE));
      pass.end();
    };
    dispatch(this.pipelines.prepare);
    for (let s = 0; s < subSteps; s++) {
      dispatch(this.pipelines.integrate);
      dispatch(this.pipelines.couple);
      if (params[6] > 1e-4) {
        dispatch(this.pipelines.resetConstraintLambdas);
        for (let iteration = 0; iteration < solverIterations; iteration++) {
          dispatch(this.pipelines.solveEdges, sim.constraintEdges.length / 2);
          dispatch(this.pipelines.solveTetrahedra, sim.tetrahedra.length / 4);
          dispatch(this.pipelines.solveConstraints);
          dispatch(this.pipelines.applyConstraintCorrection);
        }
        dispatch(this.pipelines.updateConstraintVelocity);
      }
    }
    dispatch(this.pipelines.finish);
    encoder.copyBufferToBuffer(this.outputBuffer, 0, this.readbackBuffer, 0, this.count * OUTPUT_FLOATS * 4);
    this.device.queue.submit([encoder.finish()]);

    await this.readbackBuffer.mapAsync((globalThis as any).GPUMapMode.READ);
    const mapped = new Float32Array(this.readbackBuffer.getMappedRange());
    let maxDisp = 0;
    for (let i = 0; i < this.count; i++) {
      const source = i * OUTPUT_FLOATS, destination = i * 3;
      const dx = mapped[source], dy = mapped[source + 1], dz = mapped[source + 2];
      sim.voxelDisp[destination] = dx;
      sim.voxelDisp[destination + 1] = dy;
      sim.voxelDisp[destination + 2] = dz;
      const fv = voxels[i];
      const mIdx = fv.nearestMuscleIndex ?? -1;
      const mInf = fv.muscleInfluence ?? 0;
      let mox = 0, moy = 0, moz = 0;
      if (muscleSim && mIdx >= 0 && mIdx < mCount && mInf > 0.01) {
        const b1Off = fv.boneIndex * 16;
        const mnx = fv.muscleNormal[0], mny = fv.muscleNormal[1], mnz = fv.muscleNormal[2];
        const wnx = boneSkinMatrices[b1Off + 0] * mnx + boneSkinMatrices[b1Off + 4] * mny + boneSkinMatrices[b1Off + 8] * mnz;
        const wny = boneSkinMatrices[b1Off + 1] * mnx + boneSkinMatrices[b1Off + 5] * mny + boneSkinMatrices[b1Off + 9] * mnz;
        const wnz = boneSkinMatrices[b1Off + 2] * mnx + boneSkinMatrices[b1Off + 6] * mny + boneSkinMatrices[b1Off + 10] * mnz;
        const nInv = 1 / (Math.hypot(wnx, wny, wnz) || 1);
        const o4 = mIdx * 4;
        const env = Math.sin(Math.PI * (fv.muscleAxialT ?? 0.5));
        const bulgeOut = this.muscleUploadScratch[o4 + 3] * env * mInf;
        const lagScale = env * mInf;
        mox = wnx * nInv * bulgeOut + this.muscleUploadScratch[o4] * lagScale;
        moy = wny * nInv * bulgeOut + this.muscleUploadScratch[o4 + 1] * lagScale;
        moz = wnz * nInv * bulgeOut + this.muscleUploadScratch[o4 + 2] * lagScale;
      }
      sim.muscleOffset[destination] = mox;
      sim.muscleOffset[destination + 1] = moy;
      sim.muscleOffset[destination + 2] = moz;
      sim.anchorWorldPos[destination] = mapped[source + 4] - dx;
      sim.anchorWorldPos[destination + 1] = mapped[source + 5] - dy;
      sim.anchorWorldPos[destination + 2] = mapped[source + 6] - dz;
    }
    this.readbackBuffer.unmap();
    const pullGain = Math.max(0, Math.min(1, fatPhysics.coupling)) * 0.64;
    if (pullGain > 1e-4 && sim.skinPullForce.length >= this.count * 3) {
      for (let i = 0; i < this.count; i++) {
        const dst = i * 3;
        const blend = pullGain * (1.0 - voxels[i].stiffness * 0.72);
        sim.voxelDisp[dst] += sim.skinPullForce[dst] * blend;
        sim.voxelDisp[dst + 1] += sim.skinPullForce[dst + 1] * blend;
        sim.voxelDisp[dst + 2] += sim.skinPullForce[dst + 2] * blend;
      }
    }
    if (selfCollision) {
      resolveFatVoxelSelfCollisions(selfCollision, sim, voxels, 0.85);
    }
    for (let i = 0; i < this.count; i++) {
      const destination = i * 3;
      const dx = sim.voxelDisp[destination];
      const dy = sim.voxelDisp[destination + 1];
      const dz = sim.voxelDisp[destination + 2];
      sim.skinDisp[destination] = dx + sim.muscleOffset[destination];
      sim.skinDisp[destination + 1] = dy + sim.muscleOffset[destination + 1];
      sim.skinDisp[destination + 2] = dz + sim.muscleOffset[destination + 2];
      sim.voxelWorldPos[destination] = sim.anchorWorldPos[destination] + dx;
      sim.voxelWorldPos[destination + 1] = sim.anchorWorldPos[destination + 1] + dy;
      sim.voxelWorldPos[destination + 2] = sim.anchorWorldPos[destination + 2] + dz;
      maxDisp = Math.max(maxDisp, Math.hypot(dx, dy, dz));
    }
    sim.hasPrevFrame = true;
    return maxDisp;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buffer of [
      this.paramsBuffer, this.voxelBuffer, this.boneMatrixBuffer, this.topologyBuffer,
      this.anchorBuffer, this.particleBuffer, this.constraintLambdaBuffer,
      this.outputBuffer, this.readbackBuffer,
    ]) {
      try { buffer.destroy(); } catch { /* Device may already be lost. */ }
    }
  }

  markLost(): void { this.lost = true; }
}

let _webGpuAdapterUnavailable = false;

export async function createWebGpuFatSimulation(
  voxels: FatVoxel[], boneCount: number, sim: FatSimBuffers,
): Promise<WebGpuFatSimulation | null> {
  if (_webGpuAdapterUnavailable) return null;
  try {
    const gpu = (navigator as Navigator & { gpu?: any }).gpu;
    if (!gpu || voxels.length === 0) return null;
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      _webGpuAdapterUnavailable = true;
      return null;
    }
    const device = await adapter.requestDevice();
    device.pushErrorScope('validation');
    const simulation = new WebGpuFatSimulationImpl(device, voxels, boneCount, sim);
    const validationError = await device.popErrorScope();
    if (validationError) {
      simulation.dispose();
      throw validationError;
    }
    device.lost.then(() => simulation.markLost());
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
