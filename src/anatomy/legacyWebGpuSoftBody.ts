/*
 * Purpose: Legacy WebGPU fat simulation backend with CPU fallback.
 * Inputs: LegacyFatSimBuffers, FatVoxel[], GPU device, and legacy physics settings.
 * Outputs: LegacyWebGpuFatSimulation providing step() and read-back of particle state.
 * To change the current GPU backend, edit webgpuSoftBody.ts; this file is legacy only.
 */
import type { FatVoxel } from './types';
import {
  DEFAULT_LEGACY_FAT_PHYSICS,
  resetLegacyFatSimBuffers,
  stepLegacyFatSimulation,
  type LegacyFatPhysicsSettings,
  type LegacyFatSimBuffers,
} from './legacySoftBody';
import {
  LEGACY_WEBGPU_ANCHOR_FLOATS,
  LEGACY_WEBGPU_FAT_SHADER,
  LEGACY_WEBGPU_OUTPUT_FLOATS,
  LEGACY_WEBGPU_PARTICLE_FLOATS,
  packLegacyInitialAnchors,
  packLegacyInitialState,
} from './legacyWebGpuSoftBodyShader';
import type { ActivePokeInput } from './softBody';
import { getSharedWebGpuDevice, isSharedWebGpuUnavailable } from './webgpuDevice';

const WORKGROUP_SIZE = 64;
const PARTICLE_FLOATS = LEGACY_WEBGPU_PARTICLE_FLOATS;
const ANCHOR_FLOATS = LEGACY_WEBGPU_ANCHOR_FLOATS;
const OUTPUT_FLOATS = LEGACY_WEBGPU_OUTPUT_FLOATS;
const SHADER = LEGACY_WEBGPU_FAT_SHADER;
const packInitialState = packLegacyInitialState;
const packInitialAnchors = packLegacyInitialAnchors;

export interface LegacyWebGpuFatSimulation {
  readonly outputBuffer: any;
  readonly voxelCount: number;
  readonly outputVec4Stride: number;
  readonly dispVec4Offset: number;
  readonly skinDispVec4Offset: number;
  readonly worldPosVec4Offset: number;
  encodeStep(
    encoder: any,
    sim: LegacyFatSimBuffers,
    boneSkinMatrices: Float32Array,
    dtRaw: number,
    jiggleScale: number,
    running: boolean,
    fatPhysics: LegacyFatPhysicsSettings,
    poke: ActivePokeInput | null,
  ): void;
  updateVoxelData(voxels: FatVoxel[]): void;
  resetState(): void;
  markLost(): void;
  step(
    sim: LegacyFatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: LegacyFatPhysicsSettings, poke: ActivePokeInput | null,
  ): Promise<number>;
  dispose(): void;
}

class LegacyWebGpuFatSimulationImpl implements LegacyWebGpuFatSimulation {
  readonly outputBuffer: any;
  readonly voxelCount: number;
  readonly outputVec4Stride = 2;
  readonly dispVec4Offset = 0;
  readonly skinDispVec4Offset = 0;
  readonly worldPosVec4Offset = 1;

  private readonly count: number;
  private readonly boneCount: number;
  private readonly paramsBuffer: any;
  private readonly voxelBuffer: any;
  private readonly materialBuffer: any;
  private readonly boneDataBuffer: any;
  private readonly boneMatrixBuffer: any;
  private readonly neighborBuffer: any;
  private readonly anchorBuffer: any;
  private readonly particleBuffer: any;
  private readonly readbackBuffer: any;
  private readonly bindGroup: any;
  private readonly pipelines: Record<string, any>;
  private readonly paramsScratch = new Float32Array(24);
  private readonly materialDataScratch: Float32Array;
  private uploadedInitialState = false;
  private disposed = false;
  private lost = false;

  constructor(private readonly device: any, voxels: FatVoxel[], boneCount: number) {
    this.count = voxels.length;
    this.voxelCount = voxels.length;
    this.boneCount = boneCount;
    const usage = (globalThis as any).GPUBufferUsage;
    const shaderStage = (globalThis as any).GPUShaderStage;
    const storageCopy = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
    const create = (size: number, flags: number) =>
      device.createBuffer({ size: Math.max(16, size), usage: flags });

    const voxelData = new Float32Array(this.count * 4);
    this.materialDataScratch = new Float32Array(this.count * 4);
    const boneData = new Float32Array(this.count * 4);
    const neighbors = new Int32Array(this.count * 6);
    for (let i = 0; i < this.count; i++) {
      const v = voxels[i], o = i * 4;
      voxelData[o] = v.x; voxelData[o + 1] = v.y;
      voxelData[o + 2] = v.z; voxelData[o + 3] = v.muscleDist;
      this.materialDataScratch[o] = v.muscleNormal[0];
      this.materialDataScratch[o + 1] = v.muscleNormal[1];
      this.materialDataScratch[o + 2] = v.muscleNormal[2];
      this.materialDataScratch[o + 3] = v.stiffness;
      boneData[o] = v.boneIndex;
      boneData[o + 1] = v.secondaryBoneIndex;
      boneData[o + 2] = v.primaryBoneWeight;
    }

    const indexByGrid = new Map<string, number>();
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      indexByGrid.set(v.ix + ',' + v.iy + ',' + v.iz, i);
    }
    const offsets: readonly [number, number, number][] = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0],
      [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ];
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      for (let k = 0; k < 6; k++) {
        const [ox, oy, oz] = offsets[k];
        const neighbor = indexByGrid.get((v.ix + ox) + ',' + (v.iy + oy) + ',' + (v.iz + oz));
        neighbors[i * 6 + k] = neighbor === undefined ? -1 : neighbor;
      }
    }

    this.paramsBuffer = create(96, usage.UNIFORM | usage.COPY_DST);
    this.voxelBuffer = create(voxelData.byteLength, storageCopy);
    this.materialBuffer = create(this.materialDataScratch.byteLength, storageCopy);
    this.boneDataBuffer = create(boneData.byteLength, storageCopy);
    this.boneMatrixBuffer = create(Math.max(64, boneCount * 64), storageCopy);
    this.neighborBuffer = create(neighbors.byteLength, storageCopy);
    this.anchorBuffer = create(this.count * ANCHOR_FLOATS * 4, storageCopy);
    this.particleBuffer = create(this.count * PARTICLE_FLOATS * 4, storageCopy);
    this.outputBuffer = create(this.count * OUTPUT_FLOATS * 4, storageCopy);
    this.readbackBuffer = create(this.count * OUTPUT_FLOATS * 4, usage.MAP_READ | usage.COPY_DST);

    device.queue.writeBuffer(this.voxelBuffer, 0, voxelData);
    device.queue.writeBuffer(this.materialBuffer, 0, this.materialDataScratch);
    device.queue.writeBuffer(this.boneDataBuffer, 0, boneData);
    device.queue.writeBuffer(this.neighborBuffer, 0, neighbors);

    const shader = device.createShaderModule({ code: SHADER });
    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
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
      bulge: pipeline('bulge'),
      finish: pipeline('finish'),
    };
    this.bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: this.voxelBuffer } },
        { binding: 2, resource: { buffer: this.materialBuffer } },
        { binding: 3, resource: { buffer: this.boneDataBuffer } },
        { binding: 4, resource: { buffer: this.boneMatrixBuffer } },
        { binding: 5, resource: { buffer: this.neighborBuffer } },
        { binding: 6, resource: { buffer: this.anchorBuffer } },
        { binding: 7, resource: { buffer: this.particleBuffer } },
        { binding: 8, resource: { buffer: this.outputBuffer } },
      ],
    });
  }

  updateVoxelData(voxels: FatVoxel[]): void {
    if (this.disposed || voxels.length !== this.count) return;
    for (let i = 0; i < this.count; i++) {
      this.materialDataScratch[i * 4 + 3] = voxels[i].stiffness;
    }
    this.device.queue.writeBuffer(this.materialBuffer, 0, this.materialDataScratch);
  }

  resetState(): void {
    this.uploadedInitialState = false;
  }

  encodeStep(
    encoder: any,
    sim: LegacyFatSimBuffers,
    boneSkinMatrices: Float32Array,
    dtRaw: number,
    jiggleScale: number,
    running: boolean,
    fatPhysics: LegacyFatPhysicsSettings = DEFAULT_LEGACY_FAT_PHYSICS,
    poke: ActivePokeInput | null = null,
  ): void {
    if (this.disposed || this.lost) throw new Error('WebGPU tissue simulation lost its device');
    if (this.count !== sim.voxelCount) {
      throw new Error(`Legacy WebGPU voxel count mismatch (${this.count} vs ${sim.voxelCount})`);
    }
    if (!this.uploadedInitialState || !sim.hasPrevFrame) {
      this.device.queue.writeBuffer(this.particleBuffer, 0, packInitialState(sim));
      this.device.queue.writeBuffer(this.anchorBuffer, 0, packInitialAnchors(sim));
      this.uploadedInitialState = true;
    }

    const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
    const subSteps = 4;
    const params = this.paramsScratch;
    params[0] = dt;
    params[1] = 1 / dt;
    params[2] = dt / subSteps;
    const softScale = Math.max(0, Math.min(4.0, fatPhysics.softness));
    params[3] = Math.max(0, jiggleScale) * softScale;
    params[4] = softScale;
    params[5] = Math.max(0.05, Math.min(1.6, fatPhysics.damping));
    params[6] = 1.0;
    params[7] = Math.max(0, Math.min(1, fatPhysics.bulge));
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
    this.device.queue.writeBuffer(this.paramsBuffer, 0, params);
    this.device.queue.writeBuffer(
      this.boneMatrixBuffer,
      0,
      boneSkinMatrices.subarray(0, Math.min(boneSkinMatrices.length, this.boneCount * 16)),
    );

    const dispatch = (computePipeline: any) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(computePipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(this.count / WORKGROUP_SIZE));
      pass.end();
    };
    dispatch(this.pipelines.prepare);
    for (let s = 0; s < subSteps; s++) {
      dispatch(this.pipelines.integrate);
      dispatch(this.pipelines.couple);
      dispatch(this.pipelines.bulge);
    }
    dispatch(this.pipelines.finish);
  }

  async step(
    sim: LegacyFatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: LegacyFatPhysicsSettings = DEFAULT_LEGACY_FAT_PHYSICS,
    poke: ActivePokeInput | null = null,
  ): Promise<number> {
    if (this.count !== voxels.length || this.count !== sim.voxelCount) {
      throw new Error(`Legacy WebGPU voxel count mismatch (${this.count} vs ${voxels.length})`);
    }
    const encoder = this.device.createCommandEncoder();
    this.encodeStep(encoder, sim, boneSkinMatrices, dtRaw, jiggleScale, running, fatPhysics, poke);
    encoder.copyBufferToBuffer(this.outputBuffer, 0, this.readbackBuffer, 0, this.count * OUTPUT_FLOATS * 4);
    this.device.queue.submit([encoder.finish()]);

    await this.readbackBuffer.mapAsync((globalThis as any).GPUMapMode.READ);
    const mapped = new Float32Array(this.readbackBuffer.getMappedRange());
    let maxDisp = 0;
    for (let i = 0; i < this.count; i++) {
      const src = i * OUTPUT_FLOATS, dst = i * 3;
      const dx = mapped[src], dy = mapped[src + 1], dz = mapped[src + 2];
      sim.voxelDisp[dst] = dx; sim.voxelDisp[dst + 1] = dy; sim.voxelDisp[dst + 2] = dz;
      sim.voxelWorldPos[dst] = mapped[src + 4];
      sim.voxelWorldPos[dst + 1] = mapped[src + 5];
      sim.voxelWorldPos[dst + 2] = mapped[src + 6];
      maxDisp = Math.max(maxDisp, Math.hypot(dx, dy, dz));
    }
    this.readbackBuffer.unmap();
    sim.hasPrevFrame = true;
    return maxDisp;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buffer of [
      this.paramsBuffer, this.voxelBuffer, this.materialBuffer, this.boneDataBuffer,
      this.boneMatrixBuffer, this.neighborBuffer, this.anchorBuffer, this.particleBuffer,
      this.outputBuffer, this.readbackBuffer,
    ]) {
      try { buffer.destroy(); } catch { /* Device may already be lost. */ }
    }
  }

  markLost(): void { this.lost = true; }
}

export async function createLegacyWebGpuFatSimulation(
  voxels: FatVoxel[], boneCount: number, existingDevice?: any,
): Promise<LegacyWebGpuFatSimulation | null> {
  if (isSharedWebGpuUnavailable() || voxels.length === 0) return null;
  try {
    const device = existingDevice ?? await getSharedWebGpuDevice();
    if (!device) return null;
    device.pushErrorScope('validation');
    const simulation = new LegacyWebGpuFatSimulationImpl(device, voxels, boneCount);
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

export async function stepLegacyFatSimulationWithFallback(
  backend: LegacyWebGpuFatSimulation | null, sim: LegacyFatSimBuffers, voxels: FatVoxel[],
  boneSkinMatrices: Float32Array, boneCenters: Float32Array, dtRaw: number,
  jiggleScale: number, running: boolean, fatPhysics: LegacyFatPhysicsSettings,
  poke: ActivePokeInput | null,
): Promise<{ maxDisp: number; webGpuFailed: boolean }> {
  if (backend) {
    try {
      const maxDisp = await backend.step(
        sim, voxels, boneSkinMatrices, dtRaw, jiggleScale, running, fatPhysics, poke,
      );
      return { maxDisp, webGpuFailed: false };
    } catch (error) {
      console.warn('WebGPU tissue simulation failed; switching to CPU fallback.', error);
      backend.dispose();
      resetLegacyFatSimBuffers(sim);
      const maxDisp = stepLegacyFatSimulation(
        sim, voxels, boneSkinMatrices, boneCenters, dtRaw, jiggleScale, running, fatPhysics, poke,
      );
      return { maxDisp, webGpuFailed: true };
    }
  }
  return {
    maxDisp: stepLegacyFatSimulation(
      sim, voxels, boneSkinMatrices, boneCenters, dtRaw, jiggleScale, running, fatPhysics, poke,
    ),
    webGpuFailed: false,
  };
}
