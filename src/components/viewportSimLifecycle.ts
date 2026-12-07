import type * as THREE from 'three';
import {
  createLegacyFatSimBuffers,
  type FatSimBuffers,
  type FatSolverMode,
  type FatVoxel,
  type LegacyFatSimBuffers,
  type LegacyWebGpuFatSimulation,
  type WebGpuAnatomyPipeline,
  type WebGpuFatSimulation,
} from '../anatomy';

export interface GpuSimLifecycleRuntime {
  simBuffers: FatSimBuffers;
  legacySimBuffers: LegacyFatSimBuffers | null;
  gpuPipeline?: Promise<WebGpuAnatomyPipeline | null>;
  gpuPipelineFailed?: boolean;
  voxelStiffnessDirty?: boolean;
  webGpuSimulation: Promise<WebGpuFatSimulation | null>;
  legacyWebGpuSimulation: Promise<LegacyWebGpuFatSimulation | null>;
  webGpuFailed: boolean;
  legacyWebGpuFailed: boolean;
  activeFatSolver: FatSolverMode;
  simGeneration: number;
  tissueSettling: boolean;
  voxelInstanced: THREE.InstancedMesh | null;
  requestRender: () => void;
}

export function disposeGpuSimulations(
  sr: Pick<GpuSimLifecycleRuntime, 'webGpuSimulation' | 'legacyWebGpuSimulation' | 'gpuPipeline'>,
): void {
  const prevWebGpu = sr.webGpuSimulation;
  const prevLegacy = sr.legacyWebGpuSimulation;
  const prevPipeline = sr.gpuPipeline;
  sr.webGpuSimulation = Promise.resolve(null);
  sr.legacyWebGpuSimulation = Promise.resolve(null);
  if (sr.gpuPipeline) sr.gpuPipeline = Promise.resolve(null);
  void prevWebGpu.then((sim) => sim?.dispose());
  void prevLegacy.then((sim) => sim?.dispose());
  void prevPipeline?.then((pipe) => pipe?.dispose());
}

/**
 * Resets solver histories and marks unified WebGPU compute pipeline states dirty
 * when voxel count or active solver mode changes.
 */
export function rebuildGpuSimulationsForRuntime(
  sr: GpuSimLifecycleRuntime,
  voxels: FatVoxel[],
  _boneCount: number,
  fatSolver: FatSolverMode,
): void {
  sr.simGeneration += 1;
  sr.webGpuFailed = false;
  sr.legacyWebGpuFailed = false;
  sr.voxelStiffnessDirty = false;
  sr.activeFatSolver = fatSolver;

  const prevWebGpu = sr.webGpuSimulation;
  const prevLegacy = sr.legacyWebGpuSimulation;
  sr.webGpuSimulation = Promise.resolve(null);
  sr.legacyWebGpuSimulation = Promise.resolve(null);
  void prevWebGpu.then((sim) => sim?.dispose());
  void prevLegacy.then((sim) => sim?.dispose());

  void sr.gpuPipeline?.then((pipe) => pipe?.resetStates());

  if (fatSolver === 'legacy') {
    sr.legacySimBuffers = createLegacyFatSimBuffers(voxels);
  } else {
    sr.legacySimBuffers = null;
  }
}

export function syncInstancedVoxelsFromBuffers(
  voxelInstanced: THREE.InstancedMesh | null,
  voxelWorldPos: Float32Array,
  voxelCount: number,
  tmpMat4: THREE.Matrix4,
): void {
  if (!voxelInstanced) return;
  const count = Math.min(voxelInstanced.count, voxelCount);
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    tmpMat4.makeTranslation(voxelWorldPos[i3], voxelWorldPos[i3 + 1], voxelWorldPos[i3 + 2]);
    voxelInstanced.setMatrixAt(i, tmpMat4);
  }
  voxelInstanced.instanceMatrix.needsUpdate = true;
}
