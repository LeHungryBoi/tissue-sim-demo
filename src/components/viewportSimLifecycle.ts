import type * as THREE from 'three';
import {
  createLegacyFatSimBuffers,
  createLegacyWebGpuFatSimulation,
  createWebGpuFatSimulation,
  type FatSimBuffers,
  type FatSolverMode,
  type FatVoxel,
  type LegacyFatSimBuffers,
  type LegacyWebGpuFatSimulation,
  type WebGpuFatSimulation,
} from '../anatomy';

export interface GpuSimLifecycleRuntime {
  simBuffers: FatSimBuffers;
  legacySimBuffers: LegacyFatSimBuffers | null;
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

export function disposeGpuSimulations(sr: Pick<GpuSimLifecycleRuntime, 'webGpuSimulation' | 'legacyWebGpuSimulation'>): void {
  const prevWebGpu = sr.webGpuSimulation;
  const prevLegacy = sr.legacyWebGpuSimulation;
  sr.webGpuSimulation = Promise.resolve(null);
  sr.legacyWebGpuSimulation = Promise.resolve(null);
  void prevWebGpu.then((sim) => sim?.dispose());
  void prevLegacy.then((sim) => sim?.dispose());
}

/**
 * Disposes stale WebGPU simulation buffers and rebuilds GPU compute pipelines
 * to match the exact voxel count and active solver mode.
 */
export function rebuildGpuSimulationsForRuntime(
  sr: GpuSimLifecycleRuntime,
  voxels: FatVoxel[],
  boneCount: number,
  fatSolver: FatSolverMode,
): void {
  sr.simGeneration += 1;
  const generation = sr.simGeneration;

  disposeGpuSimulations(sr);
  sr.webGpuFailed = false;
  sr.legacyWebGpuFailed = false;
  sr.activeFatSolver = fatSolver;

  if (fatSolver === 'legacy') {
    sr.legacySimBuffers = createLegacyFatSimBuffers(voxels);
    const nextLegacy = createLegacyWebGpuFatSimulation(voxels, boneCount);
    void nextLegacy.then((sim) => {
      if (sr.simGeneration !== generation) sim?.dispose();
    });
    sr.legacyWebGpuSimulation = nextLegacy;
  } else {
    sr.legacySimBuffers = null;
    const nextXpbd = createWebGpuFatSimulation(voxels, boneCount, sr.simBuffers);
    void nextXpbd.then((sim) => {
      if (sr.simGeneration !== generation) sim?.dispose();
    });
    sr.webGpuSimulation = nextXpbd;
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
