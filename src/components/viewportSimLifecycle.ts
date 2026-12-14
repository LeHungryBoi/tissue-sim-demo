import type * as THREE from 'three';
import {
  createLegacyFatSimBuffers,
  type FatSimBuffers,
  type FatSolverMode,
  type FatVoxel,
  type LegacyFatSimBuffers,
} from '../anatomy';

export interface SimulationLifecycleRuntime {
  simBuffers: FatSimBuffers;
  legacySimBuffers: LegacyFatSimBuffers | null;
  voxelStiffnessDirty?: boolean;
  activeFatSolver: FatSolverMode;
  simGeneration: number;
}

/**
 * Advance the simulation generation and rebuild only the CPU-side solver state
 * when the voxel set or fat-solver mode changes.
 */
export function rebuildSimulationsForRuntime(
  sr: SimulationLifecycleRuntime,
  voxels: FatVoxel[],
  fatSolver: FatSolverMode,
): void {
  sr.simGeneration += 1;
  sr.voxelStiffnessDirty = false;
  sr.activeFatSolver = fatSolver;
  sr.legacySimBuffers = fatSolver === 'legacy' ? createLegacyFatSimBuffers(voxels) : null;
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
