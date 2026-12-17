/*
 * Purpose: Couples the fat tet cage (bone-rigid anchors and relative displacements) with per-voxel CPU fat buffers.
 * Inputs: FatTetCage, posed bone skin matrices and cage relative displacements.
 * Outputs: Cage anchor targets in `out`; voxelDisp/skinDisp/voxelWorldPos in FatSimBuffers.
 * To change cage construction, edit fatTetCage.ts; to change GPU stepping, edit scene/nedoFatBackend.ts.
 */
import { FAT_CAGE_INVALID_INDEX, type FatTetCage } from './fatTetCage';
import type { FatSimBuffers } from './softBody';

/**
 * Computes world-space cage anchor targets by rigidly transporting each cage lattice vertex with
 * its dominant driving bone. Because every cage tetrahedron only connects vertices bound to the
 * same bone, all tets stay positively oriented (rigid motion, zero strain) in every pose, and the
 * anchors depend only on the skeleton — never on muscle/soft-tissue state.
 */
export function computeFatCageAnchors(
  cage: FatTetCage,
  boneSkinMatrices: Float32Array,
  out: Float32Array,
): Float32Array {
  const vertexCount = cage.vertexCount;
  if (out.length < vertexCount * 3) {
    throw new Error(`computeFatCageAnchors out buffer too small (${out.length} < ${vertexCount * 3}).`);
  }
  const positions = cage.positions;
  const repBones = cage.cageRepBone;
  const boneCount = Math.floor(boneSkinMatrices.length / 16);
  for (let c = 0; c < vertexCount; c++) {
    const o = c * 3;
    const px = positions[o];
    const py = positions[o + 1];
    const pz = positions[o + 2];
    const b = boneCount > 0 ? Math.min(repBones[c], boneCount - 1) : -1;
    if (b >= 0) {
      const m = b * 16;
      out[o] = boneSkinMatrices[m] * px + boneSkinMatrices[m + 4] * py + boneSkinMatrices[m + 8] * pz + boneSkinMatrices[m + 12];
      out[o + 1] = boneSkinMatrices[m + 1] * px + boneSkinMatrices[m + 5] * py + boneSkinMatrices[m + 9] * pz + boneSkinMatrices[m + 13];
      out[o + 2] = boneSkinMatrices[m + 2] * px + boneSkinMatrices[m + 6] * py + boneSkinMatrices[m + 10] * pz + boneSkinMatrices[m + 14];
    } else {
      out[o] = px;
      out[o + 1] = py;
      out[o + 2] = pz;
    }
  }
  return out;
}

/**
 * Blends cage relative displacements onto every fat voxel and writes the CPU deformation buffers
 * consumed by skin/fascia deformation (`skinDisp` = voxelDisp + muscleOffset) and fat voxel instancing
 * (`voxelWorldPos` = anchor + voxelDisp). Returns the max voxel displacement magnitude in meters.
 */
export function applyFatCageDisplacement(
  cage: FatTetCage,
  cageDisp: Float32Array,
  sim: FatSimBuffers,
): number {
  const n = sim.voxelCount;
  const voxelDisp = sim.voxelDisp;
  const skinDisp = sim.skinDisp;
  const muscleOffset = sim.muscleOffset;
  const voxelWorldPos = sim.voxelWorldPos;
  const anchorWorldPos = sim.anchorWorldPos;
  const indices = cage.voxelCageIndices;
  const weights = cage.voxelCageWeights;
  let maxSq = 0;
  for (let v = 0; v < n; v++) {
    const base = v * 8;
    let dx = 0;
    let dy = 0;
    let dz = 0;
    for (let k = 0; k < 8; k++) {
      const w = weights[base + k];
      if (w === 0) continue;
      const c = indices[base + k];
      if (c === FAT_CAGE_INVALID_INDEX) continue;
      const c3 = c * 3;
      dx += cageDisp[c3] * w;
      dy += cageDisp[c3 + 1] * w;
      dz += cageDisp[c3 + 2] * w;
    }
    if (!Number.isFinite(dx + dy + dz)) {
      dx = 0;
      dy = 0;
      dz = 0;
    }
    const v3 = v * 3;
    voxelDisp[v3] = dx;
    voxelDisp[v3 + 1] = dy;
    voxelDisp[v3 + 2] = dz;
    skinDisp[v3] = dx + muscleOffset[v3];
    skinDisp[v3 + 1] = dy + muscleOffset[v3 + 1];
    skinDisp[v3 + 2] = dz + muscleOffset[v3 + 2];
    voxelWorldPos[v3] = anchorWorldPos[v3] + dx;
    voxelWorldPos[v3 + 1] = anchorWorldPos[v3 + 1] + dy;
    voxelWorldPos[v3 + 2] = anchorWorldPos[v3 + 2] + dz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > maxSq) maxSq = d2;
  }
  sim.hasPrevFrame = true;
  sim.stepCounter++;
  return Math.sqrt(maxSq);
}
