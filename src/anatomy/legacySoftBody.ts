/*
 * Purpose: Legacy fat soft-body pipeline (buffer allocation, reset, and CPU stepping).
 * Inputs: LegacyFatPhysicsSettings (adds `bulge`), FatVoxel[], skeleton bones, poke input.
 * Outputs: LegacyFatSimBuffers and stepped particle state for the legacy solver path.
 * To change the default fat simulation, edit softBody.ts; this file is legacy only.
 */
import { stepLegacyFatSubstep } from './legacyFatSolver';
import { clamp } from './math';
import type { ActivePokeInput } from './pokeProbe';
import type { FatPhysicsSettings, FatVoxel } from './types';

export interface LegacyFatPhysicsSettings extends FatPhysicsSettings {
  /** Original legacy neighbor-pressure bulge control (0..1). */
  bulge: number;
}

export const DEFAULT_LEGACY_FAT_PHYSICS: LegacyFatPhysicsSettings = {
  softness: 1.4,
  damping: 0.9,
  coupling: 1.0,
  fasciaStiffness: 0.55,
  bulge: 0.75,
};

export interface LegacyFatSimBuffers {
  voxelCount: number;
  voxelDisp: Float32Array;
  voxelVel: Float32Array;
  voxelWorldPos: Float32Array;
  prevAnchorPos: Float32Array;
  prevAnchorVel: Float32Array;
  neighbors: Int32Array;
  compEnergy: Float32Array;
  scratchDisp: Float32Array;
  scratchVel: Float32Array;
  accelX: Float32Array;
  accelY: Float32Array;
  accelZ: Float32Array;
  anchorWorldPos: Float32Array;
  worldNormal: Float32Array;
  hasPrevFrame: boolean;
}

const NEIGHBOR_OFFSETS: readonly [number, number, number][] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

export function createLegacyFatSimBuffers(
  voxelsOrCount: FatVoxel[] | number,
  _boneCount = 17,
): LegacyFatSimBuffers {
  const voxels = Array.isArray(voxelsOrCount) ? voxelsOrCount : null;
  const voxelCount = voxels ? voxels.length : (voxelsOrCount as number);
  const neighbors = new Int32Array(voxelCount * 6).fill(-1);

  if (voxels && voxels.length > 0) {
    const map = new Map<string, number>();
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      map.set(`${v.ix},${v.iy},${v.iz}`, i);
    }
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      const i6 = i * 6;
      for (let k = 0; k < 6; k++) {
        const [ox, oy, oz] = NEIGHBOR_OFFSETS[k];
        const ni = map.get(`${v.ix + ox},${v.iy + oy},${v.iz + oz}`);
        neighbors[i6 + k] = ni !== undefined ? ni : -1;
      }
    }
  }

  const voxelWorldPos = new Float32Array(voxelCount * 3);
  if (voxels) {
    for (let i = 0; i < voxels.length; i++) {
      voxelWorldPos[i * 3] = voxels[i].x;
      voxelWorldPos[i * 3 + 1] = voxels[i].y;
      voxelWorldPos[i * 3 + 2] = voxels[i].z;
    }
  }

  return {
    voxelCount,
    voxelDisp: new Float32Array(voxelCount * 3),
    voxelVel: new Float32Array(voxelCount * 3),
    voxelWorldPos,
    prevAnchorPos: new Float32Array(voxelCount * 3),
    prevAnchorVel: new Float32Array(voxelCount * 3),
    neighbors,
    compEnergy: new Float32Array(voxelCount),
    scratchDisp: new Float32Array(voxelCount * 3),
    scratchVel: new Float32Array(voxelCount * 3),
    accelX: new Float32Array(voxelCount),
    accelY: new Float32Array(voxelCount),
    accelZ: new Float32Array(voxelCount),
    anchorWorldPos: new Float32Array(voxelCount * 3),
    worldNormal: new Float32Array(voxelCount * 3),
    hasPrevFrame: false,
  };
}

export function resetLegacyFatSimBuffers(sim: LegacyFatSimBuffers): void {
  sim.voxelDisp.fill(0);
  sim.voxelVel.fill(0);
  sim.prevAnchorVel.fill(0);
  sim.accelX.fill(0);
  sim.accelY.fill(0);
  sim.accelZ.fill(0);
  sim.compEnergy.fill(0);
  sim.hasPrevFrame = false;
}

export function stepLegacyFatSimulation(
  sim: LegacyFatSimBuffers,
  voxels: FatVoxel[],
  boneSkinMatrices: Float32Array,
  _boneCenters: Float32Array,
  dtRaw: number,
  jiggleScale: number,
  running: boolean,
  fatPhysics: LegacyFatPhysicsSettings = DEFAULT_LEGACY_FAT_PHYSICS,
  poke: ActivePokeInput | null = null,
): number {
  const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
  const n = voxels.length;
  if (n === 0) return 0;

  const invDt = 1 / dt;
  const subSteps = 4;
  const subDt = dt / subSteps;
  const softScale = clamp(fatPhysics.softness, 0, 4.0);
  const dampRatioBase = clamp(fatPhysics.damping, 0.05, 1.6);
  const couplingStrength = 1.0;
  const bulgeStrength = clamp(fatPhysics.bulge, 0, 1);
  const jScale = Math.max(0, jiggleScale) * softScale;
  const firstFrame = !sim.hasPrevFrame;

  const accelX = sim.accelX;
  const accelY = sim.accelY;
  const accelZ = sim.accelZ;
  accelX.fill(0);
  accelY.fill(0);
  accelZ.fill(0);

  // Stage 1: Bone -> Fat anchor positions, rotated normals & inertial acceleration
  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const b1Off = fv.boneIndex * 16;
    const b2Off = fv.secondaryBoneIndex * 16;
    const w1 = fv.primaryBoneWeight;
    const w2 = 1.0 - w1;
    const rx = fv.x, ry = fv.y, rz = fv.z;

    let bx = boneSkinMatrices[b1Off + 0] * rx + boneSkinMatrices[b1Off + 4] * ry + boneSkinMatrices[b1Off + 8] * rz + boneSkinMatrices[b1Off + 12];
    let by = boneSkinMatrices[b1Off + 1] * rx + boneSkinMatrices[b1Off + 5] * ry + boneSkinMatrices[b1Off + 9] * rz + boneSkinMatrices[b1Off + 13];
    let bz = boneSkinMatrices[b1Off + 2] * rx + boneSkinMatrices[b1Off + 6] * ry + boneSkinMatrices[b1Off + 10] * rz + boneSkinMatrices[b1Off + 14];
    if (w2 > 0.001 && fv.secondaryBoneIndex !== fv.boneIndex) {
      const x2 = boneSkinMatrices[b2Off + 0] * rx + boneSkinMatrices[b2Off + 4] * ry + boneSkinMatrices[b2Off + 8] * rz + boneSkinMatrices[b2Off + 12];
      const y2 = boneSkinMatrices[b2Off + 1] * rx + boneSkinMatrices[b2Off + 5] * ry + boneSkinMatrices[b2Off + 9] * rz + boneSkinMatrices[b2Off + 13];
      const z2 = boneSkinMatrices[b2Off + 2] * rx + boneSkinMatrices[b2Off + 6] * ry + boneSkinMatrices[b2Off + 10] * rz + boneSkinMatrices[b2Off + 14];
      bx = bx * w1 + x2 * w2;
      by = by * w1 + y2 * w2;
      bz = bz * w1 + z2 * w2;
    }
    sim.anchorWorldPos[i3] = bx;
    sim.anchorWorldPos[i3 + 1] = by;
    sim.anchorWorldPos[i3 + 2] = bz;

    const mnx = fv.muscleNormal[0], mny = fv.muscleNormal[1], mnz = fv.muscleNormal[2];
    const wnx = boneSkinMatrices[b1Off + 0] * mnx + boneSkinMatrices[b1Off + 4] * mny + boneSkinMatrices[b1Off + 8] * mnz;
    const wny = boneSkinMatrices[b1Off + 1] * mnx + boneSkinMatrices[b1Off + 5] * mny + boneSkinMatrices[b1Off + 9] * mnz;
    const wnz = boneSkinMatrices[b1Off + 2] * mnx + boneSkinMatrices[b1Off + 6] * mny + boneSkinMatrices[b1Off + 10] * mnz;
    const nLen = Math.hypot(wnx, wny, wnz) || 1;
    sim.worldNormal[i3] = wnx / nLen;
    sim.worldNormal[i3 + 1] = wny / nLen;
    sim.worldNormal[i3 + 2] = wnz / nLen;

    if (firstFrame || !running) {
      sim.prevAnchorPos[i3] = bx;
      sim.prevAnchorPos[i3 + 1] = by;
      sim.prevAnchorPos[i3 + 2] = bz;
      sim.prevAnchorVel[i3] = 0;
      sim.prevAnchorVel[i3 + 1] = 0;
      sim.prevAnchorVel[i3 + 2] = 0;
    } else {
      const avx = (bx - sim.prevAnchorPos[i3]) * invDt;
      const avy = (by - sim.prevAnchorPos[i3 + 1]) * invDt;
      const avz = (bz - sim.prevAnchorPos[i3 + 2]) * invDt;
      const velocityAlpha = 1.0 - Math.exp(-dt / 0.035);
      const svx = sim.prevAnchorVel[i3] * (1.0 - velocityAlpha) + avx * velocityAlpha;
      const svy = sim.prevAnchorVel[i3 + 1] * (1.0 - velocityAlpha) + avy * velocityAlpha;
      const svz = sim.prevAnchorVel[i3 + 2] * (1.0 - velocityAlpha) + avz * velocityAlpha;
      const rawAx = (svx - sim.prevAnchorVel[i3]) * invDt;
      const rawAy = (svy - sim.prevAnchorVel[i3 + 1]) * invDt;
      const rawAz = (svz - sim.prevAnchorVel[i3 + 2]) * invDt;
      accelX[i] = (rawAx * 58) / Math.hypot(58, rawAx);
      accelY[i] = (rawAy * 72) / Math.hypot(72, rawAy);
      accelZ[i] = (rawAz * 58) / Math.hypot(58, rawAz);
      sim.prevAnchorPos[i3] = bx;
      sim.prevAnchorPos[i3 + 1] = by;
      sim.prevAnchorPos[i3 + 2] = bz;
      sim.prevAnchorVel[i3] = svx;
      sim.prevAnchorVel[i3 + 1] = svy;
      sim.prevAnchorVel[i3 + 2] = svz;
    }
  }

  if (softScale <= 1e-4 || jScale <= 1e-4) {
    sim.voxelDisp.fill(0);
    sim.voxelVel.fill(0);
    sim.compEnergy.fill(0);
    sim.voxelWorldPos.set(sim.anchorWorldPos);
    sim.hasPrevFrame = true;
    return 0;
  }

  // Stage 2: Sub-stepped viscoelastic integration + neighbor coupling + lateral bulge
  for (let s = 0; s < subSteps; s++) {
    stepLegacyFatSubstep(
      sim, voxels, subDt, softScale, dampRatioBase, couplingStrength, bulgeStrength, jScale, poke,
    );
  }

  // Stage 3: Final safety envelope & world position writeout
  let maxDisp = 0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let dx = sim.voxelDisp[i3], dy = sim.voxelDisp[i3 + 1], dz = sim.voxelDisp[i3 + 2];
    const wnx = sim.worldNormal[i3], wny = sim.worldNormal[i3 + 1], wnz = sim.worldNormal[i3 + 2];
    const nProj = dx * wnx + dy * wny + dz * wnz;
    const minProj = -Math.max(0.003, voxels[i].muscleDist * 0.72);
    if (nProj < minProj) {
      const corr = minProj - nProj;
      dx += corr * wnx; dy += corr * wny; dz += corr * wnz;
    }

    const reachScale = Math.max(0.4 * Math.min(1, softScale / 0.25), jScale);
    const localMaxDisp = Math.min(0.065, Math.min(0.058, 0.005 + voxels[i].muscleDist * 0.88) * reachScale);
    const dLen = Math.hypot(dx, dy, dz);
    if (dLen > localMaxDisp) {
      const s = localMaxDisp / dLen;
      dx *= s; dy *= s; dz *= s;
      sim.voxelVel[i3] *= 0.75;
      sim.voxelVel[i3 + 1] *= 0.75;
      sim.voxelVel[i3 + 2] *= 0.75;
    }
    if (dLen > maxDisp) maxDisp = dLen;

    sim.voxelDisp[i3] = dx;
    sim.voxelDisp[i3 + 1] = dy;
    sim.voxelDisp[i3 + 2] = dz;
    sim.voxelWorldPos[i3] = sim.anchorWorldPos[i3] + dx;
    sim.voxelWorldPos[i3 + 1] = sim.anchorWorldPos[i3 + 1] + dy;
    sim.voxelWorldPos[i3 + 2] = sim.anchorWorldPos[i3 + 2] + dz;
  }

  sim.hasPrevFrame = true;
  return maxDisp;
}
