/*
 * Purpose: Spatial hash over fat voxels and per-vertex voxel binding lookup.
 * Inputs: FatVoxel[] and a skin vertex position with skin zone id.
 * Outputs: VoxelSpatialHash and the set of influencing fat voxels/weights.
 * To change which voxels are zone-compatible, edit skinZoneRules.ts; not this file.
 */
import { isVoxelCompatibleWithZone } from './skinZoneRules';
import type { FatVoxel, Vec3 } from './types';

export interface VoxelSpatialHash {
  cellSize: number;
  gMinX: number;
  gMinY: number;
  gMinZ: number;
  gNx: number;
  gNy: number;
  gNz: number;
  buckets: (number[] | null)[];
  topVIdx: number[];
  topVDist: number[];
}

export function buildVoxelSpatialHash(voxels: FatVoxel[]): VoxelSpatialHash {
  const cellSize = 0.095;
  let vMinX = Infinity, vMinY = Infinity, vMinZ = Infinity;
  let vMaxX = -Infinity, vMaxY = -Infinity, vMaxZ = -Infinity;
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    if (v.x < vMinX) vMinX = v.x;
    if (v.y < vMinY) vMinY = v.y;
    if (v.z < vMinZ) vMinZ = v.z;
    if (v.x > vMaxX) vMaxX = v.x;
    if (v.y > vMaxY) vMaxY = v.y;
    if (v.z > vMaxZ) vMaxZ = v.z;
  }
  const gMinX = Number.isFinite(vMinX) ? Math.floor(vMinX / cellSize) - 2 : 0;
  const gMinY = Number.isFinite(vMinY) ? Math.floor(vMinY / cellSize) - 2 : 0;
  const gMinZ = Number.isFinite(vMinZ) ? Math.floor(vMinZ / cellSize) - 2 : 0;
  const gNx = Number.isFinite(vMaxX) ? Math.max(1, Math.floor(vMaxX / cellSize) - gMinX + 3) : 1;
  const gNy = Number.isFinite(vMaxY) ? Math.max(1, Math.floor(vMaxY / cellSize) - gMinY + 3) : 1;
  const gNz = Number.isFinite(vMaxZ) ? Math.max(1, Math.floor(vMaxZ / cellSize) - gMinZ + 3) : 1;
  const buckets: (number[] | null)[] = new Array(gNx * gNy * gNz).fill(null);

  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    const gx = Math.floor(v.x / cellSize) - gMinX;
    const gy = Math.floor(v.y / cellSize) - gMinY;
    const gz = Math.floor(v.z / cellSize) - gMinZ;
    if (gx < 0 || gx >= gNx || gy < 0 || gy >= gNy || gz < 0 || gz >= gNz) continue;
    const flatIdx = gx + (gy + gz * gNy) * gNx;
    let list = buckets[flatIdx];
    if (!list) {
      list = [];
      buckets[flatIdx] = list;
    }
    list.push(i);
  }

  return {
    cellSize,
    gMinX,
    gMinY,
    gMinZ,
    gNx,
    gNy,
    gNz,
    buckets,
    topVIdx: [-1, -1, -1, -1, -1, -1],
    topVDist: [Infinity, Infinity, Infinity, Infinity, Infinity, Infinity],
  };
}

const TWO_SIGMA_SQ_VOXEL = 2 * 0.068 * 0.068;

export function bindVertexToFatVoxels(
  v: number,
  p: Vec3,
  zoneId: number,
  boneZoneByIndex: readonly number[],
  voxels: FatVoxel[],
  hash: VoxelSpatialHash,
  voxelIndices: Int32Array,
  voxelWeights: Float32Array,
  fatMobility: Float32Array,
): void {
  const { cellSize, gMinX, gMinY, gMinZ, gNx, gNy, gNz, buckets, topVIdx, topVDist } = hash;
  topVIdx.fill(-1);
  topVDist.fill(Infinity);
  const gx = Math.floor(p[0] / cellSize) - gMinX;
  const gy = Math.floor(p[1] / cellSize) - gMinY;
  const gz = Math.floor(p[2] / cellSize) - gMinZ;

  const scanRadius = (maxDistSq: number) => {
    topVIdx.fill(-1);
    topVDist.fill(Infinity);
    for (let ox = -1; ox <= 1; ox++) {
      const rx = gx + ox;
      if (rx < 0 || rx >= gNx) continue;
      for (let oy = -1; oy <= 1; oy++) {
        const ry = gy + oy;
        if (ry < 0 || ry >= gNy) continue;
        for (let oz = -1; oz <= 1; oz++) {
          const rz = gz + oz;
          if (rz < 0 || rz >= gNz) continue;
          const list = buckets[rx + (ry + rz * gNy) * gNx];
          if (!list) continue;
          for (let li = 0; li < list.length; li++) {
            const vi = list[li];
            const fv = voxels[vi];
            if (!isVoxelCompatibleWithZone(zoneId, boneZoneByIndex[fv.boneIndex], p[1], p[0])) continue;

            const dx = p[0] - fv.x;
            const dy = p[1] - fv.y;
            const dz = p[2] - fv.z;
            const distSq = dx * dx + dy * dy + dz * dz;
            if (distSq > maxDistSq) continue;
            if (distSq < topVDist[5]) {
              topVDist[5] = distSq;
              topVIdx[5] = vi;
              for (let k = 5; k > 0 && topVDist[k] < topVDist[k - 1]; k--) {
                const td = topVDist[k - 1];
                topVDist[k - 1] = topVDist[k];
                topVDist[k] = td;
                const ti = topVIdx[k - 1];
                topVIdx[k - 1] = topVIdx[k];
                topVIdx[k] = ti;
              }
            }
          }
        }
      }
    }
  };

  scanRadius(0.026);
  if (topVIdx[2] < 0) {
    scanRadius(0.052);
  }

  let vwSum = 0;
  let avgThick = 0;
  for (let k = 0; k < 6; k++) {
    const vi = topVIdx[k];
    voxelIndices[v * 6 + k] = vi;
    if (vi >= 0) {
      const w = Math.exp(-topVDist[k] / TWO_SIGMA_SQ_VOXEL);
      voxelWeights[v * 6 + k] = w;
      vwSum += w;
      avgThick += w * Math.min(1, voxels[vi].muscleDist / 0.022);
    }
  }
  if (vwSum > 1e-8) {
    for (let k = 0; k < 6; k++) {
      voxelWeights[v * 6 + k] /= vwSum;
    }
    fatMobility[v] = 0.60 + 0.40 * (avgThick / vwSum);
  } else {
    fatMobility[v] = 0.18;
  }
}
