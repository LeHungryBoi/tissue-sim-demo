/*
 * Purpose: Builds a coarse tetrahedral soft-body cage from the subcutaneous fat voxel domain.
 * Inputs: FatVoxel[], SkeletonBone[], voxel pitch and stride/pin options.
 * Outputs: FatTetCage — regular-lattice cage vertices, positive-volume tets, pin set and
 *          per-voxel trilinear cage interpolation weights.
 * To change how the cage is stepped on the GPU, edit scene/nedoFatBackend.ts; this module is pure data.
 */
import { canConnectFatVoxels, encodeVoxelGridKey } from './softBodyTopology';
import type { FatVoxel, SkeletonBone } from './types';

export const FAT_CAGE_INVALID_INDEX = 0xffffffff;
export const FAT_CAGE_DEFAULT_STRIDE = 1;
const FAT_CAGE_LARGE_BODY_VOXELS = 4200;
export const FAT_CAGE_DEFAULT_PIN_FRACTION = 0;
/** Fat-depth normalization matching the XPBD anchor compliance ramp: tNorm = (muscleDist - 4mm) / 110mm. */
const FAT_DEPTH_OFFSET_M = 0.004;
const FAT_DEPTH_SPAN_M = 0.11;

/** Corner index bits: bit0 = +X, bit1 = +Y, bit2 = +Z. */
const CORNER_X = [0, 1, 0, 1, 0, 1, 0, 1] as const;
const CORNER_Y = [0, 0, 1, 1, 0, 0, 1, 1] as const;
const CORNER_Z = [0, 0, 0, 0, 1, 1, 1, 1] as const;

export interface FatTetCageOptions {
  /** Voxel grid spacing in meters (FatVoxel.x === ix * pitch). */
  pitch: number;
  /** Lattice stride in voxel units (default: 1 for <= 4200 voxels, else 2 to bound GPU cost). */
  stride?: number;
  /** Optional fraction of cage vertices hard-pinned to their anchors (default 0; springs anchor all). */
  pinFraction?: number;
  /** Optional externally provided pin mask (length = vertexCount) overriding pinFraction. */
  pinMask?: Uint8Array;
}

export interface FatTetCageStats {
  buildMs: number;
  stride: number;
  cageVertexCount: number;
  tetCount: number;
  pinCount: number;
  voxelCount: number;
  latticeSpacingM: number;
  totalVolumeM3: number;
  minTetVolumeM3: number;
  meanTetVolumeM3: number;
  unreferencedCageVerticesRemoved: number;
  maxTetsPerCell: number;
  fallbackVoxels: number;
}

export interface FatTetCage {
  /** Cage rest vertices on the regular coarse lattice (3 * vertexCount, bind-pose world meters). */
  readonly positions: Float32Array;
  /** Tetrahedral vertex indices (4 * tetCount), every tet has strictly positive rest volume. */
  readonly tetrahedra: Uint32Array;
  readonly vertexCount: number;
  readonly tetCount: number;
  readonly voxelCount: number;
  /** Per-tet volume in m^3 (positive). */
  readonly tetVolumes: Float32Array;
  /** Per-cage-vertex volume share in m^3 (used for spring mass scaling). */
  readonly vertexVolumes: Float32Array;
  /** Dominant driving bone index per cage vertex (rigid anchor transform; every tet shares one bone). */
  readonly cageRepBone: Uint16Array;
  /** Up to 8 trilinear cage corner indices per voxel (8 * voxelCount), or FAT_CAGE_INVALID_INDEX. */
  readonly voxelCageIndices: Uint32Array;
  /** Trilinear cage corner weights per voxel (8 * voxelCount), normalized per voxel. */
  readonly voxelCageWeights: Float32Array;
  /** Hard-pinned cage vertex indices (deep / stiff tissue tethered directly to the skeleton). */
  readonly pinVertices: Uint32Array;
  /** Mean normalized fat depth tNorm in [0, 1] over all voxels (0.06 thin 0/0 .. 0.40 at 2/2). */
  readonly meanDepthT: number;
  /** Per cage-vertex normalized fat depth tNorm (weighted mean of mapped voxels, 0..1). */
  readonly vertexDepthT: Float32Array;
  readonly stats: FatTetCageStats;
}

interface TetCandidate {
  a: number;
  b: number;
  c: number;
  d: number;
  mask: number;
  latticeVolume: number;
}

function cornerDet(a: number, b: number, c: number, d: number): number {
  const ax = CORNER_X[b] - CORNER_X[a];
  const ay = CORNER_Y[b] - CORNER_Y[a];
  const az = CORNER_Z[b] - CORNER_Z[a];
  const bx = CORNER_X[c] - CORNER_X[a];
  const by = CORNER_Y[c] - CORNER_Y[a];
  const bz = CORNER_Z[c] - CORNER_Z[a];
  const cx = CORNER_X[d] - CORNER_X[a];
  const cy = CORNER_Y[d] - CORNER_Y[a];
  const cz = CORNER_Z[d] - CORNER_Z[a];
  return ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
}

const TET_CANDIDATES: readonly TetCandidate[] = (() => {
  const list: TetCandidate[] = [];
  for (let a = 0; a < 8; a++) {
    for (let b = a + 1; b < 8; b++) {
      for (let c = b + 1; c < 8; c++) {
        for (let d = c + 1; d < 8; d++) {
          const det = cornerDet(a, b, c, d);
          if (Math.abs(det) <= 0.5) continue;
          list.push({
            a,
            b,
            c,
            d,
            mask: (1 << a) | (1 << b) | (1 << c) | (1 << d),
            latticeVolume: Math.abs(det) / 6,
          });
        }
      }
    }
  }
  return list;
})();

function popcount4(mask: number): number {
  return (
    (mask & 1) +
    ((mask >> 1) & 1) +
    ((mask >> 2) & 1) +
    ((mask >> 3) & 1) +
    ((mask >> 4) & 1) +
    ((mask >> 5) & 1) +
    ((mask >> 6) & 1) +
    ((mask >> 7) & 1)
  );
}

function signedTetVolume(
  positions: Float32Array,
  i0: number,
  i1: number,
  i2: number,
  i3: number,
): number {
  const x0 = positions[i0 * 3];
  const y0 = positions[i0 * 3 + 1];
  const z0 = positions[i0 * 3 + 2];
  const ax = positions[i1 * 3] - x0;
  const ay = positions[i1 * 3 + 1] - y0;
  const az = positions[i1 * 3 + 2] - z0;
  const bx = positions[i2 * 3] - x0;
  const by = positions[i2 * 3 + 1] - y0;
  const bz = positions[i2 * 3 + 2] - z0;
  const cx = positions[i3 * 3] - x0;
  const cy = positions[i3 * 3 + 1] - y0;
  const cz = positions[i3 * 3 + 2] - z0;
  return (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6;
}

interface GroupAcc {
  key: number;
  cx: number;
  cy: number;
  cz: number;
  rep: number;
  repDistSq: number;
  boneCounts: Map<number, number>;
}

function createEmptyCage(voxelCount: number, buildMs: number): FatTetCage {
  return {
    positions: new Float32Array(0),
    tetrahedra: new Uint32Array(0),
    vertexCount: 0,
    tetCount: 0,
    voxelCount,
    tetVolumes: new Float32Array(0),
    vertexVolumes: new Float32Array(0),
    cageRepBone: new Uint16Array(0),
    voxelCageIndices: new Uint32Array(voxelCount * 8).fill(FAT_CAGE_INVALID_INDEX),
    voxelCageWeights: new Float32Array(voxelCount * 8),
    pinVertices: new Uint32Array(0),
    meanDepthT: 0,
    vertexDepthT: new Float32Array(0),
    stats: {
      buildMs,
      stride: FAT_CAGE_DEFAULT_STRIDE,
      cageVertexCount: 0,
      tetCount: 0,
      pinCount: 0,
      voxelCount,
      latticeSpacingM: 0,
      totalVolumeM3: 0,
      minTetVolumeM3: 0,
      meanTetVolumeM3: 0,
      unreferencedCageVerticesRemoved: 0,
      maxTetsPerCell: 0,
      fallbackVoxels: 0,
    },
  };
}

/**
 * Group fat voxels onto a coarse regular lattice, tetrahedralize every occupied lattice cell
 * (greedy cover by non-coplanar corner tets, respecting anatomical compartment connectivity),
 * and precompute trilinear voxel -> cage interpolation weights.
 */
export function buildFatTetCage(
  voxels: FatVoxel[],
  bones: SkeletonBone[] | null = null,
  options: FatTetCageOptions,
): FatTetCage {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const pitch = options.pitch;
  if (!(pitch > 0) || !Number.isFinite(pitch)) {
    throw new Error(`buildFatTetCage requires a finite positive pitch (got ${pitch}).`);
  }
  const nVox = voxels.length;
  if (nVox === 0) return createEmptyCage(0, 0);
  const autoStride = nVox > FAT_CAGE_LARGE_BODY_VOXELS ? 2 : FAT_CAGE_DEFAULT_STRIDE;
  const stride = Math.max(1, Math.floor(options.stride ?? autoStride));
  const pinFraction = Math.min(1, Math.max(0, options.pinFraction ?? FAT_CAGE_DEFAULT_PIN_FRACTION));
  const spacing = stride * pitch;

  // 1) Assign every voxel to its nearest coarse lattice point.
  const groupMap = new Map<number, GroupAcc>();
  for (let i = 0; i < nVox; i++) {
    const v = voxels[i];
    const cx = Math.round(v.ix / stride);
    const cy = Math.round(v.iy / stride);
    const cz = Math.round(v.iz / stride);
    const key = encodeVoxelGridKey(cx, cy, cz);
    const lx = cx * spacing;
    const ly = cy * spacing;
    const lz = cz * spacing;
    const dx = v.x - lx;
    const dy = v.y - ly;
    const dz = v.z - lz;
    const d2 = dx * dx + dy * dy + dz * dz;
    const cur = groupMap.get(key);
    if (!cur) {
      const boneCounts = new Map<number, number>();
      boneCounts.set(v.boneIndex, 1);
      groupMap.set(key, { key, cx, cy, cz, rep: i, repDistSq: d2, boneCounts });
    } else {
      if (d2 < cur.repDistSq) {
        cur.rep = i;
        cur.repDistSq = d2;
      }
      cur.boneCounts.set(v.boneIndex, (cur.boneCounts.get(v.boneIndex) ?? 0) + 1);
    }
  }

  const groups = Array.from(groupMap.values()).sort(
    (a, b) => (a.cx - b.cx) || (a.cy - b.cy) || (a.cz - b.cz),
  );
  const origCount = groups.length;
  const keyToGroup = new Map<number, number>();
  for (let i = 0; i < origCount; i++) keyToGroup.set(groups[i].key, i);

  const latticePositions = new Float32Array(origCount * 3);
  const repBone = new Uint16Array(origCount);
  const domBone = new Int16Array(origCount);
  for (let i = 0; i < origCount; i++) {
    const g = groups[i];
    latticePositions[i * 3] = g.cx * spacing;
    latticePositions[i * 3 + 1] = g.cy * spacing;
    latticePositions[i * 3 + 2] = g.cz * spacing;
    let bestBone = 0;
    let bestCount = -1;
    for (const [bone, count] of g.boneCounts) {
      if (count > bestCount || (count === bestCount && bone < bestBone)) {
        bestBone = bone;
        bestCount = count;
      }
    }
    domBone[i] = bestBone;
    repBone[i] = bestBone >= 0 && bestBone < 65535 ? bestBone : 0;
  }

  // 2) Enumerate occupied coarse cells (min corner) adjacent to any present lattice point.
  const cells = new Map<number, [number, number, number]>();
  for (let i = 0; i < origCount; i++) {
    const g = groups[i];
    for (let ox = 0; ox < 2; ox++) {
      for (let oy = 0; oy < 2; oy++) {
        for (let oz = 0; oz < 2; oz++) {
          const bx = g.cx - ox;
          const by = g.cy - oy;
          const bz = g.cz - oz;
          const key = encodeVoxelGridKey(bx, by, bz);
          if (!cells.has(key)) cells.set(key, [bx, by, bz]);
        }
      }
    }
  }

  // 3) Greedy tetrahedral cover per cell.
  const tetList: number[] = [];
  const ids = new Int32Array(8);
  const conn = new Uint8Array(64);
  let maxTetsPerCell = 0;
  for (const [bx, by, bz] of cells.values()) {
    let presentMask = 0;
    for (let c = 0; c < 8; c++) {
      const key = encodeVoxelGridKey(bx + CORNER_X[c], by + CORNER_Y[c], bz + CORNER_Z[c]);
      const gi = keyToGroup.get(key);
      if (gi === undefined) {
        ids[c] = -1;
      } else {
        ids[c] = gi;
        presentMask |= 1 << c;
      }
    }
    if ((presentMask & (presentMask - 1)) === 0 || popcount4(presentMask) < 4) continue;

    conn.fill(0);
    for (let a = 0; a < 8; a++) {
      if (ids[a] < 0) continue;
      conn[a * 8 + a] = 1;
      const va = voxels[groups[ids[a]].rep];
      for (let b = a + 1; b < 8; b++) {
        if (ids[b] < 0) continue;
        // Tets may only span cage vertices rigidly bound to the same bone, so skeletal
        // articulation produces a rigid motion per tet and cannot fold/invert it.
        const ok =
          domBone[ids[a]] === domBone[ids[b]] &&
          (bones ? canConnectFatVoxels(va, voxels[groups[ids[b]].rep], bones) : true);
        if (ok) {
          conn[a * 8 + b] = 1;
          conn[b * 8 + a] = 1;
        }
      }
    }

    let remaining = presentMask;
    let cellTets = 0;
    while (remaining) {
      let best: TetCandidate | null = null;
      let bestNew = 0;
      let bestVol = -1;
      for (let ci = 0; ci < TET_CANDIDATES.length; ci++) {
        const cand = TET_CANDIDATES[ci];
        if ((cand.mask & remaining) === 0) continue;
        if ((cand.mask & presentMask) !== cand.mask) continue;
        if (
          !conn[cand.a * 8 + cand.b] ||
          !conn[cand.a * 8 + cand.c] ||
          !conn[cand.a * 8 + cand.d] ||
          !conn[cand.b * 8 + cand.c] ||
          !conn[cand.b * 8 + cand.d] ||
          !conn[cand.c * 8 + cand.d]
        ) {
          continue;
        }
        const nw = popcount4(cand.mask & remaining);
        if (nw > bestNew || (nw === bestNew && cand.latticeVolume > bestVol)) {
          best = cand;
          bestNew = nw;
          bestVol = cand.latticeVolume;
        }
      }
      if (!best) break;
      let i0 = ids[best.a];
      let i1 = ids[best.b];
      let i2 = ids[best.c];
      let i3 = ids[best.d];
      let vol = signedTetVolume(latticePositions, i0, i1, i2, i3);
      if (vol < 0) {
        const swap = i2;
        i2 = i3;
        i3 = swap;
        vol = -vol;
      }
      if (vol > 1e-12) {
        tetList.push(i0, i1, i2, i3);
        cellTets++;
      }
      remaining &= ~best.mask;
    }
    if (cellTets > maxTetsPerCell) maxTetsPerCell = cellTets;
  }

  if (tetList.length === 0) return createEmptyCage(nVox, 0);

  // 4) Compact away any cage vertex that no tet references (NeDO rejects unreferenced vertices).
  const used = new Uint8Array(origCount);
  for (let i = 0; i < tetList.length; i++) used[tetList[i]] = 1;
  let remap: Int32Array | null = null;
  let vertexCount = origCount;
  if (used.some((u) => u === 0)) {
    remap = new Int32Array(origCount).fill(-1);
    vertexCount = 0;
    for (let i = 0; i < origCount; i++) if (used[i]) remap[i] = vertexCount++;
  }
  const mapGroup = (gi: number): number => {
    if (gi < 0) return -1;
    const m = remap ? remap[gi] : gi;
    return m;
  };
  const positions = new Float32Array(vertexCount * 3);
  const cageRepBone = new Uint16Array(vertexCount);
  const vertexDepthT = new Float32Array(vertexCount);
  for (let i = 0; i < origCount; i++) {
    if (used[i] === 0) continue;
    const j = mapGroup(i);
    positions[j * 3] = latticePositions[i * 3];
    positions[j * 3 + 1] = latticePositions[i * 3 + 1];
    positions[j * 3 + 2] = latticePositions[i * 3 + 2];
    cageRepBone[j] = repBone[i];
  }
  const tetrahedra = new Uint32Array(tetList.length);
  for (let i = 0; i < tetList.length; i++) tetrahedra[i] = mapGroup(tetList[i]);

  // 5) Per-voxel cage mapping: trilinear corner weights (displacement) + nearest group for pin scoring.
  const voxelCageIndices = new Uint32Array(nVox * 8).fill(FAT_CAGE_INVALID_INDEX);
  const voxelCageWeights = new Float32Array(nVox * 8);
  const pinScoreSum = new Float32Array(vertexCount);
  const pinScoreCount = new Uint32Array(vertexCount);
  const localIdx = new Int32Array(8);
  const localW = new Float32Array(8);
  let fallbackVoxels = 0;
  let depthTSum = 0;
  const depthTSumPerVertex = new Float32Array(origCount);
  const depthTWeightPerVertex = new Float32Array(origCount);

  const nearestCageForCoarse = (
    cx: number,
    cy: number,
    cz: number,
    preferredBone: number,
  ): number => {
    let fallback = -1;
    for (let r = 0; r <= 4; r++) {
      for (let dz = -r; dz <= r; dz++) {
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            if (Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) !== r) continue;
            const gi = keyToGroup.get(encodeVoxelGridKey(cx + dx, cy + dy, cz + dz));
            if (gi === undefined) continue;
            const ci = mapGroup(gi);
            if (ci < 0) continue;
            // Prefer a cage vertex rigidly bound to the voxel's own bone so a stitched voxel
            // never inherits displacement transported across a joint.
            if (repBone[gi] === preferredBone) return ci;
            if (fallback < 0) fallback = ci;
          }
        }
      }
    }
    if (fallback >= 0) return fallback;
    return vertexCount > 0 ? 0 : -1;
  };

  for (let v = 0; v < nVox; v++) {
    const vox = voxels[v];
    const voxDepthT = Math.min(1, Math.max(0, (vox.muscleDist - FAT_DEPTH_OFFSET_M) / FAT_DEPTH_SPAN_M));
    depthTSum += voxDepthT;
    const fx = vox.ix / stride;
    const fy = vox.iy / stride;
    const fz = vox.iz / stride;
    const bx = Math.floor(fx);
    const by = Math.floor(fy);
    const bz = Math.floor(fz);
    const tx = fx - bx;
    const ty = fy - by;
    const tz = fz - bz;
    const wx = [1 - tx, tx];
    const wy = [1 - ty, ty];
    const wz = [1 - tz, tz];
    localW.fill(0);
    localIdx.fill(-1);
    let sumW = 0;
    let maxSlot = -1;
    let maxW = 0;
    for (let c = 0; c < 8; c++) {
      const dx = CORNER_X[c];
      const dy = CORNER_Y[c];
      const dz = CORNER_Z[c];
      const gi = keyToGroup.get(encodeVoxelGridKey(bx + dx, by + dy, bz + dz));
      if (gi === undefined) continue;
      const ci = mapGroup(gi);
      if (ci < 0) continue;
      const w = wx[dx] * wy[dy] * wz[dz];
      if (w <= 1e-9) continue;
      localIdx[c] = ci;
      localW[c] = w;
      sumW += w;
      if (w > maxW) {
        maxW = w;
        maxSlot = c;
      }
    }
    let anchorCage = -1;
    if (sumW > 1e-9) {
      let bestW = -1;
      for (let c = 0; c < 8; c++) {
        if (localIdx[c] < 0) continue;
        localW[c] /= sumW;
        const w = localW[c];
        voxelCageIndices[v * 8 + c] = localIdx[c];
        voxelCageWeights[v * 8 + c] = w;
        if (w > bestW) {
          bestW = w;
          anchorCage = localIdx[c];
        }
      }
      for (let c = 0; c < 8; c++) {
        const gi = localIdx[c];
        if (gi < 0) continue;
        const w = localW[c];
        depthTSumPerVertex[gi] += w * voxDepthT;
        depthTWeightPerVertex[gi] += w;
      }
    } else {
      fallbackVoxels++;
      const ci = nearestCageForCoarse(Math.round(fx), Math.round(fy), Math.round(fz), vox.boneIndex);
      if (ci >= 0) {
        voxelCageIndices[v * 8] = ci;
        voxelCageWeights[v * 8] = 1;
        anchorCage = ci;
        depthTSumPerVertex[ci] += voxDepthT;
        depthTWeightPerVertex[ci] += 1;
      }
    }
    if (anchorCage < 0) {
      anchorCage = nearestCageForCoarse(Math.round(fx), Math.round(fy), Math.round(fz), vox.boneIndex);
    }
    if (anchorCage < 0) anchorCage = 0;
    pinScoreCount[anchorCage]++;
    pinScoreSum[anchorCage] += vox.muscleDist - 0.035 * vox.stiffness;
  }

  // 5b) Per-cage-vertex mean fat depth from the voxel mapping weights just built.
  const meanDepthTAll = nVox > 0 ? depthTSum / nVox : 0;
  for (let i = 0; i < origCount; i++) {
    if (used[i] === 0) continue;
    const j = mapGroup(i);
    const dw = depthTWeightPerVertex[i];
    vertexDepthT[j] = dw > 0 ? depthTSumPerVertex[i] / dw : meanDepthTAll;
  }

  // 6) Volumes, pin selection and stats.
  const tetCount = tetrahedra.length / 4;
  const tetVolumes = new Float32Array(tetCount);
  const vertexVolumes = new Float32Array(vertexCount);
  let totalVolume = 0;
  let minVolume = Infinity;
  for (let t = 0; t < tetCount; t++) {
    const i0 = tetrahedra[t * 4];
    const i1 = tetrahedra[t * 4 + 1];
    const i2 = tetrahedra[t * 4 + 2];
    const i3 = tetrahedra[t * 4 + 3];
    const vol = signedTetVolume(positions, i0, i1, i2, i3);
    tetVolumes[t] = vol;
    totalVolume += vol;
    if (vol < minVolume) minVolume = vol;
    const q = vol * 0.25;
    vertexVolumes[i0] += q;
    vertexVolumes[i1] += q;
    vertexVolumes[i2] += q;
    vertexVolumes[i3] += q;
  }

  let pinVertices: Uint32Array;
  if (options.pinMask && options.pinMask.length === vertexCount) {
    const list: number[] = [];
    for (let i = 0; i < vertexCount; i++) if (options.pinMask[i]) list.push(i);
    pinVertices = new Uint32Array(list);
  } else {
    const pinCount = Math.max(0, Math.min(vertexCount, Math.round(vertexCount * pinFraction)));
    const order = new Int32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) order[i] = i;
    const score = new Float32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) {
      score[i] = pinScoreSum[i] / (pinScoreCount[i] || 1);
    }
    order.sort((a, b) => score[a] - score[b] || a - b);
    const pinned = order.subarray(0, pinCount);
    pinned.sort();
    pinVertices = new Uint32Array(pinned);
  }

  const buildMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  return {
    positions,
    tetrahedra,
    vertexCount,
    tetCount,
    voxelCount: nVox,
    tetVolumes,
    vertexVolumes,
    cageRepBone,
    voxelCageIndices,
    voxelCageWeights,
    pinVertices,
    meanDepthT: meanDepthTAll,
    vertexDepthT,
    stats: {
      buildMs,
      stride,
      cageVertexCount: vertexCount,
      tetCount,
      pinCount: pinVertices.length,
      voxelCount: nVox,
      latticeSpacingM: spacing,
      totalVolumeM3: totalVolume,
      minTetVolumeM3: minVolume,
      meanTetVolumeM3: tetCount > 0 ? totalVolume / tetCount : 0,
      unreferencedCageVerticesRemoved: origCount - vertexCount,
      maxTetsPerCell,
      fallbackVoxels,
    },
  };
}
