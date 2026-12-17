/*
 * Purpose: 脂肪晶格的"双层壳"四面体笼（tetCage）构建与离线校验。
 *          内层（interior）= 完整立方体的 stella-octangula 体，与现有 XPBD CUBE2 同构；
 *          壳层（shell）     = 为未被内层引用的体素补的覆盖四面体（1-ring→2-ring 择优）；
 *          碎片层（shard）   = 对孤立体素用 3 个 ghost 顶点补的最小四面体。
 * Inputs: FatVoxel[]（位置为 pitch 的整数倍）、pitch、可选解剖连接过滤、可选逆质量。
 * Outputs: TetCage 与 CageValidation；纯离线模块，不分配 WASM arena。
 * To change the solver step order, edit softBody.ts; not this file.
 */
import { encodeVoxelGridKey } from './softBodyTopology';
import type { FatVoxel } from './types';

/** 四面体所属层：0=完整立方体内部体，1=壳层覆盖体，2=孤立碎片体。 */
export const TET_FAMILY = { interior: 0, shell: 1, shard: 2 } as const;
export type TetFamilyId = (typeof TET_FAMILY)[keyof typeof TET_FAMILY];

/** NeDO `validateTetMesh` 使用的拒收阈值，保持一致以便对齐。 */
export const NEDO_TET_VOLUME_EPS = 1e-14;

export interface TetCageOptions {
  /** 晶格间距（米）。 */
  pitch: number;
  /** 是否生成完整立方体的内部体（默认 true）。 */
  includeInterior?: boolean;
  /** 是否为未被引用的体素补壳层四面体（默认 true）。 */
  coverShell?: boolean;
  /** 孤立体素策略：'shard' 用 ghost 顶点补齐（默认），'drop' 剔除并计数。 */
  isolatedPolicy?: 'shard' | 'drop';
  /** 壳层候选邻居上限（按距离排序后截断，默认 12）。 */
  maxStarCandidates?: number;
  /** 最小四面体体积，默认取 NeDO 阈值 1e-14。 */
  minTetVolume?: number;
  /** 最小高/最长边比，剔除极扁四面体（默认 0.02）。 */
  minHeightRatio?: number;
  /**
   * P1-1 锚点集合：升序的原始体素索引子集。给出时笼只为这些体素建顶点，
   * 顶点 i 对应原始体素 keep[i]；未列出的体素完全不进入笼。
   */
  keep?: Int32Array;
  /** 解剖连接过滤：入参是**原始体素索引**；返回 false 的体素对不会出现在同一个四面体内。 */
  connect?: (a: number, b: number) => boolean;
}

export interface TetCageStats {
  /** 笼的锚点数（= keep.length，未给 keep 时等于体素数）。 */
  voxelCount: number;
  /** 输入体素总数（keep 时为全集，便于对比剔除比例）。 */
  sourceVoxelCount: number;
  vertexCount: number;
  ghostVertices: number;
  tetCount: number;
  familyCounts: [number, number, number];
  droppedIsolated: number;
  coveredVoxels: number;
  buildMs: number;
}

export interface TetCage {
  /** 原始体素数；cage 顶点 0..voxelCount-1 与体素一一对应（锚点索引不变）。 */
  voxelCount: number;
  /** 3 * vertexCount；前 voxelCount 个顶点即体素位置。 */
  positions: Float32Array;
  /** 顶点 → 体素索引；ghost 顶点为 -1。 */
  vertexVoxel: Int32Array;
  /** 4 * tetCount。 */
  tets: Uint32Array;
  /** 每个四面体所属层。 */
  family: Uint8Array;
  /** 静止体积（正数）。 */
  restVolumes: Float32Array;
  stats: TetCageStats;
}

const CUBE_CORNERS: readonly [number, number, number][] = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
];

/** 与现有 CUBE2 拓扑一致的 2 个 stella-octangula 中心四面体（角点局部索引）。 */
const STELLA_TETS: readonly [number, number, number, number][] = [
  [0, 3, 6, 5],
  [7, 4, 2, 1],
];

interface Positions {
  /** 体素位置，3*N。 */
  voxel: Float32Array;
  /** ghost 位置，3*G。 */
  ghost: number[];
}

function readX(p: Positions, n: number, vi: number): number {
  return vi < n ? p.voxel[vi * 3] : p.ghost[(vi - n) * 3];
}
function readY(p: Positions, n: number, vi: number): number {
  return vi < n ? p.voxel[vi * 3 + 1] : p.ghost[(vi - n) * 3 + 1];
}
function readZ(p: Positions, n: number, vi: number): number {
  return vi < n ? p.voxel[vi * 3 + 2] : p.ghost[(vi - n) * 3 + 2];
}

function tetSignedVolume(p: Positions, n: number, i0: number, i1: number, i2: number, i3: number): number {
  const ax = readX(p, n, i1) - readX(p, n, i0);
  const ay = readY(p, n, i1) - readY(p, n, i0);
  const az = readZ(p, n, i1) - readZ(p, n, i0);
  const bx = readX(p, n, i2) - readX(p, n, i0);
  const by = readY(p, n, i2) - readY(p, n, i0);
  const bz = readZ(p, n, i2) - readZ(p, n, i0);
  const cx = readX(p, n, i3) - readX(p, n, i0);
  const cy = readY(p, n, i3) - readY(p, n, i0);
  const cz = readZ(p, n, i3) - readZ(p, n, i0);
  return (
    ax * (by * cz - bz * cy) +
    ay * (bz * cx - bx * cz) +
    az * (bx * cy - by * cx)
  ) / 6;
}

/** 最短高 / 最长边：O(1) 形状质量指标，用于剔除薄片四面体。 */
function tetHeightRatio(
  p: Positions, n: number, i0: number, i1: number, i2: number, i3: number, volume: number,
): number {
  const idx = [i0, i1, i2, i3];
  let maxEdgeSq = 0;
  for (let a = 0; a < 4; a++) {
    for (let b = a + 1; b < 4; b++) {
      const dx = readX(p, n, idx[a]) - readX(p, n, idx[b]);
      const dy = readY(p, n, idx[a]) - readY(p, n, idx[b]);
      const dz = readZ(p, n, idx[a]) - readZ(p, n, idx[b]);
      const d = dx * dx + dy * dy + dz * dz;
      if (d > maxEdgeSq) maxEdgeSq = d;
    }
  }
  if (maxEdgeSq <= 0) return 0;
  // A_max <= 0.5 * maxEdge^2（三角形两边夹角的保守上界）
  return (3 * volume) / (0.5 * maxEdgeSq * Math.sqrt(maxEdgeSq));
}

/**
 * 构建双层壳四面体笼。保证：每个保留的体素至少出现在一个四面体中；
 * 每个四面体的有符号体积 > 0 且不小于 minTetVolume。
 */
export function buildTetCage(voxels: FatVoxel[], options: TetCageOptions): TetCage {
  const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
  const N = voxels.length;
  const pitch = options.pitch;
  const includeInterior = options.includeInterior !== false;
  const coverShell = options.coverShell !== false;
  const isolatedPolicy = options.isolatedPolicy ?? 'shard';
  const maxCandidates = Math.max(4, options.maxStarCandidates ?? 12);
  const minVol = options.minTetVolume ?? NEDO_TET_VOLUME_EPS;
  const minHeight = options.minHeightRatio ?? 0.02;
  const connect = options.connect ?? (() => true);

  const keep = options.keep;
  const anchorCount = keep ? keep.length : N;
  const voxelOf = (vi: number): number => (keep ? keep[vi] : vi);

  const grid = new Map<number, number>();
  for (let i = 0; i < anchorCount; i++) {
    const v = voxels[voxelOf(i)];
    grid.set(encodeVoxelGridKey(v.ix, v.iy, v.iz), i);
  }

  const voxelPos = new Float32Array(anchorCount * 3);
  for (let i = 0; i < anchorCount; i++) {
    const v = voxels[voxelOf(i)];
    voxelPos[i * 3] = v.x;
    voxelPos[i * 3 + 1] = v.y;
    voxelPos[i * 3 + 2] = v.z;
  }
  const pos: Positions = { voxel: voxelPos, ghost: [] };

  const tetList: number[] = [];
  const familyList: number[] = [];
  const volList: number[] = [];
  const referenced = new Uint8Array(anchorCount);
  const familyCounts: [number, number, number] = [0, 0, 0];

  const pushTet = (a: number, b: number, c: number, d: number, family: TetFamilyId): boolean => {
    let v = tetSignedVolume(pos, anchorCount, a, b, c, d);
    let i1 = b;
    let i2 = c;
    if (v < 0) { i1 = c; i2 = b; v = -v; }
    if (!(v > minVol)) return false;
    if (tetHeightRatio(pos, anchorCount, a, i1, i2, d, v) < minHeight) return false;
    tetList.push(a, i1, i2, d);
    familyList.push(family);
    volList.push(v);
    familyCounts[family]++;
    referenced[a] = 1;
    referenced[i1] = 1;
    referenced[i2] = 1;
    referenced[d] = 1;
    return true;
  };

  // ---- 内层：完整立方体的 stella-octangula 体 ----
  if (includeInterior) {
    const corners = new Int32Array(8);
    for (let i = 0; i < anchorCount; i++) {
      const v = voxels[voxelOf(i)];
      corners[0] = i;
      let complete = true;
      for (let c = 1; c < 8; c++) {
        const off = CUBE_CORNERS[c];
        const idx = grid.get(encodeVoxelGridKey(v.ix + off[0], v.iy + off[1], v.iz + off[2]));
        if (idx === undefined) { complete = false; break; }
        corners[c] = idx;
      }
      if (!complete) continue;
      for (let lt = 0; lt < STELLA_TETS.length; lt++) {
        const s = STELLA_TETS[lt];
        const ids = [corners[s[0]], corners[s[1]], corners[s[2]], corners[s[3]]];
        let ok = true;
        for (let a = 0; a < 4 && ok; a++) {
          for (let b = a + 1; b < 4; b++) {
            if (!connect(voxelOf(ids[a]), voxelOf(ids[b]))) { ok = false; break; }
          }
        }
        if (!ok) continue;
        pushTet(ids[0], ids[1], ids[2], ids[3], TET_FAMILY.interior);
      }
    }
  }

  // ---- 壳层：为未被引用的体素补覆盖四面体 ----
  const targetVol = (pitch * pitch * pitch) / 6; // Kuhn 角四面体体积，作为形状目标
  const candIdx: number[] = [];
  const candDist: number[] = [];
  let droppedIsolated = 0;
  let ghostCount = 0;

  const collectCandidates = (i: number): number => {
    candIdx.length = 0;
    candDist.length = 0;
    const v = voxels[voxelOf(i)];
    for (let r = 1; r <= 2; r++) {
      for (let dx = -r; dx <= r; dx++) {
        for (let dy = -r; dy <= r; dy++) {
          for (let dz = -r; dz <= r; dz++) {
            if (Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) !== r) continue;
            const idx = grid.get(encodeVoxelGridKey(v.ix + dx, v.iy + dy, v.iz + dz));
            if (idx === undefined || idx === i) continue;
            if (!connect(voxelOf(i), voxelOf(idx))) continue;
            candIdx.push(idx);
            candDist.push(dx * dx + dy * dy + dz * dz);
          }
        }
      }
      if (candIdx.length >= maxCandidates * 2) break;
    }
    const order = candIdx.map((_, k) => k);
    order.sort((a, b) => (candDist[a] - candDist[b]) || (candIdx[a] - candIdx[b]));
    const kept = order.slice(0, maxCandidates).map((k) => candIdx[k]);
    candIdx.length = 0;
    for (const k of kept) candIdx.push(k);
    return candIdx.length;
  };

  if (coverShell) {
    for (let i = 0; i < anchorCount; i++) {
      if (referenced[i]) continue;
      const count = collectCandidates(i);
      // 两轮择优：先要求"不扁"（h/L >= tight），取最胖者；若无解再退回全阈值。
      const tight = Math.max(minHeight, 0.12);
      let bestA = -1;
      let bestB = -1;
      let bestC = -1;
      for (let pass = 0; pass < 2 && bestA < 0; pass++) {
        const hMin = pass === 0 ? tight : minHeight;
        let bestScore = -Infinity;
        for (let a = 0; a < count; a++) {
          for (let b = a + 1; b < count; b++) {
            for (let c = b + 1; c < count; c++) {
              const ia = candIdx[a];
              const ib = candIdx[b];
              const ic = candIdx[c];
              let vol = tetSignedVolume(pos, anchorCount, i, ia, ib, ic);
              if (vol < 0) vol = -vol;
              if (!(vol > minVol)) continue;
              const hRatio = tetHeightRatio(pos, anchorCount, i, ia, ib, ic, vol);
              if (hRatio < hMin) continue;
              const score = hRatio - 0.02 * Math.abs(vol / targetVol - 1);
              if (score > bestScore) { bestScore = score; bestA = ia; bestB = ib; bestC = ic; }
            }
          }
        }
        if (bestA >= 0) break;
      }
      if (bestA >= 0 && pushTet(i, bestA, bestB, bestC, TET_FAMILY.shell)) continue;

      if (isolatedPolicy === 'drop') { droppedIsolated++; continue; }

      // 碎片兜底：围绕节点生成 3 个正交 ghost 顶点，构造体积 = r^3/3 的小四面体
      const v = voxels[voxelOf(i)];
      const r = pitch * 0.35;
      const g0 = anchorCount + ghostCount;
      pos.ghost.push(
        v.x + r, v.y, v.z,
        v.x - 0.5 * r, v.y + 0.8660254 * r, v.z,
        v.x - 0.5 * r, v.y - 0.8660254 * r, v.z + 0.4 * r,
      );
      if (pushTet(i, g0, g0 + 1, g0 + 2, TET_FAMILY.shard)) {
        ghostCount += 3;
      } else {
        pos.ghost.length -= 9;
        droppedIsolated++;
      }
    }
  }

  // ---- 组装 ----
  const tetCount = familyList.length;
  const vertexCount = anchorCount + ghostCount;
  const outPositions = new Float32Array(vertexCount * 3);
  outPositions.set(voxelPos);
  for (let g = 0; g < ghostCount * 3; g++) outPositions[anchorCount * 3 + g] = pos.ghost[g];

  const vertexVoxel = new Int32Array(vertexCount).fill(-1);
  for (let i = 0; i < anchorCount; i++) vertexVoxel[i] = voxelOf(i);

  const tets = new Uint32Array(tetCount * 4);
  for (let i = 0; i < tetCount * 4; i++) tets[i] = tetList[i];
  const family = new Uint8Array(tetCount);
  for (let i = 0; i < tetCount; i++) family[i] = familyList[i];
  const restVolumes = new Float32Array(tetCount);
  for (let i = 0; i < tetCount; i++) restVolumes[i] = volList[i];

  let covered = 0;
  for (let i = 0; i < anchorCount; i++) if (referenced[i]) covered++;
  const t1 = typeof performance !== 'undefined' ? performance.now() : 0;

  return {
    voxelCount: anchorCount,
    positions: outPositions,
    vertexVoxel,
    tets,
    family,
    restVolumes,
    stats: {
      voxelCount: anchorCount,
      sourceVoxelCount: N,
      vertexCount,
      ghostVertices: ghostCount,
      tetCount,
      familyCounts,
      droppedIsolated,
      coveredVoxels: covered,
      buildMs: +(t1 - t0).toFixed(3),
    },
  };
}
