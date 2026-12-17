/*
 * Purpose: P1-1 锚点抽取规划——在脂肪体素集合上确定"哪些体素成为软体锚点"，
 *          并给出到压缩索引的确定性映射，供 tetCage 与求解器使用同一份 keep 集合。
 * Inputs: FatVoxel[]、pitch、可选解剖连通过滤、邻居数下限。
 * Outputs: AnchorSpawn { keep, remap, dropped, stats }；纯函数，无副作用、无全局状态。
 * To change how anchors are consumed, edit tetCage.ts / softBody.ts; not this file.
 */
import { encodeVoxelGridKey } from './softBodyTopology';
import type { FatVoxel } from './types';

const AXIAL: readonly [number, number, number][] = [
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
];

export interface AnchorSpawnOptions {
  /** 晶格间距（米），仅用于自检与上报；不影响判定逻辑。 */
  pitch: number;
  /** 'all' = 保持现状全量保留；'connected' = 按 minNeighbors 剔除。默认 'all'。 */
  policy?: 'all' | 'connected';
  /** policy='connected' 时的轴向邻居下限（含）；默认 1，即剔除完全孤立体素。 */
  minNeighbors?: number;
  /** 解剖连通过滤：返回 false 的邻居不计入邻居数。 */
  connect?: (a: number, b: number) => boolean;
}

export interface AnchorSpawn {
  /** 保留下来的原始体素索引，严格升序。 */
  keep: Int32Array;
  /** 原始索引 → 压缩索引；-1 表示被剔除。长度 = 输入体素数。 */
  remap: Int32Array;
  dropped: {
    /** 轴向邻居数为 0 的体素数量。 */
    isolated: number;
    /** 邻居数在 (0, minNeighbors) 之间的体素数量。 */
    lowConnectivity: number;
  };
  stats: {
    sourceVoxels: number;
    kept: number;
    keptPct: number;
    /** 保留体素的轴向邻居数分布（下标 = 邻居数 0..6）。 */
    neighborHistogram: number[];
    /** 判定耗时（毫秒，仅诊断用）。 */
    planMs: number;
  };
}

/**
 * 规划锚点集合（P1-1）。
 *
 * 确定性保证：
 *  - 只按 i = 0..N-1 升序扫描，结果与 Map 迭代序、对象键序无关；
 *  - 邻居计数只用整数，不做浮点比较；
 *  - `connect` 只会以 (较小索引, 较大索引) 的固定顺序被调用一次（每个有向邻居对只算一次）。
 */
export function planAnchorSpawn(voxels: FatVoxel[], options: AnchorSpawnOptions): AnchorSpawn {
  const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
  const N = voxels.length;
  const policy = options.policy ?? 'all';
  const minNeighbors = policy === 'all' ? 0 : Math.max(1, options.minNeighbors ?? 1);
  const connect = options.connect ?? (() => true);

  const grid = new Map<number, number>();
  for (let i = 0; i < N; i++) {
    grid.set(encodeVoxelGridKey(voxels[i].ix, voxels[i].iy, voxels[i].iz), i);
  }

  const neighborCount = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const v = voxels[i];
    let count = 0;
    for (let k = 0; k < 6; k++) {
      const off = AXIAL[k];
      const j = grid.get(encodeVoxelGridKey(v.ix + off[0], v.iy + off[1], v.iz + off[2]));
      if (j === undefined || j === i) continue;
      // 固定顺序调用，保证 connect 的可见副作用（若有）也可复现
      const lo = i < j ? i : j;
      const hi = i < j ? j : i;
      if (!connect(lo, hi)) continue;
      count++;
    }
    neighborCount[i] = count;
  }

  const keepList: number[] = [];
  const remap = new Int32Array(N).fill(-1);
  let isolated = 0;
  let lowConnectivity = 0;
  const histogram = [0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < N; i++) {
    const c = neighborCount[i];
    if (c === 0) isolated++;
    else if (c < minNeighbors) lowConnectivity++;
    if (c >= minNeighbors) {
      remap[i] = keepList.length;
      keepList.push(i);
      histogram[c]++;
    }
  }

  const keep = Int32Array.from(keepList);
  const t1 = typeof performance !== 'undefined' ? performance.now() : 0;
  return {
    keep,
    remap,
    dropped: { isolated, lowConnectivity },
    stats: {
      sourceVoxels: N,
      kept: keep.length,
      keptPct: N > 0 ? +((keep.length / N) * 100).toFixed(2) : 0,
      neighborHistogram: histogram,
      planMs: +(t1 - t0).toFixed(3),
    },
  };
}

/** 自检：keep 必须严格升序且 remap 与 keep 互逆。返回问题列表（空 = 通过）。 */
export function verifyAnchorSpawn(spawn: AnchorSpawn): string[] {
  const problems: string[] = [];
  const seen = new Uint8Array(spawn.remap.length);
  let prev = -1;
  for (let k = 0; k < spawn.keep.length; k++) {
    const original = spawn.keep[k];
    if (original <= prev) problems.push(`keep[${k}]=${original} 未严格升序（前一个 ${prev}）`);
    if (original < 0 || original >= spawn.remap.length) {
      problems.push(`keep[${k}]=${original} 越界`);
      continue;
    }
    prev = original;
    if (seen[original]) problems.push(`keep 中 ${original} 重复`);
    seen[original] = 1;
    if (spawn.remap[original] !== k) {
      problems.push(`remap[${original}]=${spawn.remap[original]} 与 keep[${k}] 不一致`);
    }
  }
  for (let i = 0; i < spawn.remap.length; i++) {
    const mapped = spawn.remap[i];
    if (mapped < 0) {
      if (seen[i]) problems.push(`被剔除的 ${i} 仍出现在 keep 中`);
      continue;
    }
    if (!seen[i]) problems.push(`remap[${i}]=${mapped} 但 ${i} 不在 keep 中`);
  }
  if (problems.length > 20) problems.length = 20;
  return problems;
}
