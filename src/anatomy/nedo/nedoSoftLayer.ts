/*
 * Purpose: P1-3 脂肪软体层——把脂肪体素锚点 + P1-1/P1-2 的粗笼接到 NeDO 软体上，
 *          提供钉扎同步与「NeDO 位移 → FatSimBuffers.voxelDisp/skinDisp」回写。
 * Inputs: 原始 FatVoxel[]、现有 FatSimBuffers（只读锚点位置）、NedoBackend。
 * Outputs: NedoSoftLayer（cage/pins/body + 预分配缓冲）与纯函数式步进辅助。
 * 视口帧循环由渲染侧接入（P1-5）；本文件不步进世界、不写 Three.js 网格。
 */
import { planAnchorSpawn } from '../anchorSpawn';
import { buildTetCage, TET_FAMILY, type TetCage } from '../tetCage';
import type { FatSimBuffers } from '../softBody';
import type { FatVoxel } from '../types';
import type { NedoBackend, NedoSoftBodyHandle, NedoSoftMaterial } from './nedoBackend';

/** 脂肪组织默认材料：接近不可压缩的软弹性体。 */
export const DEFAULT_NEDO_FAT_MATERIAL: Required<NedoSoftMaterial> = {
  density: 916,
  youngModulus: 20000,
  poissonRatio: 0.45,
  friction: 0.5,
  strainDamping: 0.6,
  dampingRate: 0.4,
};

/** 视觉安全上限：单帧位移超过该值时截断，避免 readback 抖动拉飞皮肤。 */
export const DEFAULT_MAX_DISPLACEMENT_M = 0.08;

export interface NedoSoftCageStats {
  sourceVoxels: number;
  /** 参与笼的锚点数（= cage.voxelCount） */
  anchorCount: number;
  vertexCount: number;
  ghostCount: number;
  tetCount: number;
  pinCount: number;
  /** 刚度阈值没有选出足够锚点时是否启用「最深层」兜底钉扎 */
  pinFallback: boolean;
  pitch: number;
  buildMs: number;
}

export interface NedoSoftCage {
  cage: TetCage;
  /** 需要跟随锚点的笼顶点索引（一定是真实体素顶点） */
  pins: Uint32Array;
  /** 与 pins 一一对应的原始体素索引 */
  pinVoxels: Int32Array;
  stats: NedoSoftCageStats;
}

export interface NedoSoftCageOptions {
  /** 笼间距（米）；缺省从体素格点自动推断 */
  pitch?: number;
  /** 刚度 ≥ 阈值（默认 0.8）的体素钉扎到锚点 */
  pinStiffnessThreshold?: number;
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/** 从 (ix,iy,iz) 与 (x,y,z) 的线性关系反推格距；失败回退 20 mm。 */
export function inferVoxelPitch(voxels: FatVoxel[]): number {
  let minIx = Infinity, maxIx = -Infinity, minX = Infinity, maxX = -Infinity;
  let minIy = Infinity, maxIy = -Infinity, minY = Infinity, maxY = -Infinity;
  let minIz = Infinity, maxIz = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const v of voxels) {
    if (v.ix < minIx) minIx = v.ix;
    if (v.ix > maxIx) maxIx = v.ix;
    if (v.iy < minIy) minIy = v.iy;
    if (v.iy > maxIy) maxIy = v.iy;
    if (v.iz < minIz) minIz = v.iz;
    if (v.iz > maxIz) maxIz = v.iz;
    if (v.x < minX) minX = v.x;
    if (v.x > maxX) maxX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.y > maxY) maxY = v.y;
    if (v.z < minZ) minZ = v.z;
    if (v.z > maxZ) maxZ = v.z;
  }
  const candidates: number[] = [];
  if (maxIx > minIx) candidates.push((maxX - minX) / (maxIx - minIx));
  if (maxIy > minIy) candidates.push((maxY - minY) / (maxIy - minIy));
  if (maxIz > minIz) candidates.push((maxZ - minZ) / (maxIz - minIz));
  const valid = candidates.filter((p) => Number.isFinite(p) && p > 1e-4);
  if (!valid.length) return 0.02;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

/**
 * 生成粗笼：P1-1 先剔除孤立体素（保证锚点连续），P1-2 再补壳层与 ghost，
 * 因此 `unreferenced === 0`（NeDO validateTetMesh 的硬要求）。
 */
export function buildNedoSoftCage(voxels: FatVoxel[], options: NedoSoftCageOptions = {}): NedoSoftCage {
  const t0 = nowMs();
  const pitch = options.pitch ?? inferVoxelPitch(voxels);
  const spawn = planAnchorSpawn(voxels, { pitch, policy: 'connected', minNeighbors: 1 });
  const keep = spawn.keep.length > 0 ? spawn.keep : undefined;
  const cage = buildTetCage(voxels, { pitch, keep, isolatedPolicy: 'shard' });

  const threshold = options.pinStiffnessThreshold ?? 0.8;
  const pinList: number[] = [];
  const pinVoxels: number[] = [];
  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0) continue;
    if (voxels[v].stiffness >= threshold) {
      pinList.push(k);
      pinVoxels.push(v);
    }
  }

  // 兜底：默认体型所有体素刚度相同（0.16），阈值筛选常为空；此时按「最深层」补钉。
  // 目标 10% 锚点作为深层附着面，保证软体不会整体自由落体。
  let pinFallback = false;
  const minPins = Math.max(24, Math.ceil(cage.voxelCount * 0.1));
  if (pinList.length < Math.min(8, cage.voxelCount)) {
    pinFallback = true;
    const candidates: number[] = [];
    for (let k = 0; k < cage.voxelCount; k++) {
      if (cage.vertexVoxel[k] >= 0) candidates.push(k);
    }
    candidates.sort((a, b) => {
      const va = voxels[cage.vertexVoxel[a]];
      const vb = voxels[cage.vertexVoxel[b]];
      return va.surfaceDepth - vb.surfaceDepth || a - b;
    });
    const chosen = new Set(pinList);
    for (const k of candidates) {
      if (pinList.length >= minPins) break;
      if (chosen.has(k)) continue;
      chosen.add(k);
      pinList.push(k);
      pinVoxels.push(cage.vertexVoxel[k]);
    }
  }

  return {
    cage,
    pins: Uint32Array.from(pinList),
    pinVoxels: Int32Array.from(pinVoxels),
    stats: {
      sourceVoxels: voxels.length,
      anchorCount: cage.voxelCount,
      vertexCount: cage.positions.length / 3,
      ghostCount: cage.stats.ghostVertices,
      tetCount: cage.stats.tetCount,
      pinCount: pinList.length,
      pinFallback,
      pitch,
      buildMs: +(nowMs() - t0).toFixed(2),
    },
  };
}

export interface NedoSoftLayer {
  cage: TetCage;
  pins: Uint32Array;
  body: NedoSoftBodyHandle;
  pinVoxels: Int32Array;
  stats: NedoSoftCageStats;
  /** 钉扎目标（3 * pins.length），热路径零分配复用 */
  pinTargets: Float32Array;
  /** 提交帧的锚点快照（3 * cage.voxelCount），供 1 帧延迟回写对齐 */
  anchorAtSubmit: Float32Array;
  /** 回读快照（3 * vertexCount） */
  readbackPositions: Float32Array;
  maxDisplacementM: number;
  disposed: boolean;
}

export interface CreateNedoSoftLayerOptions {
  backend: NedoBackend;
  sim: FatSimBuffers;
  voxels: FatVoxel[];
  /** 复用已构建的笼，避免重复 40–260 ms 的构建 */
  cage?: NedoSoftCage;
  cageOptions?: NedoSoftCageOptions;
  material?: NedoSoftMaterial;
  maxDisplacementM?: number;
}

/**
 * Maps the current animated anchors onto the cage so the NeDO body starts in the
 * current bone pose instead of its bind-pose rest positions (avoids a huge initial
 * stretch / velocity spike when NeDO is enabled mid-animation).
 * Ghost vertices follow the offset of the real vertex of their shard tet.
 */
function buildInitialPose(softCage: NedoSoftCage, sim: FatSimBuffers): Float32Array {
  const { cage } = softCage;
  const anchors = sim.anchorWorldPos;
  const initial = new Float32Array(cage.positions);
  if (anchors.length < sim.voxelCount * 3) return initial;
  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    initial[k * 3] = anchors[v * 3];
    initial[k * 3 + 1] = anchors[v * 3 + 1];
    initial[k * 3 + 2] = anchors[v * 3 + 2];
  }
  // Shard tets: place each ghost relative to its single real vertex's anchor offset.
  const { tets, family } = cage;
  for (let t = 0; t < family.length; t++) {
    if (family[t] !== TET_FAMILY.shard) continue;
    const o = t * 4;
    let anchorVertex = -1;
    for (let c = 0; c < 4; c++) {
      if (tets[o + c] < cage.voxelCount) { anchorVertex = tets[o + c]; break; }
    }
    if (anchorVertex < 0) continue;
    const v = cage.vertexVoxel[anchorVertex];
    if (v < 0 || v >= sim.voxelCount) continue;
    const ox = initial[anchorVertex * 3] - cage.positions[anchorVertex * 3];
    const oy = initial[anchorVertex * 3 + 1] - cage.positions[anchorVertex * 3 + 1];
    const oz = initial[anchorVertex * 3 + 2] - cage.positions[anchorVertex * 3 + 2];
    for (let c = 0; c < 4; c++) {
      const k = tets[o + c];
      if (k < cage.voxelCount) continue;
      initial[k * 3] = cage.positions[k * 3] + ox;
      initial[k * 3 + 1] = cage.positions[k * 3 + 1] + oy;
      initial[k * 3 + 2] = cage.positions[k * 3 + 2] + oz;
    }
  }
  return initial;
}

export function createNedoSoftLayer(options: CreateNedoSoftLayerOptions): NedoSoftLayer {
  const softCage = options.cage ?? buildNedoSoftCage(options.voxels, options.cageOptions);
  const { cage } = softCage;
  // Rest shape matches the current bone pose. Hyperelasticity is rotation
  // invariant, so intra-bone tets stay stress-free while the animation moves.
  const initialPositions = buildInitialPose(softCage, options.sim);
  const body = options.backend.addSoftBody({
    positions: initialPositions,
    initialPositions,
    tetrahedra: cage.tets,
    pinnedVertices: softCage.pins,
    material: { ...DEFAULT_NEDO_FAT_MATERIAL, ...options.material },
    selfContact: false,
    renderExport: false,
    fixInvertedRestTets: true,
  });
  return {
    cage: softCage.cage,
    pins: softCage.pins,
    body,
    pinVoxels: softCage.pinVoxels,
    stats: softCage.stats,
    pinTargets: new Float32Array(softCage.pins.length * 3),
    anchorAtSubmit: new Float32Array(softCage.cage.voxelCount * 3),
    readbackPositions: new Float32Array((softCage.cage.positions.length / 3) * 3),
    maxDisplacementM: options.maxDisplacementM ?? DEFAULT_MAX_DISPLACEMENT_M,
    disposed: false,
  };
}

/**
 * 每帧在锚点阶段之后调用：把锚点世界位置同步为钉扎目标，并快照整笼锚点。
 * 期望 `sim.voxelWorldPos` 此时仍等于纯锚点位置（见 softBody.ts Stage 1 末尾）。
 */
export function syncNedoPins(layer: NedoSoftLayer, sim: FatSimBuffers): void {
  if (layer.disposed) return;
  const { pins, pinVoxels, pinTargets, anchorAtSubmit, cage } = layer;
  for (let k = 0; k < pins.length; k++) {
    const v = pinVoxels[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    pinTargets[k * 3] = sim.voxelWorldPos[v * 3];
    pinTargets[k * 3 + 1] = sim.voxelWorldPos[v * 3 + 1];
    pinTargets[k * 3 + 2] = sim.voxelWorldPos[v * 3 + 2];
  }
  if (pins.length > 0) layer.body.setPinTargets(pins, pinTargets);
  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    anchorAtSubmit[k * 3] = sim.voxelWorldPos[v * 3];
    anchorAtSubmit[k * 3 + 1] = sim.voxelWorldPos[v * 3 + 1];
    anchorAtSubmit[k * 3 + 2] = sim.voxelWorldPos[v * 3 + 2];
  }
}

/**
 * 消费 1 帧延迟的 NeDO 位置快照并写回 `voxelDisp` / `skinDisp` / `voxelWorldPos`。
 * 未命中笼的体素在首次成功回写时清零，避免继承 XPBD 的残留形变。
 */
export function writeNedoVoxelDisp(
  layer: NedoSoftLayer,
  sim: FatSimBuffers,
  positions?: Float32Array,
): boolean {
  if (layer.disposed) return false;
  const pos = positions ?? (layer.body.consumePositions(layer.readbackPositions) ? layer.readbackPositions : null);
  if (!pos) return false;

  const limit = layer.maxDisplacementM;
  const limitSq = limit * limit;
  const { anchorAtSubmit, cage } = layer;
  const { voxelDisp, skinDisp, muscleOffset, voxelWorldPos } = sim;

  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    let dx = pos[k * 3] - anchorAtSubmit[k * 3];
    let dy = pos[k * 3 + 1] - anchorAtSubmit[k * 3 + 1];
    let dz = pos[k * 3 + 2] - anchorAtSubmit[k * 3 + 2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > limitSq) {
      const scale = limit / Math.sqrt(d2);
      dx *= scale;
      dy *= scale;
      dz *= scale;
    }
    const i3 = v * 3;
    voxelDisp[i3] = dx;
    voxelDisp[i3 + 1] = dy;
    voxelDisp[i3 + 2] = dz;
    skinDisp[i3] = dx + muscleOffset[i3];
    skinDisp[i3 + 1] = dy + muscleOffset[i3 + 1];
    skinDisp[i3 + 2] = dz + muscleOffset[i3 + 2];
    voxelWorldPos[i3] = anchorAtSubmit[k * 3] + dx;
    voxelWorldPos[i3 + 1] = anchorAtSubmit[k * 3 + 1] + dy;
    voxelWorldPos[i3 + 2] = anchorAtSubmit[k * 3 + 2] + dz;
  }
  return true;
}

export function disposeNedoSoftLayer(layer: NedoSoftLayer): void {
  if (layer.disposed) return;
  layer.disposed = true;
  layer.body.dispose();
}
