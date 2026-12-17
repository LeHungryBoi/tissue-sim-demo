/*
 * Purpose: P1-3 脂肪软体层——把脂肪体素锚点 + P1-1/P1-2 的粗笼接到 NeDO 软体上，
 *          提供钉扎同步与「NeDO 位移 → FatSimBuffers.voxelDisp/skinDisp」回写。
 * Inputs: 原始 FatVoxel[]、现有 FatSimBuffers（只读锚点位置）、NedoBackend。
 * Outputs: NedoSoftLayer（cage/pins/body + 预分配缓冲）与纯函数式步进辅助。
 * 视口帧循环由渲染侧接入（P1-5）；本文件不步进世界、不写 Three.js 网格。
 */
import { planAnchorSpawn } from '../anchorSpawn';
import { clamp } from '../math';
import { computeFatDampingRatio, DEFAULT_FAT_PHYSICS } from '../pokeProbe';
import { resolveFatSwingTuning } from '../skinSwingHeatmap';
import { buildTetCage, TET_FAMILY, type TetCage } from '../tetCage';
import type { FatSimBuffers } from '../softBody';
import type { FatPhysicsSettings, FatVoxel } from '../types';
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

/** P1-6 真皮膜牵引逐顶点力上限（N）：覆盖典型 ~1.4 N 峰值并阻断正反馈。 */
export const DEFAULT_SKIN_PULL_LIMIT_N = 1.5;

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
  /** 每个 pin 锚定到的真实笼顶点（ghost pin 指向 shard 父顶点） */
  pinAnchorVertices: Int32Array;
  /** pin 顶点相对锚定顶点的静止偏移（3 * pins.length） */
  pinRestOffsets: Float32Array;
  stats: NedoSoftCageStats;
  /** 钉扎目标（3 * pins.length），热路径零分配复用 */
  pinTargets: Float32Array;
  /** 当前帧锚点快照（3 * cage.voxelCount），供下一次回读提交对齐 */
  anchorAtSubmit: Float32Array;
  /** 正在 GPU 回读中的那一帧锚点快照（可变延迟对齐） */
  pendingAnchors: Float32Array;
  hasPendingAnchors: boolean;
  /** 锚点弹簧顶点索引（稀疏采样，减少求解器弹簧开销） */
  springIndices: Uint32Array;
  /** 每个弹簧对应锚定的真实笼顶点（ghost 跟随 shard 父顶点） */
  springAnchorVertices: Int32Array;
  /** 弹簧顶点相对锚定真实顶点的静止偏移（3 * springIndices.length） */
  springRestOffsets: Float32Array;
  /** 锚点弹簧目标（3 * springIndices.length），每帧由 syncNedoPins 更新 */
  springTargets: Float32Array;
  /** 回读快照（3 * vertexCount） */
  readbackPositions: Float32Array;

  /** 真实笼顶点索引（0..cage.voxelCount-1） */
  realIndices: Uint32Array;
  /** 每真实笼顶点质量（kg） */
  vertexMass: Float32Array;
  /** 每真实笼顶点外力（3 * cage.voxelCount，N） */
  forces: Float32Array;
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
  /** 由 UI/体型参数推导材料与牵引刚度；缺省用 DEFAULT_FAT_PHYSICS */
  fatPhysics?: FatPhysicsSettings;
}

function materialFromPhysics(s: FatPhysicsSettings): Required<NedoSoftMaterial> {
  const soft = clamp(s.softness, 0.15, 4);
  const damping = clamp(s.damping, 0.05, 1.6);
  return {
    density: 916,
    youngModulus: clamp(30000 / soft, 4000, 250000),
    poissonRatio: 0.445,
    friction: 0.48,
    strainDamping: 0.0006 + damping * 0.0012,
    dampingRate: 0.12 + damping * 0.22,
  };
}

function computeVertexMass(softCage: NedoSoftCage, density: number): Float32Array {
  const { cage } = softCage;
  const n = cage.voxelCount;
  const mass = new Float32Array(n);
  const pos = cage.positions;
  const tets = cage.tets;
  for (let t = 0; t < cage.stats.tetCount; t++) {
    const o = t * 4;
    const a = tets[o] * 3, b = tets[o + 1] * 3, c = tets[o + 2] * 3, d = tets[o + 3] * 3;
    const ax = pos[b] - pos[a], ay = pos[b + 1] - pos[a + 1], az = pos[b + 2] - pos[a + 2];
    const bx = pos[c] - pos[a], by = pos[c + 1] - pos[a + 1], bz = pos[c + 2] - pos[a + 2];
    const cx = pos[d] - pos[a], cy = pos[d + 1] - pos[a + 1], cz = pos[d + 2] - pos[a + 2];
    const vol = Math.abs(
      ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx),
    ) / 6;
    const m = vol * density * 0.25;
    for (let k = 0; k < 4; k++) {
      const vi = tets[o + k];
      if (vi < n) mass[vi] += m;
    }
  }
  for (let k = 0; k < n; k++) if (!(mass[k] > 1e-8)) mass[k] = 1e-5;
  return mass;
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
  const baseMaterial = materialFromPhysics(options.fatPhysics ?? DEFAULT_FAT_PHYSICS);
  const material: Required<NedoSoftMaterial> = { ...baseMaterial, ...options.material };
  const vertexCount = cage.positions.length / 3;
  const realVertexCount = cage.voxelCount;
  const vm = computeVertexMass(softCage, material.density);
  // Tetrahedral mesh can contain small detached components (shell clusters). Find the
  // main component; detached bits are pinned rigidly to their anchors (they have no
  // elastic path to the main body and otherwise lag >80 mm).
  const ufParent = new Int32Array(vertexCount).fill(-1);
  const ufFind = (a: number): number => {
    let r = a;
    while (ufParent[r] !== r) r = ufParent[r];
    while (ufParent[a] !== r) { const n = ufParent[a]; ufParent[a] = r; a = n; }
    return r;
  };
  for (let t = 0; t < cage.stats.tetCount; t++) {
    const o = t * 4;
    for (let c = 0; c < 4; c++) if (ufParent[cage.tets[o + c]] < 0) ufParent[cage.tets[o + c]] = cage.tets[o + c];
    const a = ufFind(cage.tets[o]);
    for (let c = 1; c < 4; c++) {
      const b = ufFind(cage.tets[o + c]);
      if (a !== b) ufParent[b] = a;
    }
  }
  const compSizes = new Int32Array(vertexCount);
  for (let k = 0; k < realVertexCount; k++) {
    if (ufParent[k] >= 0) compSizes[ufFind(k)]++;
  }
  let mainRoot = -1;
  let mainSize = 0;
  for (let k = 0; k < realVertexCount; k++) {
    const r = ufParent[k] >= 0 ? ufFind(k) : -1;
    if (r >= 0 && compSizes[r] > mainSize) { mainSize = compSizes[r]; mainRoot = r; }
  }
  const fp = options.fatPhysics ?? DEFAULT_FAT_PHYSICS;
  const soft = clamp(fp.softness, 0.15, 4);
  const coupling = clamp(fp.coupling, 0, 1);
  const fascia = clamp(fp.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness, 0, 1.5);

  // Shard ghost vertices follow their single real parent vertex.
  const ghostParent = new Int32Array(vertexCount).fill(-1);
  for (let t = 0; t < cage.stats.tetCount; t++) {
    if (cage.family[t] !== TET_FAMILY.shard) continue;
    const o = t * 4;
    let parent = -1;
    for (let c = 0; c < 4; c++) {
      if (cage.tets[o + c] < realVertexCount) { parent = cage.tets[o + c]; break; }
    }
    if (parent < 0) continue;
    for (let c = 0; c < 4; c++) {
      const k = cage.tets[o + c];
      if (k >= realVertexCount) ghostParent[k] = parent;
    }
  }

  // Weakly coupled / zero-volume vertices cannot follow through tet elasticity (their
  // NeDO mass is ~0), so pin them kinematically to their anchors. Ghosts are pinned to
  // their parent's anchor + rest offset. Strong real vertices use implicit anchor springs
  // on a sparse lattice (~1/8) to stay within the 6 ms frame budget.
  const nonShardDegree = new Uint16Array(realVertexCount);
  for (let t = 0; t < cage.stats.tetCount; t++) {
    if (cage.family[t] === TET_FAMILY.shard) continue;
    const o = t * 4;
    for (let c = 0; c < 4; c++) {
      const k = cage.tets[o + c];
      if (k < realVertexCount) nonShardDegree[k]++;
    }
  }
  const pinList: number[] = [];
  const pinAnchorVerticesList: number[] = [];
  const pinRestOffsetsList: number[] = [];
  for (let k = 0; k < realVertexCount; k++) {
    const v = cage.vertexVoxel[k];
    const vox = v >= 0 && v < options.voxels.length ? options.voxels[v] : null;
    const detached = ufParent[k] < 0 || ufFind(k) !== mainRoot;
    if (!vox || detached || vm[k] < 5e-4 || nonShardDegree[k] === 0) {
      pinList.push(k);
      pinAnchorVerticesList.push(k);
      pinRestOffsetsList.push(0, 0, 0);
    }
  }
  for (let k = realVertexCount; k < vertexCount; k++) {
    const parent = ghostParent[k];
    if (parent < 0) continue;
    pinList.push(k);
    pinAnchorVerticesList.push(parent);
    pinRestOffsetsList.push(
      cage.positions[k * 3] - cage.positions[parent * 3],
      cage.positions[k * 3 + 1] - cage.positions[parent * 3 + 1],
      cage.positions[k * 3 + 2] - cage.positions[parent * 3 + 2],
    );
  }
  const pins = Uint32Array.from(pinList);
  const pinAnchorVertices = Int32Array.from(pinAnchorVerticesList);
  const pinRestOffsets = Float32Array.from(pinRestOffsetsList);
  const pinTargets = new Float32Array(pins.length * 3);
  for (let p = 0; p < pins.length; p++) {
    const k3 = pins[p] * 3;
    pinTargets[p * 3] = initialPositions[k3];
    pinTargets[p * 3 + 1] = initialPositions[k3 + 1];
    pinTargets[p * 3 + 2] = initialPositions[k3 + 2];
  }
  const pinnedSet = new Set(pinList.filter((k) => k < realVertexCount));

  const body = options.backend.addSoftBody({
    positions: initialPositions,
    initialPositions,
    tetrahedra: cage.tets,
    pinnedVertices: pins.length > 0 ? pins : undefined,
    material,
    selfContact: false,
    renderExport: false,
    fixInvertedRestTets: true,
  });

  // Every non-pinned vertex gets its own implicit anchor spring: a sparse cover leaves
  // neighbors lagging when a tet inverts (tetInversionGuard suppresses its elasticity).
  const selected: number[] = [];
  for (let k = 0; k < realVertexCount; k++) {
    if (!pinnedSet.has(k)) selected.push(k);
  }
  const springIndices = Uint32Array.from(selected);
  const springCount = springIndices.length;
  const springAnchorVertices = new Int32Array(springCount);
  const springRestOffsets = new Float32Array(springCount * 3);
  const springTargets = new Float32Array(springCount * 3);
  const stiffness = new Float32Array(springCount);
  const maxForce = new Float32Array(springCount);
  const damping = new Float32Array(springCount);
  for (let s = 0; s < springCount; s++) {
    const k = springIndices[s];
    springAnchorVertices[s] = k;
    const v = cage.vertexVoxel[k];
    const vox = v >= 0 && v < options.voxels.length ? options.voxels[v] : null;
    const st = clamp((vox?.stiffness ?? 0.16) + (vox?.fasciaStiffness ?? 0) * fascia, 0, 0.96);
    // NeDO springs are applied as explicit gradient forces, so high natural frequencies
    // are unstable at the 120 Hz substep. Keep w in a damped, stable band.
    const w = clamp(((150 + st * 120) / Math.sqrt(Math.max(0.5, soft))) * (1 + 0.06 * coupling), 100, 260);
    const m = Math.max(vm[k], 5e-4);
    stiffness[s] = m * w * w;
    maxForce[s] = m * 2500;
    const zeta = Math.min(0.55, computeFatDampingRatio(fp.damping, st) * 0.45);
    damping[s] = 2 * zeta * m * w;
  }
  const initTargets = new Float32Array(springCount * 3);
  for (let s = 0; s < springCount; s++) {
    const k3 = springIndices[s] * 3;
    initTargets[s * 3] = initialPositions[k3];
    initTargets[s * 3 + 1] = initialPositions[k3 + 1];
    initTargets[s * 3 + 2] = initialPositions[k3 + 2];
  }
  if (springCount > 0) {
    body.addVertexSprings(springIndices, initTargets, stiffness, maxForce, damping, 0);
  }
  springTargets.set(initTargets);
  const readbackPositions = new Float32Array(vertexCount * 3);
  readbackPositions.set(initialPositions);
  const anchorAtSubmit = new Float32Array(realVertexCount * 3);
  anchorAtSubmit.set(initialPositions.subarray(0, realVertexCount * 3));
  return {
    cage: softCage.cage,
    pins,
    body,
    pinAnchorVertices,
    pinRestOffsets,
    stats: { ...softCage.stats, pinCount: pins.length },
    pinTargets,
    anchorAtSubmit,
    pendingAnchors: new Float32Array(realVertexCount * 3),
    hasPendingAnchors: false,
    springIndices,
    springAnchorVertices,
    springRestOffsets,
    springTargets,
    readbackPositions,
    realIndices: Uint32Array.from({ length: realVertexCount }, (_, k) => k),
    vertexMass: vm,
    forces: new Float32Array(realVertexCount * 3),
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
  const {
    pins, pinAnchorVertices, pinRestOffsets, pinTargets, anchorAtSubmit,
    springIndices, springAnchorVertices, springRestOffsets, springTargets, cage,
  } = layer;
  for (let p = 0; p < pins.length; p++) {
    const anchorK = pinAnchorVertices[p];
    if (anchorK < 0) continue;
    const v = cage.vertexVoxel[anchorK];
    if (v < 0 || v >= sim.voxelCount) continue;
    const p3 = p * 3;
    pinTargets[p3] = sim.voxelWorldPos[v * 3] + pinRestOffsets[p3];
    pinTargets[p3 + 1] = sim.voxelWorldPos[v * 3 + 1] + pinRestOffsets[p3 + 1];
    pinTargets[p3 + 2] = sim.voxelWorldPos[v * 3 + 2] + pinRestOffsets[p3 + 2];
  }
  if (pins.length > 0) layer.body.setPinTargets(pins, pinTargets);
  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    anchorAtSubmit[k * 3] = sim.voxelWorldPos[v * 3];
    anchorAtSubmit[k * 3 + 1] = sim.voxelWorldPos[v * 3 + 1];
    anchorAtSubmit[k * 3 + 2] = sim.voxelWorldPos[v * 3 + 2];
  }
  for (let s = 0; s < springIndices.length; s++) {
    const anchorK = springAnchorVertices[s];
    if (anchorK < 0) continue;
    const v = cage.vertexVoxel[anchorK];
    if (v < 0 || v >= sim.voxelCount) continue;
    const o3 = s * 3;
    springTargets[o3] = sim.voxelWorldPos[v * 3] + springRestOffsets[o3];
    springTargets[o3 + 1] = sim.voxelWorldPos[v * 3 + 1] + springRestOffsets[o3 + 1];
    springTargets[o3 + 2] = sim.voxelWorldPos[v * 3 + 2] + springRestOffsets[o3 + 2];
  }
  layer.body.setVertexSpringTargets(springTargets);
}

/**
 * 提交一帧 GPU 回读快照；只有成功入队时记录该帧锚点，用于 snapshot ↔ anchor 精确对齐。
 * 串行 GPU 回读延迟常大于 1 帧，不能假设"上一帧提交的快照对应上一帧锚点"。
 */
export function scheduleNedoReadback(layer: NedoSoftLayer): void {
  if (layer.disposed) return;
  if (layer.body.scheduleReadback()) {
    layer.pendingAnchors.set(layer.anchorAtSubmit);
    layer.hasPendingAnchors = true;
  }
}

/**
 * 消费最近一帧完成的 NeDO 位置快照并写回 `voxelDisp` / `skinDisp` / `voxelWorldPos`。
 * 位移相对该快照提交时的锚点计算，再 rebase 到当前锚点。
 */
export function writeNedoVoxelDisp(
  layer: NedoSoftLayer,
  sim: FatSimBuffers,
  positions?: Float32Array,
): boolean {
  if (layer.disposed) return false;
  const pos =
    positions ??
    (layer.body.consumePositions(layer.readbackPositions) ? layer.readbackPositions : null);
  if (!pos) return false;

  const limit = layer.maxDisplacementM;
  const limitSq = limit * limit;
  const { cage } = layer;
  const anchorAtSubmit = layer.hasPendingAnchors ? layer.pendingAnchors : layer.anchorAtSubmit;
  layer.hasPendingAnchors = false;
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

export interface NedoForceOptions {
  fatPhysics?: FatPhysicsSettings;
}

/**
 * P1-6: dermal membrane pull (sim.skinPullForce) clamped per voxel to limitN (N) and
 * uploaded as external vertex forces. Anchor tethering is handled implicitly by NeDO
 * springs, so this only carries the skin traction coupling.
 */
export function applySkinPullForces(
  layer: NedoSoftLayer,
  sim: FatSimBuffers,
  limitN: number,
  options: NedoForceOptions = {},
): void {
  if (layer.disposed) return;
  const fp = options.fatPhysics ?? DEFAULT_FAT_PHYSICS;
  const tuning = resolveFatSwingTuning(fp);
  const soft = clamp(fp.softness, 0.15, 4);
  const coupling = clamp(fp.coupling, 0, 1);
  const fascia = clamp(fp.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness, 0, 1.5);
  const pullBase = (0.35 + 0.4 * coupling) * tuning.skinPullScale;
  const { stiffness, fasciaBias } = sim.soa;
  const skinPull = sim.skinPullForce;
  const { cage, vertexMass, forces } = layer;
  const limit = Math.max(0, limitN);
  const limitSq = limit * limit;

  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    const k3 = k * 3;
    const i3 = v * 3;
    const st = clamp(stiffness[v] + fasciaBias[v] * fascia, 0, 0.96);
    const w = Math.min(40, ((28 + st * 48) / Math.sqrt(Math.max(0.25, soft))) * (1 + 0.14 * coupling));
    const gain = w * w * pullBase * (1 - st * 0.68) * vertexMass[k];
    let px = skinPull[i3] * gain;
    let py = skinPull[i3 + 1] * gain;
    let pz = skinPull[i3 + 2] * gain;
    const p2 = px * px + py * py + pz * pz;
    if (p2 > limitSq && p2 > 1e-12) {
      const s = limit / Math.sqrt(p2);
      px *= s;
      py *= s;
      pz *= s;
    }
    forces[k3] = px;
    forces[k3 + 1] = py;
    forces[k3 + 2] = pz;
  }
  layer.body.setVertexForces(layer.realIndices, forces);
}

export function disposeNedoSoftLayer(layer: NedoSoftLayer): void {
  if (layer.disposed) return;
  layer.disposed = true;
  layer.body.dispose();
}
