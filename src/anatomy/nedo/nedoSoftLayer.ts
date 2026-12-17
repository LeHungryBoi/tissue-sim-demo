/*
 * Purpose: P1-3 脂肪软体层——把脂肪体素锚点 + P1-1/P1-2 的粗笼接到 NeDO 软体上，
 *          提供钉扎同步与「NeDO 位移 → FatSimBuffers.voxelDisp/skinDisp」回写。
 * Inputs: 原始 FatVoxel[]、现有 FatSimBuffers（只读锚点位置）、NedoBackend。
 * Outputs: NedoSoftLayer（cage/pins/body + 预分配缓冲）与纯函数式步进辅助。
 * 视口帧循环由渲染侧接入（P1-5）；本文件不步进世界、不写 Three.js 网格。
 */
import { planAnchorSpawn } from '../anchorSpawn';
import { clamp } from '../math';
import { computeFatDampingRatio, DEFAULT_FAT_PHYSICS, type ActivePokeInput } from '../pokeProbe';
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
  pinVoxels: Int32Array;
  stats: NedoSoftCageStats;
  /** 钉扎目标（3 * pins.length），热路径零分配复用 */
  pinTargets: Float32Array;
  /** 提交帧的锚点快照（3 * cage.voxelCount），供 1 帧延迟回写对齐 */
  anchorAtSubmit: Float32Array;
  /** 回读快照（3 * vertexCount） */
  readbackPositions: Float32Array;
  /** 回读速度（3 * vertexCount，m/s） */
  readbackVelocities: Float32Array;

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
  // Force-driven mode (design §3.4b): no hard pins. Every real vertex is tethered to
  // its anchor by external spring-damper forces; pins teleported with fast skeleton
  // motion inject shock velocities that NeDO cannot dissipate.
  const body = options.backend.addSoftBody({
    positions: initialPositions,
    initialPositions,
    tetrahedra: cage.tets,
    material,
    selfContact: false,
    renderExport: false,
    fixInvertedRestTets: true,
  });
  const vertexCount = cage.positions.length / 3;
  const realVertexCount = cage.voxelCount;
  const readbackPositions = new Float32Array(vertexCount * 3);
  readbackPositions.set(initialPositions);
  const anchorAtSubmit = new Float32Array(realVertexCount * 3);
  anchorAtSubmit.set(initialPositions.subarray(0, realVertexCount * 3));
  const vm = computeVertexMass(softCage, material.density);
  return {
    cage: softCage.cage,
    pins: new Uint32Array(0),
    body,
    pinVoxels: new Int32Array(0),
    stats: { ...softCage.stats, pinCount: 0 },
    pinTargets: new Float32Array(0),
    anchorAtSubmit,
    readbackPositions,
    readbackVelocities: new Float32Array(vertexCount * 3),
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
  const pos =
    positions ??
    (layer.body.consumePositions(layer.readbackPositions, layer.readbackVelocities)
      ? layer.readbackPositions
      : null);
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

export interface NedoForceOptions {
  fatPhysics?: FatPhysicsSettings;
  running?: boolean;
  poke?: ActivePokeInput | null;
}

/**
 * Anchor tether forces for every real cage vertex: k·(anchor − x) − c·v, plus optional
 * poke indentation. Pinned vertices are overwritten by the solver; free vertices need
 * this tether to follow global/limb motion without lagging behind and saturating the
 * displacement cap. Writes into layer.forces (not uploaded until applySkinPullForces).
 */
export function computeNedoAnchorForces(
  layer: NedoSoftLayer,
  sim: FatSimBuffers,
  options: NedoForceOptions = {},
): void {
  if (layer.disposed) return;
  const fp = options.fatPhysics ?? DEFAULT_FAT_PHYSICS;
  const tuning = resolveFatSwingTuning(fp);
  const soft = clamp(fp.softness, 0.15, 4);
  const coupling = clamp(fp.coupling, 0, 1);
  const fascia = clamp(fp.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness, 0, 1.5);
  const runDamp = options.running ? tuning.runDamping : 1;
  const { stiffness, fasciaBias } = sim.soa;
  const anchor = sim.anchorWorldPos;
  const anchorVel = sim.prevAnchorVel;
  const { cage, vertexMass, readbackPositions, readbackVelocities, forces } = layer;

  const poke = options.poke ?? null;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);
  const rad = pokeActive ? Math.max(0.02, poke!.radius) : 0;
  const radSq = rad * rad;
  const [pdx, pdy, pdz] = poke ? poke.dir : [0, 0, 0];
  const [ppx, ppy, ppz] = poke ? poke.worldPos : [0, 0, 0];
  const depth = pokeActive ? Math.max(0, poke!.depth) : 0;

  for (let k = 0; k < cage.voxelCount; k++) {
    const v = cage.vertexVoxel[k];
    if (v < 0 || v >= sim.voxelCount) continue;
    const k3 = k * 3;
    const i3 = v * 3;
    const m = vertexMass[k];
    const st = clamp(stiffness[v] + fasciaBias[v] * fascia, 0, 0.96);
    // External forces are constant across the frame's substeps, so explicit stability
    // requires w·dt and 2ζw·dt < 2; cap at 40 rad/s with ζ≤0.6 for the 1/60 s budget.
    const w = Math.min(40, ((28 + st * 48) / Math.sqrt(Math.max(0.25, soft))) * (1 + 0.14 * coupling));
    const w2 = w * w;
    const kSpring = m * w2;
    const zeta = Math.min(0.6, computeFatDampingRatio(fp.damping, st) * runDamp);
    const cDamp = 2 * zeta * w * m;
    const dx = anchor[i3] - readbackPositions[k3];
    const dy = anchor[i3 + 1] - readbackPositions[k3 + 1];
    const dz = anchor[i3 + 2] - readbackPositions[k3 + 2];
    const rvx = readbackVelocities[k3] - anchorVel[i3];
    const rvy = readbackVelocities[k3 + 1] - anchorVel[i3 + 1];
    const rvz = readbackVelocities[k3 + 2] - anchorVel[i3 + 2];
    // Spring-damper tether to the animated anchor (implicit inertia is provided by NeDO).
    let fx = kSpring * dx - cDamp * rvx;
    let fy = kSpring * dy - cDamp * rvy;
    let fz = kSpring * dz - cDamp * rvz;

    if (depth > 0 && radSq > 1e-8) {
      const x = anchor[i3] - ppx;
      const y = anchor[i3 + 1] - ppy;
      const z = anchor[i3 + 2] - ppz;
      const d2 = x * x + y * y + z * z;
      if (d2 < radSq) {
        const t = Math.sqrt(d2 / radSq);
        const fall = 0.5 * (1 + Math.cos(Math.PI * t));
        const target = depth * fall * (1 - st * 0.72);
        const ox = readbackPositions[k3] - anchor[i3];
        const oy = readbackPositions[k3 + 1] - anchor[i3 + 1];
        const oz = readbackPositions[k3 + 2] - anchor[i3 + 2];
        const gap = target - (ox * pdx + oy * pdy + oz * pdz);
        if (gap > 0) {
          const pf = kSpring * gap * 0.8;
          fx += pdx * pf;
          fy += pdy * pf;
          fz += pdz * pf;
        }
      }
    }

    const maxF = m * 300;
    const f2 = fx * fx + fy * fy + fz * fz;
    if (f2 > maxF * maxF) {
      const s = maxF / Math.sqrt(f2);
      fx *= s;
      fy *= s;
      fz *= s;
    }
    forces[k3] = fx;
    forces[k3 + 1] = fy;
    forces[k3 + 2] = fz;
  }
}

/**
 * P1-6: add dermal membrane pull (sim.skinPullForce) onto the tether forces, clamp
 * each voxel's traction to limitN (Newtons), then upload all real-vertex forces.
 * Must be called after computeNedoAnchorForces and before backend.advance.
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
    forces[k3] += px;
    forces[k3 + 1] += py;
    forces[k3 + 2] += pz;
  }
  layer.body.setVertexForces(layer.realIndices, forces);
}

export function disposeNedoSoftLayer(layer: NedoSoftLayer): void {
  if (layer.disposed) return;
  layer.disposed = true;
  layer.body.dispose();
}
