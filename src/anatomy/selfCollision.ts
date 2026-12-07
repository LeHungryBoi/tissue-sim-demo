/*
 * Purpose: Real-time posed body self-collision proxies, XPBD fat contact, and joint-crease corrective.
 * Inputs: Posed SkeletonJoint map, bodyFat, muscleMass, FatSimBuffers / skin/fascia vertex buffers.
 * Outputs: SelfCollisionContext plus zero-GC fat and surface collision/crease passes.
 * To change XPBD constraints, edit xpbdFatSolver.ts; to change bone skinning, edit skinDeformation.ts.
 */
import { clamp } from './math';
import type { FatSimBuffers } from './softBody';
import {
  SKIN_ZONE_FOREARM_L,
  SKIN_ZONE_FOREARM_R,
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_SHIN_L,
  SKIN_ZONE_SHIN_R,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
} from './skinZoneRules';
import type { FatVoxel, Vec3 } from './types';

export const COLLISION_PART_TORSO = 0;
export const COLLISION_PART_ARM_L = 1;
export const COLLISION_PART_ARM_R = 2;
export const COLLISION_PART_FOREARM_L = 3;
export const COLLISION_PART_FOREARM_R = 4;
export const COLLISION_PART_THIGH_L = 5;
export const COLLISION_PART_THIGH_R = 6;
export const COLLISION_PART_SHIN_L = 7;
export const COLLISION_PART_SHIN_R = 8;

export interface SelfCollisionCapsule {
  partId: number;
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
  abx: number;
  aby: number;
  abz: number;
  invAbSq: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  radius: number;
}

export interface SelfCollisionContext {
  capsules: SelfCollisionCapsule[];
  activeCount: number;
  pelvis: Vec3;
  thorax: Vec3;
  neckBase: Vec3;
  shoulderL: Vec3;
  shoulderR: Vec3;
  hipL: Vec3;
  hipR: Vec3;
}

let _creaseNeighborAccum = new Float32Array(0);
let _creaseNeighborCount = new Uint16Array(0);
let _creaseMinEdgeRatioSq = new Float32Array(0);
let _creaseGainBuf = new Float32Array(0);
let _creaseActiveTris = new Uint32Array(0);

// Fast 9x9 lookup table for shouldPartsCollide(partA, partB)
const _partCollideLut = new Uint8Array(81);
for (let a = 0; a < 9; a++) {
  for (let b = 0; b < 9; b++) {
    let ok = a !== b;
    if ((a === 1 && b === 3) || (a === 3 && b === 1)) ok = false;
    if ((a === 2 && b === 4) || (a === 4 && b === 2)) ok = false;
    if ((a === 5 && b === 7) || (a === 7 && b === 5)) ok = false;
    if ((a === 6 && b === 8) || (a === 8 && b === 6)) ok = false;
    if ((a === 0 && (b === 7 || b === 8)) || (b === 0 && (a === 7 || a === 8))) ok = false;
    _partCollideLut[a * 9 + b] = ok ? 1 : 0;
  }
}

export function createSelfCollisionContext(): SelfCollisionContext {
  const capsules: SelfCollisionCapsule[] = Array.from({ length: 12 }, () => ({
    partId: COLLISION_PART_TORSO,
    ax: 0,
    ay: 0,
    az: 0,
    bx: 0,
    by: 0,
    bz: 0,
    abx: 0,
    aby: 0,
    abz: 0,
    invAbSq: 0,
    minX: 0,
    maxX: 0,
    minY: 0,
    maxY: 0,
    minZ: 0,
    maxZ: 0,
    radius: 0.05,
  }));
  return {
    capsules,
    activeCount: 0,
    pelvis: [0, 0.927, -0.056],
    thorax: [0, 1.288, -0.068],
    neckBase: [0, 1.448, -0.028],
    shoulderL: [0.176, 1.372, -0.024],
    shoulderR: [-0.176, 1.372, -0.024],
    hipL: [0.094, 0.868, -0.008],
    hipR: [-0.094, 0.868, -0.008],
  };
}

function setCapsule(
  c: SelfCollisionCapsule,
  partId: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  radius: number,
): void {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const abSq = abx * abx + aby * aby + abz * abz;
  c.partId = partId;
  c.ax = ax;
  c.ay = ay;
  c.az = az;
  c.bx = bx;
  c.by = by;
  c.bz = bz;
  c.abx = abx;
  c.aby = aby;
  c.abz = abz;
  c.invAbSq = abSq > 1e-8 ? 1 / abSq : 0;
  c.minX = (ax < bx ? ax : bx) - radius;
  c.maxX = (ax > bx ? ax : bx) + radius;
  c.minY = (ay < by ? ay : by) - radius;
  c.maxY = (ay > by ? ay : by) + radius;
  c.minZ = (az < bz ? az : bz) - radius;
  c.maxZ = (az > bz ? az : bz) + radius;
  c.radius = radius;
}

function writeVec3(dst: Vec3, src: Vec3 | undefined): void {
  if (!src) return;
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
}

/**
 * Updates posed torso & limb self-collision capsules from live skeleton joint coordinates.
 * Upper-arm and thigh segments begin 24% distal to shoulder/hip sockets so joint roots never self-repel.
 */
export function updateSelfCollisionContext(
  ctx: SelfCollisionContext,
  jointPositions: Map<string, Vec3>,
  bodyFat: number,
  muscleMass: number,
): void {
  const pelvis = jointPositions.get('pelvis');
  const lumbar = jointPositions.get('lumbar');
  const thorax = jointPositions.get('thorax');
  const sternumTop = jointPositions.get('sternumTop');
  const neckBase = jointPositions.get('neckBase');
  const shL = jointPositions.get('shoulderL');
  const elL = jointPositions.get('elbowL');
  const wrL = jointPositions.get('wristCutL');
  const shR = jointPositions.get('shoulderR');
  const elR = jointPositions.get('elbowR');
  const wrR = jointPositions.get('wristCutR');
  const hpL = jointPositions.get('hipL');
  const knL = jointPositions.get('kneeL');
  const anL = jointPositions.get('ankleCutL');
  const hpR = jointPositions.get('hipR');
  const knR = jointPositions.get('kneeR');
  const anR = jointPositions.get('ankleCutR');

  if (!pelvis || !thorax || !shL || !elL || !wrL || !shR || !elR || !wrR || !hpL || !knL || !anL || !hpR || !knR || !anR) {
    ctx.activeCount = 0;
    return;
  }

  writeVec3(ctx.pelvis, pelvis);
  writeVec3(ctx.thorax, thorax);
  writeVec3(ctx.neckBase, neckBase);
  writeVec3(ctx.shoulderL, shL);
  writeVec3(ctx.shoulderR, shR);
  writeVec3(ctx.hipL, hpL);
  writeVec3(ctx.hipR, hpR);

  const fatExtra = Math.max(0, bodyFat - 0.10);
  const musExtra = Math.max(0, muscleMass - 0.10);

  // Estimate torso anterior direction (+Z rotated by yaw/pitch) from shoulder chord x spine up
  const shVecX = shL[0] - shR[0];
  const shVecY = shL[1] - shR[1];
  const shVecZ = shL[2] - shR[2];
  const spX = thorax[0] - pelvis[0];
  const spY = thorax[1] - pelvis[1];
  const spZ = thorax[2] - pelvis[2];
  let fwdX = shVecY * spZ - shVecZ * spY;
  let fwdY = shVecZ * spX - shVecX * spZ;
  let fwdZ = shVecX * spY - shVecY * spX;
  const fwdLen = Math.hypot(fwdX, fwdY, fwdZ) || 1;
  fwdX /= fwdLen;
  fwdY /= fwdLen;
  fwdZ /= fwdLen;
  if (fwdZ < 0) {
    // Fallback cross orientation check (shoulderL - shoulderR is +X, spine is +Y => (+X)x(+Y) = +Z)
    fwdX = -fwdX;
    fwdY = -fwdY;
    fwdZ = -fwdZ;
  }

  const lumb = lumbar ?? [
    (pelvis[0] + thorax[0]) * 0.5,
    (pelvis[1] + thorax[1]) * 0.5,
    (pelvis[2] + thorax[2]) * 0.5,
  ];
  const stern = sternumTop ?? thorax;

  let idx = 0;
  // 0: Mid-torso spine/ribcage core
  setCapsule(
    ctx.capsules[idx++],
    COLLISION_PART_TORSO,
    pelvis[0] + fwdX * 0.045,
    pelvis[1] + fwdY * 0.045,
    pelvis[2] + fwdZ * 0.045,
    thorax[0] + fwdX * 0.055,
    thorax[1] + fwdY * 0.055,
    thorax[2] + fwdZ * 0.055,
    0.114 + fatExtra * 0.025 + musExtra * 0.010,
  );
  // 1: Anterior belly / waist core
  setCapsule(
    ctx.capsules[idx++],
    COLLISION_PART_TORSO,
    pelvis[0] + fwdX * 0.070,
    pelvis[1] + fwdY * 0.070 + 0.02,
    pelvis[2] + fwdZ * 0.070,
    lumb[0] + fwdX * 0.072,
    lumb[1] + fwdY * 0.072 + 0.02,
    lumb[2] + fwdZ * 0.072,
    0.108 + fatExtra * 0.029 + musExtra * 0.008,
  );
  // 2: Upper chest / pectoral core
  setCapsule(
    ctx.capsules[idx++],
    COLLISION_PART_TORSO,
    thorax[0] + fwdX * 0.062,
    thorax[1] + fwdY * 0.062,
    thorax[2] + fwdZ * 0.062,
    stern[0] + fwdX * 0.048,
    stern[1] + fwdY * 0.048 - 0.02,
    stern[2] + fwdZ * 0.048,
    0.120 + fatExtra * 0.020 + musExtra * 0.014,
  );

  // 3..6: Upper arms (starting 20% below shoulder socket) & forearms (with distal wrist/hand reach)
  const addArm = (partArm: number, partFore: number, sh: Vec3, el: Vec3, wr: Vec3) => {
    const uax = sh[0] + (el[0] - sh[0]) * 0.20;
    const uay = sh[1] + (el[1] - sh[1]) * 0.20;
    const uaz = sh[2] + (el[2] - sh[2]) * 0.20;
    setCapsule(
      ctx.capsules[idx++],
      partArm,
      uax,
      uay,
      uaz,
      el[0],
      el[1],
      el[2],
      0.042 + fatExtra * 0.011 + musExtra * 0.008,
    );
    const fx = wr[0] - el[0];
    const fy = wr[1] - el[1];
    const fz = wr[2] - el[2];
    const fLen = Math.hypot(fx, fy, fz) || 1;
    const handExtend = 0.042;
    setCapsule(
      ctx.capsules[idx++],
      partFore,
      el[0],
      el[1],
      el[2],
      wr[0] + (fx / fLen) * handExtend,
      wr[1] + (fy / fLen) * handExtend,
      wr[2] + (fz / fLen) * handExtend,
      0.033 + fatExtra * 0.007 + musExtra * 0.006,
    );
  };
  addArm(COLLISION_PART_ARM_L, COLLISION_PART_FOREARM_L, shL, elL, wrL);
  addArm(COLLISION_PART_ARM_R, COLLISION_PART_FOREARM_R, shR, elR, wrR);

  // 7..10: Thighs (starting 34% below hip socket) & shins
  const addLeg = (partThigh: number, partShin: number, hp: Vec3, kn: Vec3, an: Vec3) => {
    setCapsule(
      ctx.capsules[idx++],
      partThigh,
      hp[0] + (kn[0] - hp[0]) * 0.34,
      hp[1] + (kn[1] - hp[1]) * 0.34,
      hp[2] + (kn[2] - hp[2]) * 0.34,
      kn[0],
      kn[1],
      kn[2],
      0.062 + fatExtra * 0.015 + musExtra * 0.010,
    );
    setCapsule(
      ctx.capsules[idx++],
      partShin,
      kn[0],
      kn[1],
      kn[2],
      an[0],
      an[1],
      an[2],
      0.042 + fatExtra * 0.008 + musExtra * 0.007,
    );
  };
  addLeg(COLLISION_PART_THIGH_L, COLLISION_PART_SHIN_L, hpL, knL, anL);
  addLeg(COLLISION_PART_THIGH_R, COLLISION_PART_SHIN_R, hpR, knR, anR);

  ctx.activeCount = idx;
}

/**
 * Resolves non-adjacent body self-collision on viscoelastic fat voxels so inward limb/hand
 * contact indents and displaces subcutaneous fat under XPBD volume preservation.
 */
export function resolveFatVoxelSelfCollisions(
  ctx: SelfCollisionContext,
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  stiffnessScale = 0.78,
): void {
  const n = voxels.length;
  const capCount = ctx.activeCount;
  if (n === 0 || capCount === 0) return;

  const capsules = ctx.capsules;
  const voxelPad = 0.011;
  const anchorWorldPos = sim.anchorWorldPos;
  const voxelDisp = sim.voxelDisp;
  const voxelVel = sim.voxelVel;
  const worldNormal = sim.worldNormal;

  const hipLx = ctx.hipL[0], hipLy = ctx.hipL[1], hipLz = ctx.hipL[2];
  const hipRx = ctx.hipR[0], hipRy = ctx.hipR[1], hipRz = ctx.hipR[2];
  const shLx = ctx.shoulderL[0], shLy = ctx.shoulderL[1], shLz = ctx.shoulderL[2];
  const shRx = ctx.shoulderR[0], shRy = ctx.shoulderR[1], shRz = ctx.shoulderR[2];

  for (let i = 0; i < n; i++) {
    const partA = voxels[i].compartmentId ?? 0;
    const partRow = partA * 9;
    const i3 = i * 3;
    let px = anchorWorldPos[i3] + voxelDisp[i3];
    let py = anchorWorldPos[i3 + 1] + voxelDisp[i3 + 1];
    let pz = anchorWorldPos[i3 + 2] + voxelDisp[i3 + 2];

    for (let ci = 0; ci < capCount; ci++) {
      const cap = capsules[ci];
      if (_partCollideLut[partRow + cap.partId] === 0) continue;

      if (
        px < cap.minX - voxelPad || px > cap.maxX + voxelPad ||
        py < cap.minY - voxelPad || py > cap.maxY + voxelPad ||
        pz < cap.minZ - voxelPad || pz > cap.maxZ + voxelPad
      ) {
        continue;
      }

      const minR = cap.radius + voxelPad;
      let t = ((px - cap.ax) * cap.abx + (py - cap.ay) * cap.aby + (pz - cap.az) * cap.abz) * cap.invAbSq;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const qx = cap.ax + cap.abx * t;
      const qy = cap.ay + cap.aby * t;
      const qz = cap.az + cap.abz * t;
      const rx = px - qx;
      const ry = py - qy;
      const rz = pz - qz;
      const dSq = rx * rx + ry * ry + rz * rz;
      if (dSq >= minR * minR) continue;

      let socketFade = 1.0;
      const limbFadePad = cap.radius > 0.12 ? (cap.radius - 0.12) * 0.6 : 0;
      if (partA === COLLISION_PART_THIGH_L && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.15 + limbFadePad)) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_THIGH_R && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.15 + limbFadePad)) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_ARM_L && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.145 + limbFadePad)) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_ARM_R && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.145 + limbFadePad)) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_TORSO) {
        if (cap.partId === COLLISION_PART_THIGH_L) {
          const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.16) / 0.14, 0, 1);
        } else if (cap.partId === COLLISION_PART_THIGH_R) {
          const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.16) / 0.14, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_L) {
          const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.13, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_R) {
          const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.13, 0, 1);
        }
      }
      if (socketFade <= 1e-4) continue;

      const d = Math.sqrt(dSq);
      const rawPen = (minR - d) * stiffnessScale * socketFade;
      const pen = rawPen < 0.026 ? rawPen : 0.026;
      if (pen <= 1e-5) continue;

      const wnx = worldNormal[i3];
      const wny = worldNormal[i3 + 1];
      const wnz = worldNormal[i3 + 2];
      let nx = d > 1e-5 ? rx / d : -wnx;
      let ny = d > 1e-5 ? ry / d : -wny;
      let nz = d > 1e-5 ? rz / d : -wnz;

      if (partA === COLLISION_PART_TORSO) {
        const outDot = nx * wnx + ny * wny + nz * wnz;
        if (outDot > -0.15) {
          const retract = (outDot + 0.15) * 1.35;
          nx -= retract * wnx;
          ny -= retract * wny;
          nz -= retract * wnz;
          const nLenSq = nx * nx + ny * ny + nz * nz;
          if (nLenSq > 1e-10) {
            const invN = 1 / Math.sqrt(nLenSq);
            nx *= invN;
            ny *= invN;
            nz *= invN;
          } else {
            nx = -wnx;
            ny = -wny;
            nz = -wnz;
          }
        }
      }

      const cx = nx * pen;
      const cy = ny * pen;
      const cz = nz * pen;
      voxelDisp[i3] += cx;
      voxelDisp[i3 + 1] += cy;
      voxelDisp[i3 + 2] += cz;
      px += cx;
      py += cy;
      pz += cz;

      const vn = voxelVel[i3] * nx + voxelVel[i3 + 1] * ny + voxelVel[i3 + 2] * nz;
      if (vn < 0) {
        const damp = vn * 0.85;
        voxelVel[i3] -= damp * nx;
        voxelVel[i3 + 1] -= damp * ny;
        voxelVel[i3 + 2] -= damp * nz;
      }
    }
  }
}

const _zonePartLut = new Uint8Array(256);
const _foldZoneLut = new Uint8Array(256);
const _creaseZoneLut = new Uint8Array(256);
for (let z = 0; z < 256; z++) {
  let part = COLLISION_PART_TORSO;
  if (z === SKIN_ZONE_UPPER_ARM_L || z === SKIN_ZONE_SHOULDER_L) part = COLLISION_PART_ARM_L;
  else if (z === SKIN_ZONE_UPPER_ARM_R || z === SKIN_ZONE_SHOULDER_R) part = COLLISION_PART_ARM_R;
  else if (z === SKIN_ZONE_FOREARM_L) part = COLLISION_PART_FOREARM_L;
  else if (z === SKIN_ZONE_FOREARM_R) part = COLLISION_PART_FOREARM_R;
  else if (z === SKIN_ZONE_THIGH_L || z === SKIN_ZONE_HIP_CREASE_L) part = COLLISION_PART_THIGH_L;
  else if (z === SKIN_ZONE_THIGH_R || z === SKIN_ZONE_HIP_CREASE_R) part = COLLISION_PART_THIGH_R;
  else if (z === SKIN_ZONE_SHIN_L) part = COLLISION_PART_SHIN_L;
  else if (z === SKIN_ZONE_SHIN_R) part = COLLISION_PART_SHIN_R;
  _zonePartLut[z] = part;

  const isCrease =
    z === SKIN_ZONE_SHOULDER_L ||
    z === SKIN_ZONE_SHOULDER_R ||
    z === SKIN_ZONE_HIP_CREASE_L ||
    z === SKIN_ZONE_HIP_CREASE_R;
  _creaseZoneLut[z] = isCrease ? 1 : 0;
  _foldZoneLut[z] =
    isCrease ||
    z === SKIN_ZONE_TRAPS_NECK ||
    z === SKIN_ZONE_UPPER_ARM_L ||
    z === SKIN_ZONE_UPPER_ARM_R
      ? 1
      : 0;
}

function zoneToCollisionPart(zoneId: number): number {
  return _zonePartLut[zoneId & 255];
}

interface FoldEdgeCache {
  vertexCount: number;
  edgeCount: number;
  edgeA: Uint32Array;
  edgeB: Uint32Array;
  invRestLenSq: Float32Array;
  foldTriOffsets: Uint32Array;
}

const _foldEdgeCache = new WeakMap<Float32Array, FoldEdgeCache>();

function getFoldEdgeCache(
  restPositions: Float32Array,
  indices: Uint32Array,
  skinZones: Uint8Array,
): FoldEdgeCache {
  const vCount = skinZones.length;
  const existing = _foldEdgeCache.get(restPositions);
  if (existing && existing.vertexCount === vCount) return existing;

  const seen = new Set<number>();
  const ea: number[] = [];
  const eb: number[] = [];
  const invSq: number[] = [];
  const triOffs: number[] = [];

  const addEdge = (u: number, w: number) => {
    const lo = u < w ? u : w;
    const hi = u < w ? w : u;
    const key = lo * 1048576 + hi;
    if (seen.has(key)) return;
    seen.add(key);
    const l3 = lo * 3, h3 = hi * 3;
    const dx = restPositions[h3] - restPositions[l3];
    const dy = restPositions[h3 + 1] - restPositions[l3 + 1];
    const dz = restPositions[h3 + 2] - restPositions[l3 + 2];
    const rSq = dx * dx + dy * dy + dz * dz;
    if (rSq <= 1e-10) return;
    ea.push(lo);
    eb.push(hi);
    invSq.push(1 / rSq);
  };

  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    if ((_foldZoneLut[skinZones[a]] | _foldZoneLut[skinZones[b]] | _foldZoneLut[skinZones[c]]) === 0) {
      continue;
    }
    triOffs.push(t);
    addEdge(a, b);
    addEdge(b, c);
    addEdge(c, a);
  }

  const cache: FoldEdgeCache = {
    vertexCount: vCount,
    edgeCount: ea.length,
    edgeA: new Uint32Array(ea),
    edgeB: new Uint32Array(eb),
    invRestLenSq: new Float32Array(invSq),
    foldTriOffsets: new Uint32Array(triOffs),
  };
  _foldEdgeCache.set(restPositions, cache);
  return cache;
}

/**
 * Post-DQS surface self-collision and joint-crease anti-pinch corrective for skin & fascia meshes.
 * Relaxes sharp DQS inward folding in axillary/inguinal creases and keeps limb/torso surfaces separated.
 */
export function applySurfaceCreaseAndSelfCollision(
  ctx: SelfCollisionContext | null | undefined,
  skinZones: Uint8Array,
  positions: Float32Array,
  indices: Uint32Array,
  isFascia = false,
  restPositions?: Float32Array,
): void {
  const vCount = skinZones.length;
  if (vCount === 0 || positions.length < vCount * 3) return;
  const idxLen = indices.length;

  // 1. Zone-masked, compression-gated tangential crease relaxation softens sharp DQS fold-in at axilla & inner thigh
  if (_creaseNeighborAccum.length < vCount * 3) {
    _creaseNeighborAccum = new Float32Array(vCount * 3);
    _creaseNeighborCount = new Uint16Array(vCount);
    _creaseMinEdgeRatioSq = new Float32Array(vCount);
    _creaseGainBuf = new Float32Array(vCount);
  }
  const triCount = (idxLen / 3) | 0;
  if (_creaseActiveTris.length < triCount) {
    _creaseActiveTris = new Uint32Array(triCount);
  }
  const minRatioSq = _creaseMinEdgeRatioSq;
  const gainBuf = _creaseGainBuf;
  const accum = _creaseNeighborAccum;
  const nCount = _creaseNeighborCount;

  minRatioSq.fill(1, 0, vCount);
  const hasRest = Boolean(restPositions && restPositions.length >= vCount * 3);
  let cachedFold: FoldEdgeCache | null = null;
  if (hasRest && restPositions) {
    cachedFold = getFoldEdgeCache(restPositions, indices, skinZones);
    const { edgeCount, edgeA, edgeB, invRestLenSq } = cachedFold;
    for (let e = 0; e < edgeCount; e++) {
      const a = edgeA[e];
      const b = edgeB[e];
      const a3 = a * 3, b3 = b * 3;
      const dx = positions[b3] - positions[a3];
      const dy = positions[b3 + 1] - positions[a3 + 1];
      const dz = positions[b3 + 2] - positions[a3 + 2];
      const ratioSq = (dx * dx + dy * dy + dz * dz) * invRestLenSq[e];
      if (ratioSq < minRatioSq[a]) minRatioSq[a] = ratioSq;
      if (ratioSq < minRatioSq[b]) minRatioSq[b] = ratioSq;
    }
  }

  const baseRelaxGain = isFascia ? 0.24 : 0.36;
  const multiPassThresh = baseRelaxGain + 0.02;
  const foldGainScale = isFascia ? 0.36 : 0.64;
  const compRatioSqThresh = 0.6768 * 0.6768; // (0.68 - 0.01*0.32)^2
  const shLx = ctx ? ctx.shoulderL[0] : 0;
  const shLy = ctx ? ctx.shoulderL[1] : 0;
  const shLz = ctx ? ctx.shoulderL[2] : 0;
  const shRx = ctx ? ctx.shoulderR[0] : 0;
  const shRy = ctx ? ctx.shoulderR[1] : 0;
  const shRz = ctx ? ctx.shoulderR[2] : 0;

  let maxCreaseGain = 0;
  for (let v = 0; v < vCount; v++) {
    const z = skinZones[v];
    const isCreaseZone =
      z === SKIN_ZONE_SHOULDER_L ||
      z === SKIN_ZONE_SHOULDER_R ||
      z === SKIN_ZONE_HIP_CREASE_L ||
      z === SKIN_ZONE_HIP_CREASE_R;
    let localGain = isCreaseZone ? baseRelaxGain : 0;
    if (
      hasRest &&
      ctx &&
      minRatioSq[v] < compRatioSqThresh &&
      (isCreaseZone || z === SKIN_ZONE_TRAPS_NECK || z === SKIN_ZONE_UPPER_ARM_L || z === SKIN_ZONE_UPPER_ARM_R)
    ) {
      const comp = clamp((0.68 - Math.sqrt(minRatioSq[v])) / 0.32, 0, 1);
      if (comp > 0.01) {
        const v3 = v * 3;
        const px = positions[v3], py = positions[v3 + 1], pz = positions[v3 + 2];
        const dlx = px - shLx, dly = py - shLy, dlz = pz - shLz;
        const drx = px - shRx, dry = py - shRy, drz = pz - shRz;
        const dShLSq = dlx * dlx + dly * dly + dlz * dlz;
        const dShRSq = drx * drx + dry * dry + drz * drz;
        const dShSq = dShLSq < dShRSq ? dShLSq : dShRSq;
        if (dShSq < 0.0625) {
          const prox = clamp((0.25 - Math.sqrt(dShSq)) / 0.09, 0, 1);
          const foldGain = foldGainScale * comp * prox;
          if (foldGain > localGain) localGain = foldGain;
        }
      }
    }
    gainBuf[v] = localGain;
    if (localGain > maxCreaseGain) maxCreaseGain = localGain;
  }

  // Collect only triangles incident to vertices with gain > 0.005 (identical neighbor averages!)
  let activeTriCount = 0;
  if (cachedFold) {
    const foldTris = cachedFold.foldTriOffsets;
    for (let i = 0; i < foldTris.length; i++) {
      const t = foldTris[i];
      if (
        gainBuf[indices[t]] > 0.005 ||
        gainBuf[indices[t + 1]] > 0.005 ||
        gainBuf[indices[t + 2]] > 0.005
      ) {
        _creaseActiveTris[activeTriCount++] = t;
      }
    }
  } else {
    for (let t = 0; t < idxLen; t += 3) {
      if (
        gainBuf[indices[t]] > 0.005 ||
        gainBuf[indices[t + 1]] > 0.005 ||
        gainBuf[indices[t + 2]] > 0.005
      ) {
        _creaseActiveTris[activeTriCount++] = t;
      }
    }
  }

  const relaxPasses = maxCreaseGain > multiPassThresh ? 8 : 1;
  for (let pass = 0; pass < relaxPasses; pass++) {
    if (pass === 1) {
      // Narrow active triangles to only those touching vertices above multiPassThresh
      let nextCount = 0;
      for (let i = 0; i < activeTriCount; i++) {
        const t = _creaseActiveTris[i];
        if (
          gainBuf[indices[t]] > multiPassThresh ||
          gainBuf[indices[t + 1]] > multiPassThresh ||
          gainBuf[indices[t + 2]] > multiPassThresh
        ) {
          _creaseActiveTris[nextCount++] = t;
        }
      }
      activeTriCount = nextCount;
      if (activeTriCount === 0) break;
    }

    accum.fill(0, 0, vCount * 3);
    nCount.fill(0, 0, vCount);

    for (let i = 0; i < activeTriCount; i++) {
      const t = _creaseActiveTris[i];
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const a3 = a * 3, b3 = b * 3, c3 = c * 3;
      const ax = positions[a3], ay = positions[a3 + 1], az = positions[a3 + 2];
      const bx = positions[b3], by = positions[b3 + 1], bz = positions[b3 + 2];
      const cx = positions[c3], cy = positions[c3 + 1], cz = positions[c3 + 2];

      if (gainBuf[a] > 0.005) {
        accum[a3] += bx + cx;
        accum[a3 + 1] += by + cy;
        accum[a3 + 2] += bz + cz;
        nCount[a] += 2;
      }
      if (gainBuf[b] > 0.005) {
        accum[b3] += ax + cx;
        accum[b3 + 1] += ay + cy;
        accum[b3 + 2] += az + cz;
        nCount[b] += 2;
      }
      if (gainBuf[c] > 0.005) {
        accum[c3] += ax + bx;
        accum[c3 + 1] += ay + by;
        accum[c3 + 2] += az + bz;
        nCount[c] += 2;
      }
    }

    const thresh = pass > 0 ? multiPassThresh : 0.005;
    for (let v = 0; v < vCount; v++) {
      let gain = gainBuf[v];
      if (gain <= thresh) continue;
      const cnt = nCount[v];
      if (cnt === 0) continue;
      if (pass > 0) {
        gain = (gain - baseRelaxGain * 0.45) * 0.72;
        if (gain <= 0.005) continue;
      }
      const v3 = v * 3;
      const inv = 1 / cnt;
      positions[v3] += (accum[v3] * inv - positions[v3]) * gain;
      positions[v3 + 1] += (accum[v3 + 1] * inv - positions[v3 + 1]) * gain;
      positions[v3 + 2] += (accum[v3 + 2] * inv - positions[v3 + 2]) * gain;
    }
  }

  // 2. Capsule self-collision pushout / torso contact indentation
  if (!ctx || ctx.activeCount === 0) return;
  const capsules = ctx.capsules;
  const capCount = ctx.activeCount;
  const surfPad = isFascia ? 0.001 : 0.005;

  const hipLx = ctx.hipL[0], hipLy = ctx.hipL[1], hipLz = ctx.hipL[2];
  const hipRx = ctx.hipR[0], hipRy = ctx.hipR[1], hipRz = ctx.hipR[2];

  // Spine segment (pelvis -> neckBase) gives outward surface normal direction for torso indentation
  const spAx = ctx.pelvis[0], spAy = ctx.pelvis[1], spAz = ctx.pelvis[2];
  const spBx = ctx.neckBase[0] - spAx;
  const spBy = ctx.neckBase[1] - spAy;
  const spBz = ctx.neckBase[2] - spAz;
  const spLenSq = spBx * spBx + spBy * spBy + spBz * spBz || 1;

  for (let v = 0; v < vCount; v++) {
    const zoneId = skinZones[v];
    const partA = zoneToCollisionPart(zoneId);
    const v3 = v * 3;
    let px = positions[v3];
    let py = positions[v3 + 1];
    let pz = positions[v3 + 2];
    let moved = false;

    if (
      zoneId === SKIN_ZONE_SHOULDER_L ||
      zoneId === SKIN_ZONE_SHOULDER_R ||
      zoneId === SKIN_ZONE_HIP_CREASE_L ||
      zoneId === SKIN_ZONE_HIP_CREASE_R
    ) {
      const partParity = partA & 1;
      for (let ci = 0; ci < capCount; ci++) {
        const cap = capsules[ci];
        if (cap.partId === COLLISION_PART_TORSO || (cap.partId & 1) === partParity) continue;
        if (
          px < cap.minX - surfPad || px > cap.maxX + surfPad ||
          py < cap.minY - surfPad || py > cap.maxY + surfPad ||
          pz < cap.minZ - surfPad || pz > cap.maxZ + surfPad
        ) {
          continue;
        }
        const minR = cap.radius + surfPad;
        let t = ((px - cap.ax) * cap.abx + (py - cap.ay) * cap.aby + (pz - cap.az) * cap.abz) * cap.invAbSq;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        const rx = px - (cap.ax + cap.abx * t);
        const ry = py - (cap.ay + cap.aby * t);
        const rz = pz - (cap.az + cap.abz * t);
        const dSq = rx * rx + ry * ry + rz * rz;
        if (dSq >= minR * minR) continue;
        const d = Math.sqrt(dSq);
        if (d > 1e-5) {
          const push = clamp(minR - d, 0, 0.025) / d;
          px += rx * push;
          py += ry * push;
          pz += rz * push;
          moved = true;
        }
      }
      if (moved) {
        positions[v3] = px;
        positions[v3 + 1] = py;
        positions[v3 + 2] = pz;
      }
      continue;
    }

    const partRow = partA * 9;
    for (let ci = 0; ci < capCount; ci++) {
      const cap = capsules[ci];
      if (_partCollideLut[partRow + cap.partId] === 0) continue;
      if (
        px < cap.minX - surfPad || px > cap.maxX + surfPad ||
        py < cap.minY - surfPad || py > cap.maxY + surfPad ||
        pz < cap.minZ - surfPad || pz > cap.maxZ + surfPad
      ) {
        continue;
      }
      const minR = cap.radius + surfPad;
      let t = ((px - cap.ax) * cap.abx + (py - cap.ay) * cap.aby + (pz - cap.az) * cap.abz) * cap.invAbSq;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const rx = px - (cap.ax + cap.abx * t);
      const ry = py - (cap.ay + cap.aby * t);
      const rz = pz - (cap.az + cap.abz * t);
      const dSq = rx * rx + ry * ry + rz * rz;
      if (dSq >= minR * minR) continue;

      let socketFade = 1.0;
      if (partA === COLLISION_PART_THIGH_L && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_THIGH_R && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_ARM_L && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.135) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_ARM_R && cap.partId === COLLISION_PART_TORSO) {
        const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.135) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_TORSO) {
        if (cap.partId === COLLISION_PART_THIGH_L) {
          const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.18) / 0.15, 0, 1);
        } else if (cap.partId === COLLISION_PART_THIGH_R) {
          const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.18) / 0.15, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_L) {
          const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.13) / 0.10, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_R) {
          const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.13) / 0.10, 0, 1);
        }
      }
      if (socketFade <= 1e-4) continue;

      const d = Math.sqrt(dSq);
      const isArmTorsoPair =
        ((partA === COLLISION_PART_ARM_L || partA === COLLISION_PART_ARM_R) &&
          cap.partId === COLLISION_PART_TORSO) ||
        (partA === COLLISION_PART_TORSO &&
          (cap.partId === COLLISION_PART_ARM_L || cap.partId === COLLISION_PART_ARM_R));
      const maxPush =
        partA === COLLISION_PART_TORSO
          ? (isArmTorsoPair ? 0.032 : 0.018)
          : (isArmTorsoPair ? 0.042 : 0.026);
      const push = clamp(minR - d, 0, maxPush) * socketFade;
      if (partA === COLLISION_PART_TORSO) {
        const tSp = clamp(((px - spAx) * spBx + (py - spAy) * spBy + (pz - spAz) * spBz) / spLenSq, 0, 1);
        let wx = px - (spAx + spBx * tSp);
        let wy = py - (spAy + spBy * tSp);
        let wz = pz - (spAz + spBz * tSp);
        const wLen = Math.sqrt(wx * wx + wy * wy + wz * wz) || 1;
        wx /= wLen;
        wy /= wLen;
        wz /= wLen;
        let nx = d > 1e-5 ? rx / d : -wx;
        let ny = d > 1e-5 ? ry / d : -wy;
        let nz = d > 1e-5 ? rz / d : -wz;
        const outDot = nx * wx + ny * wy + nz * wz;
        if (outDot > -0.15) {
          const retract = (outDot + 0.15) * 1.35;
          nx -= retract * wx;
          ny -= retract * wy;
          nz -= retract * wz;
          const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
          nx /= nLen;
          ny /= nLen;
          nz /= nLen;
        }
        px += nx * push;
        py += ny * push;
        pz += nz * push;
        moved = true;
      } else if (d > 1e-5) {
        const s = push / d;
        px += rx * s;
        py += ry * s;
        pz += rz * s;
        moved = true;
      }
    }

    if (moved) {
      positions[v3] = px;
      positions[v3 + 1] = py;
      positions[v3 + 2] = pz;
    }
  }

  // 3. Posed pelvic-frame gluteal cleft clamp: prevents opposite thigh swing from prying cheeks apart
  if (!isFascia && restPositions && restPositions.length >= vCount * 3) {
    let rX = hipLx - hipRx;
    let rY = hipLy - hipRy;
    let rZ = hipLz - hipRz;
    const rLen = Math.sqrt(rX * rX + rY * rY + rZ * rZ) || 1;
    rX /= rLen; rY /= rLen; rZ /= rLen;

    let uX = ctx.thorax[0] - spAx;
    let uY = ctx.thorax[1] - spAy;
    let uZ = ctx.thorax[2] - spAz;
    const ur = uX * rX + uY * rY + uZ * rZ;
    uX -= ur * rX; uY -= ur * rY; uZ -= ur * rZ;
    const uLen = Math.sqrt(uX * uX + uY * uY + uZ * uZ) || 1;
    uX /= uLen; uY /= uLen; uZ /= uLen;

    const fX = rY * uZ - rZ * uY;
    const fY = rZ * uX - rX * uZ;
    const fZ = rX * uY - rY * uX;

    const midHipX = (hipLx + hipRx) * 0.5;
    const midHipY = (hipLy + hipRy) * 0.5;
    const midHipZ = (hipLz + hipRz) * 0.5;

    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const restX = restPositions[v3];
      const absRestX = restX < 0 ? -restX : restX;
      if (absRestX >= 0.068 || restPositions[v3 + 2] >= -0.020) continue;

      const px = positions[v3];
      const py = positions[v3 + 1];
      const pz = positions[v3 + 2];

      const dxH = px - midHipX;
      const dyH = py - midHipY;
      const dzH = pz - midHipZ;
      const posedZ = dxH * fX + dyH * fY + dzH * fZ;
      if (posedZ >= -0.010) continue;

      const posedY = (px - spAx) * uX + (py - spAy) * uY + (pz - spAz) * uZ;
      if (posedY <= -0.15 || posedY >= 0.045) continue;

      const posedX = dxH * rX + dyH * rY + dzH * rZ;
      const restSign = restX >= 0 ? 1 : -1;
      const signedX = posedX * restSign;
      const maxX = absRestX + 0.0006 > 0.002 ? absRestX + 0.0006 : 0.002;
      const targetSignedX = clamp(signedX, 0.001, maxX);
      const deltaSigned = targetSignedX - signedX;
      if (deltaSigned > -1e-6 && deltaSigned < 1e-6) continue;

      const latFade = clamp(1.0 - (absRestX - 0.032) / 0.036, 0, 1);
      const yFade = clamp((posedY + 0.15) / 0.035, 0, 1) * clamp((0.045 - posedY) / 0.030, 0, 1);
      const corr = deltaSigned * restSign * latFade * yFade;
      positions[v3] = px + rX * corr;
      positions[v3 + 1] = py + rY * corr;
      positions[v3 + 2] = pz + rZ * corr;
    }
  }
}
