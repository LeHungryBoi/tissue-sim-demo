/*
 * Purpose: Real-time posed body self-collision proxies, XPBD fat contact, and joint-crease corrective.
 * Inputs: Posed SkeletonJoint map, bodyFat, muscleMass, FatSimBuffers / skin/fascia vertex buffers.
 * Outputs: SelfCollisionContext plus zero-GC fat and surface collision/crease passes.
 * To change XPBD constraints, edit xpbdFatSolver.ts; to change bone skinning, edit skinDeformation.ts.
 */
import {
  applyGluteAndInnerThighContact,
  computeHipLiftAbductOpenness,
} from './gluteThighContact';
import { clamp } from './math';
import type { SkinWasmCache } from './skinStretchCoupling';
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

const CAP_STRIDE = 16;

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
  /** Flat capsule table (16 floats/capsule) for cache-local inner collision loops. */
  capData: Float32Array;
  /** Per-part pre-filtered capsule byte-stride offsets (`part * 16` indices into `capData`). */
  partCapOffsets: Uint8Array;
  partCapList: Uint8Array;
  /** Per-part pre-filtered opposite-side limb capsule offsets for crease zones. */
  creaseCapOffsets: Uint8Array;
  creaseCapList: Uint8Array;
  pelvis: Vec3;
  thorax: Vec3;
  neckBase: Vec3;
  shoulderL: Vec3;
  shoulderR: Vec3;
  hipL: Vec3;
  hipR: Vec3;
  gluteOpenL: number;
  gluteOpenR: number;
  medialReach: number;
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
    ax: 0, ay: 0, az: 0,
    bx: 0, by: 0, bz: 0,
    abx: 0, aby: 0, abz: 0,
    invAbSq: 0,
    minX: 0, maxX: 0,
    minY: 0, maxY: 0,
    minZ: 0, maxZ: 0,
    radius: 0.05,
  }));
  return {
    capsules,
    activeCount: 0,
    capData: new Float32Array(12 * CAP_STRIDE),
    partCapOffsets: new Uint8Array(10),
    partCapList: new Uint8Array(9 * 12),
    creaseCapOffsets: new Uint8Array(10),
    creaseCapList: new Uint8Array(9 * 12),
    pelvis: [0, 0.927, -0.056],
    thorax: [0, 1.288, -0.068],
    neckBase: [0, 1.448, -0.028],
    shoulderL: [0.176, 1.364, -0.024],
    shoulderR: [-0.176, 1.364, -0.024],
    hipL: [0.094, 0.868, -0.008],
    hipR: [-0.094, 0.868, -0.008],
    gluteOpenL: 0,
    gluteOpenR: 0,
    medialReach: 0.016,
  };
}

function setCapsule(
  ctx: SelfCollisionContext,
  idx: number,
  partId: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  radius: number,
): void {
  const c = ctx.capsules[idx];
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const abSq = abx * abx + aby * aby + abz * abz;
  const invAbSq = abSq > 1e-8 ? 1 / abSq : 0;
  const minX = (ax < bx ? ax : bx) - radius;
  const maxX = (ax > bx ? ax : bx) + radius;
  const minY = (ay < by ? ay : by) - radius;
  const maxY = (ay > by ? ay : by) + radius;
  const minZ = (az < bz ? az : bz) - radius;
  const maxZ = (az > bz ? az : bz) + radius;

  c.partId = partId;
  c.ax = ax; c.ay = ay; c.az = az;
  c.bx = bx; c.by = by; c.bz = bz;
  c.abx = abx; c.aby = aby; c.abz = abz;
  c.invAbSq = invAbSq;
  c.minX = minX; c.maxX = maxX;
  c.minY = minY; c.maxY = maxY;
  c.minZ = minZ; c.maxZ = maxZ;
  c.radius = radius;

  const off = idx * CAP_STRIDE;
  const d = ctx.capData;
  d[off] = partId;
  d[off + 1] = ax;
  d[off + 2] = ay;
  d[off + 3] = az;
  d[off + 4] = abx;
  d[off + 5] = aby;
  d[off + 6] = abz;
  d[off + 7] = invAbSq;
  d[off + 8] = minX;
  d[off + 9] = maxX;
  d[off + 10] = minY;
  d[off + 11] = maxY;
  d[off + 12] = minZ;
  d[off + 13] = maxZ;
  d[off + 14] = radius;
  d[off + 15] = radius > 0.12 ? (radius - 0.12) * 0.6 : 0;
}

function writeVec3(dst: Vec3, src: Vec3 | undefined): void {
  if (!src) return;
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
}

/**
 * Updates posed torso & limb self-collision capsules from live skeleton joint coordinates.
 * Upper-arm and thigh segments begin distal to shoulder/hip sockets so joint roots never self-repel.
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
  const { openL, openR } = computeHipLiftAbductOpenness(pelvis, thorax, hpL, hpR, knL, knR);
  ctx.gluteOpenL = openL;
  ctx.gluteOpenR = openR;
  ctx.medialReach = 0.016 + Math.min(fatExtra, 2.0) * 0.015 + Math.min(musExtra, 2.0) * 0.0045;

  const shVecX = shL[0] - shR[0];
  const shVecY = shL[1] - shR[1];
  const shVecZ = shL[2] - shR[2];
  const spX = thorax[0] - pelvis[0];
  const spY = thorax[1] - pelvis[1];
  const spZ = thorax[2] - pelvis[2];
  let fwdX = shVecY * spZ - shVecZ * spY;
  let fwdY = shVecZ * spX - shVecX * spZ;
  let fwdZ = shVecX * spY - shVecY * spX;
  const fwdLen = Math.sqrt(fwdX * fwdX + fwdY * fwdY + fwdZ * fwdZ) || 1;
  fwdX /= fwdLen; fwdY /= fwdLen; fwdZ /= fwdLen;
  if (fwdZ < 0) {
    fwdX = -fwdX; fwdY = -fwdY; fwdZ = -fwdZ;
  }

  const lumbX = lumbar ? lumbar[0] : (pelvis[0] + thorax[0]) * 0.5;
  const lumbY = lumbar ? lumbar[1] : (pelvis[1] + thorax[1]) * 0.5;
  const lumbZ = lumbar ? lumbar[2] : (pelvis[2] + thorax[2]) * 0.5;
  const stern = sternumTop ?? thorax;

  let idx = 0;
  setCapsule(
    ctx, idx++, COLLISION_PART_TORSO,
    pelvis[0] + fwdX * 0.045, pelvis[1] + fwdY * 0.045, pelvis[2] + fwdZ * 0.045,
    thorax[0] + fwdX * 0.055, thorax[1] + fwdY * 0.055, thorax[2] + fwdZ * 0.055,
    0.114 + fatExtra * 0.025 + musExtra * 0.010,
  );
  setCapsule(
    ctx, idx++, COLLISION_PART_TORSO,
    pelvis[0] + fwdX * 0.070, pelvis[1] + fwdY * 0.070 + 0.02, pelvis[2] + fwdZ * 0.070,
    lumbX + fwdX * 0.072, lumbY + fwdY * 0.072 + 0.02, lumbZ + fwdZ * 0.072,
    0.108 + fatExtra * 0.029 + musExtra * 0.008,
  );
  setCapsule(
    ctx, idx++, COLLISION_PART_TORSO,
    thorax[0] + fwdX * 0.062, thorax[1] + fwdY * 0.062, thorax[2] + fwdZ * 0.062,
    stern[0] + fwdX * 0.048, stern[1] + fwdY * 0.048 - 0.02, stern[2] + fwdZ * 0.048,
    0.120 + fatExtra * 0.020 + musExtra * 0.014,
  );

  const armR = 0.042 + fatExtra * 0.011 + musExtra * 0.008;
  const foreR = 0.033 + fatExtra * 0.007 + musExtra * 0.006;
  const addArm = (partArm: number, partFore: number, sh: Vec3, el: Vec3, wr: Vec3) => {
    setCapsule(
      ctx, idx++, partArm,
      sh[0] + (el[0] - sh[0]) * 0.20,
      sh[1] + (el[1] - sh[1]) * 0.20,
      sh[2] + (el[2] - sh[2]) * 0.20,
      el[0], el[1], el[2],
      armR,
    );
    const fx = wr[0] - el[0], fy = wr[1] - el[1], fz = wr[2] - el[2];
    const invF = 0.042 / (Math.sqrt(fx * fx + fy * fy + fz * fz) || 1);
    setCapsule(
      ctx, idx++, partFore,
      el[0], el[1], el[2],
      wr[0] + fx * invF, wr[1] + fy * invF, wr[2] + fz * invF,
      foreR,
    );
  };
  addArm(COLLISION_PART_ARM_L, COLLISION_PART_FOREARM_L, shL, elL, wrL);
  addArm(COLLISION_PART_ARM_R, COLLISION_PART_FOREARM_R, shR, elR, wrR);

  const thighR = 0.062 + fatExtra * 0.015 + musExtra * 0.010;
  const shinR = 0.042 + fatExtra * 0.008 + musExtra * 0.007;
  const addLeg = (partThigh: number, partShin: number, hp: Vec3, kn: Vec3, an: Vec3) => {
    setCapsule(
      ctx, idx++, partThigh,
      hp[0] + (kn[0] - hp[0]) * 0.34,
      hp[1] + (kn[1] - hp[1]) * 0.34,
      hp[2] + (kn[2] - hp[2]) * 0.34,
      kn[0], kn[1], kn[2],
      thighR,
    );
    setCapsule(ctx, idx++, partShin, kn[0], kn[1], kn[2], an[0], an[1], an[2], shinR);
  };
  addLeg(COLLISION_PART_THIGH_L, COLLISION_PART_SHIN_L, hpL, knL, anL);
  addLeg(COLLISION_PART_THIGH_R, COLLISION_PART_SHIN_R, hpR, knR, anR);

  ctx.activeCount = idx;

  // Rebuild compact per-part colliding capsule offset lists (avoids inner-loop LUT branches)
  let pCursor = 0;
  let cCursor = 0;
  for (let partA = 0; partA < 9; partA++) {
    ctx.partCapOffsets[partA] = pCursor;
    ctx.creaseCapOffsets[partA] = cCursor;
    const row = partA * 9;
    const parity = partA & 1;
    for (let ci = 0; ci < idx; ci++) {
      const pid = ctx.capsules[ci].partId;
      if (_partCollideLut[row + pid] !== 0) {
        ctx.partCapList[pCursor++] = ci * CAP_STRIDE;
      }
      if (pid !== COLLISION_PART_TORSO && (pid & 1) !== parity) {
        ctx.creaseCapList[cCursor++] = ci * CAP_STRIDE;
      }
    }
  }
  ctx.partCapOffsets[9] = pCursor;
  ctx.creaseCapOffsets[9] = cCursor;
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
  if (n === 0 || ctx.activeCount === 0) return;

  const capData = ctx.capData;
  const partCapOffsets = ctx.partCapOffsets;
  const partCapList = ctx.partCapList;
  const voxelPad = 0.011;
  const anchorWorldPos = sim.anchorWorldPos;
  const voxelDisp = sim.voxelDisp;
  const voxelVel = sim.voxelVel;
  const worldNormal = sim.worldNormal;
  const compIds = sim.soa.populated ? sim.soa.compartmentId : null;

  const hipLx = ctx.hipL[0], hipLy = ctx.hipL[1], hipLz = ctx.hipL[2];
  const hipRx = ctx.hipR[0], hipRy = ctx.hipR[1], hipRz = ctx.hipR[2];
  const shLx = ctx.shoulderL[0], shLy = ctx.shoulderL[1], shLz = ctx.shoulderL[2];
  const shRx = ctx.shoulderR[0], shRy = ctx.shoulderR[1], shRz = ctx.shoulderR[2];

  for (let i = 0; i < n; i++) {
    const partA = compIds ? compIds[i] : (voxels[i].compartmentId ?? 0);
    const listStart = partCapOffsets[partA];
    const listEnd = partCapOffsets[partA + 1];
    const i3 = i * 3;
    let px = anchorWorldPos[i3] + voxelDisp[i3];
    let py = anchorWorldPos[i3 + 1] + voxelDisp[i3 + 1];
    let pz = anchorWorldPos[i3 + 2] + voxelDisp[i3 + 2];

    for (let li = listStart; li < listEnd; li++) {
      const off = partCapList[li];
      if (
        px < capData[off + 8] - voxelPad || px > capData[off + 9] + voxelPad ||
        py < capData[off + 10] - voxelPad || py > capData[off + 11] + voxelPad ||
        pz < capData[off + 12] - voxelPad || pz > capData[off + 13] + voxelPad
      ) {
        continue;
      }

      const radius = capData[off + 14];
      const minR = radius + voxelPad;
      const ax = capData[off + 1], ay = capData[off + 2], az = capData[off + 3];
      const abx = capData[off + 4], aby = capData[off + 5], abz = capData[off + 6];
      let t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) * capData[off + 7];
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const rx = px - (ax + abx * t);
      const ry = py - (ay + aby * t);
      const rz = pz - (az + abz * t);
      const dSq = rx * rx + ry * ry + rz * rz;
      if (dSq >= minR * minR) continue;

      const capPartId = capData[off];
      let socketFade = 1.0;
      const limbFadePad = capData[off + 15];
      if (partA === COLLISION_PART_THIGH_L && capPartId === COLLISION_PART_TORSO) {
        const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.15 + limbFadePad)) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_THIGH_R && capPartId === COLLISION_PART_TORSO) {
        const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.15 + limbFadePad)) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_ARM_L && capPartId === COLLISION_PART_TORSO) {
        const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.145 + limbFadePad)) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_ARM_R && capPartId === COLLISION_PART_TORSO) {
        const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - (0.145 + limbFadePad)) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_TORSO) {
        if (capPartId === COLLISION_PART_THIGH_L) {
          const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.16) / 0.14, 0, 1);
        } else if (capPartId === COLLISION_PART_THIGH_R) {
          const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.16) / 0.14, 0, 1);
        } else if (capPartId === COLLISION_PART_ARM_L) {
          const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.13, 0, 1);
        } else if (capPartId === COLLISION_PART_ARM_R) {
          const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.13, 0, 1);
        }
      }
      if (socketFade <= 1e-4) continue;

      const d = Math.sqrt(dSq);
      const rawPen = (minR - d) * stiffnessScale * socketFade;
      const pen = rawPen < 0.026 ? rawPen : 0.026;
      if (pen <= 1e-5) continue;

      const wnx = worldNormal[i3], wny = worldNormal[i3 + 1], wnz = worldNormal[i3 + 2];
      let nx = d > 1e-5 ? rx / d : -wnx;
      let ny = d > 1e-5 ? ry / d : -wny;
      let nz = d > 1e-5 ? rz / d : -wnz;

      if (partA === COLLISION_PART_TORSO) {
        const outDot = nx * wnx + ny * wny + nz * wnz;
        if (outDot > -0.15) {
          const retract = (outDot + 0.15) * 1.35;
          nx -= retract * wnx; ny -= retract * wny; nz -= retract * wnz;
          const nLenSq = nx * nx + ny * ny + nz * nz;
          if (nLenSq > 1e-10) {
            const invN = 1 / Math.sqrt(nLenSq);
            nx *= invN; ny *= invN; nz *= invN;
          } else {
            nx = -wnx; ny = -wny; nz = -wnz;
          }
        }
      }

      const cx = nx * pen, cy = ny * pen, cz = nz * pen;
      voxelDisp[i3] += cx;
      voxelDisp[i3 + 1] += cy;
      voxelDisp[i3 + 2] += cz;
      px += cx; py += cy; pz += cz;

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

interface FoldEdgeCache {
  vertexCount: number;
  edgeCount: number;
  edgeA: Int32Array;
  edgeB: Int32Array;
  edgeA3: Int32Array;
  edgeB3: Int32Array;
  invRestLenSq: Float32Array;
  foldTriOffsets: Uint32Array;
  /** Unique vertices belonging to `_foldZoneLut` (or incident to fold edges). */
  foldVerts: Int32Array;
  /** Candidate vertices in the rest-pose gluteal cleft strip (`|x| < 0.068 && z < -0.020`). */
  cleftVerts: Int32Array;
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
  const foldVertMask = new Uint8Array(vCount);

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
    foldVertMask[lo] = 1;
    foldVertMask[hi] = 1;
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

  const foldVertList: number[] = [];
  const cleftVertList: number[] = [];
  for (let v = 0; v < vCount; v++) {
    if (foldVertMask[v] || _foldZoneLut[skinZones[v]]) {
      foldVertList.push(v);
    }
    const v3 = v * 3;
    const rx = restPositions[v3];
    const ry = restPositions[v3 + 1];
    if ((rx < 0 ? -rx : rx) < 0.14 && ry > 0.44 && ry < 1.02) {
      cleftVertList.push(v);
    }
  }

  const edgeCount = ea.length;
  const edgeA = new Int32Array(ea);
  const edgeB = new Int32Array(eb);
  const edgeA3 = new Int32Array(edgeCount);
  const edgeB3 = new Int32Array(edgeCount);
  for (let e = 0; e < edgeCount; e++) {
    edgeA3[e] = edgeA[e] * 3;
    edgeB3[e] = edgeB[e] * 3;
  }

  const cache: FoldEdgeCache = {
    vertexCount: vCount,
    edgeCount,
    edgeA,
    edgeB,
    edgeA3,
    edgeB3,
    invRestLenSq: new Float32Array(invSq),
    foldTriOffsets: new Uint32Array(triOffs),
    foldVerts: new Int32Array(foldVertList),
    cleftVerts: new Int32Array(cleftVertList),
  };
  _foldEdgeCache.set(restPositions, cache);
  return cache;
}

/**
 * Post-DQS surface self-collision and joint-crease anti-pinch corrective for skin & fascia meshes.
 * Operates strictly on cached fold-zone and cleft-zone vertex lists and flat per-part capsule arrays.
 */
export function applySurfaceCreaseAndSelfCollision(
  ctx: SelfCollisionContext | null | undefined,
  skinZones: Uint8Array,
  positions: Float32Array,
  indices: Uint32Array,
  isFascia = false,
  restPositions?: Float32Array,
  wasmCache?: SkinWasmCache | null,
): void {
  const vCount = skinZones.length;
  if (vCount === 0 || positions.length < vCount * 3) return;
  const idxLen = indices.length;

  const hasRest = Boolean(restPositions && restPositions.length >= vCount * 3);
  const cachedFold = hasRest && restPositions ? getFoldEdgeCache(restPositions, indices, skinZones) : null;

  const baseRelaxGain = isFascia ? 0.24 : 0.36;
  const multiPassThresh = baseRelaxGain + 0.02;
  const foldGainScale = isFascia ? 0.36 : 0.64;
  const compRatioSqThresh = 0.6768 * 0.6768;
  const shLx = ctx ? ctx.shoulderL[0] : 0;
  const shLy = ctx ? ctx.shoulderL[1] : 0;
  const shLz = ctx ? ctx.shoulderL[2] : 0;
  const shRx = ctx ? ctx.shoulderR[0] : 0;
  const shRy = ctx ? ctx.shoulderR[1] : 0;
  const shRz = ctx ? ctx.shoulderR[2] : 0;

  if (wasmCache && wasmCache.creaseReady && hasRest) {
    const inPlace = positions === wasmCache.pos;
    if (!inPlace) {
      wasmCache.pos.set(positions);
      wasmCache.arena.exports.unpack12To16(wasmCache.posPtr, vCount);
    }
    const pr = wasmCache.creaseParams;
    pr[0] = ctx ? 1 : 0;
    pr[1] = shLx; pr[2] = shLy; pr[3] = shLz;
    pr[4] = shRx; pr[5] = shRy; pr[6] = shRz;
    pr[7] = baseRelaxGain;
    pr[8] = foldGainScale;
    pr[9] = compRatioSqThresh;
    wasmCache.arena.exports.creaseRelax(
      wasmCache.posPtr,
      wasmCache.foldVertsPtr,
      wasmCache.foldFlagsPtr,
      wasmCache.fvLen,
      wasmCache.foldEdgesPtr,
      wasmCache.feLen,
      wasmCache.foldTrisPtr,
      wasmCache.ftLen,
      wasmCache.creaseAuxPtr,
      wasmCache.accumPtr,
      wasmCache.activeTrisPtr,
      wasmCache.creaseParamsPtr,
      isFascia ? 1 : 4,
      wasmCache.foldActiveVertsPtr,
    );
    if (!inPlace) {
      wasmCache.arena.exports.pack16To12(wasmCache.posPtr, vCount);
      positions.set(wasmCache.pos);
    }
  } else {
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

    let maxCreaseGain = 0;
    if (cachedFold) {
      const foldVerts = cachedFold.foldVerts;
      const fvLen = foldVerts.length;
      for (let i = 0; i < fvLen; i++) {
        minRatioSq[foldVerts[i]] = 1;
      }
      const { edgeCount, edgeA, edgeB, edgeA3, edgeB3, invRestLenSq } = cachedFold;
      for (let e = 0; e < edgeCount; e++) {
        const a3 = edgeA3[e];
        const b3 = edgeB3[e];
        const dx = positions[b3] - positions[a3];
        const dy = positions[b3 + 1] - positions[a3 + 1];
        const dz = positions[b3 + 2] - positions[a3 + 2];
        const ratioSq = (dx * dx + dy * dy + dz * dz) * invRestLenSq[e];
        const a = edgeA[e];
        const b = edgeB[e];
        if (ratioSq < minRatioSq[a]) minRatioSq[a] = ratioSq;
        if (ratioSq < minRatioSq[b]) minRatioSq[b] = ratioSq;
      }

      for (let i = 0; i < fvLen; i++) {
        const v = foldVerts[i];
        const z = skinZones[v];
        let localGain = _creaseZoneLut[z] ? baseRelaxGain : 0;
        if (ctx && minRatioSq[v] < compRatioSqThresh && _foldZoneLut[z]) {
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
    } else {
      for (let v = 0; v < vCount; v++) {
        const localGain = _creaseZoneLut[skinZones[v]] ? baseRelaxGain : 0;
        gainBuf[v] = localGain;
        if (localGain > maxCreaseGain) maxCreaseGain = localGain;
      }
    }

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

    const relaxPasses = maxCreaseGain > multiPassThresh ? (isFascia ? 1 : 4) : 1;
    const foldVerts = cachedFold ? cachedFold.foldVerts : null;
    for (let pass = 0; pass < relaxPasses; pass++) {
      if (pass === 1) {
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

      if (foldVerts) {
        const fvLen = foldVerts.length;
        for (let i = 0; i < fvLen; i++) {
          const v = foldVerts[i];
          const v3 = v * 3;
          accum[v3] = 0;
          accum[v3 + 1] = 0;
          accum[v3 + 2] = 0;
          nCount[v] = 0;
        }
      } else {
        accum.fill(0, 0, vCount * 3);
        nCount.fill(0, 0, vCount);
      }

      const thresh = pass > 0 ? multiPassThresh : 0.005;
      for (let i = 0; i < activeTriCount; i++) {
        const t = _creaseActiveTris[i];
        const a = indices[t];
        const b = indices[t + 1];
        const c = indices[t + 2];
        const a3 = a * 3, b3 = b * 3, c3 = c * 3;
        const ax = positions[a3], ay = positions[a3 + 1], az = positions[a3 + 2];
        const bx = positions[b3], by = positions[b3 + 1], bz = positions[b3 + 2];
        const cx = positions[c3], cy = positions[c3 + 1], cz = positions[c3 + 2];

        if (gainBuf[a] > thresh) {
          accum[a3] += bx + cx; accum[a3 + 1] += by + cy; accum[a3 + 2] += bz + cz;
          nCount[a] += 2;
        }
        if (gainBuf[b] > thresh) {
          accum[b3] += ax + cx; accum[b3 + 1] += ay + cy; accum[b3 + 2] += az + cz;
          nCount[b] += 2;
        }
        if (gainBuf[c] > thresh) {
          accum[c3] += ax + bx; accum[c3 + 1] += ay + by; accum[c3 + 2] += az + bz;
          nCount[c] += 2;
        }
      }

      if (foldVerts) {
        const fvLen = foldVerts.length;
        for (let i = 0; i < fvLen; i++) {
          const v = foldVerts[i];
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
      } else {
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
    }

    // Clear cached fold gains so a subsequent no-rest call cannot see stale values
    if (foldVerts) {
      for (let i = 0; i < foldVerts.length; i++) gainBuf[foldVerts[i]] = 0;
    }
  }

  // 2. Flat per-part capsule self-collision pushout / torso contact indentation
  if (!ctx || ctx.activeCount === 0) return;
  const capData = ctx.capData;
  const partCapOffsets = ctx.partCapOffsets;
  const partCapList = ctx.partCapList;
  const creaseCapOffsets = ctx.creaseCapOffsets;
  const creaseCapList = ctx.creaseCapList;
  const surfPad = isFascia ? 0.001 : 0.005;

  const hipLx = ctx.hipL[0], hipLy = ctx.hipL[1], hipLz = ctx.hipL[2];
  const hipRx = ctx.hipR[0], hipRy = ctx.hipR[1], hipRz = ctx.hipR[2];
  const spAx = ctx.pelvis[0], spAy = ctx.pelvis[1], spAz = ctx.pelvis[2];
  const spBx = ctx.neckBase[0] - spAx;
  const spBy = ctx.neckBase[1] - spAy;
  const spBz = ctx.neckBase[2] - spAz;
  const invSpLenSq = 1 / (spBx * spBx + spBy * spBy + spBz * spBz || 1);

  if (wasmCache) {
    if (!wasmCache.partFlagsReady) {
      const pf = wasmCache.partFlags;
      const bCounts = new Int32Array(18);
      for (let v = 0; v < vCount; v++) {
        const z = skinZones[v];
        const partA = _zonePartLut[z];
        const isCrease = _creaseZoneLut[z];
        pf[v] = partA | (isCrease << 4);
        bCounts[isCrease * 9 + partA]++;
      }
      const bOffsets = new Int32Array(18);
      let cursor = 0;
      const bVerts = wasmCache.surfBucketVerts;
      const bMeta = wasmCache.surfBucketMeta;
      const vertsBasePtr = wasmCache.surfBucketVertsPtr;
      for (let b = 0; b < 18; b++) {
        const cnt = bCounts[b];
        const padded = (cnt + 3) & ~3;
        bOffsets[b] = cursor;
        const m4 = b * 4;
        bMeta[m4] = vertsBasePtr + cursor * 4;
        bMeta[m4 + 1] = vertsBasePtr + (cursor + padded) * 4;
        bMeta[m4 + 2] = b % 9;
        bMeta[m4 + 3] = (b / 9) | 0;
        for (let k = cnt; k < padded; k++) {
          bVerts[cursor + k] = wasmCache.infDummyVertByteOff;
        }
        cursor += padded;
      }
      for (let v = 0; v < vCount; v++) {
        const flag = pf[v];
        const b = (flag >> 4) * 9 + (flag & 0x0f);
        bVerts[bOffsets[b]++] = v * 16;
      }
      wasmCache.partFlagsReady = true;
    }
    const inPlace = positions === wasmCache.pos;
    if (!inPlace) {
      wasmCache.pos.set(positions);
      wasmCache.arena.exports.unpack12To16(wasmCache.posPtr, vCount);
    }
    const wCap = wasmCache.capData;
    for (let c = 0; c < ctx.activeCount; c++) {
      const o = c * CAP_STRIDE;
      const mr = capData[o + 14] + surfPad;
      wCap[o] = capData[o + 1];
      wCap[o + 1] = capData[o + 2];
      wCap[o + 2] = capData[o + 3];
      wCap[o + 3] = capData[o + 7];
      wCap[o + 4] = capData[o + 4];
      wCap[o + 5] = capData[o + 5];
      wCap[o + 6] = capData[o + 6];
      wCap[o + 7] = mr;
      wCap[o + 8] = capData[o + 8] - surfPad;
      wCap[o + 9] = capData[o + 10] - surfPad;
      wCap[o + 10] = capData[o + 12] - surfPad;
      wCap[o + 11] = mr * mr;
      wCap[o + 12] = capData[o + 9] + surfPad;
      wCap[o + 13] = capData[o + 11] + surfPad;
      wCap[o + 14] = capData[o + 13] + surfPad;
      wCap[o + 15] = capData[o];
    }
    wasmCache.partOff.set(partCapOffsets);
    wasmCache.partList.set(partCapList);
    wasmCache.creaseOff.set(creaseCapOffsets);
    wasmCache.creaseList.set(creaseCapList);
    const j = wasmCache.joints;
    j[0] = hipLx; j[1] = hipLy; j[2] = hipLz;
    j[3] = hipRx; j[4] = hipRy; j[5] = hipRz;
    j[6] = shLx; j[7] = shLy; j[8] = shLz;
    j[9] = shRx; j[10] = shRy; j[11] = shRz;
    j[12] = spAx; j[13] = spAy; j[14] = spAz;
    j[15] = spBx; j[16] = spBy; j[17] = spBz;
    j[18] = invSpLenSq;
    wasmCache.arena.exports.surfaceCapsulePushout(
      wasmCache.posPtr,
      wasmCache.surfBucketMetaPtr,
      wasmCache.capPtr,
      wasmCache.partOffPtr,
      wasmCache.partListPtr,
      wasmCache.creaseOffPtr,
      wasmCache.creaseListPtr,
      wasmCache.jointsPtr,
      18,
      surfPad,
    );
    if (!inPlace) {
      wasmCache.arena.exports.pack16To12(wasmCache.posPtr, vCount);
      positions.set(wasmCache.pos);
    }
  } else for (let v = 0; v < vCount; v++) {
    const zoneId = skinZones[v];
    const partA = _zonePartLut[zoneId];
    const v3 = v * 3;
    let px = positions[v3];
    let py = positions[v3 + 1];
    let pz = positions[v3 + 2];
    let moved = false;

    if (_creaseZoneLut[zoneId]) {
      const cStart = creaseCapOffsets[partA];
      const cEnd = creaseCapOffsets[partA + 1];
      for (let li = cStart; li < cEnd; li++) {
        const off = creaseCapList[li];
        if (
          px < capData[off + 8] - surfPad || px > capData[off + 9] + surfPad ||
          py < capData[off + 10] - surfPad || py > capData[off + 11] + surfPad ||
          pz < capData[off + 12] - surfPad || pz > capData[off + 13] + surfPad
        ) {
          continue;
        }
        const minR = capData[off + 14] + surfPad;
        const ax = capData[off + 1], ay = capData[off + 2], az = capData[off + 3];
        const abx = capData[off + 4], aby = capData[off + 5], abz = capData[off + 6];
        let t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) * capData[off + 7];
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        const rx = px - (ax + abx * t);
        const ry = py - (ay + aby * t);
        const rz = pz - (az + abz * t);
        const dSq = rx * rx + ry * ry + rz * rz;
        if (dSq >= minR * minR) continue;
        const d = Math.sqrt(dSq);
        if (d > 1e-5) {
          const push = Math.min(minR - d, 0.025) / d;
          px += rx * push; py += ry * push; pz += rz * push;
          moved = true;
        }
      }
      if (moved) {
        positions[v3] = px; positions[v3 + 1] = py; positions[v3 + 2] = pz;
      }
      continue;
    }

    const pStart = partCapOffsets[partA];
    const pEnd = partCapOffsets[partA + 1];
    for (let li = pStart; li < pEnd; li++) {
      const off = partCapList[li];
      if (
        px < capData[off + 8] - surfPad || px > capData[off + 9] + surfPad ||
        py < capData[off + 10] - surfPad || py > capData[off + 11] + surfPad ||
        pz < capData[off + 12] - surfPad || pz > capData[off + 13] + surfPad
      ) {
        continue;
      }
      const minR = capData[off + 14] + surfPad;
      const ax = capData[off + 1], ay = capData[off + 2], az = capData[off + 3];
      const abx = capData[off + 4], aby = capData[off + 5], abz = capData[off + 6];
      let t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) * capData[off + 7];
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const rx = px - (ax + abx * t);
      const ry = py - (ay + aby * t);
      const rz = pz - (az + abz * t);
      const dSq = rx * rx + ry * ry + rz * rz;
      if (dSq >= minR * minR) continue;

      const capPartId = capData[off];
      let socketFade = 1.0;
      if (partA === COLLISION_PART_THIGH_L && capPartId === COLLISION_PART_TORSO) {
        const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_THIGH_R && capPartId === COLLISION_PART_TORSO) {
        const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.15) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_ARM_L && capPartId === COLLISION_PART_TORSO) {
        const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.135) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_ARM_R && capPartId === COLLISION_PART_TORSO) {
        const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
        socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.135) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_TORSO) {
        if (capPartId === COLLISION_PART_THIGH_L) {
          const dx = px - hipLx, dy = py - hipLy, dz = pz - hipLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.18) / 0.15, 0, 1);
        } else if (capPartId === COLLISION_PART_THIGH_R) {
          const dx = px - hipRx, dy = py - hipRy, dz = pz - hipRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.18) / 0.15, 0, 1);
        } else if (capPartId === COLLISION_PART_ARM_L) {
          const dx = px - shLx, dy = py - shLy, dz = pz - shLz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.13) / 0.10, 0, 1);
        } else if (capPartId === COLLISION_PART_ARM_R) {
          const dx = px - shRx, dy = py - shRy, dz = pz - shRz;
          socketFade = clamp((Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.13) / 0.10, 0, 1);
        }
      }
      if (socketFade <= 1e-4) continue;

      const d = Math.sqrt(dSq);
      const isArmTorsoPair =
        ((partA === COLLISION_PART_ARM_L || partA === COLLISION_PART_ARM_R) &&
          capPartId === COLLISION_PART_TORSO) ||
        (partA === COLLISION_PART_TORSO &&
          (capPartId === COLLISION_PART_ARM_L || capPartId === COLLISION_PART_ARM_R));
      const maxPush =
        partA === COLLISION_PART_TORSO
          ? (isArmTorsoPair ? 0.032 : 0.018)
          : (isArmTorsoPair ? 0.042 : 0.026);
      const push = Math.min(minR - d, maxPush) * socketFade;
      if (partA === COLLISION_PART_TORSO) {
        const tSp = clamp(((px - spAx) * spBx + (py - spAy) * spBy + (pz - spAz) * spBz) * invSpLenSq, 0, 1);
        let wx = px - (spAx + spBx * tSp);
        let wy = py - (spAy + spBy * tSp);
        let wz = pz - (spAz + spBz * tSp);
        const wLen = Math.sqrt(wx * wx + wy * wy + wz * wz) || 1;
        wx /= wLen; wy /= wLen; wz /= wLen;
        let nx = d > 1e-5 ? rx / d : -wx;
        let ny = d > 1e-5 ? ry / d : -wy;
        let nz = d > 1e-5 ? rz / d : -wz;
        const outDot = nx * wx + ny * wy + nz * wz;
        if (outDot > -0.15) {
          const retract = (outDot + 0.15) * 1.35;
          nx -= retract * wx; ny -= retract * wy; nz -= retract * wz;
          const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
          nx /= nLen; ny /= nLen; nz /= nLen;
        }
        px += nx * push; py += ny * push; pz += nz * push;
        moved = true;
      } else if (d > 1e-5) {
        const s = push / d;
        px += rx * s; py += ry * s; pz += rz * s;
        moved = true;
      }
    }

    if (moved) {
      positions[v3] = px; positions[v3 + 1] = py; positions[v3 + 2] = pz;
    }
  }

  // 3. Posed pelvic-frame gluteal cleft apposition/opening & upper inner-thigh contact
  if (!isFascia && ctx) {
    if (wasmCache && wasmCache.cleftReady) {
      const inPlace = positions === wasmCache.pos;
      if (!inPlace) {
        wasmCache.pos.set(positions);
        wasmCache.arena.exports.unpack12To16(wasmCache.posPtr, vCount);
      }
      const { pelvis, thorax, hipL, hipR, gluteOpenL, gluteOpenR, medialReach } = ctx;
      let rX = hipL[0] - hipR[0], rY = hipL[1] - hipR[1], rZ = hipL[2] - hipR[2];
      const rLen = Math.hypot(rX, rY, rZ) || 1;
      rX /= rLen; rY /= rLen; rZ /= rLen;
      let uX = thorax[0] - pelvis[0], uY = thorax[1] - pelvis[1], uZ = thorax[2] - pelvis[2];
      const ur = uX * rX + uY * rY + uZ * rZ;
      uX -= ur * rX; uY -= ur * rY; uZ -= ur * rZ;
      const uLen = Math.hypot(uX, uY, uZ) || 1;
      uX /= uLen; uY /= uLen; uZ /= uLen;
      const cp = wasmCache.cleftParams;
      cp[0] = rX; cp[1] = rY; cp[2] = rZ;
      cp[3] = uX; cp[4] = uY; cp[5] = uZ;
      cp[6] = rY * uZ - rZ * uY;
      cp[7] = rZ * uX - rX * uZ;
      cp[8] = rX * uY - rY * uX;
      cp[9] = (hipL[0] + hipR[0]) * 0.5;
      cp[10] = (hipL[1] + hipR[1]) * 0.5;
      cp[11] = (hipL[2] + hipR[2]) * 0.5;
      cp[12] = pelvis[0]; cp[13] = pelvis[1]; cp[14] = pelvis[2];
      cp[15] = gluteOpenL;
      cp[16] = gluteOpenR;
      cp[17] = medialReach;
      wasmCache.arena.exports.gluteThighContact(
        wasmCache.posPtr,
        wasmCache.cleftVertsPtr,
        wasmCache.cleftLen,
        wasmCache.cleftParamsPtr,
      );
      if (!inPlace) {
        wasmCache.arena.exports.pack16To12(wasmCache.posPtr, vCount);
        positions.set(wasmCache.pos);
      }
    } else if (cachedFold && restPositions) {
      applyGluteAndInnerThighContact(
        cachedFold.cleftVerts,
        positions,
        restPositions,
        skinZones,
        ctx.pelvis,
        ctx.thorax,
        ctx.hipL,
        ctx.hipR,
        ctx.gluteOpenL,
        ctx.gluteOpenR,
        ctx.medialReach,
      );
    }
  }
}
