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
let _creaseMinEdgeRatio = new Float32Array(0);
let _creaseGainBuf = new Float32Array(0);

export function createSelfCollisionContext(): SelfCollisionContext {
  const capsules: SelfCollisionCapsule[] = Array.from({ length: 12 }, () => ({
    partId: COLLISION_PART_TORSO,
    ax: 0,
    ay: 0,
    az: 0,
    bx: 0,
    by: 0,
    bz: 0,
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
  c.partId = partId;
  c.ax = ax;
  c.ay = ay;
  c.az = az;
  c.bx = bx;
  c.by = by;
  c.bz = bz;
  c.radius = radius;
}

function closestDistSqToCapsule(
  px: number,
  py: number,
  pz: number,
  c: SelfCollisionCapsule,
): [number, number, number, number] {
  const abx = c.bx - c.ax;
  const aby = c.by - c.ay;
  const abz = c.bz - c.az;
  const abSq = abx * abx + aby * aby + abz * abz;
  let t = 0;
  if (abSq > 1e-8) {
    t = ((px - c.ax) * abx + (py - c.ay) * aby + (pz - c.az) * abz) / abSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const qx = c.ax + abx * t;
  const qy = c.ay + aby * t;
  const qz = c.az + abz * t;
  const dx = px - qx;
  const dy = py - qy;
  const dz = pz - qz;
  return [dx * dx + dy * dy + dz * dz, qx, qy, qz];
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

function shouldPartsCollide(partA: number, partB: number): boolean {
  if (partA === partB) return false;
  // Same-limb upper vs lower segments connect cleanly across elbow/knee and never collide
  if ((partA === 1 && partB === 3) || (partA === 3 && partB === 1)) return false;
  if ((partA === 2 && partB === 4) || (partA === 4 && partB === 2)) return false;
  if ((partA === 5 && partB === 7) || (partA === 7 && partB === 5)) return false;
  if ((partA === 6 && partB === 8) || (partA === 8 && partB === 6)) return false;
  // Torso vs shin doesn't occur in normal gait and avoids spurious knee proximity
  if ((partA === 0 && (partB === 7 || partB === 8)) || (partB === 0 && (partA === 7 || partA === 8))) {
    return false;
  }
  return true;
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

  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const partA = fv.compartmentId ?? 0;
    const i3 = i * 3;
    let px = sim.anchorWorldPos[i3] + sim.voxelDisp[i3];
    let py = sim.anchorWorldPos[i3 + 1] + sim.voxelDisp[i3 + 1];
    let pz = sim.anchorWorldPos[i3 + 2] + sim.voxelDisp[i3 + 2];

    const wnx = sim.worldNormal[i3];
    const wny = sim.worldNormal[i3 + 1];
    const wnz = sim.worldNormal[i3 + 2];

    for (let ci = 0; ci < capCount; ci++) {
      const cap = capsules[ci];
      if (!shouldPartsCollide(partA, cap.partId)) continue;

      const minR = cap.radius + voxelPad;
      const [dSq, qx, qy, qz] = closestDistSqToCapsule(px, py, pz, cap);
      if (dSq >= minR * minR) continue;

      let socketFade = 1.0;
      const limbFadePad = Math.max(0, cap.radius - 0.12) * 0.6;
      if (partA === COLLISION_PART_THIGH_L && cap.partId === COLLISION_PART_TORSO) {
        socketFade = clamp((Math.hypot(px - ctx.hipL[0], py - ctx.hipL[1], pz - ctx.hipL[2]) - (0.15 + limbFadePad)) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_THIGH_R && cap.partId === COLLISION_PART_TORSO) {
        socketFade = clamp((Math.hypot(px - ctx.hipR[0], py - ctx.hipR[1], pz - ctx.hipR[2]) - (0.15 + limbFadePad)) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_ARM_L && cap.partId === COLLISION_PART_TORSO) {
        socketFade = clamp((Math.hypot(px - ctx.shoulderL[0], py - ctx.shoulderL[1], pz - ctx.shoulderL[2]) - (0.145 + limbFadePad)) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_ARM_R && cap.partId === COLLISION_PART_TORSO) {
        socketFade = clamp((Math.hypot(px - ctx.shoulderR[0], py - ctx.shoulderR[1], pz - ctx.shoulderR[2]) - (0.145 + limbFadePad)) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_TORSO) {
        if (cap.partId === COLLISION_PART_THIGH_L) {
          socketFade = clamp((Math.hypot(px - ctx.hipL[0], py - ctx.hipL[1], pz - ctx.hipL[2]) - 0.16) / 0.14, 0, 1);
        } else if (cap.partId === COLLISION_PART_THIGH_R) {
          socketFade = clamp((Math.hypot(px - ctx.hipR[0], py - ctx.hipR[1], pz - ctx.hipR[2]) - 0.16) / 0.14, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_L) {
          socketFade = clamp((Math.hypot(px - ctx.shoulderL[0], py - ctx.shoulderL[1], pz - ctx.shoulderL[2]) - 0.15) / 0.13, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_R) {
          socketFade = clamp((Math.hypot(px - ctx.shoulderR[0], py - ctx.shoulderR[1], pz - ctx.shoulderR[2]) - 0.15) / 0.13, 0, 1);
        }
      }
      if (socketFade <= 1e-4) continue;

      const d = Math.sqrt(dSq);
      const rawPen = (minR - d) * stiffnessScale * socketFade;
      const pen = Math.min(rawPen, 0.026);
      if (pen <= 1e-5) continue;

      let nx = d > 1e-5 ? (px - qx) / d : -wnx;
      let ny = d > 1e-5 ? (py - qy) / d : -wny;
      let nz = d > 1e-5 ? (pz - qz) / d : -wnz;

      // When a limb capsule presses against torso fat from the outside, push inward & sideways
      // along the torso surface normal rather than pushing torso fat outward through the limb.
      if (partA === COLLISION_PART_TORSO) {
        const outDot = nx * wnx + ny * wny + nz * wnz;
        if (outDot > -0.15) {
          const retract = (outDot + 0.15) * 1.35;
          nx -= retract * wnx;
          ny -= retract * wny;
          nz -= retract * wnz;
          const nLen = Math.hypot(nx, ny, nz);
          if (nLen > 1e-5) {
            nx /= nLen;
            ny /= nLen;
            nz /= nLen;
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
      sim.voxelDisp[i3] += cx;
      sim.voxelDisp[i3 + 1] += cy;
      sim.voxelDisp[i3 + 2] += cz;
      px += cx;
      py += cy;
      pz += cz;

      const vn = sim.voxelVel[i3] * nx + sim.voxelVel[i3 + 1] * ny + sim.voxelVel[i3 + 2] * nz;
      if (vn < 0) {
        sim.voxelVel[i3] -= vn * nx * 0.85;
        sim.voxelVel[i3 + 1] -= vn * ny * 0.85;
        sim.voxelVel[i3 + 2] -= vn * nz * 0.85;
      }
    }
  }
}

function zoneToCollisionPart(zoneId: number): number {
  if (zoneId === SKIN_ZONE_UPPER_ARM_L || zoneId === SKIN_ZONE_SHOULDER_L) return COLLISION_PART_ARM_L;
  if (zoneId === SKIN_ZONE_UPPER_ARM_R || zoneId === SKIN_ZONE_SHOULDER_R) return COLLISION_PART_ARM_R;
  if (zoneId === SKIN_ZONE_FOREARM_L) return COLLISION_PART_FOREARM_L;
  if (zoneId === SKIN_ZONE_FOREARM_R) return COLLISION_PART_FOREARM_R;
  if (zoneId === SKIN_ZONE_THIGH_L || zoneId === SKIN_ZONE_HIP_CREASE_L) return COLLISION_PART_THIGH_L;
  if (zoneId === SKIN_ZONE_THIGH_R || zoneId === SKIN_ZONE_HIP_CREASE_R) return COLLISION_PART_THIGH_R;
  if (zoneId === SKIN_ZONE_SHIN_L) return COLLISION_PART_SHIN_L;
  if (zoneId === SKIN_ZONE_SHIN_R) return COLLISION_PART_SHIN_R;
  if (zoneId <= SKIN_ZONE_TRAPS_NECK) return COLLISION_PART_TORSO;
  return COLLISION_PART_TORSO;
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

  // 1. Zone-masked, compression-gated tangential crease relaxation softens sharp DQS fold-in at axilla & inner thigh
  if (_creaseNeighborAccum.length < vCount * 3) {
    _creaseNeighborAccum = new Float32Array(vCount * 3);
    _creaseNeighborCount = new Uint16Array(vCount);
    _creaseMinEdgeRatio = new Float32Array(vCount);
    _creaseGainBuf = new Float32Array(vCount);
  }
  _creaseMinEdgeRatio.fill(1, 0, vCount);
  const hasRest = Boolean(restPositions && restPositions.length >= vCount * 3);
  if (hasRest && restPositions) {
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const za = skinZones[a], zb = skinZones[b], zc = skinZones[c];
      const relevantA =
        za === SKIN_ZONE_SHOULDER_L || za === SKIN_ZONE_SHOULDER_R ||
        za === SKIN_ZONE_TRAPS_NECK || za === SKIN_ZONE_UPPER_ARM_L || za === SKIN_ZONE_UPPER_ARM_R ||
        za === SKIN_ZONE_HIP_CREASE_L || za === SKIN_ZONE_HIP_CREASE_R;
      const relevantB =
        zb === SKIN_ZONE_SHOULDER_L || zb === SKIN_ZONE_SHOULDER_R ||
        zb === SKIN_ZONE_TRAPS_NECK || zb === SKIN_ZONE_UPPER_ARM_L || zb === SKIN_ZONE_UPPER_ARM_R ||
        zb === SKIN_ZONE_HIP_CREASE_L || zb === SKIN_ZONE_HIP_CREASE_R;
      const relevantC =
        zc === SKIN_ZONE_SHOULDER_L || zc === SKIN_ZONE_SHOULDER_R ||
        zc === SKIN_ZONE_TRAPS_NECK || zc === SKIN_ZONE_UPPER_ARM_L || zc === SKIN_ZONE_UPPER_ARM_R ||
        zc === SKIN_ZONE_HIP_CREASE_L || zc === SKIN_ZONE_HIP_CREASE_R;
      if (!relevantA && !relevantB && !relevantC) continue;

      const checkEdge = (u: number, w: number) => {
        const u3 = u * 3, w3 = w * 3;
        const rLen = Math.hypot(
          restPositions[w3] - restPositions[u3],
          restPositions[w3 + 1] - restPositions[u3 + 1],
          restPositions[w3 + 2] - restPositions[u3 + 2],
        );
        if (rLen <= 1e-5) return;
        const pLen = Math.hypot(
          positions[w3] - positions[u3],
          positions[w3 + 1] - positions[u3 + 1],
          positions[w3 + 2] - positions[u3 + 2],
        );
        const ratio = pLen / rLen;
        if (ratio < _creaseMinEdgeRatio[u]) _creaseMinEdgeRatio[u] = ratio;
        if (ratio < _creaseMinEdgeRatio[w]) _creaseMinEdgeRatio[w] = ratio;
      };
      checkEdge(a, b);
      checkEdge(b, c);
      checkEdge(c, a);
    }
  }

  const baseRelaxGain = isFascia ? 0.24 : 0.36;
  let maxCreaseGain = 0;
  for (let v = 0; v < vCount; v++) {
    const z = skinZones[v];
    const isCreaseZone =
      z === SKIN_ZONE_SHOULDER_L ||
      z === SKIN_ZONE_SHOULDER_R ||
      z === SKIN_ZONE_HIP_CREASE_L ||
      z === SKIN_ZONE_HIP_CREASE_R;
    let localGain = isCreaseZone ? baseRelaxGain : 0;
    const isShoulderFoldZone =
      isCreaseZone ||
      z === SKIN_ZONE_TRAPS_NECK ||
      z === SKIN_ZONE_UPPER_ARM_L ||
      z === SKIN_ZONE_UPPER_ARM_R;
    if (hasRest && isShoulderFoldZone && ctx) {
      const comp = clamp((0.68 - _creaseMinEdgeRatio[v]) / 0.32, 0, 1);
      if (comp > 0.01) {
        const v3 = v * 3;
        const px = positions[v3], py = positions[v3 + 1], pz = positions[v3 + 2];
        const dShL = Math.hypot(px - ctx.shoulderL[0], py - ctx.shoulderL[1], pz - ctx.shoulderL[2]);
        const dShR = Math.hypot(px - ctx.shoulderR[0], py - ctx.shoulderR[1], pz - ctx.shoulderR[2]);
        const dSh = dShL < dShR ? dShL : dShR;
        const prox = clamp((0.25 - dSh) / 0.09, 0, 1);
        const foldGain = (isFascia ? 0.36 : 0.64) * comp * prox;
        if (foldGain > localGain) localGain = foldGain;
      }
    }
    _creaseGainBuf[v] = localGain;
    if (localGain > maxCreaseGain) maxCreaseGain = localGain;
  }

  const relaxPasses = maxCreaseGain > baseRelaxGain + 0.02 ? 8 : 1;
  for (let pass = 0; pass < relaxPasses; pass++) {
    _creaseNeighborAccum.fill(0, 0, vCount * 3);
    _creaseNeighborCount.fill(0, 0, vCount);

    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const a3 = a * 3, b3 = b * 3, c3 = c * 3;
      _creaseNeighborAccum[a3] += positions[b3] + positions[c3];
      _creaseNeighborAccum[a3 + 1] += positions[b3 + 1] + positions[c3 + 1];
      _creaseNeighborAccum[a3 + 2] += positions[b3 + 2] + positions[c3 + 2];
      _creaseNeighborCount[a] += 2;

      _creaseNeighborAccum[b3] += positions[a3] + positions[c3];
      _creaseNeighborAccum[b3 + 1] += positions[a3 + 1] + positions[c3 + 1];
      _creaseNeighborAccum[b3 + 2] += positions[a3 + 2] + positions[c3 + 2];
      _creaseNeighborCount[b] += 2;

      _creaseNeighborAccum[c3] += positions[a3] + positions[b3];
      _creaseNeighborAccum[c3 + 1] += positions[a3 + 1] + positions[b3 + 1];
      _creaseNeighborAccum[c3 + 2] += positions[a3 + 2] + positions[b3 + 2];
      _creaseNeighborCount[c] += 2;
    }

    for (let v = 0; v < vCount; v++) {
      const cnt = _creaseNeighborCount[v];
      if (cnt === 0) continue;
      let gain = _creaseGainBuf[v];
      if (pass > 0) {
        if (gain <= baseRelaxGain + 0.02) continue;
        gain = (gain - baseRelaxGain * 0.45) * 0.72;
      }
      if (gain <= 0.005) continue;
      const v3 = v * 3;
      const inv = 1 / cnt;
      positions[v3] += (_creaseNeighborAccum[v3] * inv - positions[v3]) * gain;
      positions[v3 + 1] += (_creaseNeighborAccum[v3 + 1] * inv - positions[v3 + 1]) * gain;
      positions[v3 + 2] += (_creaseNeighborAccum[v3 + 2] * inv - positions[v3 + 2]) * gain;
    }
  }

  // 2. Capsule self-collision pushout / torso contact indentation
  if (!ctx || ctx.activeCount === 0) return;
  const capsules = ctx.capsules;
  const capCount = ctx.activeCount;
  const surfPad = isFascia ? 0.001 : 0.005;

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

    // Skip vertices right inside shoulder/hip crease roots where limb capsule meets torso organically
    if (
      zoneId === SKIN_ZONE_SHOULDER_L ||
      zoneId === SKIN_ZONE_SHOULDER_R ||
      zoneId === SKIN_ZONE_HIP_CREASE_L ||
      zoneId === SKIN_ZONE_HIP_CREASE_R
    ) {
      // Only check contralateral limb contact on crease zones (never self-side torso vs shoulder root)
      for (let ci = 0; ci < capCount; ci++) {
        const cap = capsules[ci];
        if (cap.partId === COLLISION_PART_TORSO || (cap.partId & 1) === (partA & 1)) continue;
        const minR = cap.radius + surfPad;
        const [dSq, qx, qy, qz] = closestDistSqToCapsule(px, py, pz, cap);
        if (dSq >= minR * minR) continue;
        const d = Math.sqrt(dSq);
        if (d > 1e-5) {
          const push = clamp(minR - d, 0, 0.025);
          px += ((px - qx) / d) * push;
          py += ((py - qy) / d) * push;
          pz += ((pz - qz) / d) * push;
        }
      }
      positions[v3] = px;
      positions[v3 + 1] = py;
      positions[v3 + 2] = pz;
      continue;
    }

    for (let ci = 0; ci < capCount; ci++) {
      const cap = capsules[ci];
      if (!shouldPartsCollide(partA, cap.partId)) continue;
      const minR = cap.radius + surfPad;
      const [dSq, qx, qy, qz] = closestDistSqToCapsule(px, py, pz, cap);
      if (dSq >= minR * minR) continue;

      let socketFade = 1.0;
      if (partA === COLLISION_PART_THIGH_L && cap.partId === COLLISION_PART_TORSO) {
        const dH = Math.hypot(px - ctx.hipL[0], py - ctx.hipL[1], pz - ctx.hipL[2]);
        socketFade = clamp((dH - 0.15) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_THIGH_R && cap.partId === COLLISION_PART_TORSO) {
        const dH = Math.hypot(px - ctx.hipR[0], py - ctx.hipR[1], pz - ctx.hipR[2]);
        socketFade = clamp((dH - 0.15) / 0.12, 0, 1);
      } else if (partA === COLLISION_PART_ARM_L && cap.partId === COLLISION_PART_TORSO) {
        const dS = Math.hypot(px - ctx.shoulderL[0], py - ctx.shoulderL[1], pz - ctx.shoulderL[2]);
        socketFade = clamp((dS - 0.135) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_ARM_R && cap.partId === COLLISION_PART_TORSO) {
        const dS = Math.hypot(px - ctx.shoulderR[0], py - ctx.shoulderR[1], pz - ctx.shoulderR[2]);
        socketFade = clamp((dS - 0.135) / 0.10, 0, 1);
      } else if (partA === COLLISION_PART_TORSO) {
        if (cap.partId === COLLISION_PART_THIGH_L) {
          const dH = Math.hypot(px - ctx.hipL[0], py - ctx.hipL[1], pz - ctx.hipL[2]);
          socketFade = clamp((dH - 0.18) / 0.15, 0, 1);
        } else if (cap.partId === COLLISION_PART_THIGH_R) {
          const dH = Math.hypot(px - ctx.hipR[0], py - ctx.hipR[1], pz - ctx.hipR[2]);
          socketFade = clamp((dH - 0.18) / 0.15, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_L) {
          const dS = Math.hypot(px - ctx.shoulderL[0], py - ctx.shoulderL[1], pz - ctx.shoulderL[2]);
          socketFade = clamp((dS - 0.13) / 0.10, 0, 1);
        } else if (cap.partId === COLLISION_PART_ARM_R) {
          const dS = Math.hypot(px - ctx.shoulderR[0], py - ctx.shoulderR[1], pz - ctx.shoulderR[2]);
          socketFade = clamp((dS - 0.13) / 0.10, 0, 1);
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
        // Compute local outward direction from posed spine centerline so limb presses torso inward
        const tSp = clamp(((px - spAx) * spBx + (py - spAy) * spBy + (pz - spAz) * spBz) / spLenSq, 0, 1);
        let wx = px - (spAx + spBx * tSp);
        let wy = py - (spAy + spBy * tSp);
        let wz = pz - (spAz + spBz * tSp);
        const wLen = Math.hypot(wx, wy, wz) || 1;
        wx /= wLen;
        wy /= wLen;
        wz /= wLen;
        let nx = d > 1e-5 ? (px - qx) / d : -wx;
        let ny = d > 1e-5 ? (py - qy) / d : -wy;
        let nz = d > 1e-5 ? (pz - qz) / d : -wz;
        const outDot = nx * wx + ny * wy + nz * wz;
        if (outDot > -0.15) {
          const retract = (outDot + 0.15) * 1.35;
          nx -= retract * wx;
          ny -= retract * wy;
          nz -= retract * wz;
          const nLen = Math.hypot(nx, ny, nz) || 1;
          nx /= nLen;
          ny /= nLen;
          nz /= nLen;
        }
        px += nx * push;
        py += ny * push;
        pz += nz * push;
      } else if (d > 1e-5) {
        px += ((px - qx) / d) * push;
        py += ((py - qy) / d) * push;
        pz += ((pz - qz) / d) * push;
      }
    }

    positions[v3] = px;
    positions[v3 + 1] = py;
    positions[v3 + 2] = pz;
  }

  // 3. Posed pelvic-frame gluteal cleft clamp: prevents opposite thigh swing from prying cheeks apart
  if (!isFascia && restPositions && restPositions.length >= vCount * 3) {
    let rX = ctx.hipL[0] - ctx.hipR[0];
    let rY = ctx.hipL[1] - ctx.hipR[1];
    let rZ = ctx.hipL[2] - ctx.hipR[2];
    const rLen = Math.hypot(rX, rY, rZ) || 1;
    rX /= rLen; rY /= rLen; rZ /= rLen;

    let uX = ctx.thorax[0] - ctx.pelvis[0];
    let uY = ctx.thorax[1] - ctx.pelvis[1];
    let uZ = ctx.thorax[2] - ctx.pelvis[2];
    const ur = uX * rX + uY * rY + uZ * rZ;
    uX -= ur * rX; uY -= ur * rY; uZ -= ur * rZ;
    const uLen = Math.hypot(uX, uY, uZ) || 1;
    uX /= uLen; uY /= uLen; uZ /= uLen;

    const fX = rY * uZ - rZ * uY;
    const fY = rZ * uX - rX * uZ;
    const fZ = rX * uY - rY * uX;

    const midHipX = (ctx.hipL[0] + ctx.hipR[0]) * 0.5;
    const midHipY = (ctx.hipL[1] + ctx.hipR[1]) * 0.5;
    const midHipZ = (ctx.hipL[2] + ctx.hipR[2]) * 0.5;
    const pelX = ctx.pelvis[0];
    const pelY = ctx.pelvis[1];
    const pelZ = ctx.pelvis[2];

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

      const posedY = (px - pelX) * uX + (py - pelY) * uY + (pz - pelZ) * uZ;
      if (posedY <= -0.15 || posedY >= 0.045) continue;

      const posedX = dxH * rX + dyH * rY + dzH * rZ;
      const restSign = restX >= 0 ? 1 : -1;
      const signedX = posedX * restSign;
      const maxX = Math.max(0.002, absRestX + 0.0006);
      const targetSignedX = clamp(signedX, 0.001, maxX);
      const deltaSigned = targetSignedX - signedX;
      if (Math.abs(deltaSigned) <= 1e-6) continue;

      const latFade = clamp(1.0 - (absRestX - 0.032) / 0.036, 0, 1);
      const yFade = clamp((posedY + 0.15) / 0.035, 0, 1) * clamp((0.045 - posedY) / 0.030, 0, 1);
      const corr = deltaSigned * restSign * latFade * yFade;
      positions[v3] = px + rX * corr;
      positions[v3 + 1] = py + rY * corr;
      positions[v3 + 2] = pz + rZ * corr;
    }
  }
}
