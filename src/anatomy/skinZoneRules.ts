/*
 * Purpose: Canonical skin zone ids, zone names, masks, and voxel/zone compatibility.
 * Inputs: SkeletonBone[] and query point Vec3 / bone zone ids.
 * Outputs: SKIN_ZONE_* constants, SkinZoneMasks, and fallback zone classification.
 * To consume these zones in vertex binding, edit skinMeshVertexBindings.ts; not this file.
 */
import { evalSingleBranchSDF, type SkinBranchSDFProxy } from './skin';
import type { SkeletonBone, Vec3 } from './types';

export const SKIN_ZONE_PELVIS_ABDOMEN = 0;
export const SKIN_ZONE_WAIST_MID_TORSO = 1;
export const SKIN_ZONE_CHEST_THORAX = 2;
export const SKIN_ZONE_TRAPS_NECK = 3;
export const SKIN_ZONE_SHOULDER_L = 4;
export const SKIN_ZONE_UPPER_ARM_L = 5;
export const SKIN_ZONE_FOREARM_L = 6;
export const SKIN_ZONE_SHOULDER_R = 7;
export const SKIN_ZONE_UPPER_ARM_R = 8;
export const SKIN_ZONE_FOREARM_R = 9;
export const SKIN_ZONE_HIP_CREASE_L = 10;
export const SKIN_ZONE_THIGH_L = 11;
export const SKIN_ZONE_SHIN_L = 12;
export const SKIN_ZONE_HIP_CREASE_R = 13;
export const SKIN_ZONE_THIGH_R = 14;
export const SKIN_ZONE_SHIN_R = 15;

export const SKIN_ZONE_NAMES: readonly string[] = [
  'Pelvis & Lower Abdomen',
  'Waist & Mid-Torso',
  'Chest & Thorax',
  'Traps & Neck',
  'Left Shoulder / Axilla',
  'Left Upper Arm',
  'Left Forearm',
  'Right Shoulder / Axilla',
  'Right Upper Arm',
  'Right Forearm',
  'Left Hip Crease',
  'Left Thigh',
  'Left Shin',
  'Right Hip Crease',
  'Right Thigh',
  'Right Shin',
];

export const SKIN_ZONE_COUNT = SKIN_ZONE_NAMES.length;

/**
 * Anatomical inguinal / gluteal crease elevation Y(p).
 * Vertices cleanly above this boundary belong to Pelvis & Lower Abdomen and are strictly isolated from thigh bones.
 */
export function getHipCreaseY(p: Vec3): number {
  const xT = Math.min(1, Math.max(0, (Math.abs(p[0]) - 0.025) / 0.115));
  const postLift = p[2] < -0.02 ? Math.min(0.015, (-0.02 - p[2]) * 0.14) : 0;
  return 0.842 + xT * 0.052 + postLift;
}

export interface SkinZoneMasks {
  zoneBoneMask: Int32Array;
  torsoAllMask: number;
  torsoLeftMask: number;
  torsoRightMask: number;
  boneZoneByIndex: number[];
}

export function buildSkinZoneMasks(bones: SkeletonBone[]): SkinZoneMasks {
  const boneIdxById = new Map<string, number>();
  bones.forEach((b, idx) => boneIdxById.set(b.id, idx));

  const bitFor = (ids: string[]): number => {
    let mask = 0;
    for (const id of ids) {
      const idx = boneIdxById.get(id);
      if (idx !== undefined) mask |= 1 << idx;
    }
    return mask;
  };

  const torsoAllMask = bitFor([
    'b_pelvisL', 'b_pelvisR', 'b_lumbar', 'b_thorax', 'b_sternum',
    'b_clavL', 'b_clavR', 'b_scapL', 'b_scapR', 'b_neckBase', 'b_neckCut',
  ]);
  const torsoLeftMask = torsoAllMask & ~bitFor(['b_clavR', 'b_scapR', 'b_pelvisR']);
  const torsoRightMask = torsoAllMask & ~bitFor(['b_clavL', 'b_scapL', 'b_pelvisL']);

  const zoneBoneMask = new Int32Array(SKIN_ZONE_COUNT);
  zoneBoneMask[SKIN_ZONE_PELVIS_ABDOMEN] = torsoAllMask;
  zoneBoneMask[SKIN_ZONE_WAIST_MID_TORSO] = torsoAllMask;
  zoneBoneMask[SKIN_ZONE_CHEST_THORAX] = torsoAllMask;
  zoneBoneMask[SKIN_ZONE_TRAPS_NECK] = torsoAllMask;
  zoneBoneMask[SKIN_ZONE_SHOULDER_L] = torsoLeftMask | bitFor(['b_upperArmL']);
  zoneBoneMask[SKIN_ZONE_UPPER_ARM_L] = torsoLeftMask | bitFor(['b_upperArmL', 'b_forearmL']);
  zoneBoneMask[SKIN_ZONE_FOREARM_L] = bitFor(['b_upperArmL', 'b_forearmL']);
  zoneBoneMask[SKIN_ZONE_SHOULDER_R] = torsoRightMask | bitFor(['b_upperArmR']);
  zoneBoneMask[SKIN_ZONE_UPPER_ARM_R] = torsoRightMask | bitFor(['b_upperArmR', 'b_forearmR']);
  zoneBoneMask[SKIN_ZONE_FOREARM_R] = bitFor(['b_upperArmR', 'b_forearmR']);
  zoneBoneMask[SKIN_ZONE_HIP_CREASE_L] = torsoAllMask | bitFor(['b_thighL']);
  zoneBoneMask[SKIN_ZONE_THIGH_L] = torsoAllMask | bitFor(['b_thighL', 'b_shinL']);
  zoneBoneMask[SKIN_ZONE_SHIN_L] = bitFor(['b_thighL', 'b_shinL']);
  zoneBoneMask[SKIN_ZONE_HIP_CREASE_R] = torsoAllMask | bitFor(['b_thighR']);
  zoneBoneMask[SKIN_ZONE_THIGH_R] = torsoAllMask | bitFor(['b_thighR', 'b_shinR']);
  zoneBoneMask[SKIN_ZONE_SHIN_R] = bitFor(['b_thighR', 'b_shinR']);

  const armLBoneIds = new Set(['b_upperArmL', 'b_forearmL']);
  const armRBoneIds = new Set(['b_upperArmR', 'b_forearmR']);
  const legLBoneIds = new Set(['b_thighL', 'b_shinL']);
  const legRBoneIds = new Set(['b_thighR', 'b_shinR']);

  const boneZoneByIndex = bones.map((b) =>
    armLBoneIds.has(b.id)
      ? 1
      : armRBoneIds.has(b.id)
        ? 2
        : legLBoneIds.has(b.id)
          ? 3
          : legRBoneIds.has(b.id)
            ? 4
            : 0,
  );

  return { zoneBoneMask, torsoAllMask, torsoLeftMask, torsoRightMask, boneZoneByIndex };
}

export function smoothstepZone(e0: number, e1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

export function isVoxelCompatibleWithZone(zoneId: number, boneZone: number, y: number): boolean {
  if (zoneId <= SKIN_ZONE_TRAPS_NECK) {
    if (boneZone === 1 || boneZone === 2 || boneZone === 3 || boneZone === 4) return false;
    return true;
  }
  if (zoneId === SKIN_ZONE_SHOULDER_L) {
    return boneZone === 1 || (boneZone === 0 && y > 1.22);
  }
  if (zoneId === SKIN_ZONE_UPPER_ARM_L) {
    return boneZone === 1 || (boneZone === 0 && y > 1.24);
  }
  if (zoneId === SKIN_ZONE_FOREARM_L) {
    return boneZone === 1;
  }
  if (zoneId === SKIN_ZONE_SHOULDER_R) {
    return boneZone === 2 || (boneZone === 0 && y > 1.22);
  }
  if (zoneId === SKIN_ZONE_UPPER_ARM_R) {
    return boneZone === 2 || (boneZone === 0 && y > 1.24);
  }
  if (zoneId === SKIN_ZONE_FOREARM_R) {
    return boneZone === 2;
  }
  if (zoneId >= SKIN_ZONE_HIP_CREASE_L && zoneId <= SKIN_ZONE_SHIN_L) {
    return boneZone !== 1 && boneZone !== 2 && boneZone !== 4;
  }
  return boneZone !== 1 && boneZone !== 2 && boneZone !== 3;
}

export function classifyFallbackSkinZone(
  p: Vec3,
  isLeftSide: boolean,
  hipCreaseY: number,
  dShoulder: number,
  dElbow: number,
  dHip: number,
  dKnee: number,
  skinProxies: SkinBranchSDFProxy[],
): { zoneId: number; armVsTorsoDiff: number; legVsTorsoDiff: number } {
  let bestBranchId = 'skin_torso';
  let bestBranchSdf = Infinity;
  let dTorsoV = Infinity;
  let dArmLV = Infinity;
  let dArmRV = Infinity;
  let dLegLV = Infinity;
  let dLegRV = Infinity;
  for (let pi = 0; pi < skinProxies.length; pi++) {
    const pr = skinProxies[pi];
    const bd = evalSingleBranchSDF(p, pr);
    if (pr.id === 'skin_torso') dTorsoV = bd;
    else if (pr.id === 'skin_arm_L') dArmLV = bd;
    else if (pr.id === 'skin_arm_R') dArmRV = bd;
    else if (pr.id === 'skin_leg_L') dLegLV = bd;
    else if (pr.id === 'skin_leg_R') dLegRV = bd;
    if (bd < bestBranchSdf) {
      bestBranchSdf = bd;
      bestBranchId = pr.id;
    }
  }
  const armVsTorsoDiff = dTorsoV - (isLeftSide ? dArmLV : dArmRV);
  const legVsTorsoDiff = dTorsoV - (isLeftSide ? dLegLV : dLegRV);
  let zoneId = SKIN_ZONE_WAIST_MID_TORSO;

  const isArmDominant =
    armVsTorsoDiff > -0.045 &&
    p[1] > 0.72 &&
    (bestBranchId === 'skin_arm_L' || bestBranchId === 'skin_arm_R' || dShoulder > -0.045);

  const isBelowLegCrease = p[1] < hipCreaseY - 0.022;
  const isNearLegRoot =
    p[1] <= hipCreaseY + 0.024 &&
    (bestBranchId === 'skin_leg_L' || bestBranchId === 'skin_leg_R' || legVsTorsoDiff > -0.055);

  if (isArmDominant) {
    if (dElbow >= 0.015) {
      zoneId = isLeftSide ? SKIN_ZONE_FOREARM_L : SKIN_ZONE_FOREARM_R;
    } else if (armVsTorsoDiff < 0.095 || dShoulder < 0.065) {
      zoneId = isLeftSide ? SKIN_ZONE_SHOULDER_L : SKIN_ZONE_SHOULDER_R;
    } else {
      zoneId = isLeftSide ? SKIN_ZONE_UPPER_ARM_L : SKIN_ZONE_UPPER_ARM_R;
    }
  } else if (isNearLegRoot) {
    if (dKnee >= 0.01) {
      zoneId = isLeftSide ? SKIN_ZONE_SHIN_L : SKIN_ZONE_SHIN_R;
    } else if (!isBelowLegCrease || legVsTorsoDiff < 0.075 || dHip < 0.035) {
      zoneId = isLeftSide ? SKIN_ZONE_HIP_CREASE_L : SKIN_ZONE_HIP_CREASE_R;
    } else {
      zoneId = isLeftSide ? SKIN_ZONE_THIGH_L : SKIN_ZONE_THIGH_R;
    }
  } else if (p[1] < 1.015) {
    zoneId = SKIN_ZONE_PELVIS_ABDOMEN;
  } else if (p[1] < 1.185) {
    zoneId = SKIN_ZONE_WAIST_MID_TORSO;
  } else if (p[1] < 1.388) {
    zoneId = SKIN_ZONE_CHEST_THORAX;
  } else {
    zoneId = SKIN_ZONE_TRAPS_NECK;
  }

  return { zoneId, armVsTorsoDiff, legVsTorsoDiff };
}
