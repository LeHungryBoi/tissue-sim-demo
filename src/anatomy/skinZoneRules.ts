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
  // Lower posteriorly so upper buttock mound belongs cleanly to pelvis rather than thigh
  const postDrop = p[2] < -0.025 ? Math.min(0.032, (-0.025 - p[2]) * 0.22) : 0;
  return 0.842 + xT * 0.052 - postDrop;
}

export type SkinRegionCompartment = 0 | 1 | 2 | 3 | 4;

/**
 * Maps fine-grained skin zones into 5 strictly isolated compartments:
 * 0 = Torso, 1 = Left Arm, 2 = Right Arm, 3 = Left Leg, 4 = Right Leg.
 */
export function getSkinZoneCompartment(zoneId: number): SkinRegionCompartment {
  if (zoneId <= SKIN_ZONE_TRAPS_NECK) return 0;
  if (zoneId <= SKIN_ZONE_FOREARM_L) return 1;
  if (zoneId <= SKIN_ZONE_FOREARM_R) return 2;
  if (zoneId <= SKIN_ZONE_SHIN_L) return 3;
  return 4;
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

  // Lower trunk (pelvis/abdomen/waist) is strictly driven by spine + pelvis bones, NEVER clavicle/scapula.
  const torsoLowerTrunkMask = bitFor(['b_pelvisL', 'b_pelvisR', 'b_lumbar', 'b_thorax']);
  const torsoUpperTrunkMask = bitFor([
    'b_lumbar', 'b_thorax', 'b_sternum',
    'b_clavL', 'b_clavR', 'b_scapL', 'b_scapR', 'b_neckBase', 'b_neckCut',
  ]);
  const torsoAllMask = torsoLowerTrunkMask | torsoUpperTrunkMask;
  const torsoLeftMask = torsoAllMask & ~bitFor(['b_clavR', 'b_scapR', 'b_pelvisR']);
  const torsoRightMask = torsoAllMask & ~bitFor(['b_clavL', 'b_scapL', 'b_pelvisL']);

  const torsoShoulderLMask = bitFor(['b_thorax', 'b_clavL', 'b_scapL']);
  const torsoShoulderRMask = bitFor(['b_thorax', 'b_clavR', 'b_scapR']);
  const torsoHipLMask = bitFor(['b_pelvisL', 'b_lumbar']);
  const torsoHipRMask = bitFor(['b_pelvisR', 'b_lumbar']);

  const armLMask = bitFor(['b_upperArmL', 'b_forearmL']);
  const armRMask = bitFor(['b_upperArmR', 'b_forearmR']);
  const legLMask = bitFor(['b_thighL', 'b_shinL']);
  const legRMask = bitFor(['b_thighR', 'b_shinR']);

  // Allow feathered proximal limb/torso weights across collar rings while keeping shins/forearms & opposite sides isolated
  const zoneBoneMask = new Int32Array(SKIN_ZONE_COUNT);
  zoneBoneMask[SKIN_ZONE_PELVIS_ABDOMEN] = torsoLowerTrunkMask | bitFor(['b_thighL', 'b_thighR']);
  zoneBoneMask[SKIN_ZONE_WAIST_MID_TORSO] = torsoLowerTrunkMask;
  zoneBoneMask[SKIN_ZONE_CHEST_THORAX] = torsoUpperTrunkMask | bitFor(['b_upperArmL', 'b_upperArmR']);
  zoneBoneMask[SKIN_ZONE_TRAPS_NECK] = torsoUpperTrunkMask | bitFor(['b_upperArmL', 'b_upperArmR']);
  // Articular socket collars bridge ipsilateral torso <-> proximal limb ONLY (zero cross-side/distal bleed)
  zoneBoneMask[SKIN_ZONE_SHOULDER_L] = bitFor(['b_upperArmL']) | torsoShoulderLMask;
  zoneBoneMask[SKIN_ZONE_UPPER_ARM_L] = armLMask | torsoShoulderLMask;
  zoneBoneMask[SKIN_ZONE_FOREARM_L] = armLMask;
  zoneBoneMask[SKIN_ZONE_SHOULDER_R] = bitFor(['b_upperArmR']) | torsoShoulderRMask;
  zoneBoneMask[SKIN_ZONE_UPPER_ARM_R] = armRMask | torsoShoulderRMask;
  zoneBoneMask[SKIN_ZONE_FOREARM_R] = armRMask;
  zoneBoneMask[SKIN_ZONE_HIP_CREASE_L] = bitFor(['b_thighL']) | torsoHipLMask;
  zoneBoneMask[SKIN_ZONE_THIGH_L] = legLMask | torsoHipLMask;
  zoneBoneMask[SKIN_ZONE_SHIN_L] = legLMask;
  zoneBoneMask[SKIN_ZONE_HIP_CREASE_R] = bitFor(['b_thighR']) | torsoHipRMask;
  zoneBoneMask[SKIN_ZONE_THIGH_R] = legRMask | torsoHipRMask;
  zoneBoneMask[SKIN_ZONE_SHIN_R] = legRMask;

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

/**
 * Allows Laplacian bone-weight feathering within each of the 5 compartments and across
 * proximal torso-limb collars (Torso <-> Shoulder <-> Upper Arm, Torso <-> Hip Crease <-> Thigh).
 */
export function areSkinZonesBoneSmoothable(zoneA: number, zoneB: number): boolean {
  if (zoneA === zoneB) return true;
  const compA = getSkinZoneCompartment(zoneA);
  const compB = getSkinZoneCompartment(zoneB);
  if (compA === compB) return true;

  const minZ = zoneA < zoneB ? zoneA : zoneB;
  const maxZ = zoneA < zoneB ? zoneB : zoneA;
  if (minZ <= SKIN_ZONE_TRAPS_NECK) {
    return (
      maxZ === SKIN_ZONE_SHOULDER_L ||
      maxZ === SKIN_ZONE_SHOULDER_R ||
      maxZ === SKIN_ZONE_UPPER_ARM_L ||
      maxZ === SKIN_ZONE_UPPER_ARM_R ||
      maxZ === SKIN_ZONE_HIP_CREASE_L ||
      maxZ === SKIN_ZONE_HIP_CREASE_R ||
      maxZ === SKIN_ZONE_THIGH_L ||
      maxZ === SKIN_ZONE_THIGH_R
    );
  }
  return false;
}

export function isVoxelCompatibleWithZone(
  zoneId: number,
  boneZone: number,
  _y: number,
  x?: number,
): boolean {
  const comp = getSkinZoneCompartment(zoneId);
  if (boneZone === comp) return true;
  const isLeftVertex = (x ?? 0) >= 0;
  // Articular collars and proximal trunk/limb transition borders share fat voxels ipsilaterally
  if (
    zoneId === SKIN_ZONE_SHOULDER_L ||
    zoneId === SKIN_ZONE_UPPER_ARM_L
  ) {
    return boneZone === 0;
  }
  if (
    zoneId === SKIN_ZONE_SHOULDER_R ||
    zoneId === SKIN_ZONE_UPPER_ARM_R
  ) {
    return boneZone === 0;
  }
  if (
    zoneId === SKIN_ZONE_HIP_CREASE_L ||
    zoneId === SKIN_ZONE_THIGH_L
  ) {
    return boneZone === 0;
  }
  if (
    zoneId === SKIN_ZONE_HIP_CREASE_R ||
    zoneId === SKIN_ZONE_THIGH_R
  ) {
    return boneZone === 0;
  }
  if (zoneId === SKIN_ZONE_CHEST_THORAX || zoneId === SKIN_ZONE_TRAPS_NECK) {
    if (x !== undefined && Math.abs(x) < 0.04) return false;
    return isLeftVertex ? boneZone === 1 : boneZone === 2;
  }
  if (zoneId === SKIN_ZONE_PELVIS_ABDOMEN) {
    if (x !== undefined && Math.abs(x) < 0.03) return false;
    return isLeftVertex ? boneZone === 3 : boneZone === 4;
  }
  return false;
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
