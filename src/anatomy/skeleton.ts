/*
 * Purpose: Defines default skeleton joints/bones and body-proportion frame math.
 * Inputs: bodyFat/muscleMass percentages, optional live SkeletonJoint[] overrides.
 * Outputs: SkeletonJoint[]/SkeletonBone[], SkeletonFrameParams, joint map helpers.
 * To change osteology proxy shapes, edit osteologySdf.ts; not this file.
 */
import { clamp, evalProgressBlend } from './math';
import type { OsteologyProxy, SkeletonBone, SkeletonJoint, Vec3 } from './types';

export const BASE_STERNUM_TOP_Z = 0.056;
export const BASE_SPINE_THORAX_Z = -0.048;
export const BASE_CLAVICLE_X = 0.150;
export const BASE_SHOULDER_X = 0.176;
export const BASE_SHOULDER_Y = 1.364;
export const BASE_ELBOW_X = 0.252;
export const BASE_ELBOW_Y = 1.088;
export const BASE_WRIST_X = 0.304;
export const BASE_WRIST_Y = 0.848;
export const BASE_HIP_X = 0.094;
export const BASE_HIP_Y = 0.868;
export const BASE_KNEE_X = 0.084;
export const BASE_KNEE_Y = 0.468;
export const BASE_ANKLE_X = 0.082;
export const BASE_ANKLE_Y = 0.086;

/**
 * Maps UI bodyFat slider (0.0 Z-Anatomy slim .. 0.10 default baseline .. 2.0 extreme upper limit)
 * to internal anatomical adipose factor (1.0 at 10% default).
 */
export function mapBodyFatToFactor(bodyFat: number): number {
  const b = clamp(bodyFat, 0, 2.0);
  if (b <= 0.10) {
    return 0.62 + (b / 0.10) * 0.38;
  }
  return 1.0 + (b - 0.10) * 1.18;
}

/**
 * Maps UI muscleMass slider (0.0 Z-Anatomy slim .. 0.10 default baseline .. 2.0 extreme hypertrophy)
 * to internal skeletal-muscle hypertrophy delta (1.0 at 10% default).
 */
export function mapMuscleMassToDelta(muscleMass: number): number {
  const m = clamp(muscleMass, 0, 2.0);
  if (m <= 0.10) {
    return 0.18 + (m / 0.10) * 0.82;
  }
  return 1.0 + (m - 0.10) * 1.15;
}

/**
 * Shared skeletal frame & limb centerline parameters unifying skeleton joints,
 * detailed osteology meshes, osteology SDF proxies, muscles, and outer skin rings.
 */
export interface SkeletonFrameParams {
  bodyFat: number;
  muscleMass: number;
  skeletonScale: number;
  /** Non-negative hypertrophy delta above 10% baseline (0..2.185). */
  musShift: number;
  /** Non-positive slim delta below 10% baseline (-0.82..0). */
  musSlim: number;
  /** Non-negative adipose delta above 10% baseline (0..2.242). */
  fatExtra: number;
  /** Base lateral arm clearance shift induced by body fat & muscle mass. */
  armPush: number;
  /** Base lateral leg clearance shift induced by body fat & muscle mass. */
  legPush: number;
  /** Total positive-side (+X) shift added to each baseline landmark coordinate. */
  clavicleShiftX: number;
  shoulderShiftX: number;
  elbowShiftX: number;
  wristShiftX: number;
  hipShiftX: number;
  kneeShiftX: number;
  ankleShiftX: number;
  /** Proportional ribcage/pelvis osteology width & depth scale factors (1.0 at baseline). */
  ribScaleX: number;
  ribScaleZ: number;
  pelvisScaleX: number;
  pelvisScaleZ: number;
  /** Proportional long-bone shaft & joint radius multiplier (1.0 at baseline). */
  boneRadiusScale: number;
}

/**
 * Computes unified skeleton frame & limb axis offsets from `(bodyFat, muscleMass, skeletonScale)`.
 * Uses progress-blended stops across slim -> baseline -> 100% -> 150% -> 200% so big-body ribcage,
 * pelvis, limb clearance, and bone caliber support large musculature and adipose volume naturally.
 * At the default baseline `(0.10, 0.10, 1.0)`, all shifts are 0 and all scales are 1.0.
 */
export function computeSkeletonFrameParams(
  bodyFat = 0.10,
  muscleMass = 0.10,
  skeletonScale = 1.0,
): SkeletonFrameParams {
  const bf = clamp(bodyFat, 0, 2.0);
  const mm = clamp(muscleMass, 0, 2.0);
  const sk = clamp(skeletonScale, 0.75, 1.40);

  const f = mapBodyFatToFactor(bf);
  const mDelta = mapMuscleMassToDelta(mm);
  const fatExtra = Math.max(0, f - 1.0);
  const musShift = Math.max(0, mDelta - 1.0);
  const musSlim = Math.min(0, mDelta - 1.0);
  const frameDelta = sk - 1.0;

  // Progress-blended lateral push & skeletal frame expansion at high presets (150%..200%)
  const fatArmPush = evalProgressBlend(bf, [
    [0.0, 0.0],
    [0.10, 0.0],
    [1.0, 0.028],
    [1.5, 0.048],
    [2.0, 0.068],
  ]);
  const musArmPush = evalProgressBlend(mm, [
    [0.0, -0.0033],
    [0.10, 0.0],
    [1.0, 0.046],
    [1.5, 0.078],
    [2.0, 0.108],
  ]);
  const armPush = fatArmPush + musArmPush;

  const fatLegPush = evalProgressBlend(bf, [
    [0.0, 0.0],
    [0.10, 0.0],
    [1.0, 0.010],
    [1.5, 0.018],
    [2.0, 0.026],
  ]);
  const musLegPush = evalProgressBlend(mm, [
    [0.0, 0.0],
    [0.10, 0.0],
    [1.0, 0.018],
    [1.5, 0.030],
    [2.0, 0.042],
  ]);
  const legPush = fatLegPush + musLegPush;

  const clavicleShiftX = armPush * 0.66 + frameDelta * BASE_CLAVICLE_X;
  const shoulderShiftX = armPush * 0.84 + frameDelta * BASE_SHOULDER_X;
  const elbowShiftX = armPush * 1.04 + frameDelta * BASE_ELBOW_X;
  const wristShiftX = armPush * 0.94 + frameDelta * BASE_WRIST_X;

  const hipShiftX = legPush * 0.88 + frameDelta * BASE_HIP_X;
  const kneeShiftX = legPush * 0.68 + frameDelta * BASE_KNEE_X;
  const ankleShiftX = legPush * 0.32 + frameDelta * BASE_ANKLE_X;

  const ribExpandMus = evalProgressBlend(mm, [
    [0.0, -0.015],
    [0.10, 0.0],
    [1.0, 0.092],
    [1.5, 0.165],
    [2.0, 0.240],
  ]);
  const ribExpandFat = evalProgressBlend(bf, [
    [0.0, 0.0],
    [0.10, 0.0],
    [1.0, 0.052],
    [1.5, 0.090],
    [2.0, 0.125],
  ]);

  const frameZ = 1.0 + frameDelta * 0.62;
  const ribScaleX = clamp(sk * (1.0 + ribExpandMus + ribExpandFat), 0.74, 1.72);
  const ribScaleZ = clamp(frameZ * (1.0 + ribExpandMus * 0.82 + ribExpandFat * 0.92), 0.78, 1.58);
  const pelvisScaleX = clamp((BASE_HIP_X + hipShiftX) / BASE_HIP_X, 0.74, 2.25);
  const pelvisScaleZ = clamp(frameZ * (1.0 + ribExpandMus * 0.68 + ribExpandFat * 0.95), 0.78, 1.58);
  const boneRadiusScale = clamp(
    1.0 +
      frameDelta * 0.55 +
      evalProgressBlend(mm, [
        [0.0, -0.04],
        [0.10, 0.0],
        [1.0, 0.14],
        [1.5, 0.24],
        [2.0, 0.34],
      ]) +
      evalProgressBlend(bf, [
        [0.0, 0.0],
        [0.10, 0.0],
        [1.0, 0.055],
        [1.5, 0.095],
        [2.0, 0.135],
      ]),
    0.72,
    1.72,
  );

  return {
    bodyFat: bf,
    muscleMass: mm,
    skeletonScale: sk,
    musShift,
    musSlim,
    fatExtra,
    armPush,
    legPush,
    clavicleShiftX,
    shoulderShiftX,
    elbowShiftX,
    wristShiftX,
    hipShiftX,
    kneeShiftX,
    ankleShiftX,
    ribScaleX,
    ribScaleZ,
    pelvisScaleX,
    pelvisScaleZ,
    boneRadiusScale,
  };
}

/**
 * Piecewise-linear positive-side (+X) offset along the exact humerus -> forearm skeletal axis.
 * Keeps arm bones, arm muscles, and arm skin rings strictly co-centered at every body setting.
 */
export function getArmAxisOffsetX(y: number, frame: SkeletonFrameParams): number {
  if (y >= BASE_SHOULDER_Y) {
    const t = clamp((y - BASE_SHOULDER_Y) / (1.396 - BASE_SHOULDER_Y), 0, 1);
    return frame.shoulderShiftX + (frame.clavicleShiftX - frame.shoulderShiftX) * t;
  }
  if (y >= BASE_ELBOW_Y) {
    const t = (BASE_SHOULDER_Y - y) / (BASE_SHOULDER_Y - BASE_ELBOW_Y);
    return frame.shoulderShiftX + (frame.elbowShiftX - frame.shoulderShiftX) * t;
  }
  const t = clamp((BASE_ELBOW_Y - y) / (BASE_ELBOW_Y - BASE_WRIST_Y), 0, 1);
  return frame.elbowShiftX + (frame.wristShiftX - frame.elbowShiftX) * t;
}

/**
 * Piecewise-linear positive-side (+X) offset along the exact femur -> tibia skeletal axis.
 */
export function getLegAxisOffsetX(y: number, frame: SkeletonFrameParams): number {
  if (y >= BASE_HIP_Y) return frame.hipShiftX;
  if (y >= BASE_KNEE_Y) {
    const t = (BASE_HIP_Y - y) / (BASE_HIP_Y - BASE_KNEE_Y);
    return frame.hipShiftX + (frame.kneeShiftX - frame.hipShiftX) * t;
  }
  const t = clamp((BASE_KNEE_Y - y) / (BASE_KNEE_Y - BASE_ANKLE_Y), 0, 1);
  return frame.kneeShiftX + (frame.ankleShiftX - frame.kneeShiftX) * t;
}

/**
 * Reconstructs ribcage, pelvis, and bone-radius scale factors directly from an active `joints` array
 * so osteology proxies, visceral cavity exclusion, and detailed 3D osteology meshes stay aligned
 * with the live skeleton without requiring extra parameters at every call site.
 */
export function inferSkeletonFrameFromJoints(joints?: readonly SkeletonJoint[]): {
  clavicleShiftX: number;
  shoulderShiftX: number;
  hipShiftX: number;
  ribScaleX: number;
  ribScaleZ: number;
  pelvisScaleX: number;
  pelvisScaleZ: number;
  boneRadiusScale: number;
  sternumTopZ: number;
} {
  if (!joints || joints.length === 0) {
    return {
      clavicleShiftX: 0,
      shoulderShiftX: 0,
      hipShiftX: 0,
      ribScaleX: 1,
      ribScaleZ: 1,
      pelvisScaleX: 1,
      pelvisScaleZ: 1,
      boneRadiusScale: 1,
      sternumTopZ: BASE_STERNUM_TOP_Z,
    };
  }
  const byId = new Map<string, SkeletonJoint>();
  for (const j of joints) byId.set(j.id, j);

  const clavL = byId.get('clavicleL');
  const shL = byId.get('shoulderL');
  const hipL = byId.get('hipL');
  const sternumTop = byId.get('sternumTop');

  const clavicleShiftX = clavL ? Math.abs(clavL.position[0]) - BASE_CLAVICLE_X : 0;
  const shoulderShiftX = shL ? Math.abs(shL.position[0]) - BASE_SHOULDER_X : 0;
  const hipShiftX = hipL ? Math.abs(hipL.position[0]) - BASE_HIP_X : 0;
  const sternumTopZ = sternumTop ? sternumTop.position[2] : BASE_STERNUM_TOP_Z;

  // Sternum Z expands forward from thoracic spine center (z = -0.048) proportionally to ribScaleZ
  const baseSternumSpan = BASE_STERNUM_TOP_Z - BASE_SPINE_THORAX_Z;
  const ribScaleZ = clamp((sternumTopZ - BASE_SPINE_THORAX_Z) / baseSternumSpan, 0.76, 1.55);

  const pelvisScaleX = clamp((BASE_HIP_X + hipShiftX) / BASE_HIP_X, 0.74, 2.15);
  // Clavicle X ratio captures both body-size shoulder widening and explicit skeletonScale breadth
  const clavRatio = clamp((BASE_CLAVICLE_X + clavicleShiftX) / BASE_CLAVICLE_X, 0.74, 2.2);
  // Ribcage grows more conservatively than the lateral glenohumeral socket so deltoids & lats wrap naturally
  const ribScaleX = clamp(1.0 + (clavRatio - 1.0) * 0.42 + (pelvisScaleX - 1.0) * 0.18, 0.74, 1.65);
  const pelvisScaleZ = clamp(1.0 + (ribScaleZ - 1.0) * 0.92, 0.76, 1.55);

  const boneRadiusScale = shL ? clamp(shL.radius / 0.020, 0.72, 1.65) : 1.0;

  return {
    clavicleShiftX,
    shoulderShiftX,
    hipShiftX,
    ribScaleX,
    ribScaleZ,
    pelvisScaleX,
    pelvisScaleZ,
    boneRadiusScale,
    sternumTopZ,
  };
}

/**
 * Z-Anatomy calibrated human osteological armature (~1.74 m adult stature) with co-registered
 * scaling across `bodyFat`, `muscleMass`, and user-adjustable `skeletonScale`.
 * Zero-arg call returns the exact baseline `(0.10, 0.10, 1.0)` coordinates.
 */
export function createDefaultSkeleton(
  bodyFat = 0.10,
  muscleMass = 0.10,
  skeletonScale = 1.0,
): {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
} {
  const frame = computeSkeletonFrameParams(bodyFat, muscleMass, skeletonScale);
  const rScale = frame.boneRadiusScale;
  const sternumTopZ =
    BASE_SPINE_THORAX_Z + (BASE_STERNUM_TOP_Z - BASE_SPINE_THORAX_Z) * frame.ribScaleZ;

  const clavX = BASE_CLAVICLE_X + frame.clavicleShiftX;
  const shX = BASE_SHOULDER_X + frame.shoulderShiftX;
  const elX = BASE_ELBOW_X + frame.elbowShiftX;
  const wrX = BASE_WRIST_X + frame.wristShiftX;
  const hipX = BASE_HIP_X + frame.hipShiftX;
  const kneeX = BASE_KNEE_X + frame.kneeShiftX;
  const ankleX = BASE_ANKLE_X + frame.ankleShiftX;

  // Keep natural relaxed acromial drop below C7 so traps flow at ~32 deg into rounded deltoids
  const shY = BASE_SHOULDER_Y + frame.musShift * 0.002;
  const clavY = 1.396 + frame.musShift * 0.002 + frame.fatExtra * 0.001;
  const joints: SkeletonJoint[] = [
    // Axial Spine & Pelvis Core (Z-Anatomy dorsal spinal curve + anterior manubrium)
    { id: 'pelvis', label: 'Sacrum / Pelvis Core', position: [0, 0.927, -0.056], radius: 0.022 * rScale },
    { id: 'lumbar', label: 'Lumbar Spine (L3)', position: [0, 1.052, -0.029], radius: 0.017 * rScale },
    { id: 'thorax', label: 'Thoracic Spine (T7)', position: [0, 1.288, -0.068], radius: 0.018 * rScale },
    { id: 'sternumTop', label: 'Manubrium / Sternum', position: [0, 1.385, sternumTopZ], radius: 0.016 * rScale },
    { id: 'neckBase', label: 'Cervical Base (C7)', position: [0, 1.448, -0.028], radius: 0.015 * rScale },
    { id: 'neckCut', label: 'Neck Cutoff (C4)', position: [0, 1.508, -0.012], radius: 0.016 * rScale, isCutoff: true },

    // Left Shoulder Girdle & Arm (+X, co-centered with arm muscles & skin rings)
    { id: 'clavicleL', label: 'Left Acromioclavicular', position: [clavX, clavY, -0.030], radius: 0.013 * rScale },
    { id: 'shoulderL', label: 'Left Glenohumeral', position: [shX, shY, -0.024], radius: 0.020 * rScale },
    { id: 'elbowL', label: 'Left Elbow', position: [elX, BASE_ELBOW_Y, -0.032], radius: 0.016 * rScale },
    { id: 'wristCutL', label: 'Left Wrist Cutoff', position: [wrX, BASE_WRIST_Y, 0.014], radius: 0.014 * rScale, isCutoff: true },

    // Right Shoulder Girdle & Arm (-X)
    { id: 'clavicleR', label: 'Right Acromioclavicular', position: [-clavX, clavY, -0.030], radius: 0.013 * rScale },
    { id: 'shoulderR', label: 'Right Glenohumeral', position: [-shX, shY, -0.024], radius: 0.020 * rScale },
    { id: 'elbowR', label: 'Right Elbow', position: [-elX, BASE_ELBOW_Y, -0.032], radius: 0.016 * rScale },
    { id: 'wristCutR', label: 'Right Wrist Cutoff', position: [-wrX, BASE_WRIST_Y, 0.014], radius: 0.014 * rScale, isCutoff: true },

    // Left Leg (+X, acetabular hip center, physiological medial femoral inclination)
    { id: 'hipL', label: 'Left Hip (Acetabulum)', position: [hipX, BASE_HIP_Y, -0.008], radius: 0.021 * rScale },
    { id: 'kneeL', label: 'Left Knee', position: [kneeX, BASE_KNEE_Y, -0.012], radius: 0.019 * rScale },
    { id: 'ankleCutL', label: 'Left Ankle Cutoff', position: [ankleX, BASE_ANKLE_Y, -0.024], radius: 0.015 * rScale, isCutoff: true },

    // Right Leg (-X)
    { id: 'hipR', label: 'Right Hip (Acetabulum)', position: [-hipX, BASE_HIP_Y, -0.008], radius: 0.021 * rScale },
    { id: 'kneeR', label: 'Right Knee', position: [-kneeX, BASE_KNEE_Y, -0.012], radius: 0.019 * rScale },
    { id: 'ankleCutR', label: 'Right Ankle Cutoff', position: [-ankleX, BASE_ANKLE_Y, -0.024], radius: 0.015 * rScale, isCutoff: true },
  ];

  const bones: SkeletonBone[] = [
    // Spine, Ribcage Manubrium & Neck
    { id: 'b_lumbar', from: 'pelvis', to: 'lumbar', radius: 0.015 * rScale },
    { id: 'b_thorax', from: 'lumbar', to: 'thorax', radius: 0.016 * rScale },
    { id: 'b_neckBase', from: 'thorax', to: 'neckBase', radius: 0.013 * rScale },
    { id: 'b_neckCut', from: 'neckBase', to: 'neckCut', radius: 0.012 * rScale },
    { id: 'b_sternum', from: 'thorax', to: 'sternumTop', radius: 0.012 * rScale },

    // Active 2-Segment Shoulder Girdle (Manubrium -> Clavicle/AC -> Glenohumeral)
    { id: 'b_clavL', from: 'sternumTop', to: 'clavicleL', radius: 0.010 * rScale },
    { id: 'b_scapL', from: 'clavicleL', to: 'shoulderL', radius: 0.011 * rScale },
    { id: 'b_clavR', from: 'sternumTop', to: 'clavicleR', radius: 0.010 * rScale },
    { id: 'b_scapR', from: 'clavicleR', to: 'shoulderR', radius: 0.011 * rScale },

    // Arms (cut off at styloid wrist)
    { id: 'b_upperArmL', from: 'shoulderL', to: 'elbowL', radius: 0.013 * rScale },
    { id: 'b_forearmL', from: 'elbowL', to: 'wristCutL', radius: 0.010 * rScale },
    { id: 'b_upperArmR', from: 'shoulderR', to: 'elbowR', radius: 0.013 * rScale },
    { id: 'b_forearmR', from: 'elbowR', to: 'wristCutR', radius: 0.010 * rScale },

    // Pelvis & Legs (cut off at malleolar ankle)
    { id: 'b_pelvisL', from: 'pelvis', to: 'hipL', radius: 0.015 * rScale },
    { id: 'b_pelvisR', from: 'pelvis', to: 'hipR', radius: 0.015 * rScale },
    { id: 'b_thighL', from: 'hipL', to: 'kneeL', radius: 0.016 * rScale },
    { id: 'b_shinL', from: 'kneeL', to: 'ankleCutL', radius: 0.012 * rScale },
    { id: 'b_thighR', from: 'hipR', to: 'kneeR', radius: 0.016 * rScale },
    { id: 'b_shinR', from: 'kneeR', to: 'ankleCutR', radius: 0.012 * rScale },
  ];

  return { joints, bones };
}

export function getJointMap(joints: SkeletonJoint[]): Map<string, SkeletonJoint> {
  const map = new Map<string, SkeletonJoint>();
  for (const j of joints) map.set(j.id, j);
  return map;
}

export {
  capsuleSDF,
  closestPointOnSegment,
  createOsteoSdfFlatCache,
  createOsteologyProxies,
  evalOsteoSdfFlat,
  evaluateOsteologySDF,
  evaluateSkeletonSDF,
  evaluateVisceralCoreSDF,
  prepareOsteoSdfFlatCache,
} from './osteologySdf';
export type { OsteoSdfFlatCache } from './osteologySdf';

