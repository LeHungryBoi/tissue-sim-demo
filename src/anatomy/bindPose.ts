/*
 * Purpose: Converts A-pose authored anatomy (Z-Anatomy calibrated joints, 219 muscles, skin branches)
 *          into a wide-clearance Star/T-pose bind pose (horizontal arms parallel to ground, legs
 *          abducted 45° laterally) so SDF extraction, voxelization, and bone/skin binding have zero
 *          cross-limb proximity ambiguity (e.g., forearm vs hip, inner thighs, axilla).
 * Inputs: A-pose SkeletonJoint[], MuscleDef[], SkinBranch[].
 * Outputs: Star/T-pose SkeletonJoint[], MuscleDef[], SkinBranch[] plus limb delta-angle helpers.
 */
import { clamp } from './math';
import {
  BASE_ANKLE_X,
  BASE_ANKLE_Y,
  BASE_ELBOW_X,
  BASE_ELBOW_Y,
  BASE_HIP_X,
  BASE_HIP_Y,
  BASE_KNEE_X,
  BASE_KNEE_Y,
  BASE_SHOULDER_X,
  BASE_SHOULDER_Y,
  getJointMap,
} from './skeleton';
import type { MuscleDef, SkeletonJoint, SkinBranch, Vec3 } from './types';

/** Target lateral leg abduction from vertical downward (45 degrees). */
export const STAR_POSE_LEG_ABDUCTION_RAD = Math.PI / 4;

/** Baseline A-pose limb angles in the XY plane (radians from +X axis, left side). */
const APOSE_ARM_L_ANGLE = Math.atan2(BASE_ELBOW_Y - BASE_SHOULDER_Y, BASE_ELBOW_X - BASE_SHOULDER_X);
const APOSE_LEG_L_ANGLE = Math.atan2(BASE_KNEE_Y - BASE_HIP_Y, BASE_KNEE_X - BASE_HIP_X);
const APOSE_ARM_R_ANGLE = Math.atan2(BASE_ELBOW_Y - BASE_SHOULDER_Y, -(BASE_ELBOW_X - BASE_SHOULDER_X));
const APOSE_LEG_R_ANGLE = Math.atan2(BASE_KNEE_Y - BASE_HIP_Y, -(BASE_KNEE_X - BASE_HIP_X));

function rotateVecZ(v: Vec3, angle: number): Vec3 {
  if (Math.abs(angle) < 1e-6) return [v[0], v[1], v[2]];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
}

function rotateAroundPivotZ(p: Vec3, pivot: Vec3, angle: number): Vec3 {
  if (Math.abs(angle) < 1e-6) return [p[0], p[1], p[2]];
  const dx = p[0] - pivot[0];
  const dy = p[1] - pivot[1];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [pivot[0] + dx * c - dy * s, pivot[1] + dx * s + dy * c, p[2]];
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function normalizeAngleDelta(a: number): number {
  let d = a;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return d;
}

/**
 * Infers the live XY-plane Z-rotation delta (relative to canonical A-pose) for each limb
 * directly from the active SkeletonJoint[] positions. Used by fatDistribution.ts so limb fat pads
 * automatically follow T-pose / Star-pose / custom armature poses.
 */
export function inferLimbPoseRotationsZ(joints: readonly SkeletonJoint[]): {
  armL: number;
  armR: number;
  legL: number;
  legR: number;
} {
  const jMap = getJointMap(joints as SkeletonJoint[]);
  const shL = jMap.get('shoulderL')?.position;
  const elL = jMap.get('elbowL')?.position;
  const shR = jMap.get('shoulderR')?.position;
  const elR = jMap.get('elbowR')?.position;
  const hpL = jMap.get('hipL')?.position;
  const knL = jMap.get('kneeL')?.position;
  const hpR = jMap.get('hipR')?.position;
  const knR = jMap.get('kneeR')?.position;

  const armL = shL && elL
    ? normalizeAngleDelta(Math.atan2(elL[1] - shL[1], elL[0] - shL[0]) - APOSE_ARM_L_ANGLE)
    : 0;
  const armR = shR && elR
    ? normalizeAngleDelta(Math.atan2(elR[1] - shR[1], elR[0] - shR[0]) - APOSE_ARM_R_ANGLE)
    : 0;
  const legL = hpL && knL
    ? normalizeAngleDelta(Math.atan2(knL[1] - hpL[1], knL[0] - hpL[0]) - APOSE_LEG_L_ANGLE)
    : 0;
  const legR = hpR && knR
    ? normalizeAngleDelta(Math.atan2(knR[1] - hpR[1], knR[0] - hpR[0]) - APOSE_LEG_R_ANGLE)
    : 0;

  return { armL, armR, legL, legR };
}

function computeArmRotationAngles(joints: readonly SkeletonJoint[]) {
  const jMap = getJointMap(joints as SkeletonJoint[]);
  const shL = jMap.get('shoulderL')?.position ?? [BASE_SHOULDER_X, BASE_SHOULDER_Y, -0.024];
  const elL = jMap.get('elbowL')?.position ?? [BASE_ELBOW_X, BASE_ELBOW_Y, -0.032];
  const shR = jMap.get('shoulderR')?.position ?? [-BASE_SHOULDER_X, BASE_SHOULDER_Y, -0.024];
  const hpL = jMap.get('hipL')?.position ?? [BASE_HIP_X, BASE_HIP_Y, -0.008];
  const knL = jMap.get('kneeL')?.position ?? [BASE_KNEE_X, BASE_KNEE_Y, -0.012];
  const hpR = jMap.get('hipR')?.position ?? [-BASE_HIP_X, BASE_HIP_Y, -0.008];
  const anL = jMap.get('ankleCutL')?.position ?? [BASE_ANKLE_X, BASE_ANKLE_Y, -0.024];

  // Rotate left arm rigidly around shoulderL so shoulderL -> elbowL is dead horizontal (+X)
  const curArmL = Math.atan2(elL[1] - shL[1], elL[0] - shL[0]);
  const armRotL = normalizeAngleDelta(0 - curArmL);
  const armRotR = -armRotL;

  // Rotate left leg rigidly around hipL so hipL -> ankle/knee is abducted 45° laterally
  const curLegL = Math.atan2((knL[1] * 0.7 + anL[1] * 0.3) - hpL[1], (knL[0] * 0.7 + anL[0] * 0.3) - hpL[0]);
  const targetLegL = -Math.PI / 2 + STAR_POSE_LEG_ABDUCTION_RAD;
  const legRotL = normalizeAngleDelta(targetLegL - curLegL);
  const legRotR = -legRotL;

  return { shL, shR, hpL, hpR, armRotL, armRotR, legRotL, legRotR };
}

/** Transforms a single A-pose MuscleDef into Star/T-pose with smooth blending on joint-bridging muscles. */
export function transformMuscleToStarBindPose(
  m: MuscleDef,
  pivotInfo: ReturnType<typeof computeArmRotationAngles>,
): MuscleDef {
  const { shL, shR, hpL, hpR, armRotL, armRotR, legRotL, legRotR } = pivotInfo;
  const bId = m.boneId;
  const dId = m.distalBoneId;

  const isArmL = bId === 'b_upperArmL' || bId === 'b_forearmL';
  const isArmR = bId === 'b_upperArmR' || bId === 'b_forearmR';
  const isLegL = bId === 'b_thighL' || bId === 'b_shinL';
  const isLegR = bId === 'b_thighR' || bId === 'b_shinR';

  const bridgesArmL = !isArmL && dId === 'b_upperArmL';
  const bridgesArmR = !isArmR && dId === 'b_upperArmR';
  const bridgesLegL = !isLegL && dId === 'b_thighL';
  const bridgesLegR = !isLegR && dId === 'b_thighR';

  if (!isArmL && !isArmR && !isLegL && !isLegR && !bridgesArmL && !bridgesArmR && !bridgesLegL && !bridgesLegR) {
    return m;
  }

  const n = m.stations.length;
  const isLeft = isArmL || isLegL || bridgesArmL || bridgesLegL;
  const isArm = isArmL || isArmR || bridgesArmL || bridgesArmR;
  const pivot = isArm ? (isLeft ? shL : shR) : (isLeft ? hpL : hpR);
  const fullAngle = isArm ? (isLeft ? armRotL : armRotR) : (isLeft ? legRotL : legRotR);

  // For bridging muscles, determine whether station 0 or station n-1 is the distal limb insertion.
  // Arm insertions on the humerus are always more lateral (|x|) than torso/scapula origins;
  // leg insertions on the femur are always inferior (lower y) to pelvic/lumbar origins.
  const firstC = m.stations[0].center;
  const lastC = m.stations[n - 1].center;
  const distalAtEnd = isArm
    ? Math.abs(lastC[0]) >= Math.abs(firstC[0])
    : lastC[1] <= firstC[1];
  const distalEndPos = distalAtEnd ? lastC : firstC;
  const isProximalShoulderBridge =
    (bridgesArmL || bridgesArmR) && Math.hypot(distalEndPos[0] - pivot[0], distalEndPos[1] - pivot[1]) < 0.11;

  const isPureDistal =
    bId === 'b_forearmL' || bId === 'b_forearmR' || bId === 'b_shinL' || bId === 'b_shinR';
  const isShoulderCap = (isArmL || isArmR) && m.region === 'shoulder';
  const isPelvisHip = (isLegL || isLegR) && m.region === 'pelvis';
  const isTorsoBridge = bridgesArmL || bridgesArmR || bridgesLegL || bridgesLegR;

  const stations = m.stations.map((st, idx) => {
    const rawT = n > 1 ? idx / (n - 1) : 1;
    const tDistal = distalAtEnd ? rawT : 1 - rawT;

    let w = 1.0;
    if (isPureDistal) {
      w = 1.0;
    } else if (isProximalShoulderBridge) {
      // Ribcage/scapula sheet muscles (lat, pec, rotator cuff, teres): keep belly hugged
      // tightly to the ribcage/scapula and only lightly pull the humeral tendon tip inside the axilla.
      w = smoothstep(0.80, 1.0, tDistal) * 0.20;
    } else if (isTorsoBridge) {
      // Mid-shaft bridging muscles (e.g., coracobrachialis, iliopsoas/adductors):
      // keep origin anchored on torso/pelvis; pull distal shaft insertion onto the limb.
      w = smoothstep(0.35, 1.0, tDistal) * 0.92;
    } else if (isShoulderCap) {
      // Deltoid originates on clavicle/acromion (above shoulder) and inserts on lateral humerus
      w = smoothstep(0.18, 0.78, tDistal);
    } else if (isPelvisHip) {
      // Glutes/iliopsoas originate on pelvis and insert on proximal femur
      w = smoothstep(0.20, 0.80, tDistal);
    } else if (isArm) {
      // Upper-arm muscles: 100% rigid below shoulder; gently tether any superior tendon above shoulder
      const belowSh = pivot[1] - st.center[1];
      w = belowSh >= 0.015 ? 1.0 : 0.35 + 0.65 * smoothstep(-0.045, 0.015, belowSh);
    } else {
      // Thigh muscles: 100% rigid below hip; gently tether any superior pelvic tendon above hip
      const belowHip = pivot[1] - st.center[1];
      w = belowHip >= 0.015 ? 1.0 : 0.35 + 0.65 * smoothstep(-0.055, 0.015, belowHip);
    }

    const ang = fullAngle * w;
    return {
      ...st,
      center: rotateAroundPivotZ(st.center, pivot, ang),
      frontRef: rotateVecZ(st.frontRef, ang),
    };
  });

  return { ...m, stations };
}

/**
 * Converts A-pose `{ joints, muscles, skinBranches }` into the canonical Star/T-pose bind pose:
 * - Both arms raised horizontally (parallel to ground, ±X)
 * - Both legs abducted 45° laterally
 */
export function applyStarBindPose(
  joints: SkeletonJoint[],
  muscles: MuscleDef[],
  skinBranches: SkinBranch[],
): {
  joints: SkeletonJoint[];
  muscles: MuscleDef[];
  skinBranches: SkinBranch[];
} {
  const pivotInfo = computeArmRotationAngles(joints);
  const { shL, shR, hpL, hpR, armRotL, armRotR, legRotL, legRotR } = pivotInfo;

  const outJoints: SkeletonJoint[] = joints.map((j) => {
    if (j.id === 'elbowL' || j.id === 'wristCutL') {
      return { ...j, position: rotateAroundPivotZ(j.position, shL, armRotL) };
    }
    if (j.id === 'elbowR' || j.id === 'wristCutR') {
      return { ...j, position: rotateAroundPivotZ(j.position, shR, armRotR) };
    }
    if (j.id === 'kneeL' || j.id === 'ankleCutL') {
      return { ...j, position: rotateAroundPivotZ(j.position, hpL, legRotL) };
    }
    if (j.id === 'kneeR' || j.id === 'ankleCutR') {
      return { ...j, position: rotateAroundPivotZ(j.position, hpR, legRotR) };
    }
    return j;
  });

  const outMuscles = muscles.map((m) => transformMuscleToStarBindPose(m, pivotInfo));

  const outBranches: SkinBranch[] = skinBranches.map((b) => {
    let pivot: Vec3 | null = null;
    let ang = 0;
    if (b.id === 'skin_arm_L') {
      pivot = shL; ang = armRotL;
    } else if (b.id === 'skin_arm_R') {
      pivot = shR; ang = armRotR;
    } else if (b.id === 'skin_leg_L') {
      pivot = hpL; ang = legRotL;
    } else if (b.id === 'skin_leg_R') {
      pivot = hpR; ang = legRotR;
    }
    if (!pivot) return b;
    const p = pivot;
    return {
      ...b,
      rings: b.rings.map((r) => ({
        ...r,
        center: rotateAroundPivotZ(r.center, p, ang),
        axis: rotateVecZ(r.axis, ang),
        frontRef: rotateVecZ(r.frontRef, ang),
      })),
    };
  });

  return { joints: outJoints, muscles: outMuscles, skinBranches: outBranches };
}
