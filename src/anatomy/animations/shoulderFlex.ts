/*
 * Purpose: Shoulder & bicep flex animation inspired by 肩膀_big_good樣式_07.gif for visual arm/shoulder anatomy checks.
 * Inputs: RunRigCache, phase (radians), active flag.
 * Outputs: SHOULDER_FLEX_META and evaluateShoulderFlexPose.
 */
import { add3, clamp, normalize3, scale3 } from '../math';
import type { Vec3 } from '../types';
import {
  buildArticulatedTorsoAndShoulders,
  evalPeriodicCatmull,
  evaluateRestPose,
  finalizeBoneMatrices,
  rotateX,
  rotateY,
  rotateZ,
  solveArticulatedLeg,
  wrap01,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const SHOULDER_FLEX_META: AnimationMeta = {
  id: 'shoulderFlex',
  label: 'Shoulder Flex',
  description:
    'Alternating bicep flex and overhead arm raise sequence for shoulder, deltoid, and axilla anatomy checks',
  basePhaseSpeed: 1.8,
  ovalLocomotion: false,
  aerialFraming: false,
};

const DEG = Math.PI / 180;

// Keyframes matching 肩膀_big_good樣式_07.gif cycle over u in [0, 1):
// u=0.00: R down, L bicep flex -> u=0.25: R flex, L lifting -> u=0.48: R flex, L overhead
// -> u=0.70: double bicep flex -> u=0.86: R overhead, L down -> wraps to u=0.00
const ARM_L_ABDUCT_DEG: readonly (readonly [number, number])[] = [
  [0.00, 86],
  [0.24, 114],
  [0.48, 156],
  [0.70, 86],
  [0.86, 40],
];

const ARM_L_ELBOW_DEG: readonly (readonly [number, number])[] = [
  [0.00, 108],
  [0.24, 68],
  [0.48, 22],
  [0.70, 108],
  [0.86, 22],
];

const ARM_R_ABDUCT_DEG: readonly (readonly [number, number])[] = [
  [0.00, 22],
  [0.24, 78],
  [0.48, 86],
  [0.70, 86],
  [0.86, 156],
];

const ARM_R_ELBOW_DEG: readonly (readonly [number, number])[] = [
  [0.00, 20],
  [0.24, 94],
  [0.48, 108],
  [0.70, 108],
  [0.86, 22],
];

function solveCoronalFlexArm(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  armFrontHints: Map<string, Vec3>,
  side: 'L' | 'R',
  abductDeg: number,
  elbowFlexDeg: number,
  thoraxYaw: number,
): void {
  const sign = side === 'L' ? 1 : -1;
  const shoulder = outJoints.get(`shoulder${side}`)!;
  const abductRad = clamp(abductDeg, 0, 178) * DEG;
  const elbowRad = clamp(elbowFlexDeg, 0, 130) * DEG;

  // Slight natural forward plane (~12 deg at flex, ~6 deg at hang/overhead)
  const flexBlend = clamp((abductDeg - 25) / 65, 0, 1) * (1 - clamp((abductDeg - 115) / 50, 0, 1));
  const fwdPlaneRad = (5 + 9 * flexBlend) * DEG;

  // Upper arm direction: 0 deg = straight down [0, -1, 0], 90 deg = horizontal [±1, 0, 0], 180 deg = up [0, 1, 0]
  let upperDir: Vec3 = [sign * Math.sin(abductRad), -Math.cos(abductRad), 0];
  upperDir = normalize3(rotateY(rotateX(upperDir, -fwdPlaneRad), thoraxYaw));
  const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

  // Forearm bends upward/inward in the coronal plane (bicep curl) + slight forward tilt
  // At abduct=90, elbow=90 -> forearm points up (+Y) and slightly inward toward head
  const foreAngleFromDown = abductRad + elbowRad;
  const foreFwdTilt = fwdPlaneRad + 0.14 * (elbowRad / (Math.PI * 0.5));
  let foreDir: Vec3 = [sign * Math.sin(foreAngleFromDown), -Math.cos(foreAngleFromDown), 0];
  foreDir = normalize3(rotateY(rotateX(foreDir, -foreFwdTilt), thoraxYaw));
  const wrist = add3(elbow, scale3(foreDir, cache.forearmLen));

  // Anatomical anterior hint: biceps face forward (+Z) and roll smoothly with elevation/flexion
  const frontUpper = normalize3(
    rotateY(rotateZ(rotateX([0, 0, 1], -fwdPlaneRad), sign * abductRad * 0.35), thoraxYaw),
  );
  const frontFore = normalize3(
    rotateY(rotateZ(rotateX([0, 0, 1], -foreFwdTilt), sign * abductRad * 0.35), thoraxYaw),
  );

  armFrontHints.set(`b_upperArm${side}`, frontUpper);
  armFrontHints.set(`b_forearm${side}`, frontFore);
  outJoints.set(`elbow${side}`, elbow);
  outJoints.set(`wristCut${side}`, wrist);
}

export function evaluateShoulderFlexPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const u = wrap01(phase / (Math.PI * 2));
  const pPelvis = cache.restJointMap.get('pelvis')!;

  const abductL = evalPeriodicCatmull(ARM_L_ABDUCT_DEG, u);
  const elbowL = evalPeriodicCatmull(ARM_L_ELBOW_DEG, u);
  const abductR = evalPeriodicCatmull(ARM_R_ABDUCT_DEG, u);
  const elbowR = evalPeriodicCatmull(ARM_R_ELBOW_DEG, u);

  const elevL = clamp(abductL * DEG, 0, 3.0);
  const elevR = clamp(abductR * DEG, 0, 3.0);

  // Subtle natural chest-proud lean & counter-shift when one arm reaches overhead
  const reachBias = clamp((abductL - abductR) / 140, -1, 1);
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos: [pPelvis[0], pPelvis[1], pPelvis[2]],
    rootYaw: 0,
    pelvisPitch: -0.02,
    thoraxPitch: -0.04,
    thoraxRoll: -0.03 * reachBias,
    thoraxTwist: 0.04 * reachBias,
    armElevL: elevL,
    armElevR: elevR,
    armFwdL: 0.12,
    armFwdR: 0.12,
  });

  const legFrontHints = new Map<string, Vec3>();
  for (const side of ['L', 'R'] as const) {
    solveArticulatedLeg(cache, outJoints, legFrontHints, side, {
      flexFwdRad: 0.02,
      abductOutRad: 0.10,
      kneeBendRad: 0.04,
      rootYaw: torso.pelvisYaw,
    });
  }

  const armFrontHints = new Map<string, Vec3>();
  solveCoronalFlexArm(cache, outJoints, armFrontHints, 'L', abductL, elbowL, torso.thoraxYaw);
  solveCoronalFlexArm(cache, outJoints, armFrontHints, 'R', abductR, elbowR, torso.thoraxYaw);

  return finalizeBoneMatrices(
    cache,
    outJoints,
    armFrontHints,
    legFrontHints,
    torso.thoraxYaw,
    torso.pelvisYaw,
  );
}
