/*
 * Purpose: Arm-flex test cycle — both arms symmetrically go down → side raise → bicep flex → back down.
 * Inputs: RunRigCache, phase (radians), active flag.
 * Outputs: ARM_FLEX_META, evaluateArmFlexAngles and evaluateArmFlexPose.
 */
import { clamp } from '../math';
import { solveCoronalFlexArm } from './armSolver';
import {
  buildArticulatedTorsoAndShoulders,
  evalPeriodicCatmull,
  evaluateRestPose,
  finalizeBoneMatrices,
  solveArticulatedLeg,
  wrap01,
} from './mathHelpers';
import type { Vec3 } from '../types';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const ARM_FLEX_META: AnimationMeta = {
  id: 'armFlex',
  label: 'Arm Flex Test',
  description:
    'Both arms (bilateral, symmetric): down → lateral raise → bicep flex → back down for arm/skin/muscle checks',
  basePhaseSpeed: 1.6,
  ovalLocomotion: false,
  aerialFraming: false,
};

const DEG = Math.PI / 180;

// Keyframes over cycle u in [0, 1):
// down (0.00..0.10) → straight lateral raise (0.34..0.42) → bicep flex (0.58..0.68) → back down (0.84..1.00)
const ARM_ABDUCT_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 8],
  [0.10, 8],
  [0.34, 85],
  [0.42, 86],
  [0.58, 86],
  [0.68, 86],
  [0.84, 30],
  [0.94, 10],
];

const ARM_ELBOW_FLEX_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 8],
  [0.10, 8],
  [0.34, 10],
  [0.42, 12],
  [0.58, 115],
  [0.68, 118],
  [0.84, 30],
  [0.94, 10],
];

/** Exposed for debug tools/bridge inspection of the arm-flex test keyframes. */
export function evaluateArmFlexAngles(phase: number): {
  abductDeg: number;
  elbowFlexDeg: number;
} {
  const u = wrap01(phase / (Math.PI * 2));
  return {
    abductDeg: evalPeriodicCatmull(ARM_ABDUCT_DEG_KEYS, u),
    elbowFlexDeg: evalPeriodicCatmull(ARM_ELBOW_FLEX_DEG_KEYS, u),
  };
}

export function evaluateArmFlexPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const pPelvis = cache.restJointMap.get('pelvis')!;
  const { abductDeg, elbowFlexDeg } = evaluateArmFlexAngles(phase);
  const elevL = clamp(abductDeg * DEG, 0, 3.0);
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos: [pPelvis[0], pPelvis[1], pPelvis[2]],
    rootYaw: 0,
    pelvisPitch: 0,
    thoraxPitch: 0,
    armElevL: elevL,
    armElevR: elevL,
    shoulderGirdleGain: 1.5,
    armFwdL: 0.06,
    armFwdR: 0.06,
  });

  const legFrontHints = new Map<string, Vec3>();
  for (const side of ['L', 'R'] as const) {
    solveArticulatedLeg(cache, outJoints, legFrontHints, side, {
      flexFwdRad: 0.015,
      abductOutRad: 0.06,
      kneeBendRad: 0.03,
      rootYaw: torso.pelvisYaw,
    });
  }

  const armFrontHints = new Map<string, Vec3>();
  solveCoronalFlexArm(cache, outJoints, armFrontHints, 'L', abductDeg, elbowFlexDeg, torso.thoraxYaw);
  solveCoronalFlexArm(cache, outJoints, armFrontHints, 'R', abductDeg, elbowFlexDeg, torso.thoraxYaw);

  return finalizeBoneMatrices(cache, outJoints, armFrontHints, legFrontHints, torso.thoraxYaw, torso.pelvisYaw);
}
