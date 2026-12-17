/*
 * Purpose: Bilateral coronal arm-raise cycle — T-pose → down → overhead (~170°) → down → T-pose.
 * Inputs: RunRigCache, phase (radians), active flag.
 * Outputs: ARM_RAISE_META, evaluateArmRaiseAngles and evaluateArmRaisePose.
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

export const ARM_RAISE_META: AnimationMeta = {
  id: 'armRaise',
  label: 'Arm Raise 170°',
  description:
    'Both arms (bilateral, symmetric): T-pose → fully down → overhead raise (~170°) → fully down → T-pose',
  basePhaseSpeed: 1.5,
  ovalLocomotion: false,
  aerialFraming: false,
};

const DEG = Math.PI / 180;

// Keyframes over cycle u in [0, 1); triplicate keys per hold keep the plateau flat
// under the periodic Catmull-Rom spline:
// T-pose (0.00..0.08) → down (0.22..0.30) → ~170° up (0.52..0.62) → down (0.82..0.90) → wraps to T-pose
const ARM_ABDUCT_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 90],
  [0.04, 90],
  [0.08, 90],
  [0.22, 4],
  [0.26, 4],
  [0.30, 4],
  [0.52, 170],
  [0.57, 170],
  [0.62, 170],
  [0.82, 4],
  [0.86, 4],
  [0.90, 4],
];

const ARM_ELBOW_FLEX_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 5],
  [0.04, 5],
  [0.08, 5],
  [0.22, 8],
  [0.26, 8],
  [0.30, 8],
  [0.52, 6],
  [0.57, 6],
  [0.62, 6],
  [0.82, 8],
  [0.86, 8],
  [0.90, 8],
];

/** Exposed for debug tools/bridge inspection of the arm-raise keyframes. */
export function evaluateArmRaiseAngles(phase: number): {
  abductDeg: number;
  elbowFlexDeg: number;
} {
  const u = wrap01(phase / (Math.PI * 2));
  return {
    abductDeg: evalPeriodicCatmull(ARM_ABDUCT_DEG_KEYS, u),
    elbowFlexDeg: evalPeriodicCatmull(ARM_ELBOW_FLEX_DEG_KEYS, u),
  };
}

export function evaluateArmRaisePose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const pPelvis = cache.restJointMap.get('pelvis')!;
  const { abductDeg, elbowFlexDeg } = evaluateArmRaiseAngles(phase);
  const elev = clamp(abductDeg * DEG, 0, 3.0);
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos: [pPelvis[0], pPelvis[1], pPelvis[2]],
    rootYaw: 0,
    pelvisPitch: 0,
    thoraxPitch: 0,
    armElevL: elev,
    armElevR: elev,
    shoulderGirdleGain: 1.75,
    armFwdL: 0.10,
    armFwdR: 0.10,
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
