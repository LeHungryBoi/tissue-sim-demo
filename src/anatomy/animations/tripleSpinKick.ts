/*
 * Purpose: Three-stage ascending aerial spin-kick sequence:
 *   1) Right leg high kick (low aerial lift)
 *   2) Left leg 360° spinning high kick (medium aerial lift)
 *   3) Both legs spread open spinning kick (highest aerial lift)
 * Inputs: RunRigCache, animation phase (radians), active flag.
 * Outputs: RigPoseResult for the current sequence phase.
 */
import type { Vec3 } from '../types';
import {
  bellPulse,
  buildArticulatedTorsoAndShoulders,
  evaluateRestPose,
  finalizeBoneMatrices,
  plateauPulse,
  smoothstep01,
  solveArticulatedArm,
  solveArticulatedLeg,
  wrap01,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const TRIPLE_SPIN_KICK_META: AnimationMeta = {
  id: 'tripleSpinKick',
  label: 'Triple Spin Kick',
  description: 'R high kick -> L spinning high kick -> double-leg spread spin kick, rising higher each kick',
  basePhaseSpeed: 2.5,
  ovalLocomotion: false,
  aerialFraming: true,
};

export function evaluateTripleSpinKickPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const u = wrap01(phase / (Math.PI * 2));
  const pPelvis = cache.restJointMap.get('pelvis')!;

  // Smooth bell envelopes for the 3 ascending kicks + prep/landing crouches
  const prepCrouch = bellPulse(u, 0.0, 0.045, 0.095);
  const kick1 = bellPulse(u, 0.06, 0.185, 0.32);
  const kick2 = bellPulse(u, 0.27, 0.43, 0.58);
  const kick3 = bellPulse(u, 0.53, 0.70, 0.87);
  const landCrouch = bellPulse(u, 0.85, 0.92, 0.99);

  // Progressive aerial elevation: each kick propels character distinctly higher off the ground
  const bridge12 = plateauPulse(u, 0.18, 0.23, 0.34, 0.43);
  const bridge23 = plateauPulse(u, 0.43, 0.49, 0.60, 0.70);
  const kickLiftY = Math.max(
    0.34 * kick1,
    0.24 * bridge12,
    0.66 * kick2,
    0.50 * bridge23,
    1.04 * kick3,
  );
  const liftY = kickLiftY - 0.075 * prepCrouch - 0.065 * landCrouch;

  // Full 360° spin for Kick 2 (0 -> 2*PI) and another 360° spin for Kick 3 (2*PI -> 4*PI)
  const spin2 = smoothstep01((u - 0.27) / 0.28);
  const spin3 = smoothstep01((u - 0.54) / 0.30);
  const rootYaw = Math.PI * 2 * (spin2 + spin3);

  const pelvisPitch = 0.08 * prepCrouch - 0.14 * kick1 - 0.16 * kick2 - 0.12 * kick3 + 0.08 * landCrouch;
  const thoraxPitch = 0.14 * prepCrouch - 0.22 * kick1 - 0.24 * kick2 - 0.18 * kick3 + 0.12 * landCrouch;
  const thoraxRoll = 0.18 * kick2 - 0.12 * kick1;
  const pelvisTwist = 0.26 * kick1 - 0.30 * kick2;
  const thoraxTwist = -0.34 * kick1 + 0.38 * kick2;

  const armElevL = 1.15 * kick1 + 1.45 * kick2 + 1.85 * kick3;
  const armElevR = 1.05 * kick1 + 1.35 * kick2 + 1.85 * kick3;

  const pelvisPos: Vec3 = [pPelvis[0], pPelvis[1] + liftY, pPelvis[2]];
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos,
    rootYaw,
    pelvisPitch,
    pelvisRoll: thoraxRoll * 0.4,
    pelvisTwist,
    thoraxPitch,
    thoraxRoll,
    thoraxTwist,
    armElevL,
    armElevR,
    armFwdL: 0.65 * kick1 + 0.25 * kick2,
    armFwdR: 0.45 * kick2 - 0.25 * kick1,
  });

  // Legs
  const legFrontHints = new Map<string, Vec3>();

  // Left leg: support crouch/tuck during Kick 1 -> high spinning roundhouse Kick 2 -> wide spread Kick 3
  const tuckL1 = kick1;
  const tuckBend = 0.92 * prepCrouch + 1.05 * landCrouch;
  const flexL = 0.58 * prepCrouch + 0.48 * tuckL1 + 1.28 * kick2 + 0.92 * kick3 + 0.60 * landCrouch;
  const abductL = 0.08 * (prepCrouch + landCrouch) + 1.24 * kick2 + 1.26 * kick3;
  const kneeL = tuckBend + 1.12 * tuckL1 + 0.12 * (kick2 + kick3);
  const turnoutL = 0.52 * (kick2 + kick3);

  // Right leg: high front kick Kick 1 -> tucked chamber Kick 2 -> wide spread Kick 3
  const tuckR2 = kick2;
  const flexR = 0.58 * prepCrouch + 2.08 * kick1 + 0.52 * tuckR2 + 0.92 * kick3 + 0.60 * landCrouch;
  const abductR = 0.08 * (prepCrouch + landCrouch) + 0.30 * kick1 + 0.28 * tuckR2 + 1.26 * kick3;
  const kneeR = tuckBend + 0.10 * kick1 + 1.20 * tuckR2 + 0.12 * kick3;
  const turnoutR = 0.20 * kick1 + 0.58 * kick3;

  solveArticulatedLeg(cache, outJoints, legFrontHints, 'L', {
    flexFwdRad: flexL,
    abductOutRad: abductL,
    kneeBendRad: kneeL,
    rootYaw: torso.pelvisYaw,
    turnoutRad: turnoutL,
  });
  solveArticulatedLeg(cache, outJoints, legFrontHints, 'R', {
    flexFwdRad: flexR,
    abductOutRad: abductR,
    kneeBendRad: kneeR,
    rootYaw: torso.pelvisYaw,
    turnoutRad: turnoutR,
  });

  // Arms: martial guard on Kick 1 & 2, dynamic wide spread during double spin kick 3
  const armFrontHints = new Map<string, Vec3>();
  solveArticulatedArm(cache, outJoints, armFrontHints, 'L', {
    flexFwdRad: 0.95 * kick1 + 0.45 * kick2 + 0.35 * kick3 + 0.35 * (prepCrouch + landCrouch),
    abductOutRad: 0.35 * kick1 + 1.10 * kick2 + 1.48 * kick3,
    elbowFlexRad: 1.55 * (1 - 0.68 * kick3) + 0.35 * kick3,
    yaw: torso.thoraxYaw,
  });
  solveArticulatedArm(cache, outJoints, armFrontHints, 'R', {
    flexFwdRad: -0.30 * kick1 + 0.85 * kick2 + 0.35 * kick3 + 0.35 * (prepCrouch + landCrouch),
    abductOutRad: 0.85 * kick1 + 0.45 * kick2 + 1.48 * kick3,
    elbowFlexRad: 1.35 * (1 - 0.68 * kick3) + 0.35 * kick3,
    yaw: torso.thoraxYaw,
  });

  return finalizeBoneMatrices(
    cache,
    outJoints,
    armFrontHints,
    legFrontHints,
    torso.thoraxYaw,
    torso.pelvisYaw,
  );
}
