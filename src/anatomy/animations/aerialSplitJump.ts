/*
 * Purpose: Aerial 180-degree straddle split jump:
 *   Crouch launch -> leap off the ground -> full 180° mid-air split -> soft landing.
 * Inputs: RunRigCache, animation phase (radians), active flag.
 * Outputs: RigPoseResult for the current jump phase.
 */
import type { Vec3 } from '../types';
import {
  bellPulse,
  buildArticulatedTorsoAndShoulders,
  evaluateRestPose,
  finalizeBoneMatrices,
  plateauPulse,
  solveArticulatedArm,
  solveArticulatedLeg,
  wrap01,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const AERIAL_SPLIT_JUMP_META: AnimationMeta = {
  id: 'aerialSplitJump',
  label: 'Aerial 180° Split Jump',
  description: 'Explosive jump off the ground into a full 180° mid-air straddle split and landing',
  basePhaseSpeed: 2.7,
  ovalLocomotion: false,
  aerialFraming: true,
};

export function evaluateAerialSplitJumpPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const u = wrap01(phase / (Math.PI * 2));
  const pPelvis = cache.restJointMap.get('pelvis')!;

  const prep = bellPulse(u, 0.0, 0.085, 0.18);
  const land = bellPulse(u, 0.80, 0.90, 0.99);

  // Flight arc u in [0.16, 0.84], peak lift ~0.92m above ground
  let flightArc = 0;
  if (u > 0.16 && u < 0.84) {
    const tAir = (u - 0.16) / 0.68;
    flightArc = Math.pow(Math.sin(tAir * Math.PI), 0.78);
  }
  const liftY = 0.92 * flightArc - 0.13 * prep - 0.10 * land;

  // Full 180° bilateral split (PI/2 = 90° abduction per leg) held crisply at aerial apex
  const splitFrac = plateauPulse(u, 0.21, 0.37, 0.63, 0.79);
  const crouchKnee = 1.05 * prep + 0.92 * land;
  const crouchHip = 0.64 * prep + 0.56 * land;

  const pelvisPitch = 0.12 * prep - 0.06 * splitFrac + 0.10 * land;
  const thoraxPitch = 0.20 * prep - 0.08 * splitFrac + 0.16 * land;
  const armElev = 2.30 * splitFrac;

  const pelvisPos: Vec3 = [pPelvis[0], pPelvis[1] + liftY, pPelvis[2]];
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos,
    rootYaw: 0,
    pelvisPitch,
    thoraxPitch,
    armElevL: armElev,
    armElevR: armElev,
    armFwdL: -0.45 * prep + 0.25 * splitFrac,
    armFwdR: -0.45 * prep + 0.25 * splitFrac,
  });

  const legFrontHints = new Map<string, Vec3>();
  const abductRad = Math.PI * 0.5 * splitFrac + 0.06 * (prep + land);
  const flexRad = crouchHip + 0.06 * splitFrac;
  const kneeRad = crouchKnee + 0.03 * splitFrac;
  const turnoutRad = 0.56 * splitFrac;

  for (const side of ['L', 'R'] as const) {
    solveArticulatedLeg(cache, outJoints, legFrontHints, side, {
      flexFwdRad: flexRad,
      abductOutRad: abductRad,
      kneeBendRad: kneeRad,
      rootYaw: torso.pelvisYaw,
      turnoutRad,
    });
  }

  const armFrontHints = new Map<string, Vec3>();
  for (const side of ['L', 'R'] as const) {
    solveArticulatedArm(cache, outJoints, armFrontHints, side, {
      flexFwdRad: -0.45 * prep + 0.24 * splitFrac + 0.32 * land,
      abductOutRad: 0.18 * (prep + land) + 2.38 * splitFrac,
      elbowFlexRad: 0.24 * splitFrac + 0.65 * (prep + land),
      yaw: torso.thoraxYaw,
    });
  }

  return finalizeBoneMatrices(
    cache,
    outJoints,
    armFrontHints,
    legFrontHints,
    torso.thoraxYaw,
    torso.pelvisYaw,
  );
}
