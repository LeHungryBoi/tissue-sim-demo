/*
 * Purpose: Airborne split descent animation:
 *   Starts ALREADY in the air in a full 180° split, then closes legs cleanly while descending to ground.
 * Inputs: RunRigCache, animation phase (radians), active flag.
 * Outputs: RigPoseResult for the current descent phase.
 */
import type { Vec3 } from '../types';
import {
  bellPulse,
  buildArticulatedTorsoAndShoulders,
  evaluateRestPose,
  finalizeBoneMatrices,
  smoothstep01,
  solveArticulatedArm,
  solveArticulatedLeg,
  wrap01,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const AIR_SPLIT_DESCENT_META: AnimationMeta = {
  id: 'airSplitDescent',
  label: 'Air Split Descent',
  description: 'Starts already airborne in a 180° leg split and smoothly closes legs while descending',
  basePhaseSpeed: 2.5,
  ovalLocomotion: false,
  aerialFraming: true,
};

export function evaluateAirSplitDescentPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const u = wrap01(phase / (Math.PI * 2));
  const pPelvis = cache.restJointMap.get('pelvis')!;

  // u=0.00..0.10: Already airborne in full 180° split
  // u=0.10..0.72: Descends toward floor while legs close together monotonically (180° -> 0°)
  // u=0.72..0.85: Landing impact cushion on floor
  // u=0.85..1.00: Smooth upward loop reset back into the airborne split at u=0
  const maxLiftY = 0.94;
  let liftFrac = 1;
  let splitFrac = 1;

  if (u <= 0.10) {
    liftFrac = 1;
    splitFrac = 1;
  } else if (u <= 0.72) {
    const tDown = smoothstep01((u - 0.10) / 0.62);
    // Gravity-like downward curve paired with earlier leg snap-closure before touchdown
    liftFrac = Math.max(0, 1 - Math.pow(tDown, 1.28));
    splitFrac = Math.max(0, 1 - smoothstep01((u - 0.10) / 0.56));
  } else if (u <= 0.85) {
    liftFrac = 0;
    splitFrac = 0;
  } else {
    const tLoopReset = smoothstep01((u - 0.85) / 0.15);
    liftFrac = Math.pow(tLoopReset, 0.82);
    splitFrac = smoothstep01((u - 0.87) / 0.13);
  }

  const landCushion = bellPulse(u, 0.69, 0.78, 0.87);
  const prepKickoff = bellPulse(u, 0.83, 0.86, 0.91);
  const liftY = maxLiftY * liftFrac - 0.08 * landCushion - 0.04 * prepKickoff;

  const pelvisPitch = -0.06 * splitFrac + 0.10 * landCushion;
  const thoraxPitch = -0.08 * splitFrac + 0.16 * landCushion;
  const armElev = 1.95 * splitFrac;

  const pelvisPos: Vec3 = [pPelvis[0], pPelvis[1] + liftY, pPelvis[2]];
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos,
    rootYaw: 0,
    pelvisPitch,
    thoraxPitch,
    armElevL: armElev,
    armElevR: armElev,
    armFwdL: 0.20 * splitFrac + 0.25 * landCushion,
    armFwdR: 0.20 * splitFrac + 0.25 * landCushion,
  });

  const legFrontHints = new Map<string, Vec3>();
  const abductRad = Math.PI * 0.5 * splitFrac;
  const flexRad = 0.06 * splitFrac + 0.50 * landCushion + 0.30 * prepKickoff;
  const kneeRad = 0.03 * splitFrac + 0.88 * landCushion + 0.52 * prepKickoff;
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
      flexFwdRad: 0.22 * splitFrac + 0.35 * landCushion,
      abductOutRad: 1.95 * splitFrac + 0.22 * landCushion,
      elbowFlexRad: 0.25 * splitFrac + 0.60 * landCushion,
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
