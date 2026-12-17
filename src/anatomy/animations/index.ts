/*
 * Purpose: Animation registry and dispatcher; each animation lives in its own sibling file.
 * Inputs: RunRigCache, AnimationId, phase (radians), active flag.
 * Outputs: ANIMATION_PRESETS, getAnimationMeta, evaluateAnimationPose, and math/cache helpers.
 * To add an animation: create `src/anatomy/animations/<name>.ts` and register it in ANIMATION_MAP below.
 */
import { AIR_SPLIT_DESCENT_META, evaluateAirSplitDescentPose } from './airSplitDescent';
import { AERIAL_SPLIT_JUMP_META, evaluateAerialSplitJumpPose } from './aerialSplitJump';
import { ARM_FLEX_META, evaluateArmFlexPose } from './armFlex';
import { ARM_RAISE_META, evaluateArmRaisePose } from './armRaise';
import { RUN_ANIMATION_META, evaluateRunPose } from './run';
import { evaluateShoulderFlexPose, SHOULDER_FLEX_META } from './shoulderFlex';
import { evaluateStaticAnimationPose, STATIC_POSE_ANIMATION_META } from './static';
import { TRIPLE_SPIN_KICK_META, evaluateTripleSpinKickPose } from './tripleSpinKick';
import { WALK_ANIMATION_META, evaluateWalkPose } from './walk';
import type { AnimationId, AnimationMeta, RigPoseResult, RunRigCache } from './types';

export type { AnimationId, AnimationMeta, RigPoseResult, RunRigCache } from './types';
export {
  createRunRigCache,
  evaluateRestPose,
  finalizeBoneMatrices,
  makeBasisMatrix4,
  mulMat4,
  rotateX,
  rotateY,
  rotateZ,
} from './mathHelpers';
export { evaluateStaticAnimationPose, STATIC_POSE_ANIMATION_META } from './static';
export { evaluateRunPose, RUN_ANIMATION_META } from './run';
export { evaluateWalkPose, WALK_ANIMATION_META } from './walk';
export { evaluateShoulderFlexPose, SHOULDER_FLEX_META } from './shoulderFlex';
export { getShoulderFlexMuscleActivation, writeShoulderFlexMuscleActivations } from './shoulderFlex';
export { evaluateArmFlexPose, evaluateArmFlexAngles, ARM_FLEX_META } from './armFlex';
export { evaluateArmRaisePose, evaluateArmRaiseAngles, ARM_RAISE_META } from './armRaise';
export { evaluateTripleSpinKickPose, TRIPLE_SPIN_KICK_META } from './tripleSpinKick';
export { evaluateAerialSplitJumpPose, AERIAL_SPLIT_JUMP_META } from './aerialSplitJump';
export { evaluateAirSplitDescentPose, AIR_SPLIT_DESCENT_META } from './airSplitDescent';

export const ANIMATION_PRESETS: readonly AnimationMeta[] = [
  RUN_ANIMATION_META,
  WALK_ANIMATION_META,
  SHOULDER_FLEX_META,
  ARM_FLEX_META,
  ARM_RAISE_META,
  TRIPLE_SPIN_KICK_META,
  AERIAL_SPLIT_JUMP_META,
  AIR_SPLIT_DESCENT_META,
  STATIC_POSE_ANIMATION_META,
];

const ANIMATION_EVALUATORS: Record<
  AnimationId,
  {
    meta: AnimationMeta;
    evaluate: (cache: RunRigCache, phase: number, active: boolean) => RigPoseResult;
  }
> = {
  static: { meta: STATIC_POSE_ANIMATION_META, evaluate: evaluateStaticAnimationPose },
  run: { meta: RUN_ANIMATION_META, evaluate: evaluateRunPose },
  walk: { meta: WALK_ANIMATION_META, evaluate: evaluateWalkPose },
  shoulderFlex: { meta: SHOULDER_FLEX_META, evaluate: evaluateShoulderFlexPose },
  armFlex: { meta: ARM_FLEX_META, evaluate: evaluateArmFlexPose },
  armRaise: { meta: ARM_RAISE_META, evaluate: evaluateArmRaisePose },
  tripleSpinKick: { meta: TRIPLE_SPIN_KICK_META, evaluate: evaluateTripleSpinKickPose },
  aerialSplitJump: { meta: AERIAL_SPLIT_JUMP_META, evaluate: evaluateAerialSplitJumpPose },
  airSplitDescent: { meta: AIR_SPLIT_DESCENT_META, evaluate: evaluateAirSplitDescentPose },
};

export const VALID_ANIMATION_IDS = new Set<AnimationId>(
  ANIMATION_PRESETS.map((preset) => preset.id),
);

export function getAnimationMeta(animationId: AnimationId = 'run'): AnimationMeta {
  return ANIMATION_EVALUATORS[animationId]?.meta ?? RUN_ANIMATION_META;
}

export function evaluateAnimationPose(
  cache: RunRigCache,
  animationId: AnimationId,
  phase: number,
  active: boolean,
): RigPoseResult {
  const entry = ANIMATION_EVALUATORS[animationId] ?? ANIMATION_EVALUATORS.run;
  return entry.evaluate(cache, phase, active);
}
