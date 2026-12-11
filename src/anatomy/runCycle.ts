/*
 * Purpose: Backward-compatible barrel re-exporting animation engine symbols from `./animations`.
 * Inputs: None; pure re-export facade.
 * Outputs: Animation types, rig cache builders, and pose evaluators.
 * To add or modify an animation, create or edit its dedicated file under `src/anatomy/animations/`.
 */
export {
  ANIMATION_PRESETS,
  VALID_ANIMATION_IDS,
  createRunRigCache,
  evaluateAerialSplitJumpPose,
  evaluateAirSplitDescentPose,
  evaluateAnimationPose,
  evaluateRestPose,
  evaluateRunPose,
  evaluateStaticAnimationPose,
  evaluateTripleSpinKickPose,
  evaluateWalkPose,
  finalizeBoneMatrices,
  getAnimationMeta,
  makeBasisMatrix4,
  mulMat4,
  rotateX,
  rotateY,
  rotateZ,
  STATIC_POSE_ANIMATION_META,
  WALK_ANIMATION_META,
  type AnimationId,
  type AnimationMeta,
  type RigPoseResult,
  type RunRigCache,
} from './animations';
