/*
 * Purpose: Neutral A-pose rest stance preset for explicit selection inside the animation menu.
 * Inputs: RunRigCache, animation phase (unused), active flag (unused).
 * Outputs: Rest-pose RigPoseResult and STATIC_POSE_ANIMATION_META.
 */
import { evaluateRestPose } from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const STATIC_POSE_ANIMATION_META: AnimationMeta = {
  id: 'static',
  label: 'Static Pose',
  description: 'Neutral A-pose rest stance without animation playback or locomotion',
  basePhaseSpeed: 0,
  ovalLocomotion: false,
  aerialFraming: false,
};

export function evaluateStaticAnimationPose(
  cache: RunRigCache,
  _phase: number,
  _active: boolean,
): RigPoseResult {
  return evaluateRestPose(cache);
}
