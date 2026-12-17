/*
 * Purpose: Types and metadata contracts for procedural skeletal animations.
 * Inputs: None; pure TypeScript types.
 * Outputs: AnimationId, AnimationMeta, RigPoseResult, RunRigCache.
 * To add a new animation file, register its id here and export it from animations/index.ts.
 */
import type { SkeletonBone, SkeletonJoint, Vec3 } from '../types';

export type AnimationId =
  | 'static'
  | 'run'
  | 'walk'
  | 'shoulderFlex'
  | 'armFlex'
  | 'armRaise'
  | 'tripleSpinKick'
  | 'aerialSplitJump'
  | 'airSplitDescent';

export interface AnimationMeta {
  id: AnimationId;
  label: string;
  description: string;
  /** Base phase speed in radians/second at 1.0x speed slider. */
  basePhaseSpeed: number;
  /** Whether RunnerViewport moves the character along the oval ground track. */
  ovalLocomotion: boolean;
  /** Optional angular speed along the oval track (rad/s at 1.0x speed). Defaults to 0.22. */
  ovalSpeed?: number;
  /** Whether default framing should accommodate high aerial jumps above ground. */
  aerialFraming: boolean;
}

export interface RigPoseResult {
  jointPositions: Map<string, Vec3>;
  /** 4x4 column-major skinning matrix (anim * restInv) per bone index */
  boneSkinMatrices: Float32Array;
  /** World center position per bone index */
  boneCenters: Float32Array;
  /** Per-bone world orientation basis (3x3) for limb acceleration */
  boneUpDirs: Float32Array;
}

export interface RunRigCache {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  restJointMap: Map<string, Vec3>;
  restInvMatrices: Float32Array;
  thighLen: number;
  shinLen: number;
  upperArmLen: number;
  forearmLen: number;
  clavicleLen: number;
  scapulaLen: number;
}
