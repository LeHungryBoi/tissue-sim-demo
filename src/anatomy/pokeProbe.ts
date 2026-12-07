/*
 * Purpose: Poke/press interaction math: presets, damping ratio, and poke targets.
 * Inputs: FatPhysicsSettings, PokePreset, skeleton bones, pointer ray, run phase.
 * Outputs: DEFAULT_FAT_PHYSICS, ActivePokeInput targets, and damping ratios.
 * To change how poke forces are integrated, edit softBody.ts; not this file.
 */
import { clamp } from './math';
import { mapBodyFatToFactor } from './skeleton';
import type { FatPhysicsSettings, PokePreset, SkeletonBone, Vec3 } from './types';

export const DEFAULT_FAT_PHYSICS: FatPhysicsSettings = {
  softness: 1.4,
  damping: 0.9,
  coupling: 0.80,
  fasciaStiffness: 0.55,
};

/**
 * Maps the UI damping control to the physical damping ratio.
 * At default 0.90, tissue is critically damped (zeta >= 1.05): it stretches under load,
 * resists sharp changes, and restores cleanly to rest without oscillating.
 */
export function computeFatDampingRatio(damping: number, stiffness: number): number {
  return clamp(damping, 0.05, 1.6) * (1.13 + clamp(stiffness, 0, 1) * 0.32);
}

export interface ActivePokeInput {
  active: boolean;
  /** World-space contact center on skin surface */
  worldPos: Vec3;
  /** Unit vector pointing inward into the body */
  dir: Vec3;
  /** World-space center of the visible 3D poke probe tip */
  probePos: Vec3;
  /** Influence radius in meters */
  radius: number;
  /** Target indentation depth in meters */
  depth: number;
}

/**
 * Computes an animated cycle poke target attached to the driving anatomical bone,
 * so pokes work both while standing still and during the full running motion.
 */
export function computeCyclePoke(
  preset: PokePreset,
  phase: number,
  force: number,
  bones: SkeletonBone[],
  boneSkinMatrices: Float32Array,
  bodyFat: number,
): ActivePokeInput | null {
  if (preset === 'none') return null;
  const f = clamp(mapBodyFatToFactor(bodyFat), 0.5, 2.2);

  let boneId = 'b_lumbar';
  let restPos: Vec3 = [0, 1.065, 0.068 + 0.048 * f];
  let restDir: Vec3 = [0, -0.05, -1];
  let radius = 0.082;

  if (preset === 'belly') {
    boneId = 'b_lumbar';
    restPos = [0.0, 1.065, 0.068 + 0.048 * f];
    restDir = [0, -0.06, -1];
    radius = 0.088;
  } else if (preset === 'chest') {
    boneId = 'b_sternum';
    restPos = [0.068, 1.255, 0.095 + 0.032 * f];
    restDir = [-0.14, -0.04, -1];
    radius = 0.074;
  } else if (preset === 'glute') {
    boneId = 'b_pelvisL';
    restPos = [0.088, 0.895, -(0.120 + 0.038 * f)];
    restDir = [-0.08, 0.04, 1];
    radius = 0.084;
  } else if (preset === 'thigh') {
    boneId = 'b_thighL';
    restPos = [0.165 + 0.022 * f, 0.68, 0.008];
    restDir = [-0.95, 0, -0.18];
    radius = 0.074;
  }

  const dLen = Math.hypot(restDir[0], restDir[1], restDir[2]) || 1;
  restDir = [restDir[0] / dLen, restDir[1] / dLen, restDir[2] / dLen];

  let bIdx = bones.findIndex((b) => b.id === boneId);
  if (bIdx < 0) bIdx = 0;
  const mOff = bIdx * 16;

  const wx =
    boneSkinMatrices[mOff + 0] * restPos[0] +
    boneSkinMatrices[mOff + 4] * restPos[1] +
    boneSkinMatrices[mOff + 8] * restPos[2] +
    boneSkinMatrices[mOff + 12];
  const wy =
    boneSkinMatrices[mOff + 1] * restPos[0] +
    boneSkinMatrices[mOff + 5] * restPos[1] +
    boneSkinMatrices[mOff + 9] * restPos[2] +
    boneSkinMatrices[mOff + 13];
  const wz =
    boneSkinMatrices[mOff + 2] * restPos[0] +
    boneSkinMatrices[mOff + 6] * restPos[1] +
    boneSkinMatrices[mOff + 10] * restPos[2] +
    boneSkinMatrices[mOff + 14];

  let dx =
    boneSkinMatrices[mOff + 0] * restDir[0] +
    boneSkinMatrices[mOff + 4] * restDir[1] +
    boneSkinMatrices[mOff + 8] * restDir[2];
  let dy =
    boneSkinMatrices[mOff + 1] * restDir[0] +
    boneSkinMatrices[mOff + 5] * restDir[1] +
    boneSkinMatrices[mOff + 9] * restDir[2];
  let dz =
    boneSkinMatrices[mOff + 2] * restDir[0] +
    boneSkinMatrices[mOff + 6] * restDir[1] +
    boneSkinMatrices[mOff + 10] * restDir[2];
  const wLen = Math.hypot(dx, dy, dz) || 1;
  dx /= wLen;
  dy /= wLen;
  dz /= wLen;

  const rawSin = Math.sin(phase);
  const pulse = rawSin > 0 ? Math.pow(rawSin, 1.15) : 0;
  const depth = clamp(force, 0.015, 0.095) * pulse;
  const probeOffset = depth - 0.022 * (1 - pulse);

  return {
    active: pulse > 0.01,
    worldPos: [wx, wy, wz],
    dir: [dx, dy, dz],
    probePos: [wx + dx * probeOffset, wy + dy * probeOffset, wz + dz * probeOffset],
    radius,
    depth,
  };
}
