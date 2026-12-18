/*
 * Purpose: Single source of truth for the NeDO fat-cage solver's user-tunable parameters.
 * Inputs: Partial or persisted NedoPhysicsSettings values, cage mean fat depth.
 * Outputs: DEFAULT_NEDO_PHYSICS, calibrated slider ranges, a clamped normalizer and the
 *          depth-adaptive tether scale that keeps NeDO lag/rebound matched to XPBD.
 * To change NeDO GPU stepping/readback, edit scene/nedoFatBackend.ts; this module is pure data.
 */
import { clamp } from './math';
import type { NedoPhysicsSettings } from './types';

export interface NedoPhysicsRange {
  min: number;
  max: number;
  step: number;
}

export type NedoPhysicsField = keyof NedoPhysicsSettings;

/**
 * Safe slider spans verified against the live WebGPU body on 0/0, 100/100 and 200/200.
 * `tetherOmega` is the base anchor-spring frequency for the thickest fat layer; thinner layers
 * are automatically tightened by `computeNedoDepthTetherScale`, so the usable base span sits
 * well below the raw per-vertex frequency. `tetherZeta` is capped because the spring damper
 * acts as a drag that adds tracking lag under fast motion rather than only killing rebound.
 */
export const NEDO_PHYSICS_RANGES: Record<NedoPhysicsField, NedoPhysicsRange> = {
  stiffnessKPa: { min: 5, max: 30, step: 1 },
  dampingRate: { min: 0, max: 2, step: 0.05 },
  poissonRatio: { min: 0.2, max: 0.46, step: 0.01 },
  tetherOmega: { min: 25, max: 90, step: 1 },
  tetherZeta: { min: 0, max: 0.4, step: 0.02 },
  maxDisplacementM: { min: 0.02, max: 0.15, step: 0.005 },
};

/**
 * Calibrated defaults. The anchor tether is the fat layer's main "jiggle spring": XPBD binds
 * each voxel to its bone anchor with omega ~20–50 rad/s and light damping, giving ~60 mm lag
 * at 100/100 run plus a soft underdamped rebound. A stiff 120 rad/s zero-damping tether left
 * the cage glued to the skeleton (~10 mm lag, no bounce). These values reproduce XPBD's lag
 * amplitude, stride swing and settle ring on the default body; dampingRate stays low because
 * the pretrained NeDO optimizer was trained with zero velocity drag.
 */
export const DEFAULT_NEDO_PHYSICS: NedoPhysicsSettings = {
  stiffnessKPa: 20,
  dampingRate: 0.45,
  poissonRatio: 0.44,
  tetherOmega: 55,
  tetherZeta: 0.18,
  maxDisplacementM: 0.1,
};

/**
 * XPBD compliance grows with local fat depth (`0.18 + depthSwing * tNorm`, tNorm 0..1 measured
 * outward from the muscle wall), so thin layers sit tight on the muscle while thick layers
 * sway. NeDO can only tether cage vertices to rigid bone anchors, so the same gradient is
 * reproduced by tightening the anchor spring for shallow fat: mean tNorm 0.063 (0/0) -> x3.2,
 * 0.198 (100/100) -> x1.03, 0.401 (200/200) -> x1.0. Calibrated so run-animation displacement
 * matches XPBD across body presets.
 */
export function computeNedoDepthTetherScale(meanDepthT: number): number {
  if (!Number.isFinite(meanDepthT) || meanDepthT <= 0) return 1;
  return clamp(1 + 16 * (0.2 - meanDepthT), 1, 3.3);
}

const FIELDS = Object.keys(DEFAULT_NEDO_PHYSICS) as NedoPhysicsField[];

/** Clamps every field to its calibrated span, falling back to defaults for missing/non-finite input. */
export function normalizeNedoPhysics(
  input?: Partial<NedoPhysicsSettings> | null,
): NedoPhysicsSettings {
  const out = { ...DEFAULT_NEDO_PHYSICS };
  if (!input || typeof input !== 'object') return out;
  for (const field of FIELDS) {
    const raw = (input as Partial<NedoPhysicsSettings>)[field];
    if (typeof raw !== 'number' || !Number.isFinite(raw)) continue;
    const range = NEDO_PHYSICS_RANGES[field];
    out[field] = clamp(raw, range.min, range.max);
  }
  return out;
}

/** Resolves optional viewport props (or persisted JSON) into safe NeDO physics settings. */
export function resolveNedoPhysics(
  input?: Partial<NedoPhysicsSettings> | null,
): NedoPhysicsSettings {
  return normalizeNedoPhysics(input);
}
