/*
 * Purpose: Single source of truth for the NeDO fat-cage solver's user-tunable parameters.
 * Inputs: Partial or persisted NedoPhysicsSettings values, cage fat-depth fields.
 * Outputs: DEFAULT_NEDO_PHYSICS, calibrated slider ranges, a clamped normalizer and the
 *          depth-adaptive per-vertex tether frequency that keeps NeDO lag/rebound matched to XPBD.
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
 * `tetherOmega` is the base anchor-spring frequency (tNorm ~0.2); `computeNedoTetherOmega`
 * tightens shallow limb fat and loosens deep outer fat per cage vertex, so the base span sits
 * well below the raw per-vertex frequency. `tetherZeta` is capped because the spring damper
 * acts as a drag that adds tracking lag under fast motion rather than only killing rebound.
 */
export const NEDO_PHYSICS_RANGES: Record<NedoPhysicsField, NedoPhysicsRange> = {
  stiffnessKPa: { min: 5, max: 30, step: 1 },
  dampingRate: { min: 0, max: 2, step: 0.05 },
  poissonRatio: { min: 0.2, max: 0.46, step: 0.01 },
  tetherOmega: { min: 10, max: 90, step: 1 },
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
  tetherOmega: 36,
  tetherZeta: 0.18,
  maxDisplacementM: 0.1,
};

/**
 * XPBD compliance grows with local fat depth (`0.18 + depthSwing * tNorm`, tNorm 0..1 measured
 * outward from the muscle wall), so thin limb fat sits tight on the muscle while thick chest /
 * glute fat sways. NeDO can only tether cage vertices to rigid bone anchors, so the same shape
 * is reproduced in two factors:
 *   - body-level: mean cage depth (0/0 ~0.06 -> x3.2, 100/100 ~0.20 -> x1.03, 200/200 ~0.40 -> x1.56)
 *     keeps thin-fat bodies from over-swinging and thick-fat bodies from saturating the clamp.
 *   - local-level: shallow fat (tNorm < 0.24) is tightened up to x3.2 so inner torso and limb fat
 *     track the skeleton; deep fat follows the inverse sqrt of XPBD's compliance weight
 *     (x1 at tNorm 0.24 -> x0.39 at tNorm 1), so thick chest/glute fat carries the visible swing.
 */
const NEDO_DEPTH_REF = 0.2;
const NEDO_MAX_TETHER_OMEGA = 190;

export function computeNedoBodyTetherScale(meanDepthT: number): number {
  if (!Number.isFinite(meanDepthT) || meanDepthT <= 0) return 1;
  if (meanDepthT <= NEDO_DEPTH_REF) {
    return clamp(1 + 16 * (NEDO_DEPTH_REF - meanDepthT), 1, 3.3);
  }
  return 1 + 2.8 * (meanDepthT - NEDO_DEPTH_REF);
}

/** Effective anchor-spring angular frequency (rad/s) for one cage vertex at `localDepthT`. */
export function computeNedoTetherOmega(
  baseOmega: number,
  meanDepthT: number,
  localDepthT: number,
): number {
  const body = computeNedoBodyTetherScale(meanDepthT);
  // Inverse square root of XPBD's per-voxel compliance/omega^2 weight, normalized at tNorm 0.2:
  // shallow fat is tighter, deep outer fat progressively looser (t=0.2 x1, 0.6 x0.59, 1.0 x0.39).
  const t = clamp(localDepthT, 0, 1);
  const xpbdWeight = (0.18 + 1.25 * t) / ((1 - 0.34 * t) * (1 - 0.34 * t));
  const deepFat = Math.sqrt(Math.max(0.005, 0.495 / xpbdWeight));
  const shallowTighten = 1 + 16 * (0.24 - t);
  const local = clamp(Math.max(deepFat, shallowTighten), 0.35, 3.2);
  return Math.min(NEDO_MAX_TETHER_OMEGA, baseOmega * body * local);
}

/**
 * XPBD caps each voxel's swing by its own fat thickness (`rawCap = 6mm + 0.78 * muscleDist`,
 * i.e. ~9 + 86*tNorm mm), which is why thin arm/leg fat barely lags while thick chest/glute fat
 * reaches ~70 mm. NeDO inherits the same shape as a per-vertex readback clamp fraction of
 * `maxDisplacementM` (the user-facing cap now applies to the thickest fat): tNorm 0.06 -> x0.16,
 * 0.2 -> x0.28, 0.4 -> x0.45, 1.0 -> x0.96.
 */
export function computeNedoLocalDispCap(maxDisplacementM: number, localDepthT: number): number {
  const frac = clamp(0.11 + 0.85 * localDepthT, 0.12, 1);
  return maxDisplacementM * frac;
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
