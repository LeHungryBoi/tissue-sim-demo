/*
 * Purpose: Single source of truth for the NeDO fat-cage solver's user-tunable parameters.
 * Inputs: Partial or persisted NedoPhysicsSettings values.
 * Outputs: DEFAULT_NEDO_PHYSICS, calibrated slider ranges, and a clamped normalizer.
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
 * Safe calibrated slider spans verified against the live WebGPU body on 0/0, 100/100 and 200/200.
 * Upper stiffness/poisson and lower tether frequency are capped where the sparse 0/0 cage starts
 * saturating the displacement clamp; tether damping is capped where viscous anchor lag grows large.
 */
export const NEDO_PHYSICS_RANGES: Record<NedoPhysicsField, NedoPhysicsRange> = {
  stiffnessKPa: { min: 5, max: 30, step: 1 },
  dampingRate: { min: 0, max: 4, step: 0.05 },
  poissonRatio: { min: 0.2, max: 0.46, step: 0.01 },
  tetherOmega: { min: 90, max: 240, step: 5 },
  tetherZeta: { min: 0, max: 0.4, step: 0.02 },
  maxDisplacementM: { min: 0.02, max: 0.15, step: 0.005 },
};

/** Calibrated defaults, matching the pre-tuning hardcoded backend values (youngModulus 20 kPa). */
export const DEFAULT_NEDO_PHYSICS: NedoPhysicsSettings = {
  stiffnessKPa: 20,
  dampingRate: 1.1,
  poissonRatio: 0.44,
  tetherOmega: 120,
  tetherZeta: 0,
  maxDisplacementM: 0.1,
};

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
