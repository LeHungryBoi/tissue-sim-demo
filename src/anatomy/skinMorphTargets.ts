/*
 * Purpose: Multi-stop skin-cage morph target infrastructure across slider regimes
 *          (0%, 10%, 100%, 150%, 200%) for bodyFat & muscleMass.
 * Inputs: Ring IDs, bodyFat, muscleMass.
 * Outputs: applySkinRingMorphTargets, evalHundredSynergyWeight, evalWaistFatFrontDelta, evalWaistMuscleFrontDelta.
 */
import { clamp, computeDefaultDiagRadii, evalProgressBlend } from './math';
import type { SkinRing, Vec3 } from './types';

export interface RingOffsetDelta {
  /** Center offset [dx, dy, dz] in meters (dx is outward +X on left limbs, auto-mirrored for right). */
  center?: readonly [number, number, number];
  /** Additive cardinal radii deltas [dFront, dBack, dSideL, dSideR] in meters. */
  radii?: readonly [number, number, number, number];
  /** Multiplicative diagonal corner adjustments [FL, FR, BL, BR] (delta around 0, e.g. +0.08 => *1.08). */
  diagDelta?: readonly [number, number, number, number];
}

export interface RingMorphKeyframes {
  fatStops?: ReadonlyArray<readonly [number, RingOffsetDelta]>;
  muscleStops?: ReadonlyArray<readonly [number, RingOffsetDelta]>;
  synergyStops?: ReadonlyArray<readonly [number, RingOffsetDelta]>;
}

const ZERO_3: [number, number, number] = [0, 0, 0];
const ZERO_4: [number, number, number, number] = [0, 0, 0, 0];
const ZR: RingOffsetDelta = { radii: [0, 0, 0, 0] };
const ZCR: RingOffsetDelta = { center: [0, 0, 0], radii: [0, 0, 0, 0] };

function evalDeltaChannel(
  progress: number,
  stops: ReadonlyArray<readonly [number, RingOffsetDelta]> | undefined,
  pick: (d: RingOffsetDelta) => readonly number[] | undefined,
  len: number,
  out: number[],
): void {
  if (!stops || stops.length === 0) return;
  let hasAny = false;
  for (let i = 0; i < stops.length; i++) {
    if (pick(stops[i][1])) {
      hasAny = true;
      break;
    }
  }
  if (!hasAny) return;

  const n = stops.length;
  const applyWeighted = (idxA: number, idxB: number, w: number) => {
    const a = pick(stops[idxA][1]);
    const b = pick(stops[idxB][1]);
    for (let k = 0; k < len; k++) {
      const va = a ? a[k] : 0;
      const vb = b ? b[k] : 0;
      out[k] += va + (vb - va) * w;
    }
  };

  if (n === 1 || progress <= stops[0][0]) {
    applyWeighted(0, 0, 0);
    return;
  }
  if (progress >= stops[n - 1][0]) {
    applyWeighted(n - 1, n - 1, 0);
    return;
  }
  for (let i = 0; i < n - 1; i++) {
    const p0 = stops[i][0];
    const p1 = stops[i + 1][0];
    if (progress <= p1) {
      const span = p1 - p0;
      if (span <= 1e-8) {
        applyWeighted(i + 1, i + 1, 0);
        return;
      }
      const t = clamp((progress - p0) / span, 0, 1);
      const s = t * t * (3 - 2 * t);
      applyWeighted(i, i + 1, s);
      return;
    }
  }
}

/**
 * Computes localized (fat ~ 100% AND muscle ~ 100%) synergy weight in [0, 1]
 * that peaks at (1.0, 1.0) and smoothly returns to 0 by baseline (0.10) and high presets (1.45+).
 */
export function evalHundredSynergyWeight(bodyFat: number, muscleMass: number): number {
  const fW = evalProgressBlend(bodyFat, [
    [0.0, 0.0],
    [0.10, 0.0],
    [0.55, 0.45],
    [1.0, 1.0],
    [1.45, 0.0],
    [2.0, 0.0],
  ]);
  const mW = evalProgressBlend(muscleMass, [
    [0.0, 0.0],
    [0.10, 0.0],
    [0.55, 0.45],
    [1.0, 1.0],
    [1.45, 0.0],
    [2.0, 0.0],
  ]);
  return fW * mW;
}

/**
 * Shared progress-blended waist anterior fat radius helper (used by skinPresets and inferAnatomyParams).
 */
export function evalWaistFatFrontDelta(bodyFat: number): number {
  return evalProgressBlend(bodyFat, [
    [0.0, 0.044 * 0.62],
    [0.10, 0.044],
    [1.0, 0.128],
    [1.50, 0.044 * 2.652 + 0.054 * 1.652],
    [2.0, 0.044 * 3.242 + 0.049 * 2.242],
  ]);
}

/**
 * Shared progress-blended waist anterior muscle radius helper (used by skinPresets and inferAnatomyParams).
 */
export function evalWaistMuscleFrontDelta(muscleMass: number): number {
  return evalProgressBlend(muscleMass, [
    [0.0, 0.011 * 0.18],
    [0.10, 0.011],
    [1.0, 0.034],
    [1.50, 0.011 + 0.024 * 1.61],
    [2.0, 0.011 + 0.024 * 2.185],
  ]);
}

/**
 * Per-ring multi-stop morph targets across slider percentages [0.0, 0.10, 1.0, 1.50, 2.0].
 * Zeroed stops leave those slider regimes untouched; 1.0 sculpts the 100% body shape.
 */
export const SKIN_RING_MORPH_TARGETS: Record<string, RingMorphKeyframes> = {
  // ==================== TORSO RINGS ====================
  pelvisFloor: {
    fatStops: [[0.0, ZR], [0.10, ZR], [1.0, { radii: [-0.004, -0.022, -0.003, -0.003] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [0.004, -0.010, 0.005, 0.005] }], [1.50, ZR]],
  },
  hips: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.034, -0.036, -0.006, -0.006], diagDelta: [-0.02, -0.02, 0.02, 0.02] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.002, -0.020, 0.002, 0.002], diagDelta: [0.01, 0.01, 0.03, 0.03] }], [1.50, ZR]],
  },
  lowerBelly: {
    fatStops: [[0.10, ZCR], [1.0, { center: [0, 0.002, -0.002], radii: [-0.042, -0.030, -0.018, -0.018], diagDelta: [0.01, 0.01, 0.02, 0.02] }], [1.50, ZCR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.004, -0.012, -0.008, -0.008], diagDelta: [0.02, 0.02, 0.02, 0.02] }], [1.50, ZR]],
  },
  waist: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.022, -0.034, -0.018, -0.018], diagDelta: [0.02, 0.02, 0.02, 0.02] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.011, -0.014, -0.008, -0.008], diagDelta: [0.03, 0.03, 0.03, 0.03] }], [1.50, ZR]],
  },
  upperWaist: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.012, -0.026, -0.004, -0.004], diagDelta: [0.03, 0.03, 0.02, 0.02] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.006, -0.014, 0.004, 0.004], diagDelta: [0.04, 0.04, 0.03, 0.03] }], [1.50, ZR]],
  },
  chest: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.004, -0.016, 0.006, 0.006], diagDelta: [0.04, 0.04, 0.03, 0.03] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [0.006, -0.008, 0.012, 0.012], diagDelta: [0.06, 0.06, 0.04, 0.04] }], [1.50, ZR]],
    synergyStops: [[0.10, ZR], [1.0, { radii: [0.002, 0.0, 0.004, 0.004], diagDelta: [0.02, 0.02, 0.02, 0.02] }], [1.50, ZR]],
  },
  upperChest: {
    fatStops: [[0.10, ZR], [1.0, { radii: [0.006, 0.004, 0.004, 0.004], diagDelta: [0.04, 0.04, 0.03, 0.03] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [0.010, 0.006, 0.010, 0.010], diagDelta: [0.06, 0.06, 0.04, 0.04] }], [1.50, ZR]],
  },
  shoulders: {
    fatStops: [[0.10, ZCR], [1.0, { center: [0, -0.006, 0], radii: [0.004, 0.004, -0.018, -0.018] }], [1.50, ZCR]],
    muscleStops: [[0.10, ZCR], [1.0, { center: [0, -0.005, 0], radii: [0.006, 0.006, -0.014, -0.014] }], [1.50, ZCR]],
  },
  trapsSlope: {
    fatStops: [[0.10, ZCR], [1.0, { center: [0, -0.006, 0], radii: [0.002, 0.002, -0.022, -0.022] }], [1.50, ZCR]],
    muscleStops: [[0.10, ZCR], [1.0, { center: [0, -0.005, -0.002], radii: [0.002, 0.004, -0.018, -0.018] }], [1.50, ZCR]],
  },
  neckBase: {
    fatStops: [[0.10, ZCR], [1.0, { center: [0, 0.002, 0], radii: [0.002, 0.002, -0.012, -0.012] }], [1.50, ZCR]],
    muscleStops: [[0.10, ZCR], [1.0, { center: [0, 0.002, 0], radii: [0.003, 0.004, -0.010, -0.010] }], [1.50, ZCR]],
  },
  neckCut: {
    fatStops: [[0.10, ZR], [1.0, { radii: [0.0, 0.0, -0.006, -0.006] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [0.0, 0.002, -0.006, -0.006] }], [1.50, ZR]],
  },

  // ==================== ARM RINGS (Left side; auto-mirrored for Right) ====================
  armSocket_L: {
    fatStops: [[0.10, ZCR], [1.0, { center: [0, -0.008, 0], radii: [-0.016, -0.018, -0.010, -0.020] }], [1.50, ZCR]],
    muscleStops: [[0.10, ZCR], [1.0, { center: [0, -0.006, 0], radii: [-0.008, -0.008, -0.004, -0.010] }], [1.50, ZCR]],
  },
  deltoid_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.018, -0.020, -0.008, -0.014] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.006, -0.008, -0.002, -0.002] }], [1.50, ZR]],
  },
  upperArm_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.028, -0.032, -0.010, -0.020] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.014, -0.016, -0.002, -0.007] }], [1.50, ZR]],
  },
  lowerUpperArm_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.013, -0.014, -0.006, -0.006] }], [1.50, { radii: [0.012, 0.014, 0.006, 0.010] }], [2.0, { radii: [0.016, 0.018, 0.008, 0.012] }]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.003, -0.003, -0.001, -0.001] }], [1.50, { radii: [0.006, 0.008, 0.004, 0.006] }], [2.0, { radii: [0.008, 0.010, 0.005, 0.008] }]],
  },
  elbow_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.010, -0.011, -0.009, -0.009] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.005, -0.005, -0.003, -0.003] }], [1.50, ZR]],
  },
  brachioradialis_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.014, -0.016, -0.012, -0.018] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.006, -0.006, -0.004, -0.004] }], [1.50, ZR]],
  },
  forearm_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.014, -0.016, -0.012, -0.016] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.007, -0.007, -0.006, -0.006] }], [1.50, ZR]],
  },
  lowerForearm_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.012, -0.013, -0.011, -0.013] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.005, -0.005, -0.005, -0.005] }], [1.50, ZR]],
  },
  wristCut_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.005, -0.006, -0.005, -0.005] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.002, -0.002, -0.002, -0.002] }], [1.50, ZR]],
  },

  // ==================== LEG RINGS (Left side; radii[2]=medial, radii[3]=lateral) ====================
  hipSocket_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.022, -0.042, 0.002, 0.006] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.002, -0.018, 0.002, 0.006] }], [1.50, ZR]],
  },
  subGlute_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.020, -0.042, 0.0, 0.0] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.006, -0.020, 0.002, 0.004] }], [1.50, ZR]],
  },
  upperThigh_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.016, -0.046, -0.004, -0.002] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.006, -0.020, 0.0, 0.004] }], [1.50, ZR]],
  },
  thigh_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.018, -0.038, -0.004, -0.002] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.008, -0.016, 0.0, 0.004] }], [1.50, ZR]],
  },
  lowerThigh_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.016, -0.030, -0.004, -0.004] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.008, -0.014, -0.002, 0.002] }], [1.50, ZR]],
  },
  knee_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.012, -0.012, 0.002, 0.003] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.002, -0.004, 0.004, 0.005] }], [1.50, ZR]],
  },
  calf_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.016, -0.024, -0.008, -0.010] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [-0.006, -0.008, -0.004, -0.004] }], [1.50, ZR]],
  },
  lowerCalf_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.002, 0.006, -0.002, -0.002] }], [1.50, ZR]],
    muscleStops: [[0.10, ZR], [1.0, { radii: [0.0, 0.004, 0.0, 0.0] }], [1.50, ZR]],
  },
  ankleCut_L: {
    fatStops: [[0.10, ZR], [1.0, { radii: [-0.002, 0.004, -0.002, -0.002] }], [1.50, ZR]],
  },
};

/**
 * Applies multi-stop skin-cage morph targets (`bodyFat`, `muscleMass`, and localized synergy)
 * to a SkinRing, keeping center, 4-way radii, and 8-way diagRadii synchronized.
 */
export function applySkinRingMorphTargets(
  ring: SkinRing,
  bodyFat: number,
  muscleMass: number,
  limbRadiusScale = 1.0,
): SkinRing {
  const kf = SKIN_RING_MORPH_TARGETS[ring.id];
  if (!kf) return ring;

  const bf = clamp(bodyFat, 0, 2.0);
  const mm = clamp(muscleMass, 0, 2.0);
  const syn = evalHundredSynergyWeight(bf, mm);

  const dc: [number, number, number] = [...ZERO_3];
  const dr: [number, number, number, number] = [...ZERO_4];
  const dd: [number, number, number, number] = [...ZERO_4];

  evalDeltaChannel(bf, kf.fatStops, (d) => d.center, 3, dc);
  evalDeltaChannel(mm, kf.muscleStops, (d) => d.center, 3, dc);

  evalDeltaChannel(bf, kf.fatStops, (d) => d.radii, 4, dr);
  evalDeltaChannel(mm, kf.muscleStops, (d) => d.radii, 4, dr);

  evalDeltaChannel(bf, kf.fatStops, (d) => d.diagDelta, 4, dd);
  evalDeltaChannel(mm, kf.muscleStops, (d) => d.diagDelta, 4, dd);

  if (syn > 1e-4 && kf.synergyStops) {
    const sc: [number, number, number] = [0, 0, 0];
    const sr: [number, number, number, number] = [0, 0, 0, 0];
    const sd: [number, number, number, number] = [0, 0, 0, 0];
    evalDeltaChannel(1.0, kf.synergyStops, (d) => d.center, 3, sc);
    evalDeltaChannel(1.0, kf.synergyStops, (d) => d.radii, 4, sr);
    evalDeltaChannel(1.0, kf.synergyStops, (d) => d.diagDelta, 4, sd);
    for (let k = 0; k < 3; k++) dc[k] += sc[k] * syn;
    for (let k = 0; k < 4; k++) {
      dr[k] += sr[k] * syn;
      dd[k] += sd[k] * syn;
    }
  }

  const nextCenter: Vec3 = [
    ring.center[0] + dc[0],
    ring.center[1] + dc[1],
    ring.center[2] + dc[2],
  ];
  const nextRadii: [number, number, number, number] = [
    Math.max(0.016, ring.radii[0] + dr[0] * limbRadiusScale),
    Math.max(0.016, ring.radii[1] + dr[1] * limbRadiusScale),
    Math.max(0.016, ring.radii[2] + dr[2] * limbRadiusScale),
    Math.max(0.016, ring.radii[3] + dr[3] * limbRadiusScale),
  ];

  const hasDiagDelta =
    Math.abs(dd[0]) > 1e-5 ||
    Math.abs(dd[1]) > 1e-5 ||
    Math.abs(dd[2]) > 1e-5 ||
    Math.abs(dd[3]) > 1e-5;
  let nextDiag = ring.diagRadii;
  if (ring.diagRadii || hasDiagDelta) {
    const basePrev = computeDefaultDiagRadii(ring.radii);
    const baseNext = computeDefaultDiagRadii(nextRadii);
    const prevScale: [number, number, number, number] = ring.diagRadii
      ? [
          ring.diagRadii[0] / Math.max(0.01, basePrev[0]),
          ring.diagRadii[1] / Math.max(0.01, basePrev[1]),
          ring.diagRadii[2] / Math.max(0.01, basePrev[2]),
          ring.diagRadii[3] / Math.max(0.01, basePrev[3]),
        ]
      : [1, 1, 1, 1];
    nextDiag = [
      baseNext[0] * (prevScale[0] + dd[0]),
      baseNext[1] * (prevScale[1] + dd[1]),
      baseNext[2] * (prevScale[2] + dd[2]),
      baseNext[3] * (prevScale[3] + dd[3]),
    ];
  }

  return {
    ...ring,
    center: nextCenter,
    radii: nextRadii,
    ...(nextDiag ? { diagRadii: nextDiag } : {}),
  };
}
