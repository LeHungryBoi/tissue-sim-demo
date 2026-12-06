/*
 * Purpose: Evaluates investing-fascia stiffness, aponeurotic tract info, and fascia SDF.
 * Inputs: World point Vec3, muscle SDF proxies, osteology proxies, bones/joints.
 * Outputs: FasciaTractInfo (stiffness, tract, compartmentId) and fascia SDF distance.
 * To change fascia mesh topology, edit fascia.ts; this file owns only the field rules.
 */
import { clamp } from './math';
import { evaluateMuscleProxiesSDF, type MuscleSDFProxy } from './muscleSdf';
import { evaluateOsteologySDF } from './skeleton';
import { getHipCreaseY } from './skinZoneRules';
import type { OsteologyProxy, SkeletonBone, SkeletonJoint, Vec3 } from './types';

export interface FasciaTractInfo {
  stiffness: number;
  tractStrength: number;
  tract: string;
  compartmentId: number;
}

/**
 * Evaluates investing fascia stiffness, aponeurotic tract strength, and osteofascial compartment ID.
 * High-stiffness tracts (iliotibial band, linea alba, thoracolumbar fascia, pectoral/crural sheets)
 * resist transverse shear and preserve anatomical sulci/contours without restricting soft adipose regions.
 */
export function evaluateFasciaTractInfo(
  p: Vec3,
  branchId?: string,
): FasciaTractInfo {
  const x = p[0];
  const absX = Math.abs(x);
  const y = p[1];
  const z = p[2];

  let compartmentId = 0;
  if (branchId === 'skin_arm_L') {
    compartmentId = y > 1.09 ? 1 : 3;
  } else if (branchId === 'skin_arm_R') {
    compartmentId = y > 1.09 ? 2 : 4;
  } else if (branchId === 'skin_leg_L') {
    compartmentId = y > 0.47 ? 5 : 7;
  } else if (branchId === 'skin_leg_R') {
    compartmentId = y > 0.47 ? 6 : 8;
  } else if (absX > 0.215 && y >= 0.80 && y <= 1.38) {
    compartmentId = x >= 0 ? (y > 1.09 ? 1 : 3) : (y > 1.09 ? 2 : 4);
  } else if (y < getHipCreaseY(p) - 0.02) {
    compartmentId = x >= 0 ? (y > 0.47 ? 5 : 7) : (y > 0.47 ? 6 : 8);
  }

  let bestTract = 'investing_fascia';
  let bestStrength = 0.08;

  // 1. Iliotibial tract (IT band) / lateral fascia lata
  if (y >= 0.46 && y <= 0.91 && absX >= 0.105 && Math.abs(z) <= 0.07) {
    const latBand = Math.exp(-Math.pow((z + 0.01) / 0.042, 2)) * clamp((absX - 0.10) / 0.045, 0, 1);
    const s = latBand * 0.94;
    if (s > bestStrength) {
      bestStrength = s;
      bestTract = 'iliotibial_tract';
    }
  }

  // 2. Thoracolumbar fascia & dorsal spinal furrow
  if (y >= 0.88 && y <= 1.25 && z <= -0.025 && absX <= 0.12) {
    const dorsalBand = Math.exp(-Math.pow(absX / 0.075, 2));
    const s = dorsalBand * 0.90;
    if (s > bestStrength) {
      bestStrength = s;
      bestTract = 'thoracolumbar';
    }
  }

  // 3. Linea alba & anterior rectus sheath
  if (y >= 0.88 && y <= 1.34 && z >= 0.025 && absX <= 0.055) {
    const albaBand = Math.exp(-Math.pow(absX / 0.028, 2));
    const s = albaBand * 0.88;
    if (s > bestStrength) {
      bestStrength = s;
      bestTract = 'linea_alba';
    }
  }

  // 4. Sternal & clavipectoral fascia
  if (y >= 1.26 && y <= 1.44 && z >= 0.015 && absX <= 0.15) {
    const sternalBand = Math.exp(-Math.pow(absX / 0.085, 2)) * clamp(1 - Math.abs(y - 1.35) / 0.11, 0, 1);
    const s = sternalBand * 0.84;
    if (s > bestStrength) {
      bestStrength = s;
      bestTract = 'clavipectoral';
    }
  }

  // 5. Iliac crest & inguinal ligament anchorage
  if (y >= 0.84 && y <= 0.96 && absX >= 0.06 && absX <= 0.17) {
    const iliacBand = Math.exp(-Math.pow((y - 0.90) / 0.04, 2));
    const s = iliacBand * 0.82;
    if (s > bestStrength) {
      bestStrength = s;
      bestTract = 'inguinal_iliac';
    }
  }

  // 6. Crural fascia & anterior tibial crest
  if (y >= 0.08 && y <= 0.46 && z >= -0.02) {
    const shinCrest = Math.exp(-Math.pow((absX - 0.082) / 0.032, 2)) * clamp((z + 0.01) / 0.04, 0, 1);
    const s = shinCrest * 0.86;
    if (s > bestStrength) {
      bestStrength = s;
      bestTract = 'crural_tibial';
    }
  }

  // 7. Brachial / antebrachial intermuscular septum
  if (compartmentId >= 1 && compartmentId <= 4) {
    const armSeptum = Math.exp(-Math.pow(z / 0.028, 2)) * 0.58;
    if (armSeptum > bestStrength) {
      bestStrength = armSeptum;
      bestTract = 'brachial_septum';
    }
  }

  const stiffness = clamp(0.30 + bestStrength * 0.65, 0.28, 0.95);
  return {
    stiffness,
    tractStrength: clamp(bestStrength, 0, 1),
    tract: bestTract,
    compartmentId,
  };
}

function smin(a: number, b: number, k: number): number {
  const h = clamp(0.5 + (0.5 * (b - a)) / k, 0, 1);
  return a * h + b * (1 - h) - k * h * (1 - h);
}

/**
 * Evaluates a smooth investing fascia SDF over muscle & osteology proxies.
 * Retained for compatibility with anatomical clearance and physics queries.
 */
export function evaluateFasciaSDF(
  p: Vec3,
  muscleProxies: MuscleSDFProxy[],
  bones: SkeletonBone[],
  jointMap: Map<string, SkeletonJoint>,
  osteoProxies: readonly OsteologyProxy[],
): number {
  const dMuscle = evaluateMuscleProxiesSDF(p, muscleProxies);
  const dOsteo = evaluateOsteologySDF(p, bones, jointMap, osteoProxies);
  const info = evaluateFasciaTractInfo(p);
  const bridgeRadius = 0.024 + info.tractStrength * 0.022;
  const envelope = smin(dMuscle, dOsteo, bridgeRadius);
  return envelope - 0.0042;
}
