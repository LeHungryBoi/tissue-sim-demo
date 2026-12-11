/*
 * Purpose: Multi-stop generative torso mound parameters (glutes, pectorals, abdominal barrel,
 *          and fascial crease depths) across slider percentages [0%, 10%, 100%, 150%, 200%].
 * Inputs: bodyFat, muscleMass, f, fatExtra, musShift, hipY, SkeletonFrameParams, getSliceCenterZ.
 * Outputs: EnvelopeMoundParams consumed by skinEnvelope.ts.
 */
import { evalProgressBlend } from './math';
import type { SkeletonFrameParams } from './skeleton';
import { evalHundredSynergyWeight } from './skinMorphTargets';

export interface EnvelopeMoundParams {
  gluteX: number;
  gluteY: number;
  gluteRx: number;
  gluteRy: number;
  gluteRz: number;
  gluteCenterZ: number;
  kGluteTorso: number;
  cleftHalfW: number;
  cleftDepth: number;
  spineHalfW: number;
  spineDepth: number;
  infraGluteY: number;
  infraGluteHalfH: number;
  infraGluteDepth: number;
  chestX: number;
  chestY: number;
  chestRx: number;
  chestRy: number;
  chestRz: number;
  chestCenterZ: number;
  kChestTorso: number;
  sternalHalfW: number;
  sternalDepth: number;
  infraPecY: number;
  infraPecHalfH: number;
  infraPecDepth: number;
  highBellyWeight: number;
  bellyY: number;
  bellyRx: number;
  bellyRy: number;
  bellyRz: number;
  bellyCenterZ: number;
}

/**
 * Evaluates multi-stop generative torso mounds (pectorals, glutes, abdominal barrel, and folds)
 * across 0% -> 10% -> 100% -> 150% -> 200% so 100% athletic-heavy proportions stay cohesive.
 */
export function evalEnvelopeShapeParams(
  bodyFat: number,
  muscleMass: number,
  f: number,
  fatExtra: number,
  musShift: number,
  hipY: number,
  sf: Pick<SkeletonFrameParams, 'ribScaleX' | 'ribScaleZ' | 'pelvisScaleX'>,
  getSliceCenterZ: (y: number) => number,
): EnvelopeMoundParams {
  const syn = evalHundredSynergyWeight(bodyFat, muscleMass);

  // Glute lobes: compact anatomical height ending crisply at the subgluteal fold (~0.81m),
  // protruding behind the 100% hips ring (-0.156m) to ~ -0.166m with smooth lumbar transition.
  const gluteX = 0.068 + (sf.pelvisScaleX - 1.0) * 0.028 + Math.min(fatExtra, 2.2) * 0.016;
  const gluteY =
    hipY +
    0.036 -
    Math.min(fatExtra, 2.4) * 0.003 +
    evalProgressBlend(bodyFat, [
      [0.10, 0],
      [1.0, -0.002],
      [1.50, 0],
    ]) +
    evalProgressBlend(muscleMass, [
      [0.10, 0],
      [1.0, 0.002],
      [1.50, 0],
    ]);
  const gluteRx =
    0.066 +
    (sf.pelvisScaleX - 1.0) * 0.024 +
    0.010 * f +
    fatExtra * 0.016 +
    musShift * 0.010 +
    evalProgressBlend(muscleMass, [
      [0.10, 0],
      [1.0, 0.012],
      [1.50, 0],
    ]);
  const gluteRy =
    0.098 +
    0.006 * f +
    fatExtra * 0.005 +
    musShift * 0.004 +
    evalProgressBlend(bodyFat, [
      [0.10, 0],
      [1.0, 0.011],
      [1.50, 0.008],
    ]) +
    evalProgressBlend(muscleMass, [
      [0.10, 0],
      [1.0, 0.006],
      [1.50, 0.006],
    ]);
  const gluteRz =
    0.052 +
    0.008 * f +
    fatExtra * 0.012 +
    musShift * 0.009 +
    evalProgressBlend(bodyFat, [
      [0.10, 0],
      [1.0, -0.005],
      [1.50, 0],
    ]);
  const gluteCenterZ =
    getSliceCenterZ(gluteY) -
    (0.028 +
      0.008 * f +
      fatExtra * 0.010 +
      musShift * 0.006 +
      evalProgressBlend(bodyFat, [
        [0.10, 0],
        [1.0, -0.002],
        [1.50, 0],
      ]));
  const kGluteTorso =
    0.038 +
    Math.min(fatExtra, 2.2) * 0.016 +
    evalProgressBlend(Math.max(bodyFat, muscleMass), [
      [0.10, 0],
      [1.0, 0.016],
      [1.50, 0],
    ]);

  const cleftHalfW = 0.017 + Math.min(fatExtra, 2.2) * 0.0045;
  const cleftDepth = 0.015 + 0.0035 * Math.max(0, f - 0.62) + Math.min(fatExtra, 2.2) * 0.0045;
  const spineHalfW = 0.032 + Math.min(fatExtra, 2.2) * 0.008;
  const spineDepth = 0.0065 + Math.min(fatExtra, 2.2) * 0.0035;
  const infraGluteY = gluteY - gluteRy * 0.86;
  const infraGluteHalfH = 0.018 + Math.min(fatExtra, 2.2) * 0.005;
  const infraGluteDepth =
    0.0028 +
    Math.min(fatExtra, 2.2) * 0.0022 +
    evalProgressBlend(bodyFat, [
      [0.10, 0],
      [1.0, -0.0018],
      [1.50, 0],
    ]);

  // Bilateral pectoral mounds: broad, athletic plate-like pecs integrated smoothly onto the upper ribcage
  const chestFatWeight = evalProgressBlend(bodyFat, [
    [0.0, 0.0],
    [0.10, 0.18],
    [0.65, 0.62],
    [1.0, 1.12],
    [1.50, 1.48],
    [2.0, 1.95],
  ]);
  const chestMusWeight = evalProgressBlend(muscleMass, [
    [0.0, 0.0],
    [0.10, 0.12],
    [1.0, 0.92],
    [1.50, 0.92],
    [2.0, 1.24],
  ]);
  const chestX =
    0.076 * sf.ribScaleX +
    evalProgressBlend(bodyFat, [
      [0.0, 0.0],
      [0.10, 0.004],
      [1.0, 0.025],
      [1.50, 0.042],
      [2.0, 0.056],
    ]) +
    musShift * 0.009;
  const chestY =
    1.244 -
    evalProgressBlend(bodyFat, [
      [0.0, 0.0],
      [0.10, 0.0],
      [1.0, -0.004],
      [1.50, 0.013],
      [2.0, 0.018],
    ]) +
    evalProgressBlend(muscleMass, [
      [0.10, 0],
      [1.0, 0.006],
      [1.50, 0],
    ]);
  const chestRx = 0.050 * sf.ribScaleX + chestFatWeight * 0.035 + chestMusWeight * 0.022;
  const chestRy = 0.048 + chestFatWeight * 0.027 + chestMusWeight * 0.019;
  const chestRz =
    0.034 +
    chestFatWeight * 0.036 +
    chestMusWeight * 0.026 +
    evalProgressBlend(bodyFat, [
      [0.10, 0],
      [1.0, 0.008],
      [1.50, 0],
    ]) +
    syn * 0.004;
  const chestCenterZ =
    getSliceCenterZ(chestY) +
    0.044 * sf.ribScaleZ +
    chestFatWeight * 0.022 +
    chestMusWeight * 0.020 +
    evalProgressBlend(bodyFat, [
      [0.10, 0],
      [1.0, 0.012],
      [1.50, 0],
    ]) +
    syn * 0.005;
  const kChestTorso = 0.020 + Math.min(fatExtra, 2.0) * 0.013 + syn * 0.012;

  const sternalHalfW = 0.032 + Math.min(fatExtra, 2.2) * 0.010;
  const sternalDepth =
    evalProgressBlend(bodyFat, [
      [0.0, 0.002],
      [0.10, 0.004],
      [1.0, 0.0075],
      [1.50, 0.008],
      [2.0, 0.007],
    ]) +
    chestMusWeight * 0.0045;
  const infraPecY = chestY - chestRy * 0.78;
  const infraPecHalfH = 0.026 + Math.min(fatExtra, 2.2) * 0.010;
  const infraPecDepth =
    evalProgressBlend(bodyFat, [
      [0.0, 0.0],
      [0.10, 0.002],
      [1.0, 0.0052],
      [1.50, 0.0045],
      [2.0, 0.0030],
    ]) +
    evalProgressBlend(muscleMass, [
      [0.10, 0],
      [1.0, 0.0025],
      [1.50, 0],
    ]);

  // Abdominal barrel: reserve overhanging low barrel for 125%..200% extreme fat; keep 100% firm & convex
  const highBellyWeight = evalProgressBlend(bodyFat, [
    [0.0, 0.0],
    [1.0, 0.0],
    [1.25, 0.32],
    [1.50, 0.72],
    [2.0, 1.0],
  ]);
  const bellyY = 1.050;
  const bellyRx = 0.148 * sf.pelvisScaleX + highBellyWeight * 0.062;
  const bellyRy = 0.138 + highBellyWeight * 0.070;
  const bellyRz = 0.056 + highBellyWeight * 0.022;
  const bellyCenterZ = getSliceCenterZ(bellyY) + 0.036 + highBellyWeight * 0.018;

  return {
    gluteX,
    gluteY,
    gluteRx,
    gluteRy,
    gluteRz,
    gluteCenterZ,
    kGluteTorso,
    cleftHalfW,
    cleftDepth,
    spineHalfW,
    spineDepth,
    infraGluteY,
    infraGluteHalfH,
    infraGluteDepth,
    chestX,
    chestY,
    chestRx,
    chestRy,
    chestRz,
    chestCenterZ,
    kChestTorso,
    sternalHalfW,
    sternalDepth,
    infraPecY,
    infraPecHalfH,
    infraPecDepth,
    highBellyWeight,
    bellyY,
    bellyRx,
    bellyRy,
    bellyRz,
    bellyCenterZ,
  };
}
