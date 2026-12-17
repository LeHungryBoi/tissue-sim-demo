/*
 * Purpose: Authors the default skin branch/ring presets for torso, limbs, and head.
 * Inputs: bodyFat and muscleMass percentages (default 0.10).
 * Outputs: SkinBranch[] with SkinRing control points for the skin cage.
 * To change how rings are turned into a cage, edit skinCage.ts; not this file.
 */
import { computeDefaultDiagRadii, evalProgressBlend } from './math';
import {
  computeSkeletonFrameParams,
  getArmAxisOffsetX,
  getLegAxisOffsetX,
  mapBodyFatToFactor,
  mapMuscleMassToDelta,
} from './skeleton';
import {
  applySkinRingMorphTargets,
  evalWaistFatFrontDelta,
  evalWaistMuscleFrontDelta,
} from './skinMorphTargets';
import type { SkinBranch, SkinRing } from './types';

export { evalWaistFatFrontDelta, evalWaistMuscleFrontDelta };

function mirrorRings(rings: SkinRing[]): SkinRing[] {
  return rings.map((r) => ({
    ...r,
    id: r.id.replace('_L', '_R'),
    label: r.label.replace('Left', 'Right'),
    center: [-r.center[0], r.center[1], r.center[2]],
    axis: [-r.axis[0], r.axis[1], r.axis[2]],
    frontRef: [-r.frontRef[0], r.frontRef[1], r.frontRef[2]],
    radii: [r.radii[0], r.radii[1], r.radii[3], r.radii[2]],
    ...(r.diagRadii
      ? {
          diagRadii: [
            r.diagRadii[1],
            r.diagRadii[0],
            r.diagRadii[3],
            r.diagRadii[2],
          ] as [number, number, number, number],
        }
      : {}),
  }));
}

function withDiagRing(
  ring: SkinRing,
  diagScale: [number, number, number, number] = [1, 1, 1, 1],
): SkinRing {
  const base = computeDefaultDiagRadii(ring.radii);
  return {
    ...ring,
    diagRadii: [
      base[0] * diagScale[0],
      base[1] * diagScale[1],
      base[2] * diagScale[2],
      base[3] * diagScale[3],
    ],
  };
}

// Multi-stop waist front deltas are defined in skinMorphTargets.ts and re-exported above.

/**
 * Anatomically proportioned outer skin envelope rings calibrated to Z-Anatomy at 0%
 * and artistically generalized via progress-blended scaling up to 200% bodyFat & muscleMass.
 */
export function createDefaultSkinBranches(
  bodyFat = 0.10,
  muscleMass = 0.10,
  skeletonScale = 1.0,
  fatRounding = 0.85,
): SkinBranch[] {
  const bf = Math.min(2.0, Math.max(0.0, bodyFat));
  const f = mapBodyFatToFactor(bf);
  const mDelta = mapMuscleMassToDelta(muscleMass);
  const frame = computeSkeletonFrameParams(bf, muscleMass, skeletonScale);

  const fatExtra = frame.fatExtra;
  const musShift = frame.musShift;
  const fatCover = Math.min(1, Math.max(0, (bf - 0.10) / 0.55));
  const roundWeight = fatCover * Math.min(1, Math.max(0, fatRounding));
  // As adipose tissue increases, fat rounds over sharp muscular shelves without losing baseline girth
  const mRelief = 1.0 - roundWeight * 0.72;
  // Use mBase (<= 1.0) for 0%->10% slimming only; above 10% use tight musShift so skinEnvelope wraps
  // the real 219 scaled muscles 1:1 instead of double-counting into an empty outer air balloon.
  const mBase = Math.min(1.0, mDelta);
  const frameDelta = frame.skeletonScale - 1.0;
  const skX = frame.skeletonScale;
  const skZ = 1.0 + frameDelta * 0.52;
  const skLimbR = 1.0 + frameDelta * 0.24;

  // Progress-blended torso adipose distribution for 100% -> 150% -> 200% anatomical shape
  const bellyDropY = evalProgressBlend(bf, [
    [0.0, 0.0],
    [0.10, 0.0],
    [1.0, 0.002],
    [1.50, 0.006],
    [2.0, 0.009],
  ]);
  const bellyFrontAdd = evalProgressBlend(bf, [
    [0.0, 0.040 * 0.62],
    [0.10, 0.040],
    [1.0, 0.040 * 2.062 + 0.056 * 1.062],
    [1.50, 0.040 * 2.652 + 0.052 * 1.652],
    [2.0, 0.040 * 3.242 + 0.048 * 2.242],
  ]);
  const hipFrontAdd = evalProgressBlend(bf, [
    [0.0, 0.056 * 0.0],
    [0.10, 0.0],
    [1.0, 0.056 * 0.88 + 0.014],
    [1.50, 0.056 * 1.36 + 0.024],
    [2.0, 0.056 * 1.76 + 0.032],
  ]);
  const bellySideAdd = evalProgressBlend(bf, [
    [0.0, 0.025 * 0.62],
    [0.10, 0.025],
    [1.0, 0.025 * 2.062 + 0.042 * 1.062],
    [1.50, 0.025 * 2.652 + 0.049 * 1.652],
    [2.0, 0.025 * 3.242 + 0.054 * 2.242],
  ]);
  const waistFrontAdd = evalWaistFatFrontDelta(bf);
  const waistMusFrontAdd = evalWaistMuscleFrontDelta(muscleMass);
  const waistSideAdd = evalProgressBlend(bf, [
    [0.0, 0.023 * 0.62],
    [0.10, 0.023],
    [1.0, 0.023 * 2.062 + 0.037 * 1.062],
    [1.50, 0.023 * 2.652 + 0.050 * 1.652],
    [2.0, 0.023 * 3.242 + 0.058 * 2.242],
  ]);
  const upperWaistFrontAdd = evalProgressBlend(bf, [
    [0.0, 0.036 * 0.62],
    [0.10, 0.036],
    [1.0, 0.036 * 2.062 + 0.045 * 1.062],
    [1.50, 0.036 * 2.652 + 0.050 * 1.652],
    [2.0, 0.036 * 3.242 + 0.052 * 2.242],
  ]);
  const upperWaistSideAdd = evalProgressBlend(bf, [
    [0.0, 0.020 * 0.62],
    [0.10, 0.020],
    [1.0, 0.020 * 2.062 + 0.029 * 1.062],
    [1.50, 0.020 * 2.652 + 0.040 * 1.652],
    [2.0, 0.020 * 3.242 + 0.048 * 2.242],
  ]);
  // Restrain midline sternal chest[0]/upperChest[0] so upper chest sweeps broadly into shoulders without puffing higher than clavicle
  const sternumFrontAdd = evalProgressBlend(bf, [
    [0.0, 0.032 * 0.62],
    [0.10, 0.032],
    [1.0, 0.032 * 2.062 + 0.018 * 1.062],
    [1.50, 0.032 * 2.652 + 0.017 * 1.652],
    [2.0, 0.032 * 3.242 + 0.016 * 2.242],
  ]);
  const upperSternumFrontAdd = evalProgressBlend(bf, [
    [0.0, 0.022 * 0.62],
    [0.10, 0.022],
    [1.0, 0.022 * 1.92 + 0.010 * 1.062],
    [1.50, 0.022 * 2.45 + 0.010 * 1.652],
    [2.0, 0.022 * 2.95 + 0.010 * 2.242],
  ]);

  // Progress-blended arm adipose distribution: smooth shoulder-to-elbow taper with balanced medial/lateral profile
  const armHighFatT = evalProgressBlend(bf, [
    [0.0, 0.0],
    [0.10, 0.0],
    [1.0, 0.35],
    [1.50, 0.72],
    [2.0, 1.0],
  ]);
  const armProxFat = fatExtra * (1.0 - armHighFatT * 0.16);
  const armTricepsFat = fatExtra * (1.0 + armHighFatT * 0.15);
  const armElbowFat = fatExtra * (1.0 - armHighFatT * 0.08);
  const armForearmFat = fatExtra * (1.0 - armHighFatT * 0.34);

  const bellyDiagBoost = 1.0 + armHighFatT * 0.09;

  const torso: SkinBranch = {
    id: 'skin_torso',
    label: 'Torso & Neck Envelope',
    side: 'C',
    capStart: true,
    capEnd: true,
    rings: [
      {
        id: 'pelvisFloor',
        label: 'Pelvis Base',
        center: [0, 0.846, -0.012 + fatExtra * 0.004],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.056 + 0.022 * f + 0.006 * mBase + 0.044 * fatExtra + 0.007 * musShift,
          0.066 + 0.020 * f + 0.009 * mBase + 0.028 * fatExtra + 0.009 * musShift,
          0.088 + 0.018 * f + 0.009 * mBase + 0.026 * fatExtra + 0.010 * musShift,
          0.088 + 0.018 * f + 0.009 * mBase + 0.026 * fatExtra + 0.010 * musShift,
        ],
      },
      withDiagRing({
        id: 'hips',
        label: 'Hip & Glutes Ring',
        center: [0, 0.895, -0.012 - fatExtra * 0.001 - musShift * 0.002],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.068 + 0.028 * f + 0.009 * mBase + hipFrontAdd + 0.018 * musShift,
          0.062 + 0.022 * f + 0.013 * mBase + 0.030 * fatExtra + 0.015 * musShift,
          0.116 + 0.019 * f + 0.013 * mBase + 0.028 * fatExtra + 0.014 * musShift,
          0.116 + 0.019 * f + 0.013 * mBase + 0.028 * fatExtra + 0.014 * musShift,
        ],
      }, [bellyDiagBoost, bellyDiagBoost, 1.0, 1.0]),
      withDiagRing({
        id: 'lowerBelly',
        label: 'Lower Abdomen & Iliac Ring',
        center: [0, 0.985 - bellyDropY, 0.002 + fatExtra * 0.008],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.058 + bellyFrontAdd + 0.010 * mBase + (0.010 + 0.012 * mRelief) * musShift,
          0.070 + 0.026 * f + 0.014 * mBase + 0.034 * fatExtra + 0.016 * musShift,
          0.110 + bellySideAdd + 0.012 * mBase + 0.018 * musShift,
          0.110 + bellySideAdd + 0.012 * mBase + 0.018 * musShift,
        ],
      }, [bellyDiagBoost, bellyDiagBoost, 1.0, 1.0]),
      withDiagRing({
        id: 'waist',
        label: 'Waist & Obliques Ring',
        center: [0, 1.065 - bellyDropY * 0.45, 0.006 + fatExtra * 0.005],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.058 + waistFrontAdd + waistMusFrontAdd,
          0.076 + 0.026 * f + 0.015 * mBase + 0.032 * fatExtra + 0.020 * musShift,
          0.102 + waistSideAdd + 0.012 * mBase + 0.022 * musShift,
          0.102 + waistSideAdd + 0.012 * mBase + 0.022 * musShift,
        ],
      }, [1.0 + armHighFatT * 0.07, 1.0 + armHighFatT * 0.06, 1.0, 1.0]),
      withDiagRing({
        id: 'upperWaist',
        label: 'Lower Ribcage Ring',
        center: [0, 1.155, 0.002 + fatExtra * 0.004],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.072 + upperWaistFrontAdd + 0.018 * mBase + (0.007 + 0.011 * mRelief) * musShift,
          0.082 + 0.026 * f + 0.020 * mBase + 0.030 * fatExtra + 0.016 * musShift,
          0.110 + upperWaistSideAdd + 0.014 * mBase + 0.015 * musShift,
          0.110 + upperWaistSideAdd + 0.014 * mBase + 0.015 * musShift,
        ],
      }, [1.0 + armHighFatT * 0.05, 1.0 + armHighFatT * 0.04, 1.0, 1.0]),
      withDiagRing({
        id: 'chest',
        label: 'Chest & Pectorals Ring',
        center: [0, 1.245, -0.004 + musShift * 0.004 * mRelief],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.070 + sternumFrontAdd + 0.020 * mBase + (0.005 + 0.011 * mRelief) * musShift,
          0.083 + 0.022 * f + 0.020 * mBase + 0.024 * fatExtra + (0.006 + 0.009 * mRelief) * musShift,
          0.122 + 0.018 * f + 0.014 * mBase + 0.030 * fatExtra + 0.013 * musShift,
          0.122 + 0.018 * f + 0.014 * mBase + 0.030 * fatExtra + 0.013 * musShift,
        ],
      }, [1.06, 1.06, 1.0, 1.0]),
      withDiagRing({
        id: 'upperChest',
        label: 'Upper Chest & Axilla Ring',
        center: [0, 1.318, -0.012 + musShift * 0.001 * mRelief],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.072 + upperSternumFrontAdd * 0.88 + 0.017 * mBase + (0.002 + 0.004 * mRelief) * musShift + 0.022 * fatExtra,
          0.082 + 0.016 * f + 0.016 * mBase + 0.018 * fatExtra + (0.004 + 0.007 * mRelief) * musShift,
          0.124 + 0.014 * f + 0.014 * mBase + 0.018 * fatExtra + 0.013 * musShift,
          0.124 + 0.014 * f + 0.014 * mBase + 0.018 * fatExtra + 0.013 * musShift,
        ],
      }),
      {
        id: 'shoulders',
        label: 'Shoulder & Clavicle Bridge',
        center: [0, 1.364 + musShift * 0.001, -0.018],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.054 + 0.012 * f + 0.011 * mBase + 0.014 * fatExtra + (0.002 + 0.003 * mRelief) * musShift,
          0.070 + 0.013 * f + 0.014 * mBase + 0.017 * fatExtra + (0.003 + 0.005 * mRelief) * musShift,
          0.128 + 0.013 * f + 0.015 * mBase + 0.022 * fatExtra + 0.017 * musShift,
          0.128 + 0.013 * f + 0.015 * mBase + 0.022 * fatExtra + 0.017 * musShift,
        ],
      },
      {
        id: 'trapsSlope',
        label: 'Upper Trapezius Slope',
        center: [0, 1.418 + musShift * 0.001, -0.022],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.047 + 0.010 * f + 0.009 * mBase + 0.010 * fatExtra + (0.002 + 0.003 * mRelief) * musShift,
          0.060 + 0.012 * f + 0.013 * mBase + 0.013 * fatExtra + (0.003 + 0.005 * mRelief) * musShift,
          0.090 + 0.012 * f + 0.013 * mBase + 0.016 * fatExtra + (0.006 + 0.009 * mRelief) * musShift,
          0.090 + 0.012 * f + 0.013 * mBase + 0.016 * fatExtra + (0.006 + 0.009 * mRelief) * musShift,
        ],
      },
      {
        id: 'neckBase',
        label: 'Neck Base Ring',
        center: [0, 1.464 + musShift * 0.001, -0.026],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.036 + 0.007 * f + 0.007 * mBase + 0.004 * fatExtra + 0.003 * musShift,
          0.051 + 0.007 * f + 0.008 * mBase + 0.005 * fatExtra + 0.004 * musShift,
          0.046 + 0.006 * f + 0.008 * mBase + 0.0045 * fatExtra + 0.004 * musShift,
          0.046 + 0.006 * f + 0.008 * mBase + 0.0045 * fatExtra + 0.004 * musShift,
        ],
      },
      {
        id: 'neckCut',
        label: 'Neck Cutoff',
        center: [0, 1.508, -0.018],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.034 + 0.005 * f + 0.004 * mBase + 0.0025 * fatExtra + 0.002 * musShift,
          0.036 + 0.005 * f + 0.006 * mBase + 0.0035 * fatExtra + 0.0025 * musShift,
          0.034 + 0.005 * f + 0.006 * mBase + 0.003 * fatExtra + 0.003 * musShift,
          0.034 + 0.005 * f + 0.006 * mBase + 0.003 * fatExtra + 0.003 * musShift,
        ],
        isCutoff: true,
      },
    ],
  };

  const armLRings: SkinRing[] = [
    {
      id: 'armSocket_L',
      label: 'Left Shoulder Cap',
      center: [
        0.172 + getArmAxisOffsetX(1.346, frame) * 0.92 + fatExtra * 0.003,
        1.346 + musShift * 0.001,
        -0.022,
      ],
      axis: [0.258, -0.966, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.036 + 0.008 * f + 0.008 * mBase + 0.012 * armProxFat + (0.005 + 0.005 * mRelief) * musShift) * skLimbR,
        (0.039 + 0.008 * f + 0.008 * mBase + 0.013 * armProxFat + (0.005 + 0.005 * mRelief) * musShift) * skLimbR,
        (0.037 + 0.006 * f + 0.007 * mBase + 0.015 * armProxFat + 0.008 * musShift) * skLimbR,
        (0.038 + 0.008 * f + 0.009 * mBase + 0.017 * armProxFat + 0.011 * musShift) * skLimbR,
      ],
    },
    {
      id: 'deltoid_L',
      label: 'Left Deltoid Curve',
      center: [0.194 + getArmAxisOffsetX(1.304, frame) * 0.96, 1.304 + musShift * 0.001, -0.024 - armHighFatT * 0.004],
      axis: [0.258, -0.966, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.040 + 0.009 * f + 0.010 * mBase + 0.015 * armProxFat + (0.007 + 0.006 * mRelief) * musShift) * skLimbR,
        (0.042 + 0.010 * f + 0.010 * mBase + 0.016 * armTricepsFat + (0.007 + 0.006 * mRelief) * musShift) * skLimbR,
        (0.037 + 0.006 * f + 0.007 * mBase + 0.015 * armProxFat + 0.008 * musShift) * skLimbR,
        (0.044 + 0.008 * f + 0.010 * mBase + 0.018 * armProxFat + 0.014 * musShift) * skLimbR,
      ],
    },
    {
      id: 'upperArm_L',
      label: 'Left Upper Arm',
      center: [0.220 + getArmAxisOffsetX(1.212, frame), 1.212, -0.025 - armHighFatT * 0.005],
      axis: [0.258, -0.966, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.034 + 0.010 * f + 0.010 * mBase + 0.012 * armProxFat + (0.009 + 0.011 * mRelief) * musShift) * skLimbR,
        (0.037 + 0.010 * f + 0.010 * mBase + 0.014 * armTricepsFat + (0.009 + 0.011 * mRelief) * musShift) * skLimbR,
        (0.035 + 0.005 * f + 0.007 * mBase + 0.014 * armProxFat + 0.009 * musShift) * skLimbR,
        (0.046 + 0.010 * f + 0.013 * mBase + 0.016 * armProxFat + 0.020 * musShift) * skLimbR,
      ],
    },
    {
      id: 'lowerUpperArm_L',
      label: 'Left Distal Upper Arm',
      center: [0.236 + getArmAxisOffsetX(1.145, frame), 1.145, -0.026 - armHighFatT * 0.003],
      axis: [0.258, -0.966, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.029 + 0.007 * f + 0.008 * mBase + 0.010 * armProxFat + (0.006 + 0.007 * mRelief) * musShift) * skLimbR,
        (0.031 + 0.007 * f + 0.008 * mBase + 0.011 * armTricepsFat + (0.006 + 0.007 * mRelief) * musShift) * skLimbR,
        (0.033 + 0.005 * f + 0.006 * mBase + 0.010 * armProxFat + 0.007 * musShift) * skLimbR,
        (0.038 + 0.006 * f + 0.008 * mBase + 0.012 * armProxFat + 0.010 * musShift) * skLimbR,
      ],
    },
    {
      id: 'elbow_L',
      label: 'Left Elbow',
      center: [0.252 + getArmAxisOffsetX(1.088, frame), 1.088, -0.028],
      axis: [0.23, -0.96, 0.14],
      frontRef: [0, 0, 1],
      radii: [
        (0.036 + 0.007 * f + 0.007 * mBase + 0.012 * armElbowFat + 0.007 * musShift) * skLimbR,
        (0.037 + 0.007 * f + 0.007 * mBase + 0.014 * armElbowFat + 0.007 * musShift) * skLimbR,
        (0.034 + 0.006 * f + 0.006 * mBase + 0.009 * armElbowFat + 0.006 * musShift) * skLimbR,
        (0.036 + 0.007 * f + 0.007 * mBase + 0.012 * armElbowFat + 0.007 * musShift) * skLimbR,
      ],
    },
    {
      id: 'brachioradialis_L',
      label: 'Left Proximal Forearm Flare',
      center: [0.266 + getArmAxisOffsetX(1.035, frame), 1.035, -0.018],
      axis: [0.22, -0.96, 0.16],
      frontRef: [0, 0, 1],
      radii: [
        (0.033 + 0.006 * f + 0.008 * mBase + 0.010 * armForearmFat + (0.006 + 0.006 * mRelief) * musShift) * skLimbR,
        (0.035 + 0.006 * f + 0.008 * mBase + 0.011 * armForearmFat + (0.006 + 0.006 * mRelief) * musShift) * skLimbR,
        (0.034 + 0.006 * f + 0.007 * mBase + 0.008 * armForearmFat + 0.008 * musShift) * skLimbR,
        (0.041 + 0.008 * f + 0.010 * mBase + 0.012 * armForearmFat + 0.011 * musShift) * skLimbR,
      ],
    },
    {
      id: 'forearm_L',
      label: 'Left Mid Forearm',
      center: [0.280 + getArmAxisOffsetX(0.960, frame), 0.960, -0.008],
      axis: [0.22, -0.96, 0.16],
      frontRef: [0, 0, 1],
      radii: [
        (0.033 + 0.006 * f + 0.008 * mBase + 0.009 * armForearmFat + (0.005 + 0.005 * mRelief) * musShift) * skLimbR,
        (0.035 + 0.006 * f + 0.008 * mBase + 0.010 * armForearmFat + (0.005 + 0.005 * mRelief) * musShift) * skLimbR,
        (0.031 + 0.005 * f + 0.007 * mBase + 0.007 * armForearmFat + 0.007 * musShift) * skLimbR,
        (0.035 + 0.006 * f + 0.008 * mBase + 0.010 * armForearmFat + 0.009 * musShift) * skLimbR,
      ],
    },
    {
      id: 'lowerForearm_L',
      label: 'Left Distal Forearm',
      center: [0.292 + getArmAxisOffsetX(0.902, frame), 0.902, 0.002],
      axis: [0.22, -0.96, 0.16],
      frontRef: [0, 0, 1],
      radii: [
        (0.027 + 0.005 * f + 0.006 * mBase + 0.007 * armForearmFat + 0.005 * musShift) * skLimbR,
        (0.028 + 0.005 * f + 0.006 * mBase + 0.007 * armForearmFat + 0.005 * musShift) * skLimbR,
        (0.029 + 0.005 * f + 0.006 * mBase + 0.006 * armForearmFat + 0.006 * musShift) * skLimbR,
        (0.031 + 0.005 * f + 0.006 * mBase + 0.007 * armForearmFat + 0.006 * musShift) * skLimbR,
      ],
    },
    {
      id: 'wristCut_L',
      label: 'Left Wrist Cutoff',
      center: [0.304 + getArmAxisOffsetX(0.848, frame), 0.848, 0.014],
      axis: [0.22, -0.96, 0.16],
      frontRef: [0, 0, 1],
      radii: [
        (0.022 + 0.004 * f + 0.004 * mBase + 0.004 * armForearmFat + 0.003 * musShift) * skLimbR,
        (0.022 + 0.004 * f + 0.004 * mBase + 0.004 * armForearmFat + 0.003 * musShift) * skLimbR,
        (0.026 + 0.004 * f + 0.004 * mBase + 0.004 * armForearmFat + 0.003 * musShift) * skLimbR,
        (0.026 + 0.004 * f + 0.004 * mBase + 0.004 * armForearmFat + 0.003 * musShift) * skLimbR,
      ],
      isCutoff: true,
    },
  ];

  // Note: for left leg (axis ~ [0,-1,0], frontRef [0,0,1]), radii[2] is MEDIAL (-X) and radii[3] is LATERAL (+X).
  const legLRings: SkinRing[] = [
    {
      id: 'hipSocket_L',
      label: 'Left Hip Root',
      center: [0.094 + getLegAxisOffsetX(0.865, frame) * 0.90, 0.865, -0.010],
      axis: [-0.025, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.058 + 0.024 * f + 0.011 * mBase + 0.038 * fatExtra + 0.014 * musShift) * skLimbR,
        (0.076 + 0.025 * f + 0.014 * mBase + 0.042 * fatExtra + 0.016 * musShift) * skLimbR,
        (0.056 + 0.010 * f + 0.006 * mBase + 0.016 * fatExtra + 0.008 * musShift) * skLimbR,
        (0.054 + 0.009 * f + 0.009 * mBase + 0.011 * fatExtra + 0.012 * musShift) * skLimbR,
      ],
    },
    {
      id: 'subGlute_L',
      label: 'Left Sub-Gluteal Transition',
      center: [0.093 + getLegAxisOffsetX(0.818, frame) * 0.95, 0.818, -0.008],
      axis: [-0.025, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.058 + 0.022 * f + 0.013 * mBase + 0.035 * fatExtra + 0.015 * musShift) * skLimbR,
        (0.071 + 0.023 * f + 0.015 * mBase + 0.039 * fatExtra + 0.016 * musShift) * skLimbR,
        (0.059 + 0.012 * f + 0.008 * mBase + 0.020 * fatExtra + 0.010 * musShift) * skLimbR,
        (0.054 + 0.010 * f + 0.010 * mBase + 0.014 * fatExtra + 0.015 * musShift) * skLimbR,
      ],
    },
    {
      id: 'upperThigh_L',
      label: 'Left Upper Thigh',
      center: [0.092 + getLegAxisOffsetX(0.772, frame), 0.772, -0.006],
      axis: [-0.025, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.054 + 0.016 * f + 0.012 * mBase + 0.032 * fatExtra + (0.010 + 0.010 * mRelief) * musShift) * skLimbR,
        (0.062 + 0.018 * f + 0.014 * mBase + 0.036 * fatExtra + (0.010 + 0.010 * mRelief) * musShift) * skLimbR,
        (0.062 + 0.013 * f + 0.009 * mBase + 0.023 * fatExtra + 0.012 * musShift) * skLimbR,
        (0.053 + 0.011 * f + 0.011 * mBase + 0.017 * fatExtra + 0.017 * musShift) * skLimbR,
      ],
    },
    {
      id: 'thigh_L',
      label: 'Left Mid Thigh',
      center: [0.090 + getLegAxisOffsetX(0.655, frame), 0.655, -0.006],
      axis: [-0.025, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.048 + 0.014 * f + 0.012 * mBase + 0.031 * fatExtra + (0.012 + 0.012 * mRelief) * musShift) * skLimbR,
        (0.050 + 0.016 * f + 0.013 * mBase + 0.034 * fatExtra + (0.012 + 0.012 * mRelief) * musShift) * skLimbR,
        (0.054 + 0.011 * f + 0.009 * mBase + 0.021 * fatExtra + 0.014 * musShift) * skLimbR,
        (0.048 + 0.011 * f + 0.014 * mBase + 0.017 * fatExtra + 0.022 * musShift) * skLimbR,
      ],
    },
    {
      id: 'lowerThigh_L',
      label: 'Left Distal Thigh',
      center: [0.086 + getLegAxisOffsetX(0.550, frame), 0.550, -0.008],
      axis: [-0.025, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.048 + 0.014 * f + 0.012 * mBase + 0.026 * fatExtra + (0.009 + 0.009 * mRelief) * musShift) * skLimbR,
        (0.045 + 0.014 * f + 0.012 * mBase + 0.026 * fatExtra + 0.016 * musShift) * skLimbR,
        (0.045 + 0.009 * f + 0.008 * mBase + 0.018 * fatExtra + 0.013 * musShift) * skLimbR,
        (0.044 + 0.010 * f + 0.012 * mBase + 0.013 * fatExtra + 0.016 * musShift) * skLimbR,
      ],
    },
    {
      id: 'knee_L',
      label: 'Left Knee',
      center: [0.084 + getLegAxisOffsetX(0.468, frame), 0.468, -0.010],
      axis: [-0.01, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.046 + 0.012 * f + 0.009 * mBase + 0.024 * fatExtra + 0.009 * musShift) * skLimbR,
        (0.039 + 0.012 * f + 0.009 * mBase + 0.024 * fatExtra + 0.009 * musShift) * skLimbR,
        (0.037 + 0.007 * f + 0.005 * mBase + 0.017 * fatExtra + 0.007 * musShift) * skLimbR,
        (0.039 + 0.008 * f + 0.008 * mBase + 0.014 * fatExtra + 0.009 * musShift) * skLimbR,
      ],
    },
    {
      id: 'calf_L',
      label: 'Left Calf',
      center: [0.084 + getLegAxisOffsetX(0.340, frame), 0.340, -0.018],
      axis: [-0.01, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.036 + 0.010 * f + 0.009 * mBase + 0.014 * fatExtra + 0.010 * musShift) * skLimbR,
        (0.054 + 0.012 * f + 0.016 * mBase + 0.024 * fatExtra + (0.009 + 0.009 * mRelief) * musShift) * skLimbR,
        (0.044 + 0.008 * f + 0.010 * mBase + 0.012 * fatExtra + 0.015 * musShift) * skLimbR,
        (0.044 + 0.010 * f + 0.012 * mBase + 0.014 * fatExtra + 0.015 * musShift) * skLimbR,
      ],
    },
    {
      id: 'lowerCalf_L',
      label: 'Left Distal Calf',
      center: [0.083 + getLegAxisOffsetX(0.210, frame), 0.210, -0.020],
      axis: [-0.01, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.028 + 0.006 * f + 0.005 * mBase + 0.008 * fatExtra + 0.006 * musShift) * skLimbR,
        (0.041 + 0.008 * f + 0.007 * mBase + 0.012 * fatExtra + 0.008 * musShift) * skLimbR,
        (0.030 + 0.005 * f + 0.005 * mBase + 0.008 * fatExtra + 0.006 * musShift) * skLimbR,
        (0.034 + 0.006 * f + 0.006 * mBase + 0.008 * fatExtra + 0.006 * musShift) * skLimbR,
      ],
    },
    {
      id: 'ankleCut_L',
      label: 'Left Ankle Cutoff',
      center: [0.082 + getLegAxisOffsetX(0.086, frame), 0.086, -0.024],
      axis: [-0.01, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        (0.023 + 0.005 * f + 0.004 * mBase + 0.005 * fatExtra + 0.003 * musShift) * skLimbR,
        (0.033 + 0.005 * f + 0.004 * mBase + 0.006 * fatExtra + 0.003 * musShift) * skLimbR,
        (0.025 + 0.004 * f + 0.004 * mBase + 0.005 * fatExtra + 0.003 * musShift) * skLimbR,
        (0.027 + 0.005 * f + 0.004 * mBase + 0.005 * fatExtra + 0.003 * musShift) * skLimbR,
      ],
      isCutoff: true,
    },
  ];

  torso.rings = torso.rings.map((r) => applySkinRingMorphTargets(r, bf, muscleMass, 1.0));
  const morphedArmLRings = armLRings.map((r) => applySkinRingMorphTargets(r, bf, muscleMass, skLimbR));
  const morphedLegLRings = legLRings.map((r) => applySkinRingMorphTargets(r, bf, muscleMass, skLimbR));

  if (Math.abs(frameDelta) > 1e-4) {
    for (const r of torso.rings) {
      const isNeck = r.id === 'neckBase' || r.id === 'neckCut';
      const rx = isNeck ? 1.0 + frameDelta * 0.35 : skX;
      const rz = isNeck ? 1.0 + frameDelta * 0.25 : skZ;
      r.radii = [r.radii[0] * rz, r.radii[1] * rz, r.radii[2] * rx, r.radii[3] * rx];
      if (r.diagRadii) {
        const dScale = Math.hypot(rx, rz) / Math.SQRT2;
        r.diagRadii = [
          r.diagRadii[0] * dScale,
          r.diagRadii[1] * dScale,
          r.diagRadii[2] * dScale,
          r.diagRadii[3] * dScale,
        ];
      }
    }
  }

  const armL: SkinBranch = {
    id: 'skin_arm_L',
    label: 'Left Arm Envelope',
    side: 'L',
    mirrorId: 'skin_arm_R',
    capStart: true,
    capEnd: true,
    rings: morphedArmLRings,
  };

  const armR: SkinBranch = {
    id: 'skin_arm_R',
    label: 'Right Arm Envelope',
    side: 'R',
    mirrorId: 'skin_arm_L',
    capStart: true,
    capEnd: true,
    rings: mirrorRings(morphedArmLRings),
  };

  const legL: SkinBranch = {
    id: 'skin_leg_L',
    label: 'Left Leg Envelope',
    side: 'L',
    mirrorId: 'skin_leg_R',
    capStart: true,
    capEnd: true,
    rings: morphedLegLRings,
  };

  const legR: SkinBranch = {
    id: 'skin_leg_R',
    label: 'Right Leg Envelope',
    side: 'R',
    mirrorId: 'skin_leg_L',
    capStart: true,
    capEnd: true,
    rings: mirrorRings(morphedLegLRings),
  };

  return [torso, armL, armR, legL, legR];
}
