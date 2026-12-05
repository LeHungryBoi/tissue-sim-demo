import {
  add3,
  buildOrthonormalFrame,
  clamp,
  dist3,
  dot3,
  evalAsymmetricRadius,
  evalCatmullRom4,
  evalCatmullRomVec3,
  len3,
  normalize3,
  scale3,
  sub3,
} from './math';
import type { MuscleDef, MuscleStation, Vec3 } from './types';

function mirrorStations(stations: MuscleStation[]): MuscleStation[] {
  return stations.map((s) => ({
    center: [-s.center[0], s.center[1], s.center[2]],
    frontRef: [-s.frontRef[0], s.frontRef[1], s.frontRef[2]],
    radii: [s.radii[0], s.radii[1], s.radii[3], s.radii[2]],
  }));
}

function makeBilateralPair(
  baseId: string,
  baseName: string,
  group: 'torso' | 'arm' | 'leg',
  boneIdL: string,
  boneIdR: string,
  leftStations: MuscleStation[],
): [MuscleDef, MuscleDef] {
  return [
    {
      id: `${baseId}_L`,
      name: `Left ${baseName}`,
      side: 'L',
      mirrorId: `${baseId}_R`,
      group,
      boneId: boneIdL,
      stations: leftStations,
    },
    {
      id: `${baseId}_R`,
      name: `Right ${baseName}`,
      side: 'R',
      mirrorId: `${baseId}_L`,
      group,
      boneId: boneIdR,
      stations: mirrorStations(leftStations),
    },
  ];
}

/**
 * Anatomically accurate human écorché musculature (headless, palm-less, sole-less):
 * Parameterized by `muscleMass` (0.0 slim .. 0.45 baseline .. 1.0 bodybuilder hypertrophy).
 * Every muscle has 3 or 4 sparsely spaced axial stations with 4-way 3D lattice control points
 * and is bound to its driving skeleton bone for real-time run-cycle articulation.
 */
export function createDefaultMuscles(muscleMass = 0.45): MuscleDef[] {
  const m = clamp(muscleMass, 0, 1);
  // Piecewise scaling: 0.65x at 0%, exact 1.0x at 45% baseline, up to ~1.72x hypertrophy at 100%
  const deltaLow = m <= 0.45 ? (m - 0.45) / 0.45 : 0;
  const deltaHigh = m > 0.45 ? (m - 0.45) / 0.55 : 0;
  const majorScale = 1.0 + deltaLow * 0.34 + deltaHigh * 0.72;
  const mediumScale = 1.0 + deltaLow * 0.30 + deltaHigh * 0.52;
  const safeGapScale = 1.0 + deltaLow * 0.25 + deltaHigh * 0.16;

  // Neck: Sternocleidomastoid (V-columns from manubrium to neck cutoff)
  const [scmL, scmR] = makeBilateralPair('scm', 'Sternocleidomastoid', 'torso', 'b_neckCut', 'b_neckCut', [
    { center: [0.015, 1.385, 0.042], frontRef: [0, 0, 1], radii: [0.01, 0.01, 0.012, 0.01] },
    { center: [0.032, 1.44, 0.022], frontRef: [0, 0, 1], radii: [0.014, 0.012, 0.014, 0.012] },
    { center: [0.042, 1.495, -0.002], frontRef: [0, 0, 1], radii: [0.011, 0.01, 0.012, 0.01] },
  ]);

  // Upper/Mid Back & Shoulder Slope: Trapezius
  const [trapL, trapR] = makeBilateralPair('trap', 'Trapezius', 'torso', 'b_neckBase', 'b_neckBase', [
    { center: [0.025, 1.49, -0.028], frontRef: [0, 0, 1], radii: [0.014, 0.018, 0.026, 0.02] },
    { center: [0.075, 1.41, -0.038], frontRef: [0, 0, 1], radii: [0.018, 0.024, 0.052, 0.036] },
    { center: [0.14, 1.375, -0.022], frontRef: [0, 0, 1], radii: [0.016, 0.02, 0.042, 0.03] },
    { center: [0.035, 1.24, -0.068], frontRef: [0, 0, 1], radii: [0.012, 0.016, 0.036, 0.025] },
  ]);

  // Chest: Pectoralis Major (fan sweeping sternum -> anterior humerus)
  const [pecL, pecR] = makeBilateralPair('pec', 'Pectoralis Major', 'torso', 'b_sternum', 'b_sternum', [
    { center: [0.018, 1.315, 0.078], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.046, 0.042] },
    { center: [0.095, 1.318, 0.076], frontRef: [0, 0, 1], radii: [0.024, 0.018, 0.048, 0.044] },
    { center: [0.182, 1.345, 0.028], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.024, 0.022] },
  ]);

  // Shoulders: Deltoid (rounded 3-head cap)
  const [deltoidL, deltoidR] = makeBilateralPair('deltoid', 'Deltoid', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.185, 1.385, -0.008], frontRef: [0, 0, 1], radii: [0.026, 0.026, 0.026, 0.018] },
    { center: [0.232, 1.335, -0.014], frontRef: [0, 0, 1], radii: [0.036, 0.035, 0.038, 0.022] },
    { center: [0.262, 1.245, -0.018], frontRef: [0, 0, 1], radii: [0.018, 0.018, 0.02, 0.016] },
  ]);

  // Arms: Biceps, Triceps, Brachioradialis/Forearm Flexors (aligned to A-pose)
  const [bicepL, bicepR] = makeBilateralPair('bicep', 'Biceps Brachii', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.228, 1.31, 0.012], frontRef: [0, 0, 1], radii: [0.018, 0.012, 0.019, 0.018] },
    { center: [0.268, 1.22, 0.014], frontRef: [0, 0, 1], radii: [0.027, 0.017, 0.024, 0.022] },
    { center: [0.304, 1.135, 0.004], frontRef: [0, 0, 1], radii: [0.015, 0.012, 0.016, 0.016] },
  ]);

  const [tricepL, tricepR] = makeBilateralPair('tricep', 'Triceps Brachii', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.228, 1.31, -0.032], frontRef: [0, 0, 1], radii: [0.014, 0.024, 0.022, 0.02] },
    { center: [0.270, 1.215, -0.038], frontRef: [0, 0, 1], radii: [0.018, 0.031, 0.026, 0.024] },
    { center: [0.308, 1.13, -0.034], frontRef: [0, 0, 1], radii: [0.012, 0.018, 0.017, 0.017] },
  ]);

  const [forearmL, forearmR] = makeBilateralPair('forearm', 'Brachioradialis & Flexors', 'arm', 'b_forearmL', 'b_forearmR', [
    { center: [0.322, 1.105, -0.012], frontRef: [0, 0, 1], radii: [0.022, 0.022, 0.024, 0.022] },
    { center: [0.358, 1.01, 0.002], frontRef: [0, 0, 1], radii: [0.025, 0.025, 0.028, 0.025] },
    { center: [0.402, 0.905, 0.024], frontRef: [0, 0, 1], radii: [0.014, 0.014, 0.019, 0.018] },
  ]);

  // Core: Paired Rectus Abdominis (defining the anatomical linea alba midline!)
  const [absL, absR] = makeBilateralPair('abs', 'Rectus Abdominis', 'torso', 'b_lumbar', 'b_lumbar', [
    { center: [0.038, 1.24, 0.068], frontRef: [0, 0, 1], radii: [0.022, 0.018, 0.036, 0.03] },
    { center: [0.038, 1.135, 0.07], frontRef: [0, 0, 1], radii: [0.024, 0.018, 0.036, 0.03] },
    { center: [0.034, 1.03, 0.066], frontRef: [0, 0, 1], radii: [0.023, 0.018, 0.034, 0.028] },
    { center: [0.026, 0.915, 0.054], frontRef: [0, 0, 1], radii: [0.018, 0.016, 0.026, 0.022] },
  ]);

  // Waist Flanks: External Obliques
  const [obliqueL, obliqueR] = makeBilateralPair('oblique', 'External Oblique', 'torso', 'b_lumbar', 'b_lumbar', [
    { center: [0.115, 1.19, 0.018], frontRef: [0, 0, 1], radii: [0.028, 0.026, 0.028, 0.024] },
    { center: [0.112, 1.07, 0.018], frontRef: [0, 0, 1], radii: [0.03, 0.028, 0.028, 0.024] },
    { center: [0.118, 0.955, 0.008], frontRef: [0, 0, 1], radii: [0.032, 0.03, 0.03, 0.024] },
  ]);

  // Back: Latissimus Dorsi + Erector Spinae
  const [latL, latR] = makeBilateralPair('lat', 'Latissimus Dorsi', 'torso', 'b_thorax', 'b_thorax', [
    { center: [0.115, 1.29, -0.042], frontRef: [0, 0, 1], radii: [0.022, 0.026, 0.048, 0.042] },
    { center: [0.105, 1.175, -0.056], frontRef: [0, 0, 1], radii: [0.02, 0.026, 0.048, 0.042] },
    { center: [0.075, 1.05, -0.056], frontRef: [0, 0, 1], radii: [0.018, 0.024, 0.04, 0.034] },
    { center: [0.055, 0.94, -0.048], frontRef: [0, 0, 1], radii: [0.015, 0.02, 0.034, 0.03] },
  ]);

  const [erectorL, erectorR] = makeBilateralPair('erector', 'Erector Spinae', 'torso', 'b_lumbar', 'b_lumbar', [
    { center: [0.032, 1.24, -0.06], frontRef: [0, 0, 1], radii: [0.018, 0.022, 0.024, 0.022] },
    { center: [0.032, 1.09, -0.054], frontRef: [0, 0, 1], radii: [0.02, 0.024, 0.026, 0.022] },
    { center: [0.03, 0.95, -0.052], frontRef: [0, 0, 1], radii: [0.018, 0.02, 0.024, 0.02] },
  ]);

  // Hips & Glutes
  const [gluteL, gluteR] = makeBilateralPair('glute', 'Gluteus Maximus', 'leg', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.072, 0.945, -0.054], frontRef: [0, 0, 1], radii: [0.024, 0.036, 0.054, 0.044] },
    { center: [0.088, 0.855, -0.072], frontRef: [0, 0, 1], radii: [0.032, 0.048, 0.064, 0.054] },
    { center: [0.09, 0.775, -0.054], frontRef: [0, 0, 1], radii: [0.022, 0.032, 0.046, 0.04] },
  ]);

  // Thighs: Rectus Femoris + Vastus Lateralis + Vastus Medialis + Adductors + Hamstrings
  const [rectusFemL, rectusFemR] = makeBilateralPair('rectusFem', 'Rectus Femoris', 'leg', 'b_thighL', 'b_thighR', [
    { center: [0.105, 0.84, 0.028], frontRef: [0, 0, 1], radii: [0.028, 0.02, 0.028, 0.028] },
    { center: [0.11, 0.70, 0.042], frontRef: [0, 0, 1], radii: [0.036, 0.024, 0.034, 0.032] },
    { center: [0.112, 0.57, 0.034], frontRef: [0, 0, 1], radii: [0.026, 0.018, 0.026, 0.026] },
    { center: [0.114, 0.495, 0.024], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.018, 0.018] },
  ]);

  const [vastusLatL, vastusLatR] = makeBilateralPair('vastusLat', 'Vastus Lateralis', 'leg', 'b_thighL', 'b_thighR', [
    { center: [0.138, 0.81, 0.008], frontRef: [0, 0, 1], radii: [0.026, 0.024, 0.028, 0.024] },
    { center: [0.144, 0.68, 0.012], frontRef: [0, 0, 1], radii: [0.034, 0.03, 0.034, 0.028] },
    { center: [0.138, 0.55, 0.016], frontRef: [0, 0, 1], radii: [0.024, 0.02, 0.024, 0.022] },
  ]);

  const [vastusMedL, vastusMedR] = makeBilateralPair('vastusMed', 'Vastus Medialis', 'leg', 'b_thighL', 'b_thighR', [
    { center: [0.084, 0.71, 0.02], frontRef: [0, 0, 1], radii: [0.024, 0.02, 0.024, 0.024] },
    { center: [0.086, 0.58, 0.024], frontRef: [0, 0, 1], radii: [0.028, 0.022, 0.026, 0.028] },
    { center: [0.092, 0.505, 0.022], frontRef: [0, 0, 1], radii: [0.02, 0.016, 0.02, 0.02] },
  ]);

  const [adductorL, adductorR] = makeBilateralPair('adductor', 'Adductor Group', 'leg', 'b_thighL', 'b_thighR', [
    { center: [0.068, 0.82, 0.0], frontRef: [0, 0, 1], radii: [0.024, 0.026, 0.024, 0.022] },
    { center: [0.075, 0.71, -0.004], frontRef: [0, 0, 1], radii: [0.022, 0.024, 0.022, 0.02] },
    { center: [0.088, 0.59, -0.002], frontRef: [0, 0, 1], radii: [0.016, 0.018, 0.018, 0.016] },
  ]);

  const [hamL, hamR] = makeBilateralPair('ham', 'Hamstrings', 'leg', 'b_thighL', 'b_thighR', [
    { center: [0.105, 0.79, -0.032], frontRef: [0, 0, 1], radii: [0.024, 0.034, 0.036, 0.034] },
    { center: [0.11, 0.67, -0.036], frontRef: [0, 0, 1], radii: [0.026, 0.038, 0.038, 0.036] },
    { center: [0.112, 0.56, -0.024], frontRef: [0, 0, 1], radii: [0.02, 0.028, 0.03, 0.028] },
    { center: [0.114, 0.485, -0.012], frontRef: [0, 0, 1], radii: [0.014, 0.018, 0.022, 0.022] },
  ]);

  // Lower Legs: Gastrocnemius/Calves + Tibialis Anterior
  const [calfL, calfR] = makeBilateralPair('calf', 'Gastrocnemius & Soleus', 'leg', 'b_shinL', 'b_shinR', [
    { center: [0.115, 0.455, -0.014], frontRef: [0, 0, 1], radii: [0.02, 0.026, 0.028, 0.028] },
    { center: [0.118, 0.345, -0.026], frontRef: [0, 0, 1], radii: [0.024, 0.044, 0.037, 0.036] },
    { center: [0.119, 0.22, -0.016], frontRef: [0, 0, 1], radii: [0.018, 0.024, 0.022, 0.022] },
    { center: [0.12, 0.115, -0.008], frontRef: [0, 0, 1], radii: [0.012, 0.016, 0.017, 0.017] },
  ]);

  const [tibL, tibR] = makeBilateralPair('tibialis', 'Tibialis Anterior', 'leg', 'b_shinL', 'b_shinR', [
    { center: [0.124, 0.43, 0.02], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.016, 0.014] },
    { center: [0.125, 0.31, 0.018], frontRef: [0, 0, 1], radii: [0.018, 0.016, 0.018, 0.014] },
    { center: [0.123, 0.135, 0.008], frontRef: [0, 0, 1], radii: [0.011, 0.01, 0.012, 0.011] },
  ]);

  const rawMuscles = [
    scmL, scmR,
    trapL, trapR,
    pecL, pecR,
    deltoidL, deltoidR,
    bicepL, bicepR,
    tricepL, tricepR,
    forearmL, forearmR,
    absL, absR,
    obliqueL, obliqueR,
    latL, latR,
    erectorL, erectorR,
    gluteL, gluteR,
    rectusFemL, rectusFemR,
    vastusLatL, vastusLatR,
    vastusMedL, vastusMedR,
    adductorL, adductorR,
    hamL, hamR,
    calfL, calfR,
    tibL, tibR,
  ];

  if (Math.abs(m - 0.45) < 1e-4) {
    return rawMuscles;
  }

  const majorIds = new Set([
    'pec',
    'deltoid',
    'bicep',
    'tricep',
    'rectusFem',
    'vastusLat',
    'glute',
    'calf',
  ]);
  const gapSensitiveIds = new Set(['adductor', 'vastusMed', 'oblique']);
  const armPushOut = deltaHigh * 0.016 + deltaLow * 0.006;
  const thighPushOut = deltaHigh * 0.008;

  return rawMuscles.map((mus) => {
    const baseKey = mus.id.replace(/_[LR]$/, '');
    const s = majorIds.has(baseKey)
      ? majorScale
      : gapSensitiveIds.has(baseKey)
        ? safeGapScale
        : mediumScale;
    const xSign = mus.side === 'L' ? 1 : mus.side === 'R' ? -1 : 0;
    const frames = getMuscleStationFrames(mus);

    return {
      ...mus,
      stations: mus.stations.map((st, stIdx) => {
        let cx = st.center[0];
        let cy = st.center[1];
        let cz = st.center[2];
        if (mus.group === 'arm') {
          cx += xSign * armPushOut;
        } else if (baseKey === 'vastusLat' || baseKey === 'rectusFem' || baseKey === 'ham') {
          cx += xSign * thighPushOut;
        } else if (baseKey === 'pec') {
          cz += deltaHigh * 0.014;
        } else if (baseKey === 'abs') {
          cz += deltaHigh * 0.01;
        } else if (baseKey === 'glute') {
          cz -= deltaHigh * 0.014;
        } else if (baseKey === 'trap') {
          cy += deltaHigh * 0.004;
        }

        const innerCap =
          baseKey === 'adductor' || baseKey === 'vastusMed' || baseKey === 'oblique'
            ? safeGapScale
            : mus.group === 'arm'
              ? safeGapScale
              : s;

        const sideVec = frames[stIdx]?.side ?? [1, 0, 0];
        const sideDotOutward = sideVec[0] * xSign;
        const r2Scale = sideDotOutward < -0.35 ? innerCap : s;
        const r3Scale = sideDotOutward > 0.35 ? innerCap : s;

        return {
          center: [cx, cy, cz] as Vec3,
          frontRef: [...st.frontRef] as Vec3,
          radii: [
            st.radii[0] * s,
            st.radii[1] * s,
            st.radii[2] * r2Scale,
            st.radii[3] * r3Scale,
          ] as [number, number, number, number],
        };
      }),
    };
  });
}

export interface StationFrame {
  center: Vec3;
  tangent: Vec3;
  front: Vec3;
  side: Vec3;
  nodePositions: [Vec3, Vec3, Vec3, Vec3];
  nodeDirs: [Vec3, Vec3, Vec3, Vec3];
}

export function getMuscleStationFrames(muscle: MuscleDef): StationFrame[] {
  const centers = muscle.stations.map((s) => s.center);
  const n = centers.length;
  return muscle.stations.map((st, idx) => {
    let tangent: Vec3;
    if (n === 1) {
      tangent = [0, 1, 0];
    } else if (idx === 0) {
      tangent = sub3(centers[1], centers[0]);
    } else if (idx === n - 1) {
      tangent = sub3(centers[n - 1], centers[n - 2]);
    } else {
      tangent = sub3(centers[idx + 1], centers[idx - 1]);
    }

    const { tangent: t, front, side } = buildOrthonormalFrame(tangent, st.frontRef);
    const back = scale3(front, -1);
    const negSide = scale3(side, -1);
    const dirs: [Vec3, Vec3, Vec3, Vec3] = [front, back, side, negSide];

    const nodePositions: [Vec3, Vec3, Vec3, Vec3] = [
      add3(st.center, scale3(dirs[0], st.radii[0])),
      add3(st.center, scale3(dirs[1], st.radii[1])),
      add3(st.center, scale3(dirs[2], st.radii[2])),
      add3(st.center, scale3(dirs[3], st.radii[3])),
    ];

    return {
      center: st.center,
      tangent: t,
      front,
      side,
      nodePositions,
      nodeDirs: dirs,
    };
  });
}

export function buildMuscleLatticeLines(muscle: MuscleDef): {
  cagePositions: Float32Array;
  spinePositions: Float32Array;
} {
  const frames = getMuscleStationFrames(muscle);
  const ringOrder = [0, 2, 1, 3];
  const cageVerts: number[] = [];
  const spineVerts: number[] = [];

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    for (let k = 0; k < 4; k++) {
      const a = f.nodePositions[ringOrder[k]];
      const b = f.nodePositions[ringOrder[(k + 1) % 4]];
      cageVerts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    }
    for (let k = 0; k < 4; k++) {
      const nPos = f.nodePositions[k];
      cageVerts.push(f.center[0], f.center[1], f.center[2], nPos[0], nPos[1], nPos[2]);
    }
    if (i < frames.length - 1) {
      const next = frames[i + 1];
      spineVerts.push(
        f.center[0],
        f.center[1],
        f.center[2],
        next.center[0],
        next.center[1],
        next.center[2],
      );
      for (let k = 0; k < 4; k++) {
        const a = f.nodePositions[k];
        const b = next.nodePositions[k];
        cageVerts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      }
    }
  }

  return {
    cagePositions: new Float32Array(cageVerts),
    spinePositions: new Float32Array(spineVerts),
  };
}

export interface MuscleMeshData {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint16Array;
}

export function buildMuscleMeshData(
  muscle: MuscleDef,
  axialSegments = 14,
  radialSegments = 12,
): MuscleMeshData {
  const centers = muscle.stations.map((s) => s.center);
  const radiiArr = muscle.stations.map((s) => s.radii);
  const frontRef = muscle.stations[0]?.frontRef ?? [0, 0, 1];

  const ringCount = axialSegments + 1;
  const vertPerRing = radialSegments + 1;
  const totalVerts = ringCount * vertPerRing + 2;

  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);

  for (let i = 0; i <= axialSegments; i++) {
    const t = i / axialSegments;
    const c = evalCatmullRomVec3(centers, t);
    const tPrev = evalCatmullRomVec3(centers, Math.max(0, t - 0.02));
    const tNext = evalCatmullRomVec3(centers, Math.min(1, t + 0.02));
    const tangent = sub3(tNext, tPrev);
    const { front, side } = buildOrthonormalFrame(tangent, frontRef);

    const endTaper = 0.65 + 0.35 * Math.sin(t * Math.PI);
    const r = evalCatmullRom4(radiiArr, t);

    for (let j = 0; j <= radialSegments; j++) {
      const v = j / radialSegments;
      const theta = v * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      const { rFront, rSide } = evalAsymmetricRadius(r, cosT, sinT);

      const idx = i * vertPerRing + j;
      positions[idx * 3] = c[0] + front[0] * rFront * endTaper + side[0] * rSide * endTaper;
      positions[idx * 3 + 1] = c[1] + front[1] * rFront * endTaper + side[1] * rSide * endTaper;
      positions[idx * 3 + 2] = c[2] + front[2] * rFront * endTaper + side[2] * rSide * endTaper;
      uvs[idx * 2] = v * 2.0;
      uvs[idx * 2 + 1] = t * 3.0;
    }
  }

  const startPoleIdx = ringCount * vertPerRing;
  const endPoleIdx = startPoleIdx + 1;
  const c0 = centers[0];
  const cN = centers[centers.length - 1];
  positions[startPoleIdx * 3] = c0[0];
  positions[startPoleIdx * 3 + 1] = c0[1];
  positions[startPoleIdx * 3 + 2] = c0[2];
  uvs[startPoleIdx * 2] = 0.5;
  uvs[startPoleIdx * 2 + 1] = 0;

  positions[endPoleIdx * 3] = cN[0];
  positions[endPoleIdx * 3 + 1] = cN[1];
  positions[endPoleIdx * 3 + 2] = cN[2];
  uvs[endPoleIdx * 2] = 0.5;
  uvs[endPoleIdx * 2 + 1] = 3.0;

  const indicesArr: number[] = [];
  for (let i = 0; i < axialSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * vertPerRing + j;
      const b = (i + 1) * vertPerRing + j;
      const c = (i + 1) * vertPerRing + (j + 1);
      const d = i * vertPerRing + (j + 1);
      indicesArr.push(a, b, d);
      indicesArr.push(b, c, d);
    }
  }

  for (let j = 0; j < radialSegments; j++) {
    indicesArr.push(startPoleIdx, j + 1, j);
  }
  const lastRingOffset = axialSegments * vertPerRing;
  for (let j = 0; j < radialSegments; j++) {
    indicesArr.push(endPoleIdx, lastRingOffset + j, lastRingOffset + j + 1);
  }

  const indices = new Uint16Array(indicesArr);

  // Ensure outward-facing winding relative to the mid-belly centerline
  const midRing = Math.floor(axialSegments / 2);
  const midCenter = evalCatmullRomVec3(centers, midRing / axialSegments);
  const aIdx = midRing * vertPerRing;
  const bIdx = (midRing + 1) * vertPerRing;
  const dIdx = midRing * vertPerRing + 1;
  const ax = positions[aIdx * 3], ay = positions[aIdx * 3 + 1], az = positions[aIdx * 3 + 2];
  const e1x = positions[bIdx * 3] - ax, e1y = positions[bIdx * 3 + 1] - ay, e1z = positions[bIdx * 3 + 2] - az;
  const e2x = positions[dIdx * 3] - ax, e2y = positions[dIdx * 3 + 1] - ay, e2z = positions[dIdx * 3 + 2] - az;
  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const outDot =
    nx * (ax - midCenter[0]) + ny * (ay - midCenter[1]) + nz * (az - midCenter[2]);
  if (outDot < 0) {
    for (let i = 0; i < indices.length; i += 3) {
      const tmp = indices[i + 1];
      indices[i + 1] = indices[i + 2];
      indices[i + 2] = tmp;
    }
  }

  const normals = computeSmoothNormals(positions, indices);
  return { positions, normals, uvs, indices };
}

export function computeSmoothNormals(
  positions: Float32Array,
  indices: Uint16Array | Uint32Array,
): Float32Array {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const ax = positions[ia],
      ay = positions[ia + 1],
      az = positions[ia + 2];
    const bx = positions[ib],
      by = positions[ib + 1],
      bz = positions[ib + 2];
    const cx = positions[ic],
      cy = positions[ic + 1],
      cz = positions[ic + 2];

    const e1x = bx - ax,
      e1y = by - ay,
      e1z = bz - az;
    const e2x = cx - ax,
      e2y = cy - ay,
      e2z = cz - az;

    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    normals[ia] += nx;
    normals[ia + 1] += ny;
    normals[ia + 2] += nz;
    normals[ib] += nx;
    normals[ib + 1] += ny;
    normals[ib + 2] += nz;
    normals[ic] += nx;
    normals[ic + 1] += ny;
    normals[ic + 2] += nz;
  }

  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.sqrt(
      normals[i] * normals[i] +
        normals[i + 1] * normals[i + 1] +
        normals[i + 2] * normals[i + 2],
    );
    if (l > 1e-8) {
      normals[i] /= l;
      normals[i + 1] /= l;
      normals[i + 2] /= l;
    } else {
      normals[i + 1] = 1;
    }
  }
  return normals;
}

export interface MuscleSDFSample {
  center: Vec3;
  front: Vec3;
  side: Vec3;
  radii: [number, number, number, number];
}

export interface MuscleSDFProxy {
  id: string;
  boneId: string;
  min: Vec3;
  max: Vec3;
  samples: MuscleSDFSample[];
}

export function buildMuscleSDFProxies(muscles: MuscleDef[], samplesPerMuscle = 7): MuscleSDFProxy[] {
  return muscles.map((m) => {
    const centers = m.stations.map((s) => s.center);
    const radiiArr = m.stations.map((s) => s.radii);
    const frontRef = m.stations[0]?.frontRef ?? [0, 0, 1];
    const samples: MuscleSDFSample[] = [];
    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];

    for (let i = 0; i < samplesPerMuscle; i++) {
      const t = i / (samplesPerMuscle - 1);
      const center = evalCatmullRomVec3(centers, t);
      const tPrev = evalCatmullRomVec3(centers, Math.max(0, t - 0.03));
      const tNext = evalCatmullRomVec3(centers, Math.min(1, t + 0.03));
      const { front, side } = buildOrthonormalFrame(sub3(tNext, tPrev), frontRef);
      const rRaw = evalCatmullRom4(radiiArr, t);
      const endTaper = 0.65 + 0.35 * Math.sin(t * Math.PI);
      const radii: [number, number, number, number] = [
        rRaw[0] * endTaper,
        rRaw[1] * endTaper,
        rRaw[2] * endTaper,
        rRaw[3] * endTaper,
      ];
      const maxR = Math.max(radii[0], radii[1], radii[2], radii[3]) + 0.025;
      for (let k = 0; k < 3; k++) {
        if (center[k] - maxR < min[k]) min[k] = center[k] - maxR;
        if (center[k] + maxR > max[k]) max[k] = center[k] + maxR;
      }
      samples.push({ center, front, side, radii });
    }
    return { id: m.id, boneId: m.boneId, min, max, samples };
  });
}

export function evaluateMuscleProxiesSDF(p: Vec3, proxies: MuscleSDFProxy[]): number {
  let minD = Infinity;
  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    if (
      p[0] < pr.min[0] ||
      p[0] > pr.max[0] ||
      p[1] < pr.min[1] ||
      p[1] > pr.max[1] ||
      p[2] < pr.min[2] ||
      p[2] > pr.max[2]
    ) {
      continue;
    }
    const samples = pr.samples;
    for (let j = 0; j < samples.length; j++) {
      const s = samples[j];
      const dx = p[0] - s.center[0];
      const dy = p[1] - s.center[1];
      const dz = p[2] - s.center[2];

      const pFront = dx * s.front[0] + dy * s.front[1] + dz * s.front[2];
      const pSide = dx * s.side[0] + dy * s.side[1] + dz * s.side[2];
      const pTangSq = Math.max(0, dx * dx + dy * dy + dz * dz - pFront * pFront - pSide * pSide);

      const rf = pFront >= 0 ? s.radii[0] : s.radii[1];
      const rs = pSide >= 0 ? s.radii[2] : s.radii[3];
      const rt = (rf + rs) * 0.55;

      const qx = pFront / rf;
      const qy = pSide / rs;
      const qzSq = pTangSq / (rt * rt);
      const qLen = Math.sqrt(qx * qx + qy * qy + qzSq);
      const d = (qLen - 1.0) * Math.min(rf, rs);
      if (d < minD) minD = d;
    }
  }
  return minD;
}

/**
 * Finds the nearest muscle surface relative to point `p` (optionally filtered to eligible bone IDs),
 * returning distance, the muscle's driving boneId, and an outward unit normal from that muscle.
 */
export function evaluateNearestMuscle(
  p: Vec3,
  proxies: MuscleSDFProxy[],
  allowedBoneIds?: Set<string>,
): { dist: number; boneId: string | null; normal: Vec3 } {
  let minD = Infinity;
  let bestBoneId: string | null = null;
  let bestCenter: Vec3 = [p[0], p[1], p[2]];

  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    if (allowedBoneIds && !allowedBoneIds.has(pr.boneId)) continue;
    if (
      p[0] < pr.min[0] - 0.18 ||
      p[0] > pr.max[0] + 0.18 ||
      p[1] < pr.min[1] - 0.18 ||
      p[1] > pr.max[1] + 0.18 ||
      p[2] < pr.min[2] - 0.18 ||
      p[2] > pr.max[2] + 0.18
    ) {
      continue;
    }
    const samples = pr.samples;
    for (let j = 0; j < samples.length; j++) {
      const s = samples[j];
      const dx = p[0] - s.center[0];
      const dy = p[1] - s.center[1];
      const dz = p[2] - s.center[2];

      const pFront = dx * s.front[0] + dy * s.front[1] + dz * s.front[2];
      const pSide = dx * s.side[0] + dy * s.side[1] + dz * s.side[2];
      const pTangSq = Math.max(0, dx * dx + dy * dy + dz * dz - pFront * pFront - pSide * pSide);

      const rf = pFront >= 0 ? s.radii[0] : s.radii[1];
      const rs = pSide >= 0 ? s.radii[2] : s.radii[3];
      const rt = (rf + rs) * 0.55;

      const qx = pFront / rf;
      const qy = pSide / rs;
      const qzSq = pTangSq / (rt * rt);
      const qLen = Math.sqrt(qx * qx + qy * qy + qzSq);
      const d = (qLen - 1.0) * Math.min(rf, rs);
      if (d < minD) {
        minD = d;
        bestBoneId = pr.boneId;
        bestCenter = s.center;
      }
    }
  }

  const nx = p[0] - bestCenter[0];
  const ny = p[1] - bestCenter[1];
  const nz = p[2] - bestCenter[2];
  const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);
  const normal: Vec3 = nLen > 1e-5 ? [nx / nLen, ny / nLen, nz / nLen] : [0, 0, 1];
  return { dist: minD, boneId: bestBoneId, normal };
}

export function applyMuscleNodeEdit(
  muscles: MuscleDef[],
  muscleId: string,
  stationIndex: number,
  nodeIndex: number,
  worldPoint: Vec3,
  mirrorX: boolean,
): MuscleDef[] {
  const target = muscles.find((m) => m.id === muscleId);
  if (!target) return muscles;
  const frames = getMuscleStationFrames(target);
  const frame = frames[stationIndex];
  const st = target.stations[stationIndex];
  if (!frame || !st) return muscles;

  const updated = muscles.map((m) => ({
    ...m,
    stations: m.stations.map((s) => ({
      center: [...s.center] as Vec3,
      frontRef: [...s.frontRef] as Vec3,
      radii: [...s.radii] as [number, number, number, number],
    })),
  }));

  const mEdit = updated.find((m) => m.id === muscleId)!;
  const mMirror =
    mirrorX && target.mirrorId ? updated.find((m) => m.id === target.mirrorId) : undefined;

  if (nodeIndex === -1) {
    mEdit.stations[stationIndex].center = [...worldPoint];
    if (mMirror) {
      mMirror.stations[stationIndex].center = [-worldPoint[0], worldPoint[1], worldPoint[2]];
    }
  } else if (nodeIndex >= 0 && nodeIndex < 4) {
    const dir = frame.nodeDirs[nodeIndex];
    const proj = dot3(sub3(worldPoint, frame.center), dir);
    const clampedR = Math.max(0.008, Math.min(0.18, proj));
    mEdit.stations[stationIndex].radii[nodeIndex] = clampedR;
    if (mMirror) {
      const mirrorNodeIdx = nodeIndex === 2 ? 3 : nodeIndex === 3 ? 2 : nodeIndex;
      mMirror.stations[stationIndex].radii[mirrorNodeIdx] = clampedR;
    }
  }

  return updated;
}

export { dist3, len3, normalize3 };
