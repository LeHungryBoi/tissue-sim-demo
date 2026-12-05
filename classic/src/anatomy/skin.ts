import {
  add3,
  buildOrthonormalFrame,
  dot3,
  evalCatmullRom4,
  evalCatmullRomVec3,
  scale3,
  smoothMin,
  sub3,
} from './math';
import { buildMuscleSDFProxies, evaluateMuscleProxiesSDF } from './muscles';
import { closestPointOnSegment, getJointMap } from './skeleton';
import { extractSurfaceNetsMesh } from './surfaceNets';
import type {
  FatVoxel,
  MuscleDef,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  SkinRing,
  UnifiedSkinMeshData,
  Vec3,
} from './types';

function mirrorRings(rings: SkinRing[]): SkinRing[] {
  return rings.map((r) => ({
    ...r,
    id: r.id.replace('_L', '_R'),
    label: r.label.replace('Left', 'Right'),
    center: [-r.center[0], r.center[1], r.center[2]],
    axis: [-r.axis[0], r.axis[1], r.axis[2]],
    frontRef: [-r.frontRef[0], r.frontRef[1], r.frontRef[2]],
    radii: [r.radii[0], r.radii[1], r.radii[3], r.radii[2]],
  }));
}

/**
 * Anatomically proportioned outer skin envelope rings parameterized by `bodyFat` (0.0 lean .. 1.0 heavy).
 * Defaults to a noticeably plump build (0.58) so subcutaneous fat and soft-body jiggle are immediately visible.
 */
export function createDefaultSkinBranches(bodyFat = 0.58, muscleMass = 0.45): SkinBranch[] {
  const f = Math.max(0, Math.min(1, bodyFat));
  const m = Math.max(0, Math.min(1, muscleMass));
  // Baseline at 0.45 is 0 adjustment; <0.45 trims slightly, >0.45 adds heroic muscular silhouette
  const mDelta = m <= 0.45 ? ((m - 0.45) / 0.45) * 0.55 : (m - 0.45) / 0.55;

  const fatExtra = Math.max(0, f - 0.5);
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
        center: [0, 0.818, -0.005],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.072 + 0.048 * f + 0.01 * mDelta,
          0.092 + 0.048 * f + 0.014 * mDelta,
          0.118 + 0.04 * f + 0.01 * mDelta,
          0.118 + 0.04 * f + 0.01 * mDelta,
        ],
      },
      {
        id: 'hips',
        label: 'Hip & Glutes Ring',
        center: [0, 0.912, -0.002],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.106 + 0.08 * f + 0.016 * mDelta,
          0.12 + 0.066 * f + 0.024 * mDelta,
          0.164 + 0.044 * f + 0.016 * mDelta,
          0.164 + 0.044 * f + 0.016 * mDelta,
        ],
      },
      {
        id: 'waist',
        label: 'Waist & Belly Ring',
        center: [0, 1.055, 0.004 + 0.014 * f],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.1 + 0.104 * f + 0.018 * mDelta,
          0.11 + 0.056 * f + 0.022 * mDelta,
          0.148 + 0.05 * f + 0.018 * mDelta,
          0.148 + 0.05 * f + 0.018 * mDelta,
        ],
      },
      {
        id: 'chest',
        label: 'Chest & Ribs Ring',
        center: [0, 1.245, 0.006],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.128 + 0.066 * f + 0.034 * mDelta,
          0.12 + 0.048 * f + 0.032 * mDelta,
          0.166 + 0.028 * f + 0.028 * mDelta,
          0.166 + 0.028 * f + 0.028 * mDelta,
        ],
      },
      {
        id: 'shoulders',
        label: 'Shoulder & Traps Ring',
        center: [0, 1.358, -0.006],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.09 + 0.028 * f + 0.026 * mDelta,
          0.096 + 0.036 * f + 0.032 * mDelta,
          0.202 + 0.024 * f + 0.036 * mDelta,
          0.202 + 0.024 * f + 0.036 * mDelta,
        ],
      },
      {
        id: 'neckBase',
        label: 'Neck Base Ring',
        center: [0, 1.43, -0.004],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.056 + 0.018 * f + 0.016 * mDelta,
          0.066 + 0.02 * f + 0.026 * mDelta,
          0.076 + 0.02 * f + 0.034 * mDelta,
          0.076 + 0.02 * f + 0.034 * mDelta,
        ],
      },
      {
        id: 'neckCut',
        label: 'Neck Cutoff',
        center: [0, 1.505, 0.0],
        axis: [0, 1, 0],
        frontRef: [0, 0, 1],
        radii: [
          0.052 + 0.014 * f + 0.008 * mDelta,
          0.054 + 0.014 * f + 0.01 * mDelta,
          0.054 + 0.014 * f + 0.01 * mDelta,
          0.054 + 0.014 * f + 0.01 * mDelta,
        ],
        isCutoff: true,
      },
    ],
  };

  const armShift = Math.max(0, mDelta) * 0.024 + fatExtra * 0.016;
  const armLRings: SkinRing[] = [
    {
      id: 'armSocket_L',
      label: 'Left Shoulder Cap',
      center: [0.208 + 0.012 * f + armShift * 0.75, 1.348, -0.01],
      axis: [0.42, -0.9, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.064 + 0.018 * f + 0.018 * mDelta,
        0.064 + 0.018 * f + 0.018 * mDelta,
        0.046 + 0.012 * f + 0.012 * mDelta,
        0.056 + 0.016 * f + 0.016 * mDelta,
      ],
    },
    {
      id: 'upperArm_L',
      label: 'Left Upper Arm',
      center: [0.268 + 0.014 * f + armShift * 0.85, 1.232, -0.016],
      axis: [0.42, -0.9, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.056 + 0.019 * f + 0.02 * mDelta,
        0.058 + 0.021 * f + 0.02 * mDelta,
        0.044 + 0.01 * f + 0.01 * mDelta,
        0.055 + 0.016 * f + 0.016 * mDelta,
      ],
    },
    {
      id: 'elbow_L',
      label: 'Left Elbow',
      center: [0.324 + 0.012 * f + armShift * 0.85, 1.12, -0.024],
      axis: [0.42, -0.9, 0.12],
      frontRef: [0, 0, 1],
      radii: [
        0.048 + 0.014 * f + 0.012 * mDelta,
        0.048 + 0.014 * f + 0.012 * mDelta,
        0.044 + 0.011 * f + 0.01 * mDelta,
        0.046 + 0.012 * f + 0.01 * mDelta,
      ],
    },
    {
      id: 'forearm_L',
      label: 'Left Forearm',
      center: [0.372 + 0.01 * f + armShift * 0.65, 1.015, -0.002],
      axis: [0.42, -0.9, 0.14],
      frontRef: [0, 0, 1],
      radii: [
        0.045 + 0.013 * f + 0.015 * mDelta,
        0.045 + 0.013 * f + 0.015 * mDelta,
        0.042 + 0.011 * f + 0.012 * mDelta,
        0.045 + 0.013 * f + 0.014 * mDelta,
      ],
    },
    {
      id: 'wristCut_L',
      label: 'Left Wrist Cutoff',
      center: [0.418 + 0.006 * f + armShift * 0.4, 0.895, 0.028],
      axis: [0.42, -0.9, 0.14],
      frontRef: [0, 0, 1],
      radii: [
        0.029 + 0.006 * f + 0.006 * mDelta,
        0.029 + 0.006 * f + 0.006 * mDelta,
        0.034 + 0.006 * f + 0.006 * mDelta,
        0.034 + 0.006 * f + 0.006 * mDelta,
      ],
      isCutoff: true,
    },
  ];

  const legShift = Math.max(0, mDelta) * 0.012 + fatExtra * 0.014;
  const legLRings: SkinRing[] = [
    {
      id: 'hipSocket_L',
      label: 'Left Hip Root',
      center: [0.106 + 0.014 * f + legShift, 0.885, -0.006],
      axis: [0.02, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.09 + 0.036 * f + 0.016 * mDelta,
        0.104 + 0.048 * f + 0.02 * mDelta,
        0.072 + 0.016 * f + 0.012 * mDelta,
        0.088 + 0.034 * f + 0.022 * mDelta,
      ],
    },
    {
      id: 'thigh_L',
      label: 'Left Mid Thigh',
      center: [0.112 + 0.014 * f + legShift, 0.68, 0.006],
      axis: [0.02, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.078 + 0.034 * f + 0.024 * mDelta,
        0.08 + 0.04 * f + 0.024 * mDelta,
        0.068 + 0.016 * f + 0.012 * mDelta,
        0.084 + 0.032 * f + 0.026 * mDelta,
      ],
    },
    {
      id: 'knee_L',
      label: 'Left Knee',
      center: [0.114 + 0.008 * f + legShift * 0.5, 0.485, 0.012],
      axis: [0.02, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.06 + 0.016 * f + 0.01 * mDelta,
        0.056 + 0.016 * f + 0.01 * mDelta,
        0.055 + 0.013 * f + 0.008 * mDelta,
        0.058 + 0.014 * f + 0.01 * mDelta,
      ],
    },
    {
      id: 'calf_L',
      label: 'Left Calf',
      center: [0.118 + 0.008 * f + legShift * 0.5, 0.345, -0.004],
      axis: [0.02, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.052 + 0.014 * f + 0.01 * mDelta,
        0.064 + 0.018 * f + 0.02 * mDelta,
        0.052 + 0.014 * f + 0.012 * mDelta,
        0.056 + 0.016 * f + 0.016 * mDelta,
      ],
    },
    {
      id: 'ankleCut_L',
      label: 'Left Ankle Cutoff',
      center: [0.12 + 0.006 * f, 0.1, -0.006],
      axis: [0.02, -1, 0],
      frontRef: [0, 0, 1],
      radii: [
        0.032 + 0.006 * f + 0.005 * mDelta,
        0.035 + 0.006 * f + 0.005 * mDelta,
        0.034 + 0.006 * f + 0.005 * mDelta,
        0.034 + 0.006 * f + 0.005 * mDelta,
      ],
      isCutoff: true,
    },
  ];

  const armL: SkinBranch = {
    id: 'skin_arm_L',
    label: 'Left Arm Envelope',
    side: 'L',
    mirrorId: 'skin_arm_R',
    capStart: true,
    capEnd: true,
    rings: armLRings,
  };

  const armR: SkinBranch = {
    id: 'skin_arm_R',
    label: 'Right Arm Envelope',
    side: 'R',
    mirrorId: 'skin_arm_L',
    capStart: true,
    capEnd: true,
    rings: mirrorRings(armLRings),
  };

  const legL: SkinBranch = {
    id: 'skin_leg_L',
    label: 'Left Leg Envelope',
    side: 'L',
    mirrorId: 'skin_leg_R',
    capStart: true,
    capEnd: true,
    rings: legLRings,
  };

  const legR: SkinBranch = {
    id: 'skin_leg_R',
    label: 'Right Leg Envelope',
    side: 'R',
    mirrorId: 'skin_leg_L',
    capStart: true,
    capEnd: true,
    rings: mirrorRings(legLRings),
  };

  return [torso, armL, armR, legL, legR];
}

export interface SkinRingFrame {
  center: Vec3;
  front: Vec3;
  side: Vec3;
  nodePositions: [Vec3, Vec3, Vec3, Vec3];
  nodeDirs: [Vec3, Vec3, Vec3, Vec3];
}

export function getSkinBranchFrames(branch: SkinBranch): SkinRingFrame[] {
  const centers = branch.rings.map((r) => r.center);
  const n = centers.length;
  return branch.rings.map((ring, idx) => {
    let tangent: Vec3;
    if (n === 1) {
      tangent = ring.axis;
    } else if (idx === 0) {
      tangent = sub3(centers[1], centers[0]);
    } else if (idx === n - 1) {
      tangent = sub3(centers[n - 1], centers[n - 2]);
    } else {
      tangent = sub3(centers[idx + 1], centers[idx - 1]);
    }
    const { front, side } = buildOrthonormalFrame(tangent, ring.frontRef);
    const dirs: [Vec3, Vec3, Vec3, Vec3] = [
      front,
      scale3(front, -1),
      side,
      scale3(side, -1),
    ];
    const nodePositions: [Vec3, Vec3, Vec3, Vec3] = [
      add3(ring.center, scale3(dirs[0], ring.radii[0])),
      add3(ring.center, scale3(dirs[1], ring.radii[1])),
      add3(ring.center, scale3(dirs[2], ring.radii[2])),
      add3(ring.center, scale3(dirs[3], ring.radii[3])),
    ];
    return { center: ring.center, front, side, nodePositions, nodeDirs: dirs };
  });
}

export function buildSkinCageLines(branch: SkinBranch): Float32Array {
  const frames = getSkinBranchFrames(branch);
  const order = [0, 2, 1, 3];
  const verts: number[] = [];
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    for (let k = 0; k < 4; k++) {
      const a = f.nodePositions[order[k]];
      const b = f.nodePositions[order[(k + 1) % 4]];
      verts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
    }
    if (i < frames.length - 1) {
      const next = frames[i + 1];
      for (let k = 0; k < 4; k++) {
        const a = f.nodePositions[k];
        const b = next.nodePositions[k];
        verts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      }
    }
  }
  return new Float32Array(verts);
}

export interface SkinBranchSDFProxy {
  id: string;
  isStartCutoff: boolean;
  isEndCutoff: boolean;
  min: Vec3;
  max: Vec3;
  samples: {
    center: Vec3;
    tangent: Vec3;
    front: Vec3;
    side: Vec3;
    radii: [number, number, number, number];
  }[];
  startPlanePoint: Vec3;
  startNormal: Vec3;
  endPlanePoint: Vec3;
  endNormal: Vec3;
}

export function buildSkinSDFProxies(
  branches: SkinBranch[],
  samplesPerBranch = 40,
): SkinBranchSDFProxy[] {
  return branches.map((b) => {
    const centers = b.rings.map((r) => r.center);
    const radiiArr = b.rings.map((r) => r.radii);
    const frontRef = b.rings[0]?.frontRef ?? [0, 0, 1];
    const samples: SkinBranchSDFProxy['samples'] = [];
    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];

    for (let i = 0; i < samplesPerBranch; i++) {
      const t = i / (samplesPerBranch - 1);
      const center = evalCatmullRomVec3(centers, t);
      const tPrev = evalCatmullRomVec3(centers, Math.max(0, t - 0.02));
      const tNext = evalCatmullRomVec3(centers, Math.min(1, t + 0.02));
      const { tangent, front, side } = buildOrthonormalFrame(sub3(tNext, tPrev), frontRef);
      const radii = evalCatmullRom4(radiiArr, t);
      const maxR = Math.max(radii[0], radii[1], radii[2], radii[3]) + 0.05;
      for (let k = 0; k < 3; k++) {
        if (center[k] - maxR < min[k]) min[k] = center[k] - maxR;
        if (center[k] + maxR > max[k]) max[k] = center[k] + maxR;
      }
      samples.push({ center, tangent, front, side, radii });
    }

    const first = samples[0];
    const last = samples[samples.length - 1];
    return {
      id: b.id,
      isStartCutoff: Boolean(b.rings[0]?.isCutoff),
      isEndCutoff: Boolean(b.rings[b.rings.length - 1]?.isCutoff),
      min,
      max,
      samples,
      startPlanePoint: first.center,
      startNormal: scale3(first.tangent, -1),
      endPlanePoint: last.center,
      endNormal: last.tangent,
    };
  });
}

export function evalSingleBranchSDF(p: Vec3, proxy: SkinBranchSDFProxy): number {
  const samples = proxy.samples;
  let bestDistSq = Infinity;
  let bestSeg = 0;
  let bestU = 0;

  for (let i = 0; i < samples.length - 1; i++) {
    const a = samples[i].center;
    const b = samples[i + 1].center;
    const abx = b[0] - a[0];
    const aby = b[1] - a[1];
    const abz = b[2] - a[2];
    const abLenSq = abx * abx + aby * aby + abz * abz;
    let u = 0;
    if (abLenSq > 1e-10) {
      u = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby + (p[2] - a[2]) * abz) / abLenSq;
      if (u < 0) u = 0;
      else if (u > 1) u = 1;
    }
    const cx = a[0] + abx * u;
    const cy = a[1] + aby * u;
    const cz = a[2] + abz * u;
    const dx = p[0] - cx;
    const dy = p[1] - cy;
    const dz = p[2] - cz;
    const dSq = dx * dx + dy * dy + dz * dz;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestSeg = i;
      bestU = u;
    }
  }

  const s0 = samples[bestSeg];
  const s1 = samples[bestSeg + 1];
  const oma = 1 - bestU;

  const cx = s0.center[0] * oma + s1.center[0] * bestU;
  const cy = s0.center[1] * oma + s1.center[1] * bestU;
  const cz = s0.center[2] * oma + s1.center[2] * bestU;

  const fxRaw = s0.front[0] * oma + s1.front[0] * bestU;
  const fyRaw = s0.front[1] * oma + s1.front[1] * bestU;
  const fzRaw = s0.front[2] * oma + s1.front[2] * bestU;
  const fLen = Math.hypot(fxRaw, fyRaw, fzRaw) || 1;
  const fx = fxRaw / fLen;
  const fy = fyRaw / fLen;
  const fz = fzRaw / fLen;

  const sxRaw = s0.side[0] * oma + s1.side[0] * bestU;
  const syRaw = s0.side[1] * oma + s1.side[1] * bestU;
  const szRaw = s0.side[2] * oma + s1.side[2] * bestU;
  const sLen = Math.hypot(sxRaw, syRaw, szRaw) || 1;
  const sx = sxRaw / sLen;
  const sy = syRaw / sLen;
  const sz = szRaw / sLen;

  const txRaw = s0.tangent[0] * oma + s1.tangent[0] * bestU;
  const tyRaw = s0.tangent[1] * oma + s1.tangent[1] * bestU;
  const tzRaw = s0.tangent[2] * oma + s1.tangent[2] * bestU;
  const tLen = Math.hypot(txRaw, tyRaw, tzRaw) || 1;
  const tx = txRaw / tLen;
  const ty = tyRaw / tLen;
  const tz = tzRaw / tLen;

  const r0 = s0.radii[0] * oma + s1.radii[0] * bestU;
  const r1 = s0.radii[1] * oma + s1.radii[1] * bestU;
  const r2 = s0.radii[2] * oma + s1.radii[2] * bestU;
  const r3 = s0.radii[3] * oma + s1.radii[3] * bestU;

  const dx = p[0] - cx;
  const dy = p[1] - cy;
  const dz = p[2] - cz;

  const pFront = dx * fx + dy * fy + dz * fz;
  const pSide = dx * sx + dy * sy + dz * sz;
  const pAxial = dx * tx + dy * ty + dz * tz;

  const rf = pFront >= 0 ? r0 : r1;
  const rs = pSide >= 0 ? r2 : r3;

  const nx = pFront / rf;
  const ny = pSide / rs;

  // Rounded ellipsoidal cap for non-cutoff anatomical root junctions (shoulders, hips, pelvis floor)
  // Flat crisp planar cap only for true anatomical cutoffs (neckCut, wristCut, ankleCut)
  let axialTerm = 0;
  let capDist = -Infinity;
  const startCapDist = dot3(sub3(p, proxy.startPlanePoint), proxy.startNormal);
  const endCapDist = dot3(sub3(p, proxy.endPlanePoint), proxy.endNormal);

  if (proxy.isStartCutoff) {
    capDist = Math.max(capDist, startCapDist);
  } else if (bestSeg === 0 && bestU <= 0.001 && pAxial < 0) {
    const capR = (rf + rs) * 0.28;
    axialTerm = pAxial / capR;
  }

  if (proxy.isEndCutoff) {
    capDist = Math.max(capDist, endCapDist);
  } else if (bestSeg === samples.length - 2 && bestU >= 0.999 && pAxial > 0) {
    const capR = (rf + rs) * 0.28;
    axialTerm = pAxial / capR;
  }

  const radialNorm = Math.sqrt(nx * nx + ny * ny + axialTerm * axialTerm);
  const radialDist = (radialNorm - 1.0) * ((rf + rs) * 0.5);

  return capDist > -Infinity ? Math.max(radialDist, capDist) : radialDist;
}

/**
 * Evaluates anatomical union SDF of outer skin branches WITHOUT webbing across inner thighs or armpits:
 * - Left & right legs never smooth-blend with each other (only hard min).
 * - Torso blends smoothly with legs only above the pelvic crease, and with arms only at the shoulder cap.
 */
export function evaluateSkinProxiesSDF(p: Vec3, proxies: SkinBranchSDFProxy[]): number {
  let dTorso = Infinity;
  let dArmL = Infinity;
  let dArmR = Infinity;
  let dLegL = Infinity;
  let dLegR = Infinity;

  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    if (
      p[0] < pr.min[0] - 0.04 ||
      p[0] > pr.max[0] + 0.04 ||
      p[1] < pr.min[1] - 0.04 ||
      p[1] > pr.max[1] + 0.04 ||
      p[2] < pr.min[2] - 0.04 ||
      p[2] > pr.max[2] + 0.04
    ) {
      continue;
    }
    const bd = evalSingleBranchSDF(p, pr);
    if (pr.id === 'skin_torso') dTorso = bd;
    else if (pr.id === 'skin_arm_L') dArmL = bd;
    else if (pr.id === 'skin_arm_R') dArmR = bd;
    else if (pr.id === 'skin_leg_L') dLegL = bd;
    else if (pr.id === 'skin_leg_R') dLegR = bd;
    else dTorso = dTorso === Infinity ? bd : Math.min(dTorso, bd);
  }

  // Blend legs with torso ONLY near the hip socket; keep left & right thighs strictly separate
  const kLeg = p[1] > 0.78 ? 0.028 * Math.min(1, (p[1] - 0.78) / 0.14) : 0;
  let dBody = dTorso;
  if (dLegL < Infinity) {
    dBody = dBody === Infinity ? dLegL : kLeg > 0.001 ? smoothMin(dBody, dLegL, kLeg) : Math.min(dBody, dLegL);
  }
  if (dLegR < Infinity) {
    dBody = dBody === Infinity ? dLegR : kLeg > 0.001 ? smoothMin(dBody, dLegR, kLeg) : Math.min(dBody, dLegR);
  }

  // Blend arms smoothly across the deltoid/clavicle/pectoral cap without any vertical seam,
  // while keeping kArm = 0 in the underarm crease (y <= 1.27) so armpits never bridge.
  let kArm = 0;
  if (p[1] > 1.27) {
    const yT = Math.min(1, (p[1] - 1.27) / 0.08);
    const xAbs = Math.abs(p[0]);
    const xT = xAbs <= 0.24 ? 1 : xAbs >= 0.34 ? 0 : 1 - (xAbs - 0.24) / 0.1;
    kArm = 0.034 * yT * yT * (3 - 2 * yT) * (xT * xT * (3 - 2 * xT));
  }
  if (dArmL < Infinity) {
    dBody = dBody === Infinity ? dArmL : kArm > 0.001 ? smoothMin(dBody, dArmL, kArm) : Math.min(dBody, dArmL);
  }
  if (dArmR < Infinity) {
    dBody = dBody === Infinity ? dArmR : kArm > 0.001 ? smoothMin(dBody, dArmR, kArm) : Math.min(dBody, dArmR);
  }

  return dBody;
}

/**
 * Builds a single, seamless, watertight sculpted human skin mesh via Surface Nets + Taubin smoothing,
 * combining the editable skin cage with subtle anatomical muscle relief, and binds every vertex
 * to both skeleton bones (for run-cycle DQS) and nearby fat voxels (for stiffness-driven jiggle).
 */
export function buildUnifiedHumanSkinMesh(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  voxels: FatVoxel[],
): UnifiedSkinMeshData {
  const skinProxies = buildSkinSDFProxies(skinBranches, 40);
  const muscleProxies = buildMuscleSDFProxies(muscles, 7);

  // Anatomical surface sculpting:
  // - Smooth union of skin envelope & padded muscle forms, clamped so muscles sculpt rich relief
  //   within the skin envelope without bulging past it as disconnected shoulder/glute spheres
  // - Smooth cosine-windowed anterior sternum/linea-alba groove & spinal midline furrow
  const combinedSdf = (p: Vec3): number => {
    const dSkin = evaluateSkinProxiesSDF(p, skinProxies);
    const dMuscleRaw = evaluateMuscleProxiesSDF(p, muscleProxies) - 0.005;
    const dMuscle = Math.max(dMuscleRaw, dSkin - 0.012);
    let d = smoothMin(dSkin, dMuscle, 0.028);

    // Subtle, smoothly tapered linea alba & spinal midline anatomical definition on torso
    if (p[1] > 0.94 && p[1] < 1.38 && Math.abs(p[0]) < 0.034) {
      const xT = Math.abs(p[0]) / 0.034;
      const xFade = 0.5 * (1 + Math.cos(Math.PI * xT));
      const yT = (p[1] - 0.94) / 0.44;
      const yFade = Math.sin(Math.PI * yT);
      const frontAtten = p[2] > 0.04 ? 0.55 : 1.0;
      d += xFade * yFade * frontAtten * 0.006;
    }
    return d;
  };

  const boundsMin: Vec3 = [-0.58, 0.05, -0.36];
  const boundsMax: Vec3 = [0.58, 1.56, 0.40];
  const extracted = extractSurfaceNetsMesh(combinedSdf, boundsMin, boundsMax, 68, 98, 44, 4);

  const vCount = extracted.positions.length / 3;
  const boneIndices = new Uint16Array(vCount * 4);
  const boneWeights = new Float32Array(vCount * 4);
  const voxelIndices = new Int32Array(vCount * 6).fill(-1);
  const voxelWeights = new Float32Array(vCount * 6);
  const fatMobility = new Float32Array(vCount);

  const jointMap = getJointMap(joints);
  const boneSegments = bones.map((b) => ({
    id: b.id,
    a: jointMap.get(b.from)!.position,
    b: jointMap.get(b.to)!.position,
  }));

  const torsoBoneIds = new Set([
    'b_lumbar',
    'b_thorax',
    'b_neckBase',
    'b_neckCut',
    'b_sternum',
    'b_clavL',
    'b_clavR',
    'b_pelvisL',
    'b_pelvisR',
  ]);
  const armLBoneIds = new Set(['b_upperArmL', 'b_forearmL']);
  const armRBoneIds = new Set(['b_upperArmR', 'b_forearmR']);
  const legLBoneIds = new Set(['b_thighL', 'b_shinL']);
  const legRBoneIds = new Set(['b_thighR', 'b_shinR']);

  // 0: torso, 1: armL, 2: armR, 3: legL, 4: legR
  const boneZoneByIndex = boneSegments.map((seg) =>
    armLBoneIds.has(seg.id)
      ? 1
      : armRBoneIds.has(seg.id)
        ? 2
        : legLBoneIds.has(seg.id)
          ? 3
          : legRBoneIds.has(seg.id)
            ? 4
            : 0,
  );

  // Spatial hash for O(1) fat-voxel neighborhood lookup per vertex
  const cellSize = 0.095;
  const voxelBuckets = new Map<string, number[]>();
  const bucketKey = (cx: number, cy: number, cz: number) => `${cx},${cy},${cz}`;
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    const cx = Math.floor(v.x / cellSize);
    const cy = Math.floor(v.y / cellSize);
    const cz = Math.floor(v.z / cellSize);
    const k = bucketKey(cx, cy, cz);
    let list = voxelBuckets.get(k);
    if (!list) {
      list = [];
      voxelBuckets.set(k, list);
    }
    list.push(i);
  }

  const p: Vec3 = [0, 0, 0];
  const topVIdx = [-1, -1, -1, -1, -1, -1];
  const topVDist = [Infinity, Infinity, Infinity, Infinity, Infinity, Infinity];
  const twoSigmaSqBone = 2 * 0.082 * 0.082;
  const twoSigmaSqVoxel = 2 * 0.056 * 0.056;
  const rawBoneW = new Float32Array(bones.length);

  const smoothstep = (e0: number, e1: number, x: number): number => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  const boneIdxById = new Map<string, number>();
  bones.forEach((b, idx) => boneIdxById.set(b.id, idx));

  const jShoulderL = jointMap.get('shoulderL')!.position;
  const jElbowL = jointMap.get('elbowL')!.position;
  const jWristL = jointMap.get('wristCutL')!.position;
  const jShoulderR = jointMap.get('shoulderR')!.position;
  const jElbowR = jointMap.get('elbowR')!.position;
  const jWristR = jointMap.get('wristCutR')!.position;
  const jHipL = jointMap.get('hipL')!.position;
  const jKneeL = jointMap.get('kneeL')!.position;
  const jAnkleL = jointMap.get('ankleCutL')!.position;
  const jHipR = jointMap.get('hipR')!.position;
  const jKneeR = jointMap.get('kneeR')!.position;
  const jAnkleR = jointMap.get('ankleCutR')!.position;

  const normDir = (a: Vec3, b: Vec3): Vec3 => {
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    const l = Math.hypot(dx, dy, dz) || 1;
    return [dx / l, dy / l, dz / l];
  };
  const makeBisector = (d1: Vec3, d2: Vec3): Vec3 => {
    const bx = d1[0] + d2[0], by = d1[1] + d2[1], bz = d1[2] + d2[2];
    const l = Math.hypot(bx, by, bz) || 1;
    return [bx / l, by / l, bz / l];
  };

  const upperDirL = normDir(jShoulderL, jElbowL);
  const foreDirL = normDir(jElbowL, jWristL);
  const elbowBisectL = makeBisector(upperDirL, foreDirL);

  const upperDirR = normDir(jShoulderR, jElbowR);
  const foreDirR = normDir(jElbowR, jWristR);
  const elbowBisectR = makeBisector(upperDirR, foreDirR);

  const thighDirL = normDir(jHipL, jKneeL);
  const shinDirL = normDir(jKneeL, jAnkleL);
  const kneeBisectL = makeBisector(thighDirL, shinDirL);

  const thighDirR = normDir(jHipR, jKneeR);
  const shinDirR = normDir(jKneeR, jAnkleR);
  const kneeBisectR = makeBisector(thighDirR, shinDirR);

  const biUpperL = boneIdxById.get('b_upperArmL')!;
  const biForeL = boneIdxById.get('b_forearmL')!;
  const biClavL = boneIdxById.get('b_clavL')!;
  const biUpperR = boneIdxById.get('b_upperArmR')!;
  const biForeR = boneIdxById.get('b_forearmR')!;
  const biClavR = boneIdxById.get('b_clavR')!;
  const biThighL = boneIdxById.get('b_thighL')!;
  const biShinL = boneIdxById.get('b_shinL')!;
  const biPelvisL = boneIdxById.get('b_pelvisL')!;
  const biThighR = boneIdxById.get('b_thighR')!;
  const biShinR = boneIdxById.get('b_shinR')!;
  const biPelvisR = boneIdxById.get('b_pelvisR')!;
  const biThorax = boneIdxById.get('b_thorax')!;

  for (let v = 0; v < vCount; v++) {
    p[0] = extracted.positions[v * 3];
    p[1] = extracted.positions[v * 3 + 1];
    p[2] = extracted.positions[v * 3 + 2];

    // Classify vertex anatomically by per-branch SDF distances so junction seams blend C1-continuously
    let bestBranchId = 'skin_torso';
    let bestBranchSdf = Infinity;
    let dTorsoV = Infinity;
    let dArmLV = Infinity;
    let dArmRV = Infinity;
    let dLegLV = Infinity;
    let dLegRV = Infinity;
    for (let pi = 0; pi < skinProxies.length; pi++) {
      const pr = skinProxies[pi];
      const bd = evalSingleBranchSDF(p, pr);
      if (pr.id === 'skin_torso') dTorsoV = bd;
      else if (pr.id === 'skin_arm_L') dArmLV = bd;
      else if (pr.id === 'skin_arm_R') dArmRV = bd;
      else if (pr.id === 'skin_leg_L') dLegLV = bd;
      else if (pr.id === 'skin_leg_R') dLegRV = bd;
      if (bd < bestBranchSdf) {
        bestBranchSdf = bd;
        bestBranchId = pr.id;
      }
    }

    // 1. Seamless C1 torso-to-limb blending + rigid anatomical hinge-joint bone weights
    rawBoneW.fill(0);
    let wTotal = 0;

    const addTorsoWeights = (scale: number) => {
      if (scale <= 1e-5) return;
      let tSum = 0;
      const tmp = new Float32Array(bones.length);
      for (let bi = 0; bi < boneSegments.length; bi++) {
        const seg = boneSegments[bi];
        if (!torsoBoneIds.has(seg.id)) continue;
        const { distSq } = closestPointOnSegment(p, seg.a, seg.b);
        const w = Math.exp(-distSq / twoSigmaSqBone);
        tmp[bi] = w;
        tSum += w;
      }
      if (tSum > 1e-8) {
        for (let bi = 0; bi < bones.length; bi++) {
          if (tmp[bi] > 0) {
            const addW = (tmp[bi] / tSum) * scale;
            rawBoneW[bi] += addW;
            wTotal += addW;
          }
        }
      }
    };

    const addArmWeights = (isL: boolean, scale: number) => {
      if (scale <= 1e-5) return;
      const sh = isL ? jShoulderL : jShoulderR;
      const el = isL ? jElbowL : jElbowR;
      const uDir = isL ? upperDirL : upperDirR;
      const bisect = isL ? elbowBisectL : elbowBisectR;

      const dElbow = (p[0] - el[0]) * bisect[0] + (p[1] - el[1]) * bisect[1] + (p[2] - el[2]) * bisect[2];
      const foreFrac = smoothstep(-0.036, 0.036, dElbow);

      const dShoulder = (p[0] - sh[0]) * uDir[0] + (p[1] - sh[1]) * uDir[1] + (p[2] - sh[2]) * uDir[2];
      const shBlend = 1.0 - smoothstep(-0.025, 0.072, dShoulder);

      const wUpper = (1.0 - foreFrac) * (1.0 - shBlend * 0.55) * scale;
      const wFore = foreFrac * scale;
      const wClav = shBlend * 0.4 * scale;
      const wThorax = shBlend * 0.15 * scale;

      rawBoneW[isL ? biUpperL : biUpperR] += wUpper;
      rawBoneW[isL ? biForeL : biForeR] += wFore;
      rawBoneW[isL ? biClavL : biClavR] += wClav;
      rawBoneW[biThorax] += wThorax;
      wTotal += wUpper + wFore + wClav + wThorax;
    };

    const addLegWeights = (isL: boolean, scale: number) => {
      if (scale <= 1e-5) return;
      const hp = isL ? jHipL : jHipR;
      const kn = isL ? jKneeL : jKneeR;
      const tDir = isL ? thighDirL : thighDirR;
      const bisect = isL ? kneeBisectL : kneeBisectR;

      const dKnee = (p[0] - kn[0]) * bisect[0] + (p[1] - kn[1]) * bisect[1] + (p[2] - kn[2]) * bisect[2];
      const shinFrac = smoothstep(-0.044, 0.044, dKnee);

      const dHip = (p[0] - hp[0]) * tDir[0] + (p[1] - hp[1]) * tDir[1] + (p[2] - hp[2]) * tDir[2];
      const hipBlend = 1.0 - smoothstep(-0.03, 0.095, dHip);

      const wThigh = (1.0 - shinFrac) * (1.0 - hipBlend * 0.48) * scale;
      const wShin = shinFrac * scale;
      const wPelvis = hipBlend * 0.48 * scale;

      rawBoneW[isL ? biThighL : biThighR] += wThigh;
      rawBoneW[isL ? biShinL : biShinR] += wShin;
      rawBoneW[isL ? biPelvisL : biPelvisR] += wPelvis;
      wTotal += wThigh + wShin + wPelvis;
    };

    const isLeftSide = p[0] >= 0;
    const dArmSide = isLeftSide ? dArmLV : dArmRV;
    const dLegSide = isLeftSide ? dLegLV : dLegRV;
    const armVsTorsoDiff = dTorsoV - dArmSide;
    const legVsTorsoDiff = dTorsoV - dLegSide;

    if (
      (bestBranchId === 'skin_arm_L' || bestBranchId === 'skin_arm_R') &&
      armVsTorsoDiff > 0.045
    ) {
      addArmWeights(bestBranchId === 'skin_arm_L', 1.0);
    } else if (
      (bestBranchId === 'skin_leg_L' || bestBranchId === 'skin_leg_R') &&
      legVsTorsoDiff > 0.045
    ) {
      addLegWeights(bestBranchId === 'skin_leg_L', 1.0);
    } else if (p[1] > 1.24 && armVsTorsoDiff > -0.045 && Math.abs(p[0]) > 0.11) {
      const armFrac = smoothstep(-0.045, 0.045, armVsTorsoDiff) * smoothstep(1.24, 1.31, p[1]);
      addArmWeights(isLeftSide, armFrac);
      addTorsoWeights(1.0 - armFrac);
    } else if (p[1] < 0.99 && legVsTorsoDiff > -0.045 && Math.abs(p[0]) > 0.005) {
      const legFrac = smoothstep(-0.045, 0.045, legVsTorsoDiff) * smoothstep(0.005, 0.06, Math.abs(p[0]));
      addLegWeights(isLeftSide, legFrac);
      addTorsoWeights(1.0 - legFrac);
    } else {
      addTorsoWeights(1.0);
    }

    if (wTotal <= 1e-8) {
      let bestBi = 0;
      let bestD = Infinity;
      for (let bi = 0; bi < boneSegments.length; bi++) {
        const { distSq } = closestPointOnSegment(p, boneSegments[bi].a, boneSegments[bi].b);
        if (distSq < bestD) {
          bestD = distSq;
          bestBi = bi;
        }
      }
      rawBoneW[bestBi] = 1;
      wTotal = 1;
    }

    // Keep top 4 bones for this vertex
    const topBIdx = [0, 0, 0, 0];
    const topBW = [0, 0, 0, 0];
    for (let bi = 0; bi < bones.length; bi++) {
      const w = rawBoneW[bi] / wTotal;
      if (w > topBW[3]) {
        topBW[3] = w;
        topBIdx[3] = bi;
        for (let k = 3; k > 0 && topBW[k] > topBW[k - 1]; k--) {
          const tw = topBW[k - 1];
          topBW[k - 1] = topBW[k];
          topBW[k] = tw;
          const ti = topBIdx[k - 1];
          topBIdx[k - 1] = topBIdx[k];
          topBIdx[k] = ti;
        }
      }
    }
    const topSum = topBW[0] + topBW[1] + topBW[2] + topBW[3] || 1;
    for (let k = 0; k < 4; k++) {
      boneIndices[v * 4 + k] = topBIdx[k];
      boneWeights[v * 4 + k] = topBW[k] / topSum;
    }

    // 2. Bind to up to 6 compatible fat voxels with smooth Gaussian falloff (never cross-contaminating limbs)
    topVIdx.fill(-1);
    topVDist.fill(Infinity);
    const cx = Math.floor(p[0] / cellSize);
    const cy = Math.floor(p[1] / cellSize);
    const cz = Math.floor(p[2] / cellSize);

    for (let ox = -1; ox <= 1; ox++) {
      for (let oy = -1; oy <= 1; oy++) {
        for (let oz = -1; oz <= 1; oz++) {
          const list = voxelBuckets.get(bucketKey(cx + ox, cy + oy, cz + oz));
          if (!list) continue;
          for (let li = 0; li < list.length; li++) {
            const vi = list[li];
            const fv = voxels[vi];
            const bz = boneZoneByIndex[fv.boneIndex];
            if (bestBranchId === 'skin_arm_L' && bz !== 1 && !(bz === 0 && p[1] > 1.26)) continue;
            if (bestBranchId === 'skin_arm_R' && bz !== 2 && !(bz === 0 && p[1] > 1.26)) continue;
            if (bestBranchId === 'skin_leg_L' && (bz === 1 || bz === 2 || bz === 4)) continue;
            if (bestBranchId === 'skin_leg_R' && (bz === 1 || bz === 2 || bz === 3)) continue;
            if (bestBranchId === 'skin_torso') {
              if ((bz === 1 || bz === 2) && p[1] <= 1.26) continue;
              if (bz === 3 && p[0] < -0.02) continue;
              if (bz === 4 && p[0] > 0.02) continue;
            }

            const dx = p[0] - fv.x;
            const dy = p[1] - fv.y;
            const dz = p[2] - fv.z;
            const distSq = dx * dx + dy * dy + dz * dz;
            if (distSq > 0.021) continue; // > ~14.5cm
            if (distSq < topVDist[5]) {
              topVDist[5] = distSq;
              topVIdx[5] = vi;
              for (let k = 5; k > 0 && topVDist[k] < topVDist[k - 1]; k--) {
                const td = topVDist[k - 1];
                topVDist[k - 1] = topVDist[k];
                topVDist[k] = td;
                const ti = topVIdx[k - 1];
                topVIdx[k - 1] = topVIdx[k];
                topVIdx[k] = ti;
              }
            }
          }
        }
      }
    }

    let vwSum = 0;
    let avgThick = 0;
    for (let k = 0; k < 6; k++) {
      const vi = topVIdx[k];
      voxelIndices[v * 6 + k] = vi;
      if (vi >= 0) {
        const w = Math.exp(-topVDist[k] / twoSigmaSqVoxel);
        voxelWeights[v * 6 + k] = w;
        vwSum += w;
        avgThick += w * Math.min(1, voxels[vi].muscleDist / 0.042);
      }
    }
    if (vwSum > 1e-8) {
      for (let k = 0; k < 6; k++) {
        voxelWeights[v * 6 + k] /= vwSum;
      }
      fatMobility[v] = 0.35 + 0.65 * (avgThick / vwSum);
    } else {
      fatMobility[v] = 0.08;
    }
  }

  // 3. Topological Laplacian smoothing on boneWeights AND fatMobility across mesh edges
  // Eliminates any sharp skin stretching or hard fat/muscle boundary transitions
  const triCount = extracted.indices.length;
  const mobAccum = new Float32Array(vCount);
  const mobCounts = new Uint16Array(vCount);
  for (let pass = 0; pass < 4; pass++) {
    mobAccum.fill(0);
    mobCounts.fill(0);
    for (let t = 0; t < triCount; t += 3) {
      const a = extracted.indices[t];
      const b = extracted.indices[t + 1];
      const c = extracted.indices[t + 2];
      mobAccum[a] += fatMobility[b] + fatMobility[c];
      mobCounts[a] += 2;
      mobAccum[b] += fatMobility[a] + fatMobility[c];
      mobCounts[b] += 2;
      mobAccum[c] += fatMobility[a] + fatMobility[b];
      mobCounts[c] += 2;
    }
    for (let v = 0; v < vCount; v++) {
      if (mobCounts[v] > 0) {
        fatMobility[v] = fatMobility[v] * 0.45 + (mobAccum[v] / mobCounts[v]) * 0.55;
      }
    }
  }

  // Light 1-pass Laplacian seam feathering on per-bone skinning weights (preserves crisp elbow/knee hinges)
  const boneCount = bones.length;
  const denseW = new Float32Array(vCount * boneCount);
  for (let v = 0; v < vCount; v++) {
    const vOff = v * boneCount;
    for (let k = 0; k < 4; k++) {
      denseW[vOff + boneIndices[v * 4 + k]] += boneWeights[v * 4 + k];
    }
  }
  const denseAccum = new Float32Array(vCount * boneCount);
  for (let pass = 0; pass < 1; pass++) {
    denseAccum.fill(0);
    mobCounts.fill(0);
    for (let t = 0; t < triCount; t += 3) {
      const a = extracted.indices[t];
      const b = extracted.indices[t + 1];
      const c = extracted.indices[t + 2];
      const aOff = a * boneCount;
      const bOff = b * boneCount;
      const cOff = c * boneCount;
      for (let bi = 0; bi < boneCount; bi++) {
        const wa = denseW[aOff + bi];
        const wb = denseW[bOff + bi];
        const wc = denseW[cOff + bi];
        denseAccum[aOff + bi] += wb + wc;
        denseAccum[bOff + bi] += wa + wc;
        denseAccum[cOff + bi] += wa + wb;
      }
      mobCounts[a] += 2;
      mobCounts[b] += 2;
      mobCounts[c] += 2;
    }
    for (let v = 0; v < vCount; v++) {
      const cnt = mobCounts[v];
      if (cnt === 0) continue;
      const vOff = v * boneCount;
      const invCnt = 1 / cnt;
      for (let bi = 0; bi < boneCount; bi++) {
        denseW[vOff + bi] = denseW[vOff + bi] * 0.8 + denseAccum[vOff + bi] * invCnt * 0.2;
      }
    }
  }
  for (let v = 0; v < vCount; v++) {
    const vOff = v * boneCount;
    const topBIdx = [0, 0, 0, 0];
    const topBW = [0, 0, 0, 0];
    for (let bi = 0; bi < boneCount; bi++) {
      const w = denseW[vOff + bi];
      if (w > topBW[3]) {
        topBW[3] = w;
        topBIdx[3] = bi;
        for (let k = 3; k > 0 && topBW[k] > topBW[k - 1]; k--) {
          const tw = topBW[k - 1];
          topBW[k - 1] = topBW[k];
          topBW[k] = tw;
          const ti = topBIdx[k - 1];
          topBIdx[k - 1] = topBIdx[k];
          topBIdx[k] = ti;
        }
      }
    }
    const topSum = topBW[0] + topBW[1] + topBW[2] + topBW[3] || 1;
    for (let k = 0; k < 4; k++) {
      boneIndices[v * 4 + k] = topBIdx[k];
      boneWeights[v * 4 + k] = topBW[k] / topSum;
    }
  }

  return {
    restPositions: extracted.positions,
    restNormals: extracted.normals,
    indices: extracted.indices,
    boneIndices,
    boneWeights,
    voxelIndices,
    voxelWeights,
    fatMobility,
  };
}

export function applySkinNodeEdit(
  branches: SkinBranch[],
  branchId: string,
  ringIndex: number,
  nodeIndex: number,
  worldPoint: Vec3,
  mirrorX: boolean,
): SkinBranch[] {
  const target = branches.find((b) => b.id === branchId);
  if (!target) return branches;
  const frames = getSkinBranchFrames(target);
  const frame = frames[ringIndex];
  const ring = target.rings[ringIndex];
  if (!frame || !ring) return branches;

  const updated = branches.map((b) => ({
    ...b,
    rings: b.rings.map((r) => ({
      ...r,
      center: [...r.center] as Vec3,
      axis: [...r.axis] as Vec3,
      frontRef: [...r.frontRef] as Vec3,
      radii: [...r.radii] as [number, number, number, number],
    })),
  }));

  const bEdit = updated.find((b) => b.id === branchId)!;
  const bMirror =
    mirrorX && target.mirrorId ? updated.find((b) => b.id === target.mirrorId) : undefined;

  if (nodeIndex === -1) {
    bEdit.rings[ringIndex].center = [...worldPoint];
    if (bMirror) {
      bMirror.rings[ringIndex].center = [-worldPoint[0], worldPoint[1], worldPoint[2]];
    }
  } else if (nodeIndex >= 0 && nodeIndex < 4) {
    const dir = frame.nodeDirs[nodeIndex];
    const proj = dot3(sub3(worldPoint, frame.center), dir);
    const clampedR = Math.max(0.022, Math.min(0.28, proj));
    bEdit.rings[ringIndex].radii[nodeIndex] = clampedR;

    if (bMirror) {
      const mirrorNodeIdx = nodeIndex === 2 ? 3 : nodeIndex === 3 ? 2 : nodeIndex;
      bMirror.rings[ringIndex].radii[mirrorNodeIdx] = clampedR;
    } else if (mirrorX && target.side === 'C' && (nodeIndex === 2 || nodeIndex === 3)) {
      bEdit.rings[ringIndex].radii[nodeIndex === 2 ? 3 : 2] = clampedR;
    }
  }

  return updated;
}
