/*
 * Purpose: Builds per-muscle SDF proxies and evaluates muscle field distances.
 * Inputs: MuscleDef[], query point Vec3, per-muscle radii/regional falloff.
 * Outputs: MuscleSDFProxy[], MuscleSDFSample, and blended muscle SDF values.
 * To change skin/fascia SDF evaluation, edit skinSdf.ts / fasciaTracts.ts; not this file.
 */
import { buildOrthonormalFrame, evalCatmullRom4, evalCatmullRomVec3, sub3 } from './math';
import type { MuscleDef, MuscleRegion, Vec3 } from './types';

export interface MuscleSDFSample {
  center: Vec3;
  tangent: Vec3;
  front: Vec3;
  side: Vec3;
  radii: [number, number, number, number];
}

export interface MuscleSDFProxy {
  id: string;
  boneId: string;
  side: 'L' | 'R' | 'C';
  group: 'torso' | 'arm' | 'leg';
  region?: MuscleRegion;
  min: Vec3;
  max: Vec3;
  samples: MuscleSDFSample[];
}

export function buildMuscleSDFProxies(
  muscles: MuscleDef[],
  samplesPerMuscle = 16,
): MuscleSDFProxy[] {
  const count = Math.max(4, samplesPerMuscle);
  return muscles.map((m) => {
    const centers = m.stations.map((s) => s.center);
    const radiiArr = m.stations.map((s) => s.radii);
    const frontRef = m.stations[0]?.frontRef ?? [0, 0, 1];
    const samples: MuscleSDFSample[] = [];
    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];

    for (let i = 0; i < count; i++) {
      const t = i / (count - 1);
      const center = evalCatmullRomVec3(centers, t);
      const tPrev = evalCatmullRomVec3(centers, Math.max(0, t - 0.025));
      const tNext = evalCatmullRomVec3(centers, Math.min(1, t + 0.025));
      const { tangent, front, side } = buildOrthonormalFrame(sub3(tNext, tPrev), frontRef);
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
      samples.push({ center, tangent, front, side, radii });
    }
    return {
      id: m.id,
      boneId: m.boneId,
      side: m.side,
      group: m.group,
      region: m.region,
      min,
      max,
      samples,
    };
  });
}

/**
 * Evaluates a continuous segment-interpolated SDF for a single muscle proxy
 * (eliminating the discrete ellipsoid beads produced by point-sample unions).
 */
export function evalSingleMuscleProxy(
  p: Vec3,
  pr: MuscleSDFProxy,
  outClosestCenter?: Vec3,
): number {
  const samples = pr.samples;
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

  if (outClosestCenter) {
    outClosestCenter[0] = cx;
    outClosestCenter[1] = cy;
    outClosestCenter[2] = cz;
  }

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

  const EPS_Q = 0.005;
  const tf = 0.5 + (0.5 * pFront) / Math.sqrt(pFront * pFront + EPS_Q * EPS_Q);
  const ts = 0.5 + (0.5 * pSide) / Math.sqrt(pSide * pSide + EPS_Q * EPS_Q);
  const rf = r1 + (r0 - r1) * tf;
  const rs = r3 + (r2 - r3) * ts;

  let axialTerm = 0;
  const ra = (rf + rs) * 0.45;
  if ((bestSeg === 0 && bestU <= 1e-4 && pAxial < 0) ||
      (bestSeg === samples.length - 2 && bestU >= 1 - 1e-4 && pAxial > 0)) {
    axialTerm = pAxial / ra;
  }

  const qx = pFront / rf;
  const qy = pSide / rs;
  const k0 = Math.sqrt(qx * qx + qy * qy + axialTerm * axialTerm);
  if (k0 < 1e-6) return -Math.min(rf, rs);
  const k1 = Math.sqrt((qx / rf) * (qx / rf) + (qy / rs) * (qy / rs) + (axialTerm / ra) * (axialTerm / ra));
  return (k0 * (k0 - 1.0)) / Math.max(1e-6, k1);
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
    const d = evalSingleMuscleProxy(p, pr);
    if (d < minD) minD = d;
  }
  return minD;
}

const _tmpMuscleCenter: Vec3 = [0, 0, 0];

/**
 * Finds the nearest muscle surface relative to point `p` (optionally filtered to eligible bone IDs),
 * returning distance, the muscle's driving boneId, and an outward unit normal from that muscle.
 */
export function evaluateNearestMuscle(
  p: Vec3,
  proxies: MuscleSDFProxy[],
  allowedBoneIds?: Set<string>,
): { dist: number; boneId: string | null; normal: Vec3; muscleIndex: number } {
  let minD = Infinity;
  let bestBoneId: string | null = null;
  let bestIndex = -1;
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
    const d = evalSingleMuscleProxy(p, pr, _tmpMuscleCenter);
    if (d < minD) {
      minD = d;
      bestBoneId = pr.boneId;
      bestIndex = i;
      bestCenter = [_tmpMuscleCenter[0], _tmpMuscleCenter[1], _tmpMuscleCenter[2]];
    }
  }

  const nx = p[0] - bestCenter[0];
  const ny = p[1] - bestCenter[1];
  const nz = p[2] - bestCenter[2];
  const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);
  const normal: Vec3 = nLen > 1e-5 ? [nx / nLen, ny / nLen, nz / nLen] : [0, 0, 1];
  return { dist: minD, boneId: bestBoneId, normal, muscleIndex: bestIndex };
}
