/*
 * Purpose: Builds skin branch SDF proxies and evaluates the combined skin field.
 * Inputs: SkinBranch[] rings and a query point Vec3 with world-space scale.
 * Outputs: SkinBranchSDFProxy[], single-branch and combined skin SDF distances.
 * To change muscle or bone SDFs, edit muscleSdf.ts / osteologySdf.ts; not this file.
 */
import {
  buildOrthonormalFrame,
  computeDefaultDiagRadii,
  dot3,
  evalCatmullRom4,
  evalCatmullRomVec3,
  scale3,
  smoothMin,
  sub3,
} from './math';
import type { SkinBranch, Vec3 } from './types';

export interface SkinBranchSDFProxy {
  id: string;
  isStartCutoff: boolean;
  isEndCutoff: boolean;
  min: Vec3;
  max: Vec3;
  centers: Vec3[];
  radiiArr: [number, number, number, number][];
  diagRadiiArr: [number, number, number, number][] | null;
  frontRef: Vec3;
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

const _sPos: Vec3 = [0, 0, 0];
const _sDeriv: Vec3 = [0, 0, 0];

function evalCatmullRomVec3AndDeriv(
  pts: Vec3[],
  t: number,
  outPos: Vec3,
  outDeriv: Vec3,
): void {
  const n = pts.length;
  if (n === 0) {
    outPos[0] = outPos[1] = outPos[2] = 0;
    outDeriv[0] = 0;
    outDeriv[1] = 1;
    outDeriv[2] = 0;
    return;
  }
  if (n === 1) {
    outPos[0] = pts[0][0];
    outPos[1] = pts[0][1];
    outPos[2] = pts[0][2];
    outDeriv[0] = 0;
    outDeriv[1] = 1;
    outDeriv[2] = 0;
    return;
  }
  const clamped = t < 0 ? 0 : t > 1 ? 1 : t;
  const spanCount = n - 1;
  const scaled = clamped * spanCount;
  const idx = scaled >= spanCount ? spanCount - 1 : Math.floor(scaled);
  const u = scaled - idx;

  const p0 = pts[idx > 0 ? idx - 1 : 0];
  const p1 = pts[idx];
  const p2 = pts[idx + 1];
  const p3 = pts[idx + 2 < n ? idx + 2 : n - 1];

  const u2 = u * u;
  const u3 = u2 * u;
  const duScale = 0.5 * spanCount;

  for (let k = 0; k < 3; k++) {
    const a = -p0[k] + p2[k];
    const b = 2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k];
    const c = -p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k];
    outPos[k] = 0.5 * (2 * p1[k] + a * u + b * u2 + c * u3);
    outDeriv[k] = duScale * (a + 2 * b * u + 3 * c * u2);
  }
}

export function buildSkinSDFProxies(
  branches: SkinBranch[],
  samplesPerBranch = 64,
): SkinBranchSDFProxy[] {
  return branches.map((b) => {
    const centers = b.rings.map((r) => r.center);
    const radiiArr = b.rings.map((r) => r.radii);
    const hasAnyDiag = b.rings.some((r) => Boolean(r.diagRadii));
    const diagRadiiArr = hasAnyDiag
      ? b.rings.map((r) => r.diagRadii ?? computeDefaultDiagRadii(r.radii))
      : null;
    const frontRef = b.rings[0]?.frontRef ?? [0, 0, 1];
    const samples: SkinBranchSDFProxy['samples'] = [];
    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];

    for (let i = 0; i < samplesPerBranch; i++) {
      const t = i / (samplesPerBranch - 1);
      const center = evalCatmullRomVec3(centers, t);
      const tPrev = evalCatmullRomVec3(centers, Math.max(0, t - 0.015));
      const tNext = evalCatmullRomVec3(centers, Math.min(1, t + 0.015));
      const { tangent, front, side } = buildOrthonormalFrame(sub3(tNext, tPrev), frontRef);
      const radii = evalCatmullRom4(radiiArr, t);
      const diag = diagRadiiArr ? evalCatmullRom4(diagRadiiArr, t) : radii;
      const maxR =
        Math.max(radii[0], radii[1], radii[2], radii[3], diag[0], diag[1], diag[2], diag[3]) + 0.05;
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
      centers,
      radiiArr,
      diagRadiiArr,
      frontRef,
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

  const segCount = Math.max(1, samples.length - 1);
  let t = (bestSeg + bestU) / segCount;
  const maxStep = 0.75 / segCount;
  for (let iter = 0; iter < 2; iter++) {
    evalCatmullRomVec3AndDeriv(proxy.centers, t, _sPos, _sDeriv);
    const dLenSq =
      _sDeriv[0] * _sDeriv[0] + _sDeriv[1] * _sDeriv[1] + _sDeriv[2] * _sDeriv[2];
    if (dLenSq <= 1e-10) break;
    const rx = p[0] - _sPos[0];
    const ry = p[1] - _sPos[1];
    const rz = p[2] - _sPos[2];
    let dt = (rx * _sDeriv[0] + ry * _sDeriv[1] + rz * _sDeriv[2]) / dLenSq;
    if (dt > maxStep) dt = maxStep;
    else if (dt < -maxStep) dt = -maxStep;
    const nextT = t + dt;
    t = nextT < 0 ? 0 : nextT > 1 ? 1 : nextT;
  }

  evalCatmullRomVec3AndDeriv(proxy.centers, t, _sPos, _sDeriv);
  const cx = _sPos[0];
  const cy = _sPos[1];
  const cz = _sPos[2];

  const tRawLen = Math.hypot(_sDeriv[0], _sDeriv[1], _sDeriv[2]) || 1;
  const tx = _sDeriv[0] / tRawLen;
  const ty = _sDeriv[1] / tRawLen;
  const tz = _sDeriv[2] / tRawLen;

  const fr = proxy.frontRef;
  const dotFT = fr[0] * tx + fr[1] * ty + fr[2] * tz;
  let fx = fr[0] - tx * dotFT;
  let fy = fr[1] - ty * dotFT;
  let fz = fr[2] - tz * dotFT;
  let fLen = Math.hypot(fx, fy, fz);
  if (fLen < 1e-4) {
    const fbX = Math.abs(tz) < 0.85 ? 0 : 1;
    const fbZ = Math.abs(tz) < 0.85 ? 1 : 0;
    const dotFb = fbX * tx + fbZ * tz;
    fx = fbX - tx * dotFb;
    fy = -ty * dotFb;
    fz = fbZ - tz * dotFb;
    fLen = Math.hypot(fx, fy, fz) || 1;
  }
  fx /= fLen;
  fy /= fLen;
  fz /= fLen;

  let sx = ty * fz - tz * fy;
  let sy = tz * fx - tx * fz;
  let sz = tx * fy - ty * fx;
  const sLen = Math.hypot(sx, sy, sz) || 1;
  sx /= sLen;
  sy /= sLen;
  sz /= sLen;

  const radii = evalCatmullRom4(proxy.radiiArr, t);

  const dx = p[0] - cx;
  const dy = p[1] - cy;
  const dz = p[2] - cz;

  const pFront = dx * fx + dy * fy + dz * fz;
  const pSide = dx * sx + dy * sy + dz * sz;
  const pAxial = dx * tx + dy * ty + dz * tz;

  const EPS_Q = 0.008;
  const tf = 0.5 + (0.5 * pFront) / Math.sqrt(pFront * pFront + EPS_Q * EPS_Q);
  const ts = 0.5 + (0.5 * pSide) / Math.sqrt(pSide * pSide + EPS_Q * EPS_Q);
  const rf = radii[1] + (radii[0] - radii[1]) * tf;
  const rs = radii[3] + (radii[2] - radii[3]) * ts;

  let effScale = 1.0;
  if (proxy.diagRadiiArr) {
    const diagR = evalCatmullRom4(proxy.diagRadiiArr, t);
    const dFront = diagR[2] + (diagR[0] - diagR[2]) * tf;
    const dBack = diagR[3] + (diagR[1] - diagR[3]) * tf;
    const dTarget = dBack + (dFront - dBack) * ts;
    const rDiagBase = (rf * rs * Math.SQRT2) / Math.max(0.004, Math.hypot(rf, rs));
    const rSq = pFront * pFront + pSide * pSide;
    const wDiag = rSq > 1e-10 ? (4 * pFront * pFront * pSide * pSide) / (rSq * rSq) : 0;
    effScale = 1.0 + (dTarget / Math.max(0.004, rDiagBase) - 1.0) * wDiag;
  }

  const nx = pFront / (rf * effScale);
  const ny = pSide / (rs * effScale);

  let axialTerm = 0;
  let capDist = -Infinity;

  if (proxy.isStartCutoff) {
    capDist = Math.max(capDist, dot3(sub3(p, proxy.startPlanePoint), proxy.startNormal));
  } else if (t <= 1e-5 && pAxial < 0) {
    const capR = (rf + rs) * 0.28;
    axialTerm = pAxial / capR;
  }

  if (proxy.isEndCutoff) {
    capDist = Math.max(capDist, dot3(sub3(p, proxy.endPlanePoint), proxy.endNormal));
  } else if (t >= 1 - 1e-5 && pAxial > 0) {
    const capR = (rf + rs) * 0.28;
    axialTerm = pAxial / capR;
  }

  const radialNorm = Math.sqrt(nx * nx + ny * ny + axialTerm * axialTerm);
  const radialDist = (radialNorm - 1.0) * (((rf + rs) * 0.5) * effScale);

  return capDist > -Infinity ? Math.max(radialDist, capDist) : radialDist;
}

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

  let kLeg = 0;
  if (p[1] > 0.785) {
    const tL = Math.min(1, (p[1] - 0.785) / 0.125);
    kLeg = 0.038 * tL * tL * (3 - 2 * tL);
  }
  let dBody = dTorso;
  if (dLegL < Infinity) {
    dBody = dBody === Infinity ? dLegL : kLeg > 0.001 ? smoothMin(dBody, dLegL, kLeg) : Math.min(dBody, dLegL);
  }
  if (dLegR < Infinity) {
    dBody = dBody === Infinity ? dLegR : kLeg > 0.001 ? smoothMin(dBody, dLegR, kLeg) : Math.min(dBody, dLegR);
  }

  let kArm = 0;
  if (p[1] > 1.27) {
    const yT = Math.min(1, (p[1] - 1.27) / 0.07);
    const xAbs = Math.abs(p[0]);
    const xT = xAbs <= 0.25 ? 1 : xAbs >= 0.38 ? 0 : 1 - (xAbs - 0.25) / 0.13;
    kArm = 0.042 * yT * yT * (3 - 2 * yT) * (xT * xT * (3 - 2 * xT));
  }
  if (dArmL < Infinity) {
    dBody = dBody === Infinity ? dArmL : kArm > 0.001 ? smoothMin(dBody, dArmL, kArm) : Math.min(dBody, dArmL);
  }
  if (dArmR < Infinity) {
    dBody = dBody === Infinity ? dArmR : kArm > 0.001 ? smoothMin(dBody, dArmR, kArm) : Math.min(dBody, dArmR);
  }

  return dBody;
}
