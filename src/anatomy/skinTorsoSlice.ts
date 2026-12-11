/*
 * Purpose: Vertically monotonic torso slice SDF table with 8-way diagonal radii support
 *          and smooth teardrop lobe evaluator for chest, glutes, and abdominal mounds.
 * Inputs: Torso SkinBranch, vertical cap height, and query 3D points.
 * Outputs: TorsoSliceTable, buildTorsoSliceTable, evalTorsoSliceCenterZ, evalTorsoSliceSDF, evalTeardropCheekSDF.
 */
import { clamp, computeDefaultDiagRadii, evalCatmullRom4, evalCatmullRomVec3 } from './math';
import type { SkinBranch, Vec3 } from './types';

export interface TorsoSliceTable {
  yMin: number;
  yMax: number;
  count: number;
  invStepY: number;
  cz: Float32Array;
  rFront: Float32Array;
  rBack: Float32Array;
  rSideL: Float32Array;
  rSideR: Float32Array;
  diagFL: Float32Array;
  diagFR: Float32Array;
  diagBL: Float32Array;
  diagBR: Float32Array;
  hasDiag: boolean;
  capH: number;
}

/**
 * Resamples the vertically monotonic `skin_torso` Catmull-Rom branch onto uniform horizontal
 * Y slices. Evaluating torso cross-sections by Y avoids 3D closest-point swallowtail caustics
 * when bodyFat radius exceeds spine curvature radius (100%–200% fat), while preserving
 * 8-way cardinal + diagonal shaping (`diagRadii`).
 */
export function buildTorsoSliceTable(
  branch: SkinBranch,
  capH: number,
  count = 64,
): TorsoSliceTable {
  const centers = branch.rings.map((r) => r.center);
  const radiiArr = branch.rings.map((r) => r.radii);
  const hasDiag = branch.rings.some((r) => Boolean(r.diagRadii));
  const diagArr = hasDiag
    ? branch.rings.map((r) => r.diagRadii ?? computeDefaultDiagRadii(r.radii))
    : null;

  const yMin = centers[0][1];
  const yMax = centers[centers.length - 1][1];
  const cz = new Float32Array(count);
  const rFront = new Float32Array(count);
  const rBack = new Float32Array(count);
  const rSideL = new Float32Array(count);
  const rSideR = new Float32Array(count);
  const diagFL = new Float32Array(count);
  const diagFR = new Float32Array(count);
  const diagBL = new Float32Array(count);
  const diagBR = new Float32Array(count);

  const fineN = 160;
  const fineY = new Float32Array(fineN);
  for (let i = 0; i < fineN; i++) {
    fineY[i] = evalCatmullRomVec3(centers, i / (fineN - 1))[1];
  }

  for (let i = 0; i < count; i++) {
    const targetY = yMin + ((yMax - yMin) * i) / (count - 1);
    let lo = 0;
    let hi = fineN - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (fineY[mid] <= targetY) lo = mid;
      else hi = mid;
    }
    const denom = fineY[hi] - fineY[lo];
    const frac = denom > 1e-6 ? clamp((targetY - fineY[lo]) / denom, 0, 1) : 0;
    const t = (lo + frac) / (fineN - 1);
    const c = evalCatmullRomVec3(centers, t);
    const r = evalCatmullRom4(radiiArr, t);
    cz[i] = c[2];
    rFront[i] = Math.max(0.012, r[0]);
    rBack[i] = Math.max(0.012, r[1]);
    rSideL[i] = Math.max(0.012, r[2]);
    rSideR[i] = Math.max(0.012, r[3]);
    if (diagArr) {
      const d = evalCatmullRom4(diagArr, t);
      diagFL[i] = Math.max(0.012, d[0]);
      diagFR[i] = Math.max(0.012, d[1]);
      diagBL[i] = Math.max(0.012, d[2]);
      diagBR[i] = Math.max(0.012, d[3]);
    }
  }

  return {
    yMin,
    yMax,
    count,
    invStepY: (count - 1) / Math.max(1e-5, yMax - yMin),
    cz,
    rFront,
    rBack,
    rSideL,
    rSideR,
    diagFL,
    diagFR,
    diagBL,
    diagBR,
    hasDiag,
    capH,
  };
}

export function evalTorsoSliceCenterZ(py: number, tbl: TorsoSliceTable): number {
  const fIdx = clamp((py - tbl.yMin) * tbl.invStepY, 0, tbl.count - 1);
  const i0 = Math.min(tbl.count - 2, Math.floor(fIdx));
  const u = fIdx - i0;
  return tbl.cz[i0] + (tbl.cz[i0 + 1] - tbl.cz[i0]) * u;
}

export function evalTorsoSliceSDF(p: Vec3, tbl: TorsoSliceTable): number {
  const px = p[0];
  const py = p[1];
  const pz = p[2];
  const fIdx = clamp((py - tbl.yMin) * tbl.invStepY, 0, tbl.count - 1);
  const i0 = Math.min(tbl.count - 2, Math.floor(fIdx));
  const u = fIdx - i0;

  const cz = tbl.cz[i0] + (tbl.cz[i0 + 1] - tbl.cz[i0]) * u;
  const rF = tbl.rFront[i0] + (tbl.rFront[i0 + 1] - tbl.rFront[i0]) * u;
  const rB = tbl.rBack[i0] + (tbl.rBack[i0 + 1] - tbl.rBack[i0]) * u;
  const rL = tbl.rSideL[i0] + (tbl.rSideL[i0 + 1] - tbl.rSideL[i0]) * u;
  const rR = tbl.rSideR[i0] + (tbl.rSideR[i0 + 1] - tbl.rSideR[i0]) * u;

  const pFront = pz - cz;
  const EPS_Q = 0.014;
  const tf = 0.5 + (0.5 * pFront) / Math.sqrt(pFront * pFront + EPS_Q * EPS_Q);
  const ts = 0.5 + (0.5 * px) / Math.sqrt(px * px + EPS_Q * EPS_Q);
  const rf = rB + (rF - rB) * tf;
  const rs = rR + (rL - rR) * ts;

  let diagScale = 1.0;
  if (tbl.hasDiag) {
    const rSq = pFront * pFront + px * px;
    if (rSq > 1e-8) {
      const invRSq = 1.0 / rSq;
      const wDiag = 4.0 * pFront * pFront * px * px * invRSq * invRSq;
      if (wDiag > 1e-4) {
        const dFL = tbl.diagFL[i0] + (tbl.diagFL[i0 + 1] - tbl.diagFL[i0]) * u;
        const dFR = tbl.diagFR[i0] + (tbl.diagFR[i0 + 1] - tbl.diagFR[i0]) * u;
        const dBL = tbl.diagBL[i0] + (tbl.diagBL[i0 + 1] - tbl.diagBL[i0]) * u;
        const dBR = tbl.diagBR[i0] + (tbl.diagBR[i0 + 1] - tbl.diagBR[i0]) * u;
        const dFront = dFR + (dFL - dFR) * ts;
        const dBack = dBR + (dBL - dBR) * ts;
        const dQuad = dBack + (dFront - dBack) * tf;
        const rDiagBase = (rf * rs * Math.SQRT2) / Math.max(0.010, Math.hypot(rf, rs));
        diagScale = clamp(1.0 + (dQuad / Math.max(0.010, rDiagBase) - 1.0) * wDiag, 0.72, 1.38);
      }
    }
  }

  const nx = pFront / (rf * diagScale);
  const ny = px / (rs * diagScale);

  // Smooth rounded ellipsoidal pelvic floor below pelvisFloor ring (no boxy slab or hard cutoff)
  let axialTerm = 0;
  if (py < tbl.yMin) {
    axialTerm = (py - tbl.yMin) / tbl.capH;
  }

  const radialNorm = Math.sqrt(nx * nx + ny * ny + axialTerm * axialTerm);
  const rawDist = (radialNorm - 1.0) * (0.5 * (rf + rs) * diagScale);

  // Approximate vertical slope correction so smoothMin blend radii stay true on steep belly/hip curves
  const dIdx = tbl.invStepY;
  const dRfDy = ((tbl.rFront[i0 + 1] - tbl.rFront[i0]) * tf + (tbl.rBack[i0 + 1] - tbl.rBack[i0]) * (1 - tf)) * dIdx;
  const dCzDy = (tbl.cz[i0 + 1] - tbl.cz[i0]) * dIdx;
  const dRsDy = ((tbl.rSideL[i0 + 1] - tbl.rSideL[i0]) * ts + (tbl.rSideR[i0 + 1] - tbl.rSideR[i0]) * (1 - ts)) * dIdx;
  const wFront = radialNorm > 1e-4 ? Math.abs(nx) / radialNorm : 0;
  const wSide = radialNorm > 1e-4 ? Math.abs(ny) / radialNorm : 0;
  const slope = wFront * (dRfDy + (pFront >= 0 ? dCzDy : -dCzDy)) + wSide * dRsDy;
  return rawDist / Math.sqrt(1.0 + Math.min(1.6, slope * slope));
}

export function evalTeardropCheekSDF(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  rx: number,
  ry: number,
  rz: number,
  taperY: number,
): number {
  const dx = px - cx;
  const dy = py - cy;
  const dz = pz - cz;
  const yn = clamp(dy / ry, -1, 1);
  // Fuller lower hemisphere, gently tapered upper sacral slope
  const sc = Math.max(0.55, 1.0 - taperY * yn * 0.5);
  const erx = rx * sc;
  const erz = rz * sc;
  const qx = dx / erx;
  const qy = dy / ry;
  const qz = dz / erz;
  const k0 = Math.hypot(qx, qy, qz);
  if (k0 < 1e-6) return -Math.min(erx, ry, erz);
  const k1 = Math.hypot(qx / erx, qy / ry, qz / erz);
  return (k0 * (k0 - 1.0)) / Math.max(1e-6, k1);
}
