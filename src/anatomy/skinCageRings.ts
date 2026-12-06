/*
 * Purpose: Generates individual skin cage rings (torso, arm, leg) and cap geometry.
 * Inputs: SkinBranch, ring t parameter, ring radii/offsets, body proportions.
 * Outputs: Ring vertex arrays (Vec3[]) and ring sampling helpers.
 * To change how rings are stitched into a cage, edit skinCage.ts; not this file.
 */
import {
  buildOrthonormalFrame,
  clamp,
  computeDefaultDiagRadii,
  evalAsymmetricRadius,
  evalAsymmetricRadius8,
  evalCatmullRom4,
  evalCatmullRomVec3,
  sub3,
} from './math';
import { mapBodyFatToFactor, mapMuscleMassToDelta } from './skeleton';
import type { SkinBranch, SkinRing, Vec3 } from './types';

export interface TorsoSample {
  center: Vec3;
  front: Vec3;
  side: Vec3;
  radii: [number, number, number, number];
  diagRadii: [number, number, number, number];
}

export function sampleTorsoAt(branch: SkinBranch, tRaw: number): TorsoSample {
  const t = clamp(tRaw, 0, 1);
  const centers = branch.rings.map((r) => r.center);
  const radiiArr = branch.rings.map((r) => r.radii);
  const diagArr = branch.rings.map((r) => r.diagRadii ?? computeDefaultDiagRadii(r.radii));
  const center = evalCatmullRomVec3(centers, t);
  const t0 = Math.max(0, t - 0.02);
  const t1 = Math.min(1, t + 0.02);
  const c0 = evalCatmullRomVec3(centers, t0);
  const c1 = evalCatmullRomVec3(centers, t1);
  const tangent = sub3(c1, c0);
  const { front, side } = buildOrthonormalFrame(tangent, [0, 0, 1]);
  const radii = evalCatmullRom4(radiiArr, t);
  const diagRadii = evalCatmullRom4(diagArr, t);
  return { center, front, side, radii, diagRadii };
}

export function getRingTById(branch: SkinBranch, id: string, fallbackIdx: number): number {
  const n = Math.max(1, branch.rings.length - 1);
  const idx = branch.rings.findIndex((r) => r.id === id);
  return (idx >= 0 ? idx : clamp(fallbackIdx, 0, n)) / n;
}

/**
 * Evaluates an anatomically sculpted 16-vertex torso cross-section from a SkinRing parameterization.
 * Angle `phi` = 0 at anterior midline (+Z), PI/2 at Left (+X), PI at posterior midline (-Z), 3PI/2 at Right (-X).
 */
export function buildTorsoRing16(
  sample: TorsoSample,
  tAxial: number,
  bodyFat: number,
  muscleMass: number,
  options: { zOffset?: number; yOffset?: number; sideScale?: number; gluteBoost?: number } = {},
): Vec3[] {
  const f = mapBodyFatToFactor(bodyFat);
  const m = mapMuscleMassToDelta(muscleMass);
  const def = clamp(1.15 - (f - 0.7) * 0.48, 0.25, 1.25) * (0.65 + 0.35 * clamp(m, 0.3, 1.8));
  const fExtra = Math.max(0, f - 1.0);

  const verts: Vec3[] = [];
  const sideScale = options.sideScale ?? 1.0;

  for (let k = 0; k < 16; k++) {
    const phi = (k / 16) * Math.PI * 2;
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);

    const sqPower = 1.0 - 0.06 * Math.abs(Math.sin(2 * phi));
    let { rFront, rSide } = evalAsymmetricRadius8(sample.radii, sample.diagRadii, cosPhi, sinPhi);
    rFront /= sqPower;
    rSide = (rSide * sideScale) / sqPower;

    let radialScale = 1.0;
    const absSin = Math.abs(sinPhi);

    if (tAxial > 0.14 && tAxial < 0.78) {
      const midBand = Math.exp(-Math.pow(absSin / 0.22, 2));
      if (cosPhi > 0.7) {
        const sternalT = clamp((tAxial - 0.25) / 0.50, 0, 1);
        radialScale -= 0.055 * def * midBand * Math.sin(Math.PI * sternalT);
        const flankBand = Math.exp(-Math.pow((absSin - 0.42) / 0.22, 2));
        radialScale += 0.042 * def * flankBand * clamp(1 - fExtra * 0.5, 0.2, 1);
      } else if (cosPhi < -0.7) {
        radialScale -= 0.085 * def * midBand;
        const erectorBand = Math.exp(-Math.pow((absSin - 0.38) / 0.24, 2));
        radialScale += 0.048 * def * erectorBand;
      }
    }

    if (tAxial > 0.36 && tAxial < 0.78) {
      const chestWindow = Math.pow(Math.sin(Math.PI * clamp((tAxial - 0.36) / 0.42, 0, 1)), 1.35);
      if (cosPhi > 0.2) {
        const pecLobe = Math.exp(-Math.pow((absSin - 0.48) / 0.32, 2));
        radialScale += 0.032 * chestWindow * pecLobe * (0.6 + 0.4 * clamp(m, 0.4, 1.8));
      } else if (cosPhi < -0.1) {
        const latLobe = Math.exp(-Math.pow((absSin - 0.78) / 0.28, 2));
        radialScale += 0.038 * chestWindow * latLobe * (0.6 + 0.4 * clamp(m, 0.4, 1.8));
      }
    }

    if (tAxial <= 0.24) {
      const gluteWindow = clamp(1.0 - Math.abs(tAxial - 0.10) / 0.14, 0, 1) + (options.gluteBoost ?? 0);
      if (cosPhi < -0.25) {
        const cleft = Math.exp(-Math.pow(absSin / 0.20, 2));
        const gluteBellies = Math.exp(-Math.pow((absSin - 0.48) / 0.28, 2));
        radialScale -= 0.115 * clamp(1.1 - fExtra * 0.4, 0.4, 1.1) * gluteWindow * cleft;
        radialScale += 0.095 * gluteWindow * gluteBellies;
      } else if (cosPhi > 0.4) {
        const inguinal = Math.exp(-Math.pow((absSin - 0.55) / 0.25, 2));
        radialScale -= 0.025 * def * gluteWindow * inguinal;
      }
    }

    if (tAxial > 0.74 && tAxial < 0.96) {
      const neckWindow = Math.sin(Math.PI * clamp((tAxial - 0.74) / 0.22, 0, 1));
      if (cosPhi > 0.85) {
        radialScale -= 0.06 * neckWindow * def;
      }
    }

    const df = rFront * radialScale;
    const ds = rSide * radialScale;
    verts.push([
      sample.center[0] + sample.front[0] * df + sample.side[0] * ds,
      sample.center[1] + sample.front[1] * df + sample.side[1] * ds + (options.yOffset ?? 0),
      sample.center[2] + sample.front[2] * df + sample.side[2] * ds + (options.zOffset ?? 0),
    ]);
  }
  return verts;
}

/**
 * Generates an anatomical 12-vertex ring for the Left arm (`k = 0..11`).
 */
export function buildLeftArmRing12(
  ring: SkinRing,
  tangent: Vec3,
  sculpt: { deltoid?: number; elbow?: number; forearm?: number; wrist?: number },
): Vec3[] {
  const { front, side } = buildOrthonormalFrame(tangent, ring.frontRef);
  const verts: Vec3[] = [];
  for (let k = 0; k < 12; k++) {
    const theta = ((k - 3) / 12) * Math.PI * 2;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const { rFront, rSide } = evalAsymmetricRadius(ring.radii, cosT, sinT);

    let scale = 1.0;
    if (sculpt.deltoid) scale += 0.012 * sculpt.deltoid * Math.max(0, -sinT);
    if (sculpt.elbow) scale += 0.05 * sculpt.elbow * Math.max(0, -cosT);
    if (sculpt.forearm) scale += 0.045 * sculpt.forearm * Math.max(0, cosT * 0.7 - sinT * 0.7);
    if (sculpt.wrist) scale *= 1.0 - 0.05 * Math.abs(cosT) * sculpt.wrist;

    verts.push([
      ring.center[0] + front[0] * rFront * scale + side[0] * rSide * scale,
      ring.center[1] + front[1] * rFront * scale + side[1] * rSide * scale,
      ring.center[2] + front[2] * rFront * scale + side[2] * rSide * scale,
    ]);
  }
  return verts;
}

/**
 * Generates an anatomical 12-vertex ring for the Left leg (`k = 0..11`).
 */
export function buildLeftLegRing12(
  ring: SkinRing,
  tangent: Vec3,
  sculpt: { thigh?: number; knee?: number; calf?: number; ankle?: number },
): Vec3[] {
  const { front, side } = buildOrthonormalFrame(tangent, ring.frontRef);
  const verts: Vec3[] = [];
  for (let k = 0; k < 12; k++) {
    const theta = -((k - 1) / 12) * Math.PI * 2;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const { rFront, rSide } = evalAsymmetricRadius(ring.radii, cosT, sinT);

    let scale = 1.0;
    if (sculpt.thigh) {
      scale += 0.045 * sculpt.thigh * Math.max(0, cosT);
      scale += 0.04 * sculpt.thigh * Math.max(0, -sinT * 0.8 + cosT * 0.3);
    }
    if (sculpt.knee) {
      scale += 0.075 * sculpt.knee * Math.pow(Math.max(0, cosT), 2);
      scale -= 0.065 * sculpt.knee * Math.pow(Math.max(0, -cosT), 2);
    }
    if (sculpt.calf) {
      const shinCrest = Math.exp(-Math.pow((sinT + 0.05) / 0.28, 2)) * Math.max(0, cosT);
      const gastrocMed = Math.exp(-Math.pow((sinT - 0.35) / 0.45, 2)) * Math.max(0, -cosT);
      scale += 0.04 * sculpt.calf * shinCrest + 0.065 * sculpt.calf * gastrocMed;
    }
    if (sculpt.ankle) {
      scale += 0.04 * sculpt.ankle * Math.pow(Math.abs(sinT), 2);
    }

    verts.push([
      ring.center[0] + front[0] * rFront * scale + side[0] * rSide * scale,
      ring.center[1] + front[1] * rFront * scale + side[1] * rSide * scale,
      ring.center[2] + front[2] * rFront * scale + side[2] * rSide * scale,
    ]);
  }
  return verts;
}

export function mirrorVertsX(verts: Vec3[]): Vec3[] {
  const n = verts.length;
  const out: Vec3[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const src = verts[(n - i) % n];
    out[i] = [-src[0], src[1], src[2]];
  }
  return out;
}

export function lerpRing(a: Vec3[], b: Vec3[], t: number): Vec3[] {
  return a.map((pa, i) => [
    pa[0] + (b[i][0] - pa[0]) * t,
    pa[1] + (b[i][1] - pa[1]) * t,
    pa[2] + (b[i][2] - pa[2]) * t,
  ]);
}

export function addOffsetToRing(ring: Vec3[], dx: number, dy: number, dz: number): Vec3[] {
  return ring.map((p) => [p[0] + dx, p[1] + dy, p[2] + dz]);
}

export function shrinkRingToBevel(ring: Vec3[], shrink = 0.96, nudge: Vec3 = [0, 0, 0]): Vec3[] {
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (const p of ring) {
    cx += p[0];
    cy += p[1];
    cz += p[2];
  }
  cx /= ring.length;
  cy /= ring.length;
  cz /= ring.length;
  return ring.map((p) => [
    cx + (p[0] - cx) * shrink + nudge[0],
    cy + (p[1] - cy) * shrink + nudge[1],
    cz + (p[2] - cz) * shrink + nudge[2],
  ]);
}

export function appendNeckCap16(
  neckCutLoop: number[],
  ptsNeckCut: Vec3[],
  zone: number,
  pushVert: (p: Vec3) => number,
  pushQuad: (a: number, b: number, c: number, d: number, z: number) => void,
): void {
  const g: number[][] = Array.from({ length: 5 }, () => new Array(5).fill(-1));
  for (let u = 0; u <= 4; u++) g[u][0] = neckCutLoop[u];
  for (let v = 0; v <= 4; v++) g[4][v] = neckCutLoop[4 + v];
  for (let u = 0; u <= 4; u++) g[4 - u][4] = neckCutLoop[8 + u];
  for (let v = 0; v <= 4; v++) g[0][4 - v] = neckCutLoop[(12 + v) & 15];

  const cTop = ptsNeckCut.reduce(
    (acc, p) => [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]] as Vec3,
    [0, 0, 0] as Vec3,
  );
  const centerNeck: Vec3 = [cTop[0] / 16, cTop[1] / 16, cTop[2] / 16];
  for (let u = 1; u <= 3; u++) {
    for (let v = 1; v <= 3; v++) {
      const sU = u / 4;
      const sV = v / 4;
      const pB = ptsNeckCut[u];
      const pT = ptsNeckCut[12 - u];
      const pL = ptsNeckCut[(16 - v) & 15];
      const pR = ptsNeckCut[4 + v];
      const pBL = ptsNeckCut[0];
      const pBR = ptsNeckCut[4];
      const pTR = ptsNeckCut[8];
      const pTL = ptsNeckCut[12];
      const pt: Vec3 = [
        (1 - sV) * pB[0] + sV * pT[0] + (1 - sU) * pL[0] + sU * pR[0]
        - ((1 - sU) * (1 - sV) * pBL[0] + sU * (1 - sV) * pBR[0] + sU * sV * pTR[0] + (1 - sU) * sV * pTL[0]),
        centerNeck[1],
        (1 - sV) * pB[2] + sV * pT[2] + (1 - sU) * pL[2] + sU * pR[2]
        - ((1 - sU) * (1 - sV) * pBL[2] + sU * (1 - sV) * pBR[2] + sU * sV * pTR[2] + (1 - sU) * sV * pTL[2]),
      ];
      g[u][v] = pushVert(pt);
    }
  }
  for (let u = 0; u < 4; u++) {
    for (let v = 0; v < 4; v++) {
      pushQuad(g[u][v], g[u + 1][v], g[u + 1][v + 1], g[u][v + 1], zone);
    }
  }
}

export function appendCap12(
  loop: number[],
  pts: Vec3[],
  zone: number,
  reverseWinding: boolean,
  pushVert: (p: Vec3) => number,
  pushQuad: (a: number, b: number, c: number, d: number, z: number) => void,
): void {
  const g: number[][] = Array.from({ length: 4 }, () => new Array(4).fill(-1));
  for (let u = 0; u <= 3; u++) g[u][0] = loop[u];
  for (let v = 0; v <= 3; v++) g[3][v] = loop[3 + v];
  for (let u = 0; u <= 3; u++) g[3 - u][3] = loop[6 + u];
  for (let v = 0; v <= 3; v++) g[0][3 - v] = loop[(9 + v) % 12];

  for (let u = 1; u <= 2; u++) {
    for (let v = 1; v <= 2; v++) {
      const sU = u / 3;
      const sV = v / 3;
      const pB = pts[u];
      const pT = pts[9 - u];
      const pL = pts[(12 - v) % 12];
      const pR = pts[3 + v];
      const pBL = pts[0];
      const pBR = pts[3];
      const pTR = pts[6];
      const pTL = pts[9];
      const pt: Vec3 = [
        (1 - sV) * pB[0] + sV * pT[0] + (1 - sU) * pL[0] + sU * pR[0]
        - ((1 - sU) * (1 - sV) * pBL[0] + sU * (1 - sV) * pBR[0] + sU * sV * pTR[0] + (1 - sU) * sV * pTL[0]),
        (1 - sV) * pB[1] + sV * pT[1] + (1 - sU) * pL[1] + sU * pR[1]
        - ((1 - sU) * (1 - sV) * pBL[1] + sU * (1 - sV) * pBR[1] + sU * sV * pTR[1] + (1 - sU) * sV * pTL[1]),
        (1 - sV) * pB[2] + sV * pT[2] + (1 - sU) * pL[2] + sU * pR[2]
        - ((1 - sU) * (1 - sV) * pBL[2] + sU * (1 - sV) * pBR[2] + sU * sV * pTR[2] + (1 - sU) * sV * pTL[2]),
      ];
      g[u][v] = pushVert(pt);
    }
  }
  for (let u = 0; u < 3; u++) {
    for (let v = 0; v < 3; v++) {
      if (reverseWinding) {
        pushQuad(g[u][v], g[u][v + 1], g[u + 1][v + 1], g[u + 1][v], zone);
      } else {
        pushQuad(g[u][v], g[u + 1][v], g[u + 1][v + 1], g[u][v + 1], zone);
      }
    }
  }
}
