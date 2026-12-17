/**
 * Reference-topology skin warp.
 *
 * Replaces the unstructured Surface Nets dual topology with the project-owned
 * quad-flow body template (clean loops, 94% valence-4 quad graph), fitted to the
 * live procedural skin surface:
 *   1. Blend the four reference body states to match current bodyFat / muscleMass.
 *   2. Iterate forward pulls (target skin vertices -> template surface) with a cached
 *      closest-triangle correspondence, and backward pulls (template vertices projected
 *      onto the exact procedural skin SDF via Newton steps, preserving muscle creases).
 *   3. Laplacian-smooth the displacement field so warping stays regular, then apply.
 */
import { buildClosestVertexIndex } from './meshClosestPoint';
import { computeVertexNormalsFast } from './surfaceNets';
import type { Vec3 } from './types';
import {
  SKIN_TOPOLOGY_REF_SEGMENTS,
  SKIN_TOPOLOGY_REF_TORSO,
  SKIN_TOPOLOGY_TEMPLATE_INDICES_B64,
  SKIN_TOPOLOGY_TEMPLATE_META,
  SKIN_TOPOLOGY_TEMPLATE_POSITIONS_B64,
  SKIN_TOPOLOGY_TEMPLATE_SEG_INDEX_B64,
  SKIN_TOPOLOGY_TEMPLATE_SEG_WEIGHT_B64,
} from './skinTopologyTemplateData';

interface TemplateData {
  states: Float32Array[];
  indices: Uint32Array;
  vertexCount: number;
  segIndex: Uint8Array;
  segWeight: Float32Array;
}

export interface SkinFitJoints {
  pelvis: Vec3;
  thorax: Vec3;
  neckBase: Vec3;
  neckCut: Vec3;
  shoulderL: Vec3;
  elbowL: Vec3;
  wristL: Vec3;
  hipL: Vec3;
  kneeL: Vec3;
  ankleL: Vec3;
  shoulderR: Vec3;
  elbowR: Vec3;
  wristR: Vec3;
  hipR: Vec3;
  kneeR: Vec3;
  ankleR: Vec3;
}

let cachedTemplate: TemplateData | null = null;

function decodeBase64(b64: string): Uint8Array {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const B = (globalThis as { Buffer?: { from(s: string, enc: string): Uint8Array } }).Buffer;
  if (B) return new Uint8Array(B.from(b64, 'base64'));
  throw new Error('No base64 decoder available for skin topology template');
}

function loadTemplateData(): TemplateData {
  if (cachedTemplate) return cachedTemplate;
  const vertexCount = SKIN_TOPOLOGY_TEMPLATE_META.vertexCount;
  const triangleCount = SKIN_TOPOLOGY_TEMPLATE_META.triangleCount;
  const stateCount = SKIN_TOPOLOGY_TEMPLATE_META.stateKeys.length;
  const posBytes = decodeBase64(SKIN_TOPOLOGY_TEMPLATE_POSITIONS_B64);
  const posView = new DataView(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength);
  const states: Float32Array[] = [];
  const floatsPerState = vertexCount * 3;
  for (let s = 0; s < stateCount; s++) {
    const arr = new Float32Array(floatsPerState);
    const base = s * floatsPerState * 4;
    for (let i = 0; i < floatsPerState; i++) arr[i] = posView.getFloat32(base + i * 4, true);
    states.push(arr);
  }
  const idxBytes = decodeBase64(SKIN_TOPOLOGY_TEMPLATE_INDICES_B64);
  const idxView = new DataView(idxBytes.buffer, idxBytes.byteOffset, idxBytes.byteLength);
  const indices = new Uint32Array(triangleCount * 3);
  for (let i = 0; i < indices.length; i++) indices[i] = idxView.getUint16(i * 2, true);
  const segIndex = decodeBase64(SKIN_TOPOLOGY_TEMPLATE_SEG_INDEX_B64);
  const segWeightBytes = decodeBase64(SKIN_TOPOLOGY_TEMPLATE_SEG_WEIGHT_B64);
  const segWeightView = new DataView(segWeightBytes.buffer, segWeightBytes.byteOffset, segWeightBytes.byteLength);
  const segWeight = new Float32Array(vertexCount * 4);
  for (let i = 0; i < segWeight.length; i++) segWeight[i] = segWeightView.getFloat32(i * 4, true);
  cachedTemplate = { states, indices, vertexCount, segIndex, segWeight };
  return cachedTemplate;
}

// Reference state (bodyFat, muscleMass) anchors: lean, muscular, fat-muscular, fat.
const REFERENCE_ANCHORS: ReadonlyArray<readonly [number, number]> = [
  [0.0, 0.0],
  [0.15, 1.0],
  [0.45, 1.1],
  [1.0, 1.1],
];

function blendTemplatePositions(template: TemplateData, bodyFat: number, muscleMass: number): Float32Array {
  const weights = REFERENCE_ANCHORS.map(([f, m]) => {
    const df = (bodyFat - f) / 0.5;
    const dm = (muscleMass - m) / 0.6;
    return 1 / Math.pow(df * df + dm * dm + 0.04, 2.0);
  });
  let sum = 0;
  for (let i = 0; i < weights.length; i++) sum += weights[i];
  const n = template.vertexCount;
  const out = new Float32Array(n * 3);
  const states = template.states;
  for (let i = 0; i < out.length; i++) {
    let v = 0;
    for (let s = 0; s < weights.length; s++) v += states[s][i] * weights[s];
    out[i] = v / sum;
  }
  return out;
}

interface SegXf {
  refA: readonly [number, number, number];
  rn: [number, number, number];
  sx: number;
  R: [number, number, number, number, number, number, number, number, number];
  tgtA: readonly [number, number, number];
}

function makeSegXf(refA: readonly [number, number, number], refB: readonly [number, number, number], tgtA: Vec3, tgtB: Vec3): SegXf | null {
  const rax = refB[0] - refA[0], ray = refB[1] - refA[1], raz = refB[2] - refA[2];
  const tax = tgtB[0] - tgtA[0], tay = tgtB[1] - tgtA[1], taz = tgtB[2] - tgtA[2];
  const rl = Math.hypot(rax, ray, raz) || 1e-9;
  const tl = Math.hypot(tax, tay, taz) || 1e-9;
  const rnx = rax / rl, rny = ray / rl, rnz = raz / rl;
  const tnx = tax / tl, tny = tay / tl, tnz = taz / tl;
  const dot = Math.max(-1, Math.min(1, rnx * tnx + rny * tny + rnz * tnz));
  const kx = rny * tnz - rnz * tny;
  const ky = rnz * tnx - rnx * tnz;
  const kz = rnx * tny - rny * tnx;
  const kl = Math.hypot(kx, ky, kz);
  let R: SegXf['R'];
  if (kl < 1e-8) {
    if (dot > 0) R = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    else R = [1, 0, 0, 0, -1, 0, 0, 0, -1];
  } else {
    const x = kx / kl, y = ky / kl, z = kz / kl;
    const c = dot, s = kl, C = 1 - c;
    R = [
      c + x * x * C, x * y * C - z * s, x * z * C + y * s,
      y * x * C + z * s, c + y * y * C, y * z * C - x * s,
      z * x * C - y * s, z * y * C + x * s, c + z * z * C,
    ];
  }
  return { refA, rn: [rnx, rny, rnz], sx: tl / rl, R, tgtA };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Skeleton-aligned initial pose: blends the morphed reference shape using baked reference
 * skin weights mapped to SomaForge's A-pose bone segments (fixes limb angle/proportion
 * differences between the reference rest pose and the procedural skeleton).
 */
function skeletalBlendPositions(template: TemplateData, bodyFat: number, muscleMass: number, joints: SkinFitJoints): Float32Array {
  const blended = blendTemplatePositions(template, bodyFat, muscleMass);
  const { vertexCount: n, segIndex, segWeight } = template;
  const mirrorX = (v: Vec3): Vec3 => [-v[0], v[1], v[2]];
  const collarL: Vec3 = [
    joints.shoulderL[0] + 0.42 * (joints.neckBase[0] - joints.shoulderL[0]),
    joints.shoulderL[1] + 0.42 * (joints.neckBase[1] - joints.shoulderL[1]),
    joints.shoulderL[2] + 0.42 * (joints.neckBase[2] - joints.shoulderL[2]),
  ];
  const collarR: Vec3 = mirrorX(collarL);
  const tgtSeg: ReadonlyArray<readonly [Vec3, Vec3] | null> = [
    null,
    [collarL, joints.shoulderL],
    [joints.shoulderL, joints.elbowL],
    [joints.elbowL, joints.wristL],
    [joints.hipL, joints.kneeL],
    [joints.kneeL, joints.ankleL],
    [collarR, joints.shoulderR],
    [joints.shoulderR, joints.elbowR],
    [joints.elbowR, joints.wristR],
    [joints.hipR, joints.kneeR],
    [joints.kneeR, joints.ankleR],
  ];
  const xfs: (SegXf | null)[] = [null];
  for (let s = 1; s < 11; s++) {
    const ref = SKIN_TOPOLOGY_REF_SEGMENTS[s];
    const tgt = tgtSeg[s];
    xfs.push(ref && tgt ? makeSegXf(ref[0], ref[1], tgt[0], tgt[1]) : null);
  }

  const refT = SKIN_TOPOLOGY_REF_TORSO;
  const refPelvis = refT.pelvis, refChest = refT.chest, refNeck = refT.neck;
  const tgtPelvis = joints.pelvis, tgtChest = joints.thorax, tgtNeck = joints.neckCut;
  const refShoulderW = refT.shoulderW, refHipW = refT.hipW;
  const tgtShoulderW = Math.abs(joints.shoulderL[0]);
  const tgtHipW = Math.abs(joints.hipL[0]);
  const applyTorso = (px: number, py: number, pz: number, out: Float32Array, o: number): void => {
    if (py <= refChest[1]) {
      const u = (py - refPelvis[1]) / (refChest[1] - refPelvis[1]);
      const uc = clamp01(u);
      const xb = refHipW + (refShoulderW - refHipW) * Math.pow(uc, 1.5);
      const xt = tgtHipW + (tgtShoulderW - tgtHipW) * Math.pow(uc, 1.5);
      const xscale = u < 0 ? tgtHipW / refHipW : xt / Math.max(1e-6, xb);
      const ty = tgtPelvis[1] + (tgtChest[1] - tgtPelvis[1]) * u;
      const tz = tgtPelvis[2] + (tgtChest[2] - tgtPelvis[2]) * u;
      const rz = refPelvis[2] + (refChest[2] - refPelvis[2]) * u;
      out[o] = px * xscale;
      out[o + 1] = ty;
      out[o + 2] = tz + (pz - rz);
      return;
    }
    const u = (py - refChest[1]) / (refNeck[1] - refChest[1]);
    const xscale = tgtShoulderW / Math.max(1e-6, refShoulderW);
    const ty = tgtChest[1] + (tgtNeck[1] - tgtChest[1]) * u;
    const tz = tgtChest[2] + (tgtNeck[2] - tgtChest[2]) * u;
    const rz = refChest[2] + (refNeck[2] - refChest[2]) * u;
    out[o] = px * xscale;
    out[o + 1] = ty;
    out[o + 2] = tz + (pz - rz);
  };
  const tmp = new Float32Array(6);
  const applySeg = (seg: number, px: number, py: number, pz: number, out: Float32Array, o: number): void => {
    const xf = xfs[seg];
    if (!xf) {
      applyTorso(px, py, pz, out, o);
      return;
    }
    const dx = px - xf.refA[0], dy = py - xf.refA[1], dz = pz - xf.refA[2];
    const rnx = xf.rn[0], rny = xf.rn[1], rnz = xf.rn[2];
    const along = dx * rnx + dy * rny + dz * rnz;
    const perpX = dx - along * rnx, perpY = dy - along * rny, perpZ = dz - along * rnz;
    const qx = along * xf.sx * rnx + perpX;
    const qy = along * xf.sx * rny + perpY;
    const qz = along * xf.sx * rnz + perpZ;
    const R = xf.R;
    out[o] = xf.tgtA[0] + R[0] * qx + R[1] * qy + R[2] * qz;
    out[o + 1] = xf.tgtA[1] + R[3] * qx + R[4] * qy + R[5] * qz;
    out[o + 2] = xf.tgtA[2] + R[6] * qx + R[7] * qy + R[8] * qz;
  };

  const out = new Float32Array(n * 3);
  for (let v = 0; v < n; v++) {
    const px = blended[v * 3], py = blended[v * 3 + 1], pz = blended[v * 3 + 2];
    let ox = 0, oy = 0, oz = 0, wsum = 0;
    for (let k = 0; k < 4; k++) {
      const w = segWeight[v * 4 + k];
      if (w <= 1e-5) continue;
      const seg = segIndex[v * 4 + k];
      applySeg(seg, px, py, pz, tmp, 0);
      ox += tmp[0] * w; oy += tmp[1] * w; oz += tmp[2] * w; wsum += w;
    }
    if (wsum < 1e-5) {
      applyTorso(px, py, pz, tmp, 3);
      ox = tmp[3]; oy = tmp[4]; oz = tmp[5]; wsum = 1;
    }
    out[v * 3] = ox / wsum;
    out[v * 3 + 1] = oy / wsum;
    out[v * 3 + 2] = oz / wsum;
  }
  return out;
}

export interface SkinTopologyFitOptions {
  iterations?: number;
  step?: number;
  backwardWeight?: number;
  forwardSampleStride?: number;
  forwardRefreshEvery?: number;
  smoothPasses?: number;
  smoothLambda?: number;
  relaxPasses?: number;
  relaxStrength?: number;
}

export interface SkinTopologyFitResult {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
}

/** Sampled skin SDF grid returned by `extractSurfaceNetsMesh`. */
export interface SkinSdfGrid {
  field: Float32Array;
  nx: number;
  ny: number;
  nz: number;
  boundsMin: Vec3;
  boundsMax: Vec3;
}

/**
 * Fits the reference quad-flow template to the procedural skin surface.
 * `sdfGrid` is the sampled scalar field that produced `targetPositions`; its trilinear
 * interpolation provides fast SDF-value/gradient queries for crease-preserving projection.
 */
export function fitSkinTopologyTemplate(
  targetPositions: Float32Array,
  bodyFat: number,
  muscleMass: number,
  sdfGrid: SkinSdfGrid,
  joints: SkinFitJoints,
  options: SkinTopologyFitOptions = {},
): SkinTopologyFitResult {
  const template = loadTemplateData();
  const indices = template.indices;
  const n = template.vertexCount;
  const iterations = options.iterations ?? 24;
  const stepSize = options.step ?? 0.95;
  const backwardWeight = options.backwardWeight ?? 1.5;
  const forwardStride = Math.max(1, options.forwardSampleStride ?? 2);
  const refreshEvery = Math.max(1, options.forwardRefreshEvery ?? 2);
  const smoothPasses = options.smoothPasses ?? 2;
  const smoothLambda = options.smoothLambda ?? 0.5;

  const pos = skeletalBlendPositions(template, bodyFat, muscleMass, joints);

  // Template vertex adjacency for Laplacian smoothing of the displacement field.
  const adjSets: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    adjSets[a].add(b); adjSets[a].add(c);
    adjSets[b].add(a); adjSets[b].add(c);
    adjSets[c].add(a); adjSets[c].add(b);
  }
  const nbr: Int32Array[] = adjSets.map((s) => Int32Array.from(s));

  // Subsample target surface vertices for the forward pull term.
  const targetVerts = targetPositions.length / 3;
  const sampleCount = Math.ceil(targetVerts / forwardStride);
  const sampleX = new Float32Array(sampleCount);
  const sampleY = new Float32Array(sampleCount);
  const sampleZ = new Float32Array(sampleCount);
  for (let s = 0, tv = 0; s < sampleCount; s++, tv += forwardStride) {
    sampleX[s] = targetPositions[tv * 3];
    sampleY[s] = targetPositions[tv * 3 + 1];
    sampleZ[s] = targetPositions[tv * 3 + 2];
  }
  const mapVert = new Int32Array(sampleCount);

  const accum = new Float32Array(n * 3);
  const wsum = new Float32Array(n);
  const disp = new Float32Array(n * 3);
  const dispTmp = new Float32Array(n * 3);

  // Fast trilinear sampling of the already-computed skin SDF grid.
  const { field, nx, ny, nz, boundsMin: gMin, boundsMax: gMax } = sdfGrid;
  const invDx = (nx - 1) / Math.max(1e-9, gMax[0] - gMin[0]);
  const invDy = (ny - 1) / Math.max(1e-9, gMax[1] - gMin[1]);
  const invDz = (nz - 1) / Math.max(1e-9, gMax[2] - gMin[2]);
  const gridCase = nx > 1 && ny > 1 && nz > 1;
  const maxIx = Math.max(0, nx - 2), maxIy = Math.max(0, ny - 2), maxIz = Math.max(0, nz - 2);
  const sampleGrid = (x: number, y: number, z: number): number => {
    if (!gridCase) return 0.05;
    let gx = (x - gMin[0]) * invDx;
    let gy = (y - gMin[1]) * invDy;
    let gz = (z - gMin[2]) * invDz;
    if (gx < 0) gx = 0; else if (gx > nx - 1) gx = nx - 1;
    if (gy < 0) gy = 0; else if (gy > ny - 1) gy = ny - 1;
    if (gz < 0) gz = 0; else if (gz > nz - 1) gz = nz - 1;
    const ix = Math.min(maxIx, Math.floor(gx));
    const iy = Math.min(maxIy, Math.floor(gy));
    const iz = Math.min(maxIz, Math.floor(gz));
    const tx = gx - ix, ty = gy - iy, tz = gz - iz;
    const sZ = nx * ny;
    const i000 = ix + iy * nx + iz * sZ;
    const i100 = i000 + 1;
    const i010 = i000 + nx;
    const i110 = i010 + 1;
    const i001 = i000 + sZ;
    const i101 = i001 + 1;
    const i011 = i001 + nx;
    const i111 = i011 + 1;
    const c00 = field[i000] + (field[i100] - field[i000]) * tx;
    const c10 = field[i010] + (field[i110] - field[i010]) * tx;
    const c01 = field[i001] + (field[i101] - field[i001]) * tx;
    const c11 = field[i011] + (field[i111] - field[i011]) * tx;
    const c0 = c00 + (c10 - c00) * ty;
    const c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
  };

  for (let it = 0; it < iterations; it++) {
    accum.fill(0);
    wsum.fill(0);

    if (it % refreshEvery === 0) {
      const vertIndex = buildClosestVertexIndex(pos, 0.05);
      for (let s = 0; s < sampleCount; s++) {
        mapVert[s] = vertIndex.closest(sampleX[s], sampleY[s], sampleZ[s]).index;
      }
    }

    // Forward: target skin samples pull their closest template vertex.
    for (let s = 0; s < sampleCount; s++) {
      const v = mapVert[s];
      if (v < 0) continue;
      const v3 = v * 3;
      accum[v3] += sampleX[s] - pos[v3];
      accum[v3 + 1] += sampleY[s] - pos[v3 + 1];
      accum[v3 + 2] += sampleZ[s] - pos[v3 + 2];
      wsum[v] += 1;
    }

    // Backward: every template vertex is Newton-projected onto the skin SDF
    // zero level (trilinear grid), preserving muscle/fat creases that coarse pulls miss.
    const cellX = (gMax[0] - gMin[0]) / Math.max(1, nx - 1);
    const cellY = (gMax[1] - gMin[1]) / Math.max(1, ny - 1);
    const cellZ = (gMax[2] - gMin[2]) / Math.max(1, nz - 1);
    const eps = 0.6 * Math.min(cellX, cellY, cellZ);
    const inv4e = 1 / (4 * eps);
    const maxStep = 0.035;
    for (let v = 0; v < n; v++) {
      const v3 = v * 3;
      const px = pos[v3], py = pos[v3 + 1], pz = pos[v3 + 2];
      const d = sampleGrid(px, py, pz);
      const d1 = sampleGrid(px + eps, py + eps, pz + eps);
      const d2 = sampleGrid(px - eps, py - eps, pz + eps);
      const d3 = sampleGrid(px - eps, py + eps, pz - eps);
      const d4 = sampleGrid(px + eps, py - eps, pz - eps);
      const gx = (d1 - d2 - d3 + d4) * inv4e;
      const gy = (d1 - d2 + d3 - d4) * inv4e;
      const gz = (d1 + d2 - d3 - d4) * inv4e;
      const g2 = gx * gx + gy * gy + gz * gz;
      let dx = 0, dy = 0, dz = 0;
      if (g2 > 1e-8) {
        const t = -d / g2;
        dx = gx * t; dy = gy * t; dz = gz * t;
        const len = Math.hypot(dx, dy, dz);
        if (len > maxStep) {
          const s = maxStep / len;
          dx *= s; dy *= s; dz *= s;
        }
      }
      accum[v3] += backwardWeight * dx;
      accum[v3 + 1] += backwardWeight * dy;
      accum[v3 + 2] += backwardWeight * dz;
      wsum[v] += backwardWeight;
    }

    for (let v = 0; v < n; v++) {
      const w = wsum[v];
      const v3 = v * 3;
      if (w > 1e-9) {
        disp[v3] = accum[v3] / w;
        disp[v3 + 1] = accum[v3 + 1] / w;
        disp[v3 + 2] = accum[v3 + 2] / w;
      } else {
        disp[v3] = 0; disp[v3 + 1] = 0; disp[v3 + 2] = 0;
      }
    }
    for (let p = 0; p < smoothPasses; p++) {
      for (let v = 0; v < n; v++) {
        const ns = nbr[v];
        let ax = 0, ay = 0, az = 0;
        for (let k = 0; k < ns.length; k++) {
          const u = ns[k] * 3;
          ax += disp[u]; ay += disp[u + 1]; az += disp[u + 2];
        }
        const inv = ns.length ? 1 / ns.length : 0;
        const v3 = v * 3;
        dispTmp[v3] = (1 - smoothLambda) * disp[v3] + smoothLambda * ax * inv;
        dispTmp[v3 + 1] = (1 - smoothLambda) * disp[v3 + 1] + smoothLambda * ay * inv;
        dispTmp[v3 + 2] = (1 - smoothLambda) * disp[v3 + 2] + smoothLambda * az * inv;
      }
      disp.set(dispTmp);
    }
    for (let v = 0; v < n; v++) {
      const v3 = v * 3;
      pos[v3] += stepSize * disp[v3];
      pos[v3 + 1] += stepSize * disp[v3 + 1];
      pos[v3 + 2] += stepSize * disp[v3 + 2];
    }
  }
  // Tangential relax + re-project onto the SDF to un-fold triangles dragged into sharp
  // concavities (armpit / groin / under-chest) while keeping crease geometry.
  const relaxPasses = options.relaxPasses ?? 10;
  const relaxStrength = options.relaxStrength ?? 0.45;
  if (relaxPasses > 0) {
    const cellXr = (gMax[0] - gMin[0]) / Math.max(1, nx - 1);
    const cellYr = (gMax[1] - gMin[1]) / Math.max(1, ny - 1);
    const cellZr = (gMax[2] - gMin[2]) / Math.max(1, nz - 1);
    const epsR = 0.6 * Math.min(cellXr, cellYr, cellZr);
    const inv4eR = 1 / (4 * epsR);
    const maxStepR = 0.02;
    const nextPos = new Float32Array(n * 3);
    for (let pass = 0; pass < relaxPasses; pass++) {
      nextPos.set(pos);
      for (let v = 0; v < n; v++) {
        const ns = nbr[v];
        if (ns.length === 0) continue;
        let ax = 0, ay = 0, az = 0;
        for (let k = 0; k < ns.length; k++) {
          const u = ns[k] * 3;
          ax += pos[u]; ay += pos[u + 1]; az += pos[u + 2];
        }
        const inv = 1 / ns.length;
        const mx = ax * inv - pos[v * 3];
        const my = ay * inv - pos[v * 3 + 1];
        const mz = az * inv - pos[v * 3 + 2];
        const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
        const d1 = sampleGrid(px + epsR, py + epsR, pz + epsR);
        const d2 = sampleGrid(px - epsR, py - epsR, pz + epsR);
        const d3 = sampleGrid(px - epsR, py + epsR, pz - epsR);
        const d4 = sampleGrid(px + epsR, py - epsR, pz - epsR);
        const gx = (d1 - d2 - d3 + d4) * inv4eR;
        const gy = (d1 - d2 + d3 - d4) * inv4eR;
        const gz = (d1 + d2 - d3 - d4) * inv4eR;
        const g2 = gx * gx + gy * gy + gz * gz;
        let tx = mx, ty = my, tz = mz;
        if (g2 > 1e-8) {
          const pn = (mx * gx + my * gy + mz * gz) / g2;
          tx = mx - pn * gx;
          ty = my - pn * gy;
          tz = mz - pn * gz;
        }
        let qx = px + relaxStrength * tx;
        let qy = py + relaxStrength * ty;
        let qz = pz + relaxStrength * tz;
        // Re-project onto the SDF zero level.
        const d = sampleGrid(qx, qy, qz);
        const e1 = sampleGrid(qx + epsR, qy + epsR, qz + epsR);
        const e2 = sampleGrid(qx - epsR, qy - epsR, qz + epsR);
        const e3 = sampleGrid(qx - epsR, qy + epsR, qz - epsR);
        const e4 = sampleGrid(qx + epsR, qy - epsR, qz - epsR);
        const hx = (e1 - e2 - e3 + e4) * inv4eR;
        const hy = (e1 - e2 + e3 - e4) * inv4eR;
        const hz = (e1 + e2 - e3 - e4) * inv4eR;
        const h2 = hx * hx + hy * hy + hz * hz;
        if (h2 > 1e-8) {
          let sx = (-d / h2) * hx;
          let sy = (-d / h2) * hy;
          let sz = (-d / h2) * hz;
          const sl = Math.hypot(sx, sy, sz);
          if (sl > maxStepR) {
            const s = maxStepR / sl;
            sx *= s; sy *= s; sz *= s;
          }
          qx += sx; qy += sy; qz += sz;
        }
        nextPos[v * 3] = qx;
        nextPos[v * 3 + 1] = qy;
        nextPos[v * 3 + 2] = qz;
      }
      pos.set(nextPos);
    }
  }

  const normals = new Float32Array(n * 3);
  computeVertexNormalsFast(pos, indices, normals);
  return { positions: pos, normals, indices };
}
