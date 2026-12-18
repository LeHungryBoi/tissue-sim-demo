/**
 * Reference-topology skin warp.
 *
 * Replaces the unstructured Surface Nets dual topology with the project-owned
 * quad-flow body template (clean loops, 94% valence-4 quad graph), fitted to the
 * live procedural skin surface:
 *   1. Blend the four reference body states to match current bodyFat / muscleMass.
 *   2. Re-pose the blended template onto SomaForge's A-pose joints with the baked
 *      reference skin weights (skeleton-aligned linear blend skinning).
 *   3. Iterate: project every template vertex onto the procedural skin SDF zero level
 *      (trilinear grid sampling + Newton step, clamped to the SDF domain), then
 *      redistribute vertices on the surface with tangential Laplacian relaxation over
 *      the quad-boundary neighbour graph and a compression-only spring along boundary
 *      edges plus both quad diagonals.
 *
 * The quad-grid caps at the neck / wrist / ankle cuts are part of the template asset
 * (`buildSkinTemplate.mjs`), not built at runtime.
 */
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
  /** Outer projection + redistribution iterations (0 returns the skeletal-blend initial guess). */
  iterations?: number;
  /** Maximum length of a single projection/relaxation move (m). */
  maxStep?: number;
  /** Newton projection substeps after each relaxation round. */
  projectSubsteps?: number;
  /** Tangential relaxation passes per outer iteration (redistributes vertices on the surface). */
  relaxPasses?: number;
  /** Tangential relaxation (neighbor-centroid) strength per pass. */
  relaxStrength?: number;
  /** Edge spring strength pulling edges toward their scaled rest length (0 disables). */
  springStrength?: number;
  /** Edge spring target: 'rest' (rest length x area scale) or 'uniform' (one even edge length for all). */
  springTarget?: 'rest' | 'uniform';
  /** Only push bunched edges apart (l < target) instead of also pulling long edges in. */
  springCompressionOnly?: boolean;
  /** Target Surface Nets triangle indices; used to estimate the target surface area for the edge spring scale. */
  targetIndices?: Uint32Array;
  /** Print per-iteration diagnostics. */
  debug?: boolean;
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
 * interpolation provides SDF value/gradient queries for surface projection. Between
 * projections, tangential relaxation and a rest-length edge spring redistribute the
 * template's vertices over the target surface so the quad flow stays regular instead
 * of collapsing into creases.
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
  const triCount = indices.length / 3;
  const iterations = Math.max(0, Math.floor(options.iterations ?? 200));
  const maxStep = options.maxStep ?? 0.06;
  const projectSubsteps = Math.max(1, Math.floor(options.projectSubsteps ?? 1));
  const relaxPasses = Math.max(0, Math.floor(options.relaxPasses ?? 3));
  const relaxStrength = options.relaxStrength ?? 0.5;
  const springStrength = Math.max(0, options.springStrength ?? 0.6);
  const springTarget = options.springTarget ?? 'rest';
  const compressionOnly = options.springCompressionOnly ?? true;
  const debug = options.debug ?? false;

  const pos = skeletalBlendPositions(template, bodyFat, muscleMass, joints);
  const normals = new Float32Array(n * 3);
  if (iterations === 0) {
    computeVertexNormalsFast(pos, indices, normals);
    return { positions: pos, normals, indices };
  }

  // The mesh is stored as paired triangles: two triangles per quad share the quad's
  // diagonal, which is a triangulation artifact rather than a grid edge.
  //  - Relaxation uses only the quad-boundary neighbours. Feeding the diagonal into the
  //    neighbour centroid would give only the two diagonal-owning corners of each quad an
  //    extra neighbour, displacing them toward their opposite corner and bending straight
  //    edge loops into a brick/zigzag pattern.
  //  - Springs act on boundary edges (rest length x area scale, compression-only) and on
  //    both quad diagonals, which keeps quads from shearing into rhombi.
  const relaxSets: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  const springSets: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  const addRelaxEdge = (a: number, b: number): void => {
    relaxSets[a].add(b);
    relaxSets[b].add(a);
  };
  const addSpringEdge = (a: number, b: number): void => {
    springSets[a].add(b);
    springSets[b].add(a);
  };
  const addTriangleEdges = (a: number, b: number, c: number): void => {
    addRelaxEdge(a, b); addRelaxEdge(b, c); addRelaxEdge(c, a);
    addSpringEdge(a, b); addSpringEdge(b, c); addSpringEdge(c, a);
  };
  let t = 0;
  for (; t + 5 < indices.length; t += 6) {
    const picks = [...new Set([
      indices[t], indices[t + 1], indices[t + 2],
      indices[t + 3], indices[t + 4], indices[t + 5],
    ])];
    // The edge shared by both triangles is the quad diagonal.
    const shared = [indices[t], indices[t + 1], indices[t + 2]].filter(
      (v, i, arr) => arr.indexOf(v) === i && (v === indices[t + 3] || v === indices[t + 4] || v === indices[t + 5]),
    );
    if (picks.length !== 4 || shared.length !== 2) {
      addTriangleEdges(indices[t], indices[t + 1], indices[t + 2]);
      addTriangleEdges(indices[t + 3], indices[t + 4], indices[t + 5]);
      continue;
    }
    const [d0, d1] = shared;
    const t1 = [indices[t], indices[t + 1], indices[t + 2]];
    const t2 = [indices[t + 3], indices[t + 4], indices[t + 5]];
    const u = t1.find((v) => v !== d0 && v !== d1);
    const w = t2.find((x) => x !== d0 && x !== d1);
    if (u === undefined || w === undefined) {
      addTriangleEdges(t1[0], t1[1], t1[2]);
      addTriangleEdges(t2[0], t2[1], t2[2]);
      continue;
    }
    // Quad boundary cycle: shared corner -> w -> shared corner -> u -> back.
    const cycle = [d0, w, d1, u];
    for (let i = 0; i < 4; i++) {
      const a = cycle[i], b = cycle[(i + 1) % 4];
      addRelaxEdge(a, b);
      addSpringEdge(a, b);
    }
    addSpringEdge(d0, d1);
    addSpringEdge(u, w);
  }
  for (; t + 2 < indices.length; t += 3) addTriangleEdges(indices[t], indices[t + 1], indices[t + 2]);

  interface EdgeGraph {
    start: Int32Array;
    list: Int32Array;
    rest: Float32Array;
  }
  const buildGraph = (sets: Set<number>[]): EdgeGraph => {
    let total = 0;
    for (let v = 0; v < n; v++) total += sets[v].size;
    const start = new Int32Array(n + 1);
    const list = new Int32Array(total);
    const rest = new Float32Array(total);
    for (let v = 0, o = 0; v < n; v++) {
      start[v] = o;
      for (const u of sets[v]) {
        list[o] = u;
        rest[o] = Math.hypot(pos[u * 3] - pos[v * 3], pos[u * 3 + 1] - pos[v * 3 + 1], pos[u * 3 + 2] - pos[v * 3 + 2]);
        o++;
      }
      start[v + 1] = o;
    }
    return { start, list, rest };
  };
  const relaxGraph = buildGraph(relaxSets);
  const springGraph = buildGraph(springSets);
  const nbrStart = relaxGraph.start;
  const nbrList = relaxGraph.list;
  const springStart = springGraph.start;
  const springList = springGraph.list;
  const restLen = springGraph.rest;
  const restArea = totalTriangleArea(pos, indices, triCount);
  const targetIndices = options.targetIndices;
  const targetArea = targetIndices ? totalTriangleArea(targetPositions, targetIndices, targetIndices.length / 3) : 0;
  const areaScale = targetArea > 1e-9 ? Math.min(2.6, Math.max(0.5, Math.sqrt(targetArea / Math.max(1e-9, restArea)))) : 1;
  // Mean edge length that tiles the target area with the template's triangle count (equilateral estimate).
  const uniformEdge = targetArea > 1e-9 ? Math.sqrt((4 * targetArea) / (Math.sqrt(3) * triCount)) : 0;

  // Trilinear sampling of the skin SDF grid.
  const { field, nx, ny, nz, boundsMin: gMin, boundsMax: gMax } = sdfGrid;
  const invDx = (nx - 1) / Math.max(1e-9, gMax[0] - gMin[0]);
  const invDy = (ny - 1) / Math.max(1e-9, gMax[1] - gMin[1]);
  const invDz = (nz - 1) / Math.max(1e-9, gMax[2] - gMin[2]);
  const gridCase = nx > 1 && ny > 1 && nz > 1;
  const maxIx = Math.max(0, nx - 2), maxIy = Math.max(0, ny - 2), maxIz = Math.max(0, nz - 2);
  const sZ = nx * ny;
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

  const cellX = (gMax[0] - gMin[0]) / Math.max(1, nx - 1);
  const cellY = (gMax[1] - gMin[1]) / Math.max(1, ny - 1);
  const cellZ = (gMax[2] - gMin[2]) / Math.max(1, nz - 1);
  const eps = 0.6 * Math.min(cellX, cellY, cellZ);
  // Keep vertices inside the sampled SDF domain: outside it the clamped trilinear
  // gradient is zero, so a vertex that escapes a boundary can never be projected back.
  const domMinX = gMin[0] + 1.5 * cellX, domMaxX = gMax[0] - 1.5 * cellX;
  const domMinY = gMin[1] + 1.5 * cellY, domMaxY = gMax[1] - 1.5 * cellY;
  const domMinZ = gMin[2] + 1.5 * cellZ, domMaxZ = gMax[2] - 1.5 * cellZ;
  const clampDomain = (x: number, y: number, z: number): void => {
    if (x < domMinX) x = domMinX; else if (x > domMaxX) x = domMaxX;
    if (y < domMinY) y = domMinY; else if (y > domMaxY) y = domMaxY;
    if (z < domMinZ) z = domMinZ; else if (z > domMaxZ) z = domMaxZ;
    g3[0] = x; g3[1] = y; g3[2] = z;
  };
  const inv4e = 1 / (4 * eps);
  const g3 = new Float32Array(3);
  const grad = (x: number, y: number, z: number, out: Float32Array): void => {
    const d1 = sampleGrid(x + eps, y + eps, z + eps);
    const d2 = sampleGrid(x - eps, y - eps, z + eps);
    const d3 = sampleGrid(x - eps, y + eps, z - eps);
    const d4 = sampleGrid(x + eps, y - eps, z - eps);
    out[0] = (d1 - d2 - d3 + d4) * inv4e;
    out[1] = (d1 - d2 + d3 - d4) * inv4e;
    out[2] = (d1 + d2 - d3 - d4) * inv4e;
  };

  const projectVertex = (v: number, maxLen: number): void => {
    const v3 = v * 3;
    const x = pos[v3], y = pos[v3 + 1], z = pos[v3 + 2];
    const d = sampleGrid(x, y, z);
    if (Math.abs(d) < 1e-5) return;
    grad(x, y, z, g3);
    const g2 = g3[0] * g3[0] + g3[1] * g3[1] + g3[2] * g3[2];
    if (g2 < 1e-8) return;
    const s = -d / g2;
    let mx = g3[0] * s, my = g3[1] * s, mz = g3[2] * s;
    const l = Math.hypot(mx, my, mz);
    if (l > maxLen) {
      const k = maxLen / l;
      mx *= k; my *= k; mz *= k;
    }
    clampDomain(x + mx, y + my, z + mz);
    pos[v3] = g3[0];
    pos[v3 + 1] = g3[1];
    pos[v3 + 2] = g3[2];
  };
  const projectAll = (): void => {
    for (let s = 0; s < projectSubsteps; s++) {
      for (let v = 0; v < n; v++) projectVertex(v, maxStep * (s === 0 ? 1 : 0.6));
    }
  };

  const updateNormalsAndArea = (): number => {
    normals.fill(0);
    let area = 0;
    for (let t = 0; t < triCount; t++) {
      const i0 = indices[t * 3] * 3, i1 = indices[t * 3 + 1] * 3, i2 = indices[t * 3 + 2] * 3;
      const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
      const bx = pos[i2] - pos[i0], by = pos[i2 + 1] - pos[i0 + 1], bz = pos[i2 + 2] - pos[i0 + 2];
      const cx = ay * bz - az * by;
      const cy = az * bx - ax * bz;
      const cz = ax * by - ay * bx;
      area += 0.5 * Math.hypot(cx, cy, cz);
      normals[i0] += cx; normals[i0 + 1] += cy; normals[i0 + 2] += cz;
      normals[i1] += cx; normals[i1 + 1] += cy; normals[i1 + 2] += cz;
      normals[i2] += cx; normals[i2 + 1] += cy; normals[i2 + 2] += cz;
    }
    for (let v = 0; v < n; v++) {
      const v3 = v * 3;
      const l = Math.hypot(normals[v3], normals[v3 + 1], normals[v3 + 2]);
      if (l > 1e-12) {
        const k = 1 / l;
        normals[v3] *= k; normals[v3 + 1] *= k; normals[v3 + 2] *= k;
      }
    }
    return area;
  };

  // Initial snap onto the target surface.
  projectAll();
  let areaNow = updateNormalsAndArea();
  if (debug) console.log(`fit init: areaRatio=${(areaNow / restArea).toFixed(3)} scale=${areaScale.toFixed(3)}`);

  for (let it = 0; it < iterations; it++) {
    const scale = areaScale;

    for (let pass = 0; pass < relaxPasses; pass++) {
      for (let v = 0; v < n; v++) {
        const s0 = nbrStart[v], s1 = nbrStart[v + 1];
        if (s1 === s0) continue;
        const v3 = v * 3;
        const px = pos[v3], py = pos[v3 + 1], pz = pos[v3 + 2];
        const nxv = normals[v3], nyv = normals[v3 + 1], nzv = normals[v3 + 2];
        let bx = 0, by = 0, bz = 0;
        let fx = 0, fy = 0, fz = 0;
        for (let k = s0; k < s1; k++) {
          const u = nbrList[k] * 3;
          bx += pos[u]; by += pos[u + 1]; bz += pos[u + 2];
        }
        // Tangential Laplacian part (toward quad-boundary neighbour centroid).
        let tx = bx / (s1 - s0) - px, ty = by / (s1 - s0) - py, tz = bz / (s1 - s0) - pz;
        if (springStrength > 0) {
          const e0 = springStart[v], e1 = springStart[v + 1];
          for (let k = e0; k < e1; k++) {
            const u = springList[k] * 3;
            const dx = pos[u] - px, dy = pos[u + 1] - py, dz = pos[u + 2] - pz;
            const l = Math.hypot(dx, dy, dz);
            if (l > 1e-6) {
              const target = springTarget === 'uniform' ? uniformEdge : restLen[k] * scale;
              if (!compressionOnly || l < target) {
                const c = (l - target) / l;
                fx += dx * c; fy += dy * c; fz += dz * c;
              }
            }
          }
          // Rest-length spring part.
          const kSpring = 0.5 / Math.max(1, e1 - e0);
          fx *= kSpring; fy *= kSpring; fz *= kSpring;
        }
        let mx = relaxStrength * tx + springStrength * fx;
        let my = relaxStrength * ty + springStrength * fy;
        let mz = relaxStrength * tz + springStrength * fz;
        const pn = mx * nxv + my * nyv + mz * nzv;
        mx -= pn * nxv; my -= pn * nyv; mz -= pn * nzv;
        const l = Math.hypot(mx, my, mz);
        const cap = maxStep * 0.6;
        if (l > cap) {
          const k = cap / l;
          mx *= k; my *= k; mz *= k;
        }
        clampDomain(px + mx, py + my, pz + mz);
        pos[v3] = g3[0]; pos[v3 + 1] = g3[1]; pos[v3 + 2] = g3[2];
      }
    }

    projectAll();
    areaNow = updateNormalsAndArea();
    if (debug && (it % 10 === 0 || it === iterations - 1)) {
      let maxDev = 0, farCount = 0;
      for (let v = 0; v < n; v++) {
        const ad = Math.abs(sampleGrid(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]));
        if (ad > maxDev) maxDev = ad;
        if (ad > 0.03) farCount++;
      }
      console.log(`fit iter ${it}: area=${areaNow.toFixed(3)} targetArea=${targetArea.toFixed(3)} scale=${areaScale.toFixed(3)} maxOffSurface=${maxDev.toFixed(4)} far=${farCount}`);
    }
  }

  computeVertexNormalsFast(pos, indices, normals);
  return { positions: pos, normals, indices };
}

function totalTriangleArea(pos: Float32Array, indices: Uint32Array, triCount: number): number {
  let area = 0;
  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3] * 3, i1 = indices[t * 3 + 1] * 3, i2 = indices[t * 3 + 2] * 3;
    const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
    const bx = pos[i2] - pos[i0], by = pos[i2 + 1] - pos[i0 + 1], bz = pos[i2 + 2] - pos[i0 + 2];
    const cx = ay * bz - az * by;
    const cy = az * bx - ax * bz;
    const cz = ax * by - ay * bx;
    area += 0.5 * Math.hypot(cx, cy, cz);
  }
  return area;
}
