/*
 * Purpose: Envelops muscles with a compatible outer skin surface via SDF and subdivision.
 * Inputs: SkinEnvelopeOptions, MuscleDef[]/proxies, skin cage branches, subdivision level.
 * Outputs: EnvelopedSkinSurface (verts/quads/zone tags) and muscle proxy grid helpers.
 * To change the final skinned mesh assembly, edit skinMesh.ts; not this file.
 */
import { clamp } from './math';
import { buildMeshSDF, evaluateMeshSDF, isPointInsideMeshSDF } from './meshSdf';
import { buildMuscleMeshData } from './muscleGeometry';
import {
  buildMuscleSDFProxies,
  evalSingleMuscleProxy,
  type MuscleSDFProxy,
} from './muscleSdf';
import { inferAnatomyParams, mapBodyFatToFactor } from './skin';
import { buildContinuousSkinCage } from './skinCage';
import {
  SKIN_ZONE_CHEST_THORAX,
  SKIN_ZONE_FOREARM_L,
  SKIN_ZONE_FOREARM_R,
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_PELVIS_ABDOMEN,
  SKIN_ZONE_SHIN_L,
  SKIN_ZONE_SHIN_R,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
  SKIN_ZONE_WAIST_MID_TORSO,
} from './skinZoneRules';
import { computeSmoothNormalsFromTriangles, subdivideQuadMesh } from './subdivision';
import type {
  MuscleDef,
  MuscleRegion,
  SkeletonJoint,
  SkinBranch,
  Vec3,
} from './types';

export interface SkinEnvelopeOptions {
  subdivisionLevels?: number;
  bodyFat?: number;
  muscleMass?: number;
  muscleSamplesPerBranch?: number;
  includeMuscleRelief?: boolean;
  minMuscleClearance?: number;
}

export interface EnvelopedSkinSurface {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  vertexZones: Uint8Array;
  bodyFat: number;
  muscleMass: number;
}

export interface MuscleProxyGrid {
  proxies: MuscleSDFProxy[];
  min: Vec3;
  max: Vec3;
  cellSize: number;
  nx: number;
  ny: number;
  nz: number;
  cells: (Int32Array | null)[];
}

interface VertexAdjacency {
  offsets: Int32Array;
  neighbors: Int32Array;
}

function buildVertexAdjacency(vCount: number, indices: Uint32Array): VertexAdjacency {
  const adjSets: Set<number>[] = Array.from({ length: vCount }, () => new Set<number>());
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    adjSets[a].add(b);
    adjSets[a].add(c);
    adjSets[b].add(a);
    adjSets[b].add(c);
    adjSets[c].add(a);
    adjSets[c].add(b);
  }
  const offsets = new Int32Array(vCount + 1);
  let total = 0;
  for (let v = 0; v < vCount; v++) {
    offsets[v] = total;
    total += adjSets[v].size;
  }
  offsets[vCount] = total;
  const neighbors = new Int32Array(total);
  for (let v = 0; v < vCount; v++) {
    let cursor = offsets[v];
    for (const nb of adjSets[v]) {
      neighbors[cursor++] = nb;
    }
  }
  return { offsets, neighbors };
}

export function buildMuscleProxyGrid(
  proxies: MuscleSDFProxy[],
  cellSize = 0.14,
): MuscleProxyGrid {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    if (pr.min[0] < min[0]) min[0] = pr.min[0];
    if (pr.min[1] < min[1]) min[1] = pr.min[1];
    if (pr.min[2] < min[2]) min[2] = pr.min[2];
    if (pr.max[0] > max[0]) max[0] = pr.max[0];
    if (pr.max[1] > max[1]) max[1] = pr.max[1];
    if (pr.max[2] > max[2]) max[2] = pr.max[2];
  }
  if (proxies.length === 0) {
    return {
      proxies,
      min: [0, 0, 0],
      max: [0, 0, 0],
      cellSize,
      nx: 1,
      ny: 1,
      nz: 1,
      cells: [null],
    };
  }

  const nx = Math.max(1, Math.ceil((max[0] - min[0]) / cellSize));
  const ny = Math.max(1, Math.ceil((max[1] - min[1]) / cellSize));
  const nz = Math.max(1, Math.ceil((max[2] - min[2]) / cellSize));
  const rawCells: number[][] = new Array(nx * ny * nz);

  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    const ix0 = Math.max(0, Math.floor((pr.min[0] - min[0]) / cellSize));
    const ix1 = Math.min(nx - 1, Math.floor((pr.max[0] - min[0]) / cellSize));
    const iy0 = Math.max(0, Math.floor((pr.min[1] - min[1]) / cellSize));
    const iy1 = Math.min(ny - 1, Math.floor((pr.max[1] - min[1]) / cellSize));
    const iz0 = Math.max(0, Math.floor((pr.min[2] - min[2]) / cellSize));
    const iz1 = Math.min(nz - 1, Math.floor((pr.max[2] - min[2]) / cellSize));
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        for (let iz = iz0; iz <= iz1; iz++) {
          const idx = ix + (iy + iz * ny) * nx;
          let arr = rawCells[idx];
          if (!arr) {
            arr = [];
            rawCells[idx] = arr;
          }
          arr.push(i);
        }
      }
    }
  }

  const cells = rawCells.map((arr) => (arr ? new Int32Array(arr) : null));
  return { proxies, min, max, cellSize, nx, ny, nz, cells };
}

function isMuscleCompatibleWithSkinZone(
  side: 'L' | 'R' | 'C',
  region: MuscleRegion | undefined,
  x: number,
  zone: number,
): boolean {
  const isLeftZone =
    zone === SKIN_ZONE_SHOULDER_L ||
    zone === SKIN_ZONE_UPPER_ARM_L ||
    zone === SKIN_ZONE_FOREARM_L ||
    zone === SKIN_ZONE_HIP_CREASE_L ||
    zone === SKIN_ZONE_THIGH_L ||
    zone === SKIN_ZONE_SHIN_L;
  const isRightZone =
    zone === SKIN_ZONE_SHOULDER_R ||
    zone === SKIN_ZONE_UPPER_ARM_R ||
    zone === SKIN_ZONE_FOREARM_R ||
    zone === SKIN_ZONE_HIP_CREASE_R ||
    zone === SKIN_ZONE_THIGH_R ||
    zone === SKIN_ZONE_SHIN_R;

  if (isLeftZone && side === 'R') return false;
  if (isRightZone && side === 'L') return false;
  if (!isLeftZone && !isRightZone) {
    if (x > 0.015 && side === 'R') return false;
    if (x < -0.015 && side === 'L') return false;
  }

  const isTorsoCore =
    zone === SKIN_ZONE_PELVIS_ABDOMEN ||
    zone === SKIN_ZONE_WAIST_MID_TORSO ||
    zone === SKIN_ZONE_CHEST_THORAX ||
    zone === SKIN_ZONE_TRAPS_NECK;
  if (
    isTorsoCore &&
    (region === 'arm' || region === 'forearm' || region === 'thigh' || region === 'calf')
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_UPPER_ARM_L ||
      zone === SKIN_ZONE_UPPER_ARM_R ||
      zone === SKIN_ZONE_FOREARM_L ||
      zone === SKIN_ZONE_FOREARM_R) &&
    region !== 'arm' &&
    region !== 'forearm'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_SHOULDER_L || zone === SKIN_ZONE_SHOULDER_R) &&
    region !== 'shoulder' &&
    region !== 'arm' &&
    region !== 'back' &&
    region !== 'thorax' &&
    region !== 'neck'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_SHIN_L || zone === SKIN_ZONE_SHIN_R) &&
    region !== 'thigh' &&
    region !== 'calf'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_THIGH_L || zone === SKIN_ZONE_THIGH_R) &&
    region !== 'thigh' &&
    region !== 'calf' &&
    region !== 'pelvis'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_HIP_CREASE_L || zone === SKIN_ZONE_HIP_CREASE_R) &&
    region !== 'pelvis' &&
    region !== 'abdomen' &&
    region !== 'thigh'
  ) {
    return false;
  }
  return true;
}

function zoneCollisionGroup(zone: number): number {
  if (zone <= SKIN_ZONE_TRAPS_NECK) return 0; // torso
  if (zone <= SKIN_ZONE_FOREARM_L) return 1; // arm L
  if (zone <= SKIN_ZONE_FOREARM_R) return 2; // arm R
  if (zone <= SKIN_ZONE_SHIN_L) return 3; // leg L
  return 4; // leg R
}

const _tmpClosestCenter: Vec3 = [0, 0, 0];

export function evaluateCompatibleMuscleSDF(
  p: Vec3,
  zone: number,
  gridOrProxies: MuscleProxyGrid | MuscleSDFProxy[],
  outDir: Vec3,
  requiredNormal?: Vec3,
  minNormalAlign = 0.15,
): number {
  let minD = Infinity;
  let bestCx = p[0];
  let bestCy = p[1];
  let bestCz = p[2];

  const evalCandidate = (pr: MuscleSDFProxy) => {
    if (!isMuscleCompatibleWithSkinZone(pr.side, pr.region, p[0], zone)) return;
    if (
      p[0] < pr.min[0] ||
      p[0] > pr.max[0] ||
      p[1] < pr.min[1] ||
      p[1] > pr.max[1] ||
      p[2] < pr.min[2] ||
      p[2] > pr.max[2]
    ) {
      return;
    }
    const d = evalSingleMuscleProxy(p, pr, _tmpClosestCenter);
    if (d >= minD) return;
    if (requiredNormal) {
      const dx = p[0] - _tmpClosestCenter[0];
      const dy = p[1] - _tmpClosestCenter[1];
      const dz = p[2] - _tmpClosestCenter[2];
      const len = Math.hypot(dx, dy, dz);
      if (len > 1e-4) {
        const align =
          (dx * requiredNormal[0] + dy * requiredNormal[1] + dz * requiredNormal[2]) / len;
        if (align < minNormalAlign) return;
      }
    }
    minD = d;
    bestCx = _tmpClosestCenter[0];
    bestCy = _tmpClosestCenter[1];
    bestCz = _tmpClosestCenter[2];
  };

  if (Array.isArray(gridOrProxies)) {
    for (let i = 0; i < gridOrProxies.length; i++) {
      evalCandidate(gridOrProxies[i]);
    }
  } else {
    const grid = gridOrProxies;
    const { min, max, cellSize, nx, ny, nz, cells, proxies } = grid;
    if (
      p[0] >= min[0] && p[0] <= max[0] &&
      p[1] >= min[1] && p[1] <= max[1] &&
      p[2] >= min[2] && p[2] <= max[2]
    ) {
      const ix = Math.max(0, Math.min(nx - 1, Math.floor((p[0] - min[0]) / cellSize)));
      const iy = Math.max(0, Math.min(ny - 1, Math.floor((p[1] - min[1]) / cellSize)));
      const iz = Math.max(0, Math.min(nz - 1, Math.floor((p[2] - min[2]) / cellSize)));
      const list = cells[ix + (iy + iz * ny) * nx];
      if (list) {
        for (let k = 0; k < list.length; k++) {
          evalCandidate(proxies[list[k]]);
        }
      }
    }
  }

  const dx = p[0] - bestCx;
  const dy = p[1] - bestCy;
  const dz = p[2] - bestCz;
  const len = Math.hypot(dx, dy, dz);
  if (len > 1e-5) {
    outDir[0] = dx / len;
    outDir[1] = dy / len;
    outDir[2] = dz / len;
  } else if (requiredNormal) {
    outDir[0] = requiredNormal[0];
    outDir[1] = requiredNormal[1];
    outDir[2] = requiredNormal[2];
  } else {
    outDir[0] = 0;
    outDir[1] = 0;
    outDir[2] = 1;
  }
  return minD;
}

function propagateSmoothDisplacement(
  vCount: number,
  adj: VertexAdjacency,
  reqMag: Float32Array,
  reqDir: Float32Array,
  disp: Float32Array,
  passes: number,
  decay: number,
): void {
  const nextDisp = new Float32Array(vCount * 3);
  for (let v = 0; v < vCount; v++) {
    const m = reqMag[v];
    const v3 = v * 3;
    if (m > 0) {
      disp[v3] = reqDir[v3] * m;
      disp[v3 + 1] = reqDir[v3 + 1] * m;
      disp[v3 + 2] = reqDir[v3 + 2] * m;
    } else {
      disp[v3] = 0;
      disp[v3 + 1] = 0;
      disp[v3 + 2] = 0;
    }
  }

  for (let pass = 0; pass < passes; pass++) {
    for (let v = 0; v < vCount; v++) {
      const start = adj.offsets[v];
      const end = adj.offsets[v + 1];
      const count = end - start;
      const v3 = v * 3;
      if (count === 0) {
        nextDisp[v3] = disp[v3];
        nextDisp[v3 + 1] = disp[v3 + 1];
        nextDisp[v3 + 2] = disp[v3 + 2];
        continue;
      }

      let ax = 0;
      let ay = 0;
      let az = 0;
      for (let e = start; e < end; e++) {
        const nb3 = adj.neighbors[e] * 3;
        ax += disp[nb3];
        ay += disp[nb3 + 1];
        az += disp[nb3 + 2];
      }
      const inv = decay / count;
      ax *= inv;
      ay *= inv;
      az *= inv;

      const curMag = Math.hypot(disp[v3], disp[v3 + 1], disp[v3 + 2]);
      const avgMag = Math.hypot(ax, ay, az);
      let ox = avgMag >= curMag ? ax : disp[v3];
      let oy = avgMag >= curMag ? ay : disp[v3 + 1];
      let oz = avgMag >= curMag ? az : disp[v3 + 2];

      const minReq = reqMag[v];
      if (minReq > 0) {
        const dx = reqDir[v3];
        const dy = reqDir[v3 + 1];
        const dz = reqDir[v3 + 2];
        const proj = ox * dx + oy * dy + oz * dz;
        if (proj < minReq) {
          const add = minReq - proj;
          ox += dx * add;
          oy += dy * add;
          oz += dz * add;
        }
      }

      nextDisp[v3] = ox;
      nextDisp[v3 + 1] = oy;
      nextDisp[v3 + 2] = oz;
    }
    disp.set(nextDisp);
  }
}

function applyLocalizedTaubin(
  positions: Float32Array,
  adj: VertexAdjacency,
  weights: Float32Array,
  passes = 1,
): void {
  const vCount = positions.length / 3;
  const scratch = new Float32Array(positions.length);

  const step = (lambda: number) => {
    scratch.set(positions);
    for (let v = 0; v < vCount; v++) {
      const w = weights[v];
      if (w <= 1e-4) continue;
      const start = adj.offsets[v];
      const end = adj.offsets[v + 1];
      const count = end - start;
      if (count === 0) continue;

      let ax = 0;
      let ay = 0;
      let az = 0;
      for (let e = start; e < end; e++) {
        const nb3 = adj.neighbors[e] * 3;
        ax += positions[nb3];
        ay += positions[nb3 + 1];
        az += positions[nb3 + 2];
      }
      const inv = 1 / count;
      const v3 = v * 3;
      const lw = lambda * w;
      scratch[v3] = positions[v3] + (ax * inv - positions[v3]) * lw;
      scratch[v3 + 1] = positions[v3 + 1] + (ay * inv - positions[v3 + 1]) * lw;
      scratch[v3 + 2] = positions[v3 + 2] + (az * inv - positions[v3 + 2]) * lw;
    }
    positions.set(scratch);
  };

  for (let p = 0; p < passes; p++) {
    step(0.24);
    step(-0.22);
  }
}

interface CandidateMuscleVertex {
  muscle: MuscleDef;
  px: number;
  py: number;
  pz: number;
  mnx: number;
  mny: number;
  mnz: number;
}

/**
 * Enforces strict geometric Skin-over-Muscle containment on the subdivided skin manifold
 * without altering muscle geometry. Expands only same-facing compatible skin regions around
 * protruding or near-surface muscles, propagates smooth skirt falloff, and prevents adjacent
 * anatomical compartments (axilla, inner thighs) from colliding across narrow clefts.
 */
function enforceSkinMuscleContainment(
  positions: Float32Array,
  normals: Float32Array,
  indices: Uint32Array,
  vertexZones: Uint8Array,
  adj: VertexAdjacency,
  muscles: MuscleDef[],
  minClearance: number,
): void {
  if (muscles.length === 0) return;

  const vCount = positions.length / 3;
  const reqMag = new Float32Array(vCount);
  const reqDir = new Float32Array(vCount * 3);
  const disp = new Float32Array(vCount * 3);
  const smoothMask = new Float32Array(vCount);
  const p: Vec3 = [0, 0, 0];

  const cellSize = 0.045;
  const vertexBuckets = new Map<string, number[]>();
  const bucketKey = (ix: number, iy: number, iz: number) => `${ix},${iy},${iz}`;

  const rebuildVertexSpatialHash = () => {
    vertexBuckets.clear();
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const ix = Math.floor(positions[v3] / cellSize);
      const iy = Math.floor(positions[v3 + 1] / cellSize);
      const iz = Math.floor(positions[v3 + 2] / cellSize);
      const k = bucketKey(ix, iy, iz);
      let arr = vertexBuckets.get(k);
      if (!arr) {
        arr = [];
        vertexBuckets.set(k, arr);
      }
      arr.push(v);
    }
  };

  const hasNearbySkinVertex = (px: number, py: number, pz: number): boolean => {
    const ix0 = Math.floor((px - 0.022) / cellSize);
    const ix1 = Math.floor((px + 0.022) / cellSize);
    const iy0 = Math.floor((py - 0.022) / cellSize);
    const iy1 = Math.floor((py + 0.022) / cellSize);
    const iz0 = Math.floor((pz - 0.022) / cellSize);
    const iz1 = Math.floor((pz + 0.022) / cellSize);
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        for (let iz = iz0; iz <= iz1; iz++) {
          if (vertexBuckets.has(bucketKey(ix, iy, iz))) return true;
        }
      }
    }
    return false;
  };

  const muscleMeshes = muscles.map((m) => ({
    muscle: m,
    mesh: buildMuscleMeshData(m, 10, 8),
  }));

  let activeCandidates: CandidateMuscleVertex[] | null = null;
  const targetMargin = Math.max(0.005, minClearance * 0.85);
  const searchR = 0.065;
  const searchRSq = searchR * searchR;

  for (let pass = 0; pass < 4; pass++) {
    const curNormals = computeSmoothNormalsFromTriangles(positions, indices);
    normals.set(curNormals);
    const skinSdf = buildMeshSDF(positions, indices, 0.034);
    rebuildVertexSpatialHash();

    reqMag.fill(0);
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      reqDir[v3] = normals[v3];
      reqDir[v3 + 1] = normals[v3 + 1];
      reqDir[v3 + 2] = normals[v3 + 2];
    }

    let anyProtrusion = false;
    const nextActive: CandidateMuscleVertex[] = [];

    const processVertex = (
      muscle: MuscleDef,
      px: number,
      py: number,
      pz: number,
      mnx: number,
      mny: number,
      mnz: number,
    ) => {
      p[0] = px;
      p[1] = py;
      p[2] = pz;
      if (pass === 0 && isPointInsideMeshSDF(p, skinSdf) && !hasNearbySkinVertex(px, py, pz)) {
        return;
      }
      const dSkin = evaluateMeshSDF(p, skinSdf);
      if (pass === 0 && dSkin > -0.022) {
        nextActive.push({ muscle, px, py, pz, mnx, mny, mnz });
      }
      if (dSkin <= -targetMargin) return;

      const needed = (targetMargin + dSkin) * 1.12;
      const ix0 = Math.floor((px - searchR) / cellSize);
      const ix1 = Math.floor((px + searchR) / cellSize);
      const iy0 = Math.floor((py - searchR) / cellSize);
      const iy1 = Math.floor((py + searchR) / cellSize);
      const iz0 = Math.floor((pz - searchR) / cellSize);
      const iz1 = Math.floor((pz + searchR) / cellSize);

      for (let ix = ix0; ix <= ix1; ix++) {
        for (let iy = iy0; iy <= iy1; iy++) {
          for (let iz = iz0; iz <= iz1; iz++) {
            const bucket = vertexBuckets.get(bucketKey(ix, iy, iz));
            if (!bucket) continue;
            for (let bi = 0; bi < bucket.length; bi++) {
              const v = bucket[bi];
              const v3 = v * 3;
              if (!isMuscleCompatibleWithSkinZone(muscle.side, muscle.region, positions[v3], vertexZones[v])) {
                continue;
              }
              const snx = normals[v3];
              const sny = normals[v3 + 1];
              const snz = normals[v3 + 2];
              if (snx * mnx + sny * mny + snz * mnz < 0.18) continue;

              const dx = positions[v3] - px;
              const dy = positions[v3 + 1] - py;
              const dz = positions[v3 + 2] - pz;
              const dSq = dx * dx + dy * dy + dz * dz;
              if (dSq > searchRSq) continue;

              const forwardDelta = -(dx * snx + dy * sny + dz * snz);
              if (forwardDelta < -0.015) continue;

              anyProtrusion = true;
              const falloff = 1.0 - Math.sqrt(dSq) / searchR;
              const pushAmt = needed * (0.45 + 0.65 * falloff);
              if (pushAmt > reqMag[v]) {
                reqMag[v] = pushAmt;
              }
            }
          }
        }
      }
    };

    if (pass === 0 || !activeCandidates) {
      for (let mi = 0; mi < muscleMeshes.length; mi++) {
        const { muscle, mesh } = muscleMeshes[mi];
        const mPos = mesh.positions;
        const mNorm = mesh.normals;
        for (let i = 0; i < mPos.length; i += 3) {
          processVertex(
            muscle,
            mPos[i],
            mPos[i + 1],
            mPos[i + 2],
            mNorm[i],
            mNorm[i + 1],
            mNorm[i + 2],
          );
        }
      }
      activeCandidates = nextActive;
    } else {
      for (let ci = 0; ci < activeCandidates.length; ci++) {
        const c = activeCandidates[ci];
        processVertex(c.muscle, c.px, c.py, c.pz, c.mnx, c.mny, c.mnz);
      }
    }

    if (!anyProtrusion) break;

    propagateSmoothDisplacement(vCount, adj, reqMag, reqDir, disp, 4, 0.78);

    // Prevent expanded vertices from pushing across narrow air clefts into opposing limbs/torso walls
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const dLen = Math.hypot(disp[v3], disp[v3 + 1], disp[v3 + 2]);
      if (dLen < 1e-4) continue;

      const dx = disp[v3] / dLen;
      const dy = disp[v3 + 1] / dLen;
      const dz = disp[v3 + 2] / dLen;
      const vx = positions[v3];
      const vy = positions[v3 + 1];
      const vz = positions[v3 + 2];
      const zg = zoneCollisionGroup(vertexZones[v]);
      let maxSafe = dLen;

      const ix0 = Math.floor((vx - cellSize) / cellSize);
      const ix1 = Math.floor((vx + cellSize) / cellSize);
      const iy0 = Math.floor((vy - cellSize) / cellSize);
      const iy1 = Math.floor((vy + cellSize) / cellSize);
      const iz0 = Math.floor((vz - cellSize) / cellSize);
      const iz1 = Math.floor((vz + cellSize) / cellSize);

      for (let ix = ix0; ix <= ix1; ix++) {
        for (let iy = iy0; iy <= iy1; iy++) {
          for (let iz = iz0; iz <= iz1; iz++) {
            const bucket = vertexBuckets.get(bucketKey(ix, iy, iz));
            if (!bucket) continue;
            for (let bi = 0; bi < bucket.length; bi++) {
              const u = bucket[bi];
              if (u === v) continue;
              if (zoneCollisionGroup(vertexZones[u]) === zg && zg === 0) continue;
              const u3 = u * 3;
              if (normals[u3] * dx + normals[u3 + 1] * dy + normals[u3 + 2] * dz > -0.35) {
                continue;
              }
              const ux = positions[u3] - vx;
              const uy = positions[u3 + 1] - vy;
              const uz = positions[u3 + 2] - vz;
              const proj = ux * dx + uy * dy + uz * dz;
              if (proj <= -0.002 || proj > dLen + 0.004) continue;
              const perpSq = ux * ux + uy * uy + uz * uz - proj * proj;
              if (perpSq < 0.025 * 0.025) {
                maxSafe = Math.min(maxSafe, Math.max(0, proj - 0.0025));
              }
            }
          }
        }
      }

      if (maxSafe < dLen) {
        disp[v3] = dx * maxSafe;
        disp[v3 + 1] = dy * maxSafe;
        disp[v3 + 2] = dz * maxSafe;
      }
    }

    smoothMask.fill(0);
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const dLen = Math.hypot(disp[v3], disp[v3 + 1], disp[v3 + 2]);
      if (dLen > 1e-5) {
        positions[v3] += disp[v3];
        positions[v3 + 1] += disp[v3 + 1];
        positions[v3 + 2] += disp[v3 + 2];
        smoothMask[v] = clamp(dLen / 0.005, 0.25, 1.0);
      }
    }
    applyLocalizedTaubin(positions, adj, smoothMask, 1);
  }

  normals.set(computeSmoothNormalsFromTriangles(positions, indices));
}

/**
 * Builds the continuous subdivided outer skin manifold and guarantees strict geometric containment
 * over all underlying muscles (shared by outer skin, subsurface fascia, and fat voxelization).
 */
export function buildEnvelopedSkinSurface(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  options: SkinEnvelopeOptions = {},
): EnvelopedSkinSurface {
  const inferred = inferAnatomyParams(skinBranches, muscles);
  const muscleMass = options.muscleMass ?? inferred.muscleMass;
  const bodyFat = options.bodyFat ?? inferred.bodyFat;
  const subLevels = options.subdivisionLevels ?? 2;

  const cage = buildContinuousSkinCage(skinBranches, bodyFat, muscleMass);
  const subdivided = subdivideQuadMesh(cage.positions, cage.quads, cage.faceZones, subLevels);
  const positions = subdivided.positions;
  const indices = subdivided.indices;
  const normals = subdivided.normals;
  const vertexZones = subdivided.vertexZones;

  const neckCutY = joints.find((j) => j.id === 'neckCut')?.position[1] ?? 1.508;
  const ankleCutY = joints.find((j) => j.id === 'ankleCutL')?.position[1] ?? 0.086;
  const wristCutY = joints.find((j) => j.id === 'wristCutL')?.position[1] ?? 0.848;

  const muscleProxies =
    muscles.length > 0
      ? buildMuscleSDFProxies(muscles, options.muscleSamplesPerBranch ?? 16)
      : [];
  const proxyGrid = buildMuscleProxyGrid(muscleProxies, 0.14);

  const includeMuscleRelief = options.includeMuscleRelief ?? true;
  if (includeMuscleRelief && muscleProxies.length > 0) {
    const f = mapBodyFatToFactor(bodyFat);
    const definition = clamp(1.12 - (f - 0.7) * 0.42, 0.12, 1.15);
    const vCount = positions.length / 3;
    const p: Vec3 = [0, 0, 0];
    const nVec: Vec3 = [0, 0, 1];
    const tmpDir: Vec3 = [0, 0, 1];

    for (let v = 0; v < vCount; v++) {
      const i3 = v * 3;
      p[0] = positions[i3];
      p[1] = positions[i3 + 1];
      p[2] = positions[i3 + 2];
      nVec[0] = normals[i3];
      nVec[1] = normals[i3 + 1];
      nVec[2] = normals[i3 + 2];

      const zone = vertexZones[v];
      if (p[1] > neckCutY - 0.018 && zone === SKIN_ZONE_TRAPS_NECK) continue;
      if (p[1] < ankleCutY + 0.016) continue;
      if ((zone === SKIN_ZONE_FOREARM_L || zone === SKIN_ZONE_FOREARM_R) && p[1] < wristCutY + 0.014) {
        continue;
      }

      const dMuscle = evaluateCompatibleMuscleSDF(p, zone, proxyGrid, tmpDir, nVec, 0.15);
      if (dMuscle > -0.008 && dMuscle < 0.030) {
        const proximity = clamp(1.0 - Math.max(0, dMuscle) / 0.030, 0, 1);
        const swell = proximity * proximity * (3 - 2 * proximity);
        const valley = dMuscle > 0.012
          ? Math.sin(Math.PI * clamp((dMuscle - 0.012) / 0.018, 0, 1))
          : 0;
        const pelvisGuard = zone === SKIN_ZONE_PELVIS_ABDOMEN && p[1] < 0.85 ? 0.25 : 1.0;
        const deltaN = clamp(
          (swell * 0.0038 - valley * 0.0022) * definition * pelvisGuard,
          -0.0035,
          0.0045,
        );
        positions[i3] += normals[i3] * deltaN;
        positions[i3 + 1] += normals[i3 + 1] * deltaN;
        positions[i3 + 2] += normals[i3 + 2] * deltaN;
      }
    }

    normals.set(computeSmoothNormalsFromTriangles(positions, indices));
  }

  if (muscles.length > 0) {
    const adj = buildVertexAdjacency(positions.length / 3, indices);
    enforceSkinMuscleContainment(
      positions,
      normals,
      indices,
      vertexZones,
      adj,
      muscles,
      options.minMuscleClearance ?? 0.0065,
    );
  }

  return {
    positions,
    normals,
    indices,
    vertexZones,
    bodyFat,
    muscleMass,
  };
}
