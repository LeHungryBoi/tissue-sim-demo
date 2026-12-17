/*
 * Purpose: Builds muscle station frames, lattice debug lines, and muscle mesh data.
 * Inputs: MuscleDef (stations, radii, bone ids).
 * Outputs: StationFrame[], MuscleMeshData, and smoothed vertex normals.
 * To change per-frame muscle skinning, edit muscleDeformation.ts; not this file.
 */
import {
  add3,
  buildOrthonormalFrame,
  evalAsymmetricRadius,
  evalCatmullRom4,
  evalCatmullRomVec3,
  scale3,
  sub3,
} from './math';
import type { MuscleDef, Vec3 } from './types';

/**
 * Fusiform belly profile: full radius across the mid-belly, tapering toward a tendon-like
 * insertion at both ends (was a blunt 0.65 radius cap that read as a pool noodle).
 */
function muscleEndTaper(t: number): number {
  const s = Math.sin(t * Math.PI);
  return 0.30 + 0.70 * Math.pow(s > 0 ? s : 0, 0.72);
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
  const centers = muscle.stations.map((s) => s.center);
  const radiiArr = muscle.stations.map((s) => s.radii);
  const frontRef = muscle.stations[0]?.frontRef ?? [0, 0, 1];
  if (centers.length === 0) {
    return { cagePositions: new Float32Array(0), spinePositions: new Float32Array(0) };
  }

  const RING_SEGS = 16;
  const LONG_LINES = 8;
  const SUBDIV_PER_SPAN = 4;
  const stationCount = Math.max(2, (centers.length - 1) * SUBDIV_PER_SPAN + 1);

  const cosRing = new Float64Array(RING_SEGS);
  const sinRing = new Float64Array(RING_SEGS);
  for (let c = 0; c < RING_SEGS; c++) {
    const theta = (c / RING_SEGS) * Math.PI * 2;
    cosRing[c] = Math.cos(theta);
    sinRing[c] = Math.sin(theta);
  }

  const cosLong = new Float64Array(LONG_LINES);
  const sinLong = new Float64Array(LONG_LINES);
  for (let l = 0; l < LONG_LINES; l++) {
    const theta = (l / LONG_LINES) * Math.PI * 2;
    cosLong[l] = Math.cos(theta);
    sinLong[l] = Math.sin(theta);
  }

  const cageVerts: number[] = [];
  const spineVerts: number[] = [];
  let prevCenter: Vec3 | null = null;
  const prevLongPts: Vec3[] = [];

  for (let s = 0; s < stationCount; s++) {
    const t = stationCount === 1 ? 0 : s / (stationCount - 1);
    const center = evalCatmullRomVec3(centers, t);
    const tPrev = evalCatmullRomVec3(centers, Math.max(0, t - 0.02));
    const tNext = evalCatmullRomVec3(centers, Math.min(1, t + 0.02));
    const tangent = sub3(tNext, tPrev);
    const { front, side } = buildOrthonormalFrame(tangent, frontRef);
    const r = evalCatmullRom4(radiiArr, t);
    const endTaper = muscleEndTaper(t);

    if (prevCenter) {
      spineVerts.push(prevCenter[0], prevCenter[1], prevCenter[2], center[0], center[1], center[2]);
    }
    prevCenter = center;

    if (s % 2 === 0 || s === stationCount - 1) {
      let firstPt: Vec3 | null = null;
      let prevPt: Vec3 | null = null;
      for (let c = 0; c < RING_SEGS; c++) {
        const { rFront, rSide } = evalAsymmetricRadius(r, cosRing[c], sinRing[c]);
        const pt: Vec3 = [
          center[0] + front[0] * rFront * endTaper + side[0] * rSide * endTaper,
          center[1] + front[1] * rFront * endTaper + side[1] * rSide * endTaper,
          center[2] + front[2] * rFront * endTaper + side[2] * rSide * endTaper,
        ];
        if (!firstPt) firstPt = pt;
        if (prevPt) {
          cageVerts.push(prevPt[0], prevPt[1], prevPt[2], pt[0], pt[1], pt[2]);
        }
        prevPt = pt;
      }
      if (firstPt && prevPt) {
        cageVerts.push(prevPt[0], prevPt[1], prevPt[2], firstPt[0], firstPt[1], firstPt[2]);
      }
    }

    for (let l = 0; l < LONG_LINES; l++) {
      const { rFront, rSide } = evalAsymmetricRadius(r, cosLong[l], sinLong[l]);
      const pt: Vec3 = [
        center[0] + front[0] * rFront * endTaper + side[0] * rSide * endTaper,
        center[1] + front[1] * rFront * endTaper + side[1] * rSide * endTaper,
        center[2] + front[2] * rFront * endTaper + side[2] * rSide * endTaper,
      ];
      if (s > 0) {
        const p0 = prevLongPts[l];
        cageVerts.push(p0[0], p0[1], p0[2], pt[0], pt[1], pt[2]);
      }
      prevLongPts[l] = pt;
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
  axialSegments = 24,
  radialSegments = 20,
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

    const endTaper = muscleEndTaper(t);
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
  outNormals?: Float32Array,
): Float32Array {
  const normals = outNormals ?? new Float32Array(positions.length);
  if (outNormals) normals.fill(0);
  const idxLen = indices.length;
  for (let i = 0; i < idxLen; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const ax = positions[ia];
    const ay = positions[ia + 1];
    const az = positions[ia + 2];
    const e1x = positions[ib] - ax;
    const e1y = positions[ib + 1] - ay;
    const e1z = positions[ib + 2] - az;
    const e2x = positions[ic] - ax;
    const e2y = positions[ic + 1] - ay;
    const e2z = positions[ic + 2] - az;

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

  const nLen = normals.length;
  for (let i = 0; i < nLen; i += 3) {
    const nx = normals[i];
    const ny = normals[i + 1];
    const nz = normals[i + 2];
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-8) {
      const inv = 1 / l;
      normals[i] = nx * inv;
      normals[i + 1] = ny * inv;
      normals[i + 2] = nz * inv;
    } else {
      normals[i + 1] = 1;
    }
  }
  return normals;
}
