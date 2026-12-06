/*
 * Purpose: Quad-mesh subdivision, triangulation, normals, and manifold validation.
 * Inputs: Quad positions/indices and subdivision level.
 * Outputs: SubdividedQuadMesh, triangle indices, normals, ManifoldCheckResult.
 * To change isosurface extraction, edit surfaceNets.ts; not this file.
 */
import type { Vec3 } from './types';

export interface SubdividedQuadMesh {
  positions: Float32Array;
  normals: Float32Array;
  quads: Uint32Array;
  indices: Uint32Array;
  faceZones: Uint8Array;
  vertexZones: Uint8Array;
}

export interface ManifoldCheckResult {
  isClosedManifold: boolean;
  vertexCount: number;
  faceCount: number;
  edgeCount: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  invertedOrOpenEdges: number;
  degenerateTriangles: number;
  eulerCharacteristic: number;
}

/**
 * Resolves vertex zone from incident face zones using a deterministic preference
 * so torso/limb junctions consistently stay clean and bilateral-symmetric.
 */
function resolveVertexZones(
  vertexCount: number,
  quads: Uint32Array,
  faceZones: Uint8Array,
): Uint8Array {
  const vertexZones = new Uint8Array(vertexCount);
  const assigned = new Uint8Array(vertexCount);
  const quadCount = quads.length / 4;

  // Prefer higher-specificity limb/junction zones only when all incident faces agree,
  // otherwise pick the lowest zone ID on boundary rings (torso root / crease consistency).
  for (let q = 0; q < quadCount; q++) {
    const z = faceZones[q] ?? 0;
    for (let k = 0; k < 4; k++) {
      const v = quads[q * 4 + k];
      if (!assigned[v] || z < vertexZones[v]) {
        vertexZones[v] = z;
        assigned[v] = 1;
      }
    }
  }
  return vertexZones;
}

/**
 * Area-weighted smooth vertex normals across an indexed triangle mesh.
 */
export function computeSmoothNormalsFromTriangles(
  positions: Float32Array,
  indices: Uint32Array,
): Float32Array {
  const normals = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const ia = indices[t] * 3;
    const ib = indices[t + 1] * 3;
    const ic = indices[t + 2] * 3;

    const ax = positions[ia];
    const ay = positions[ia + 1];
    const az = positions[ia + 2];
    const abx = positions[ib] - ax;
    const aby = positions[ib + 1] - ay;
    const abz = positions[ib + 2] - az;
    const acx = positions[ic] - ax;
    const acy = positions[ic + 1] - ay;
    const acz = positions[ic + 2] - az;

    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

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
    const nx = normals[i];
    const ny = normals[i + 1];
    const nz = normals[i + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-8) {
      normals[i] = nx / len;
      normals[i + 1] = ny / len;
      normals[i + 2] = nz / len;
    } else {
      normals[i + 1] = 1;
    }
  }
  return normals;
}

/**
 * Shortest-diagonal triangulation of an all-quad mesh to prevent saddle shading artifacts.
 */
export function triangulateQuads(
  positions: Float32Array,
  quads: Uint32Array,
): Uint32Array {
  const quadCount = quads.length / 4;
  const indices = new Uint32Array(quadCount * 6);
  for (let q = 0; q < quadCount; q++) {
    const a = quads[q * 4];
    const b = quads[q * 4 + 1];
    const c = quads[q * 4 + 2];
    const d = quads[q * 4 + 3];

    const acDx = positions[c * 3] - positions[a * 3];
    const acDy = positions[c * 3 + 1] - positions[a * 3 + 1];
    const acDz = positions[c * 3 + 2] - positions[a * 3 + 2];
    const acSq = acDx * acDx + acDy * acDy + acDz * acDz;

    const bdDx = positions[d * 3] - positions[b * 3];
    const bdDy = positions[d * 3 + 1] - positions[b * 3 + 1];
    const bdDz = positions[d * 3 + 2] - positions[b * 3 + 2];
    const bdSq = bdDx * bdDx + bdDy * bdDy + bdDz * bdDz;

    const o = q * 6;
    if (acSq <= bdSq) {
      indices[o] = a;
      indices[o + 1] = b;
      indices[o + 2] = c;
      indices[o + 3] = a;
      indices[o + 4] = c;
      indices[o + 5] = d;
    } else {
      indices[o] = a;
      indices[o + 1] = b;
      indices[o + 2] = d;
      indices[o + 3] = b;
      indices[o + 4] = c;
      indices[o + 5] = d;
    }
  }
  return indices;
}

function catmullClarkStep(
  positions: Float32Array,
  quads: Uint32Array,
  faceZones: Uint8Array,
): {
  positions: Float32Array;
  quads: Uint32Array;
  faceZones: Uint8Array;
} {
  const vCount = positions.length / 3;
  const qCount = quads.length / 4;

  // 1. Face centroids
  const facePoints = new Float32Array(qCount * 3);
  for (let q = 0; q < qCount; q++) {
    const a = quads[q * 4] * 3;
    const b = quads[q * 4 + 1] * 3;
    const c = quads[q * 4 + 2] * 3;
    const d = quads[q * 4 + 3] * 3;
    facePoints[q * 3] = (positions[a] + positions[b] + positions[c] + positions[d]) * 0.25;
    facePoints[q * 3 + 1] = (positions[a + 1] + positions[b + 1] + positions[c + 1] + positions[d + 1]) * 0.25;
    facePoints[q * 3 + 2] = (positions[a + 2] + positions[b + 2] + positions[c + 2] + positions[d + 2]) * 0.25;
  }

  // 2. Build unique edge table & accumulate per-vertex face/edge averages
  const edgeMap = new Map<number, number>();
  const edgeA: number[] = [];
  const edgeB: number[] = [];
  const edgeF0: number[] = [];
  const edgeF1: number[] = [];
  const quadEdges = new Uint32Array(qCount * 4);

  const vertFaceSum = new Float32Array(vCount * 3);
  const vertFaceCount = new Uint16Array(vCount);
  const vertEdgeMidSum = new Float32Array(vCount * 3);
  const vertEdgeCount = new Uint16Array(vCount);

  const stride = Math.max(1, vCount + 1);
  const getOrCreateEdge = (u: number, v: number, faceIdx: number): number => {
    const lo = u < v ? u : v;
    const hi = u < v ? v : u;
    const key = lo * stride + hi;
    let eIdx = edgeMap.get(key);
    if (eIdx === undefined) {
      eIdx = edgeA.length;
      edgeMap.set(key, eIdx);
      edgeA.push(lo);
      edgeB.push(hi);
      edgeF0.push(faceIdx);
      edgeF1.push(-1);

      const mx = (positions[lo * 3] + positions[hi * 3]) * 0.5;
      const my = (positions[lo * 3 + 1] + positions[hi * 3 + 1]) * 0.5;
      const mz = (positions[lo * 3 + 2] + positions[hi * 3 + 2]) * 0.5;
      vertEdgeMidSum[lo * 3] += mx;
      vertEdgeMidSum[lo * 3 + 1] += my;
      vertEdgeMidSum[lo * 3 + 2] += mz;
      vertEdgeCount[lo]++;
      vertEdgeMidSum[hi * 3] += mx;
      vertEdgeMidSum[hi * 3 + 1] += my;
      vertEdgeMidSum[hi * 3 + 2] += mz;
      vertEdgeCount[hi]++;
    } else if (edgeF1[eIdx] === -1) {
      edgeF1[eIdx] = faceIdx;
    }
    return eIdx;
  };

  for (let q = 0; q < qCount; q++) {
    const a = quads[q * 4];
    const b = quads[q * 4 + 1];
    const c = quads[q * 4 + 2];
    const d = quads[q * 4 + 3];

    quadEdges[q * 4] = getOrCreateEdge(a, b, q);
    quadEdges[q * 4 + 1] = getOrCreateEdge(b, c, q);
    quadEdges[q * 4 + 2] = getOrCreateEdge(c, d, q);
    quadEdges[q * 4 + 3] = getOrCreateEdge(d, a, q);

    const fx = facePoints[q * 3];
    const fy = facePoints[q * 3 + 1];
    const fz = facePoints[q * 3 + 2];
    for (const v of [a, b, c, d]) {
      vertFaceSum[v * 3] += fx;
      vertFaceSum[v * 3 + 1] += fy;
      vertFaceSum[v * 3 + 2] += fz;
      vertFaceCount[v]++;
    }
  }

  const eCount = edgeA.length;
  const totalVerts = vCount + qCount + eCount;
  const nextPositions = new Float32Array(totalVerts * 3);

  // 3. Updated original vertices
  for (let v = 0; v < vCount; v++) {
    const n = vertEdgeCount[v];
    const fN = vertFaceCount[v];
    const v3 = v * 3;
    if (n === 0 || fN === 0) {
      nextPositions[v3] = positions[v3];
      nextPositions[v3 + 1] = positions[v3 + 1];
      nextPositions[v3 + 2] = positions[v3 + 2];
      continue;
    }
    const fAvgX = vertFaceSum[v3] / fN;
    const fAvgY = vertFaceSum[v3 + 1] / fN;
    const fAvgZ = vertFaceSum[v3 + 2] / fN;
    const rAvgX = vertEdgeMidSum[v3] / n;
    const rAvgY = vertEdgeMidSum[v3 + 1] / n;
    const rAvgZ = vertEdgeMidSum[v3 + 2] / n;

    const invN = 1 / n;
    nextPositions[v3] = (fAvgX + 2 * rAvgX + (n - 3) * positions[v3]) * invN;
    nextPositions[v3 + 1] = (fAvgY + 2 * rAvgY + (n - 3) * positions[v3 + 1]) * invN;
    nextPositions[v3 + 2] = (fAvgZ + 2 * rAvgZ + (n - 3) * positions[v3 + 2]) * invN;
  }

  // 4. Copy face points at [vCount .. vCount + qCount - 1]
  nextPositions.set(facePoints, vCount * 3);

  // 5. Compute edge points at [vCount + qCount .. totalVerts - 1]
  const edgeBaseOffset = vCount + qCount;
  for (let e = 0; e < eCount; e++) {
    const va = edgeA[e] * 3;
    const vb = edgeB[e] * 3;
    const f0 = edgeF0[e];
    const f1 = edgeF1[e];
    const out = (edgeBaseOffset + e) * 3;
    if (f1 >= 0) {
      const fa = f0 * 3;
      const fb = f1 * 3;
      nextPositions[out] = (positions[va] + positions[vb] + facePoints[fa] + facePoints[fb]) * 0.25;
      nextPositions[out + 1] = (positions[va + 1] + positions[vb + 1] + facePoints[fa + 1] + facePoints[fb + 1]) * 0.25;
      nextPositions[out + 2] = (positions[va + 2] + positions[vb + 2] + facePoints[fa + 2] + facePoints[fb + 2]) * 0.25;
    } else {
      nextPositions[out] = (positions[va] + positions[vb]) * 0.5;
      nextPositions[out + 1] = (positions[va + 1] + positions[vb + 1]) * 0.5;
      nextPositions[out + 2] = (positions[va + 2] + positions[vb + 2]) * 0.5;
    }
  }

  // 6. Emit 4 child quads per parent quad
  const nextQuads = new Uint32Array(qCount * 16);
  const nextFaceZones = new Uint8Array(qCount * 4);
  for (let q = 0; q < qCount; q++) {
    const a = quads[q * 4];
    const b = quads[q * 4 + 1];
    const c = quads[q * 4 + 2];
    const d = quads[q * 4 + 3];
    const fp = vCount + q;
    const e0 = edgeBaseOffset + quadEdges[q * 4];
    const e1 = edgeBaseOffset + quadEdges[q * 4 + 1];
    const e2 = edgeBaseOffset + quadEdges[q * 4 + 2];
    const e3 = edgeBaseOffset + quadEdges[q * 4 + 3];
    const zone = faceZones[q] ?? 0;

    const o = q * 16;
    nextQuads[o + 0] = a;  nextQuads[o + 1] = e0; nextQuads[o + 2] = fp; nextQuads[o + 3] = e3;
    nextQuads[o + 4] = b;  nextQuads[o + 5] = e1; nextQuads[o + 6] = fp; nextQuads[o + 7] = e0;
    nextQuads[o + 8] = c;  nextQuads[o + 9] = e2; nextQuads[o + 10] = fp; nextQuads[o + 11] = e1;
    nextQuads[o + 12] = d; nextQuads[o + 13] = e3; nextQuads[o + 14] = fp; nextQuads[o + 15] = e2;

    const zBase = q * 4;
    nextFaceZones[zBase] = zone;
    nextFaceZones[zBase + 1] = zone;
    nextFaceZones[zBase + 2] = zone;
    nextFaceZones[zBase + 3] = zone;
  }

  return {
    positions: nextPositions,
    quads: nextQuads,
    faceZones: nextFaceZones,
  };
}

/**
 * Runs `levels` iterations of Catmull-Clark quad subdivision on a closed manifold base cage,
 * propagates topological face zones cleanly, triangulates by shortest diagonal, and computes smooth normals.
 */
export function subdivideQuadMesh(
  basePositions: Float32Array,
  baseQuads: Uint32Array,
  baseFaceZones: Uint8Array,
  levels = 2,
): SubdividedQuadMesh {
  let positions = basePositions;
  let quads = baseQuads;
  let faceZones = baseFaceZones;

  for (let lvl = 0; lvl < levels; lvl++) {
    const res = catmullClarkStep(positions, quads, faceZones);
    positions = res.positions;
    quads = res.quads;
    faceZones = res.faceZones;
  }

  const indices = triangulateQuads(positions, quads);
  const normals = computeSmoothNormalsFromTriangles(positions, indices);
  const vertexZones = resolveVertexZones(positions.length / 3, quads, faceZones);

  return {
    positions,
    normals,
    quads,
    indices,
    faceZones,
    vertexZones,
  };
}

/**
 * Verifies watertight closed 2-manifold topology on an indexed triangle mesh:
 * - Zero boundary edges, zero non-manifold edges, zero inverted half-edges
 * - Zero degenerate triangles
 * - Computes Euler characteristic V - E + F (= 2 for a single closed genus-0 body).
 */
export function verifyClosedManifold(
  indices: Uint32Array,
  vertexCount: number,
  positions?: Float32Array,
): ManifoldCheckResult {
  const directed = new Map<string, number>();
  const undirected = new Map<string, number>();
  let degenerateTriangles = 0;

  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    if (a === b || b === c || c === a) {
      degenerateTriangles++;
      continue;
    }
    if (positions) {
      const ab: Vec3 = [
        positions[b * 3] - positions[a * 3],
        positions[b * 3 + 1] - positions[a * 3 + 1],
        positions[b * 3 + 2] - positions[a * 3 + 2],
      ];
      const ac: Vec3 = [
        positions[c * 3] - positions[a * 3],
        positions[c * 3 + 1] - positions[a * 3 + 1],
        positions[c * 3 + 2] - positions[a * 3 + 2],
      ];
      const cx = ab[1] * ac[2] - ab[2] * ac[1];
      const cy = ab[2] * ac[0] - ab[0] * ac[2];
      const cz = ab[0] * ac[1] - ab[1] * ac[0];
      if (cx * cx + cy * cy + cz * cz < 1e-18) degenerateTriangles++;
    }

    const pairs: [number, number][] = [
      [a, b],
      [b, c],
      [c, a],
    ];
    for (const [u, v] of pairs) {
      const dk = `${u}->${v}`;
      directed.set(dk, (directed.get(dk) ?? 0) + 1);
      const lo = u < v ? u : v;
      const hi = u < v ? v : u;
      const uk = `${lo}:${hi}`;
      undirected.set(uk, (undirected.get(uk) ?? 0) + 1);
    }
  }

  let boundaryEdges = 0;
  let nonManifoldEdges = 0;
  let invertedOrOpenEdges = 0;

  for (const [, count] of undirected) {
    if (count === 1) boundaryEdges++;
    else if (count !== 2) nonManifoldEdges++;
  }
  for (const [dk, count] of directed) {
    if (count !== 1) {
      invertedOrOpenEdges++;
      continue;
    }
    const [u, v] = dk.split('->');
    if (directed.get(`${v}->${u}`) !== 1) {
      invertedOrOpenEdges++;
    }
  }

  const faceCount = indices.length / 3;
  const edgeCount = undirected.size;
  const eulerCharacteristic = vertexCount - edgeCount + faceCount;

  return {
    isClosedManifold:
      boundaryEdges === 0 &&
      nonManifoldEdges === 0 &&
      invertedOrOpenEdges === 0 &&
      degenerateTriangles === 0 &&
      eulerCharacteristic === 2,
    vertexCount,
    faceCount,
    edgeCount,
    boundaryEdges,
    nonManifoldEdges,
    invertedOrOpenEdges,
    degenerateTriangles,
    eulerCharacteristic,
  };
}
