import type { Vec3 } from './types';

export interface SurfaceNetsResult {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
}

const CUBE_EDGES: [number, number][] = [
  [0, 1],
  [2, 3],
  [4, 5],
  [6, 7],
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
];

const CORNER_OFFSETS: [number, number, number][] = [
  [0, 0, 0],
  [1, 0, 0],
  [0, 1, 0],
  [1, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [0, 1, 1],
  [1, 1, 1],
];

/**
 * Extracts a smooth, watertight, single-surface human mesh from a 3D signed distance field
 * using Naive Surface Nets followed by Taubin (volume-preserving) Laplacian smoothing.
 */
export function extractSurfaceNetsMesh(
  sdf: (p: Vec3) => number,
  boundsMin: Vec3,
  boundsMax: Vec3,
  nx: number,
  ny: number,
  nz: number,
  taubinPasses = 3,
): SurfaceNetsResult {
  const dx = (boundsMax[0] - boundsMin[0]) / (nx - 1);
  const dy = (boundsMax[1] - boundsMin[1]) / (ny - 1);
  const dz = (boundsMax[2] - boundsMin[2]) / (nz - 1);

  const field = new Float32Array(nx * ny * nz);
  const p: Vec3 = [0, 0, 0];

  for (let z = 0; z < nz; z++) {
    p[2] = boundsMin[2] + z * dz;
    const zOff = z * nx * ny;
    for (let y = 0; y < ny; y++) {
      p[1] = boundsMin[1] + y * dy;
      const yOff = zOff + y * nx;
      for (let x = 0; x < nx; x++) {
        p[0] = boundsMin[0] + x * dx;
        // Force positive boundary shell so surface always closes cleanly inside grid
        if (
          x === 0 ||
          x === nx - 1 ||
          y === 0 ||
          y === ny - 1 ||
          z === 0 ||
          z === nz - 1
        ) {
          field[yOff + x] = 0.05;
        } else {
          field[yOff + x] = sdf(p);
        }
      }
    }
  }

  const strideY = nx;
  const strideZ = nx * ny;
  const cellVertIndex = new Int32Array((nx - 1) * (ny - 1) * (nz - 1)).fill(-1);
  const verts: number[] = [];

  const cornerVals = new Float32Array(8);

  // 1. Place one surface vertex per sign-changing cube
  for (let z = 0; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        let mask = 0;
        for (let c = 0; c < 8; c++) {
          const [cx, cy, cz] = CORNER_OFFSETS[c];
          const v = field[x + cx + (y + cy) * strideY + (z + cz) * strideZ];
          cornerVals[c] = v;
          if (v < 0) mask |= 1 << c;
        }
        if (mask === 0 || mask === 255) continue;

        let sx = 0,
          sy = 0,
          sz = 0,
          crossings = 0;

        for (let e = 0; e < 12; e++) {
          const [c0, c1] = CUBE_EDGES[e];
          const v0 = cornerVals[c0];
          const v1 = cornerVals[c1];
          if ((v0 < 0) === (v1 < 0)) continue;

          const denom = v0 - v1;
          const t = Math.abs(denom) > 1e-8 ? v0 / denom : 0.5;
          const o0 = CORNER_OFFSETS[c0];
          const o1 = CORNER_OFFSETS[c1];
          sx += o0[0] + (o1[0] - o0[0]) * t;
          sy += o0[1] + (o1[1] - o0[1]) * t;
          sz += o0[2] + (o1[2] - o0[2]) * t;
          crossings++;
        }

        if (crossings === 0) continue;
        const inv = 1 / crossings;
        const vx = boundsMin[0] + (x + sx * inv) * dx;
        const vy = boundsMin[1] + (y + sy * inv) * dy;
        const vz = boundsMin[2] + (z + sz * inv) * dz;

        const cellIdx = x + y * (nx - 1) + z * (nx - 1) * (ny - 1);
        cellVertIndex[cellIdx] = verts.length / 3;
        verts.push(vx, vy, vz);
      }
    }
  }

  // 2. Emit quads (2 triangles) for every sign-changing grid edge
  const tris: number[] = [];
  const cellStrideY = nx - 1;
  const cellStrideZ = (nx - 1) * (ny - 1);

  const emitQuad = (
    i0: number,
    i1: number,
    i2: number,
    i3: number,
    flip: boolean,
  ) => {
    if (i0 < 0 || i1 < 0 || i2 < 0 || i3 < 0) return;
    if (flip) {
      tris.push(i0, i1, i2, i0, i2, i3);
    } else {
      tris.push(i0, i2, i1, i0, i3, i2);
    }
  };

  // X-aligned edges (shared by 4 cells in Y-Z plane)
  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        const v0 = field[x + y * strideY + z * strideZ];
        const v1 = field[x + 1 + y * strideY + z * strideZ];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = cellVertIndex[x + (y - 1) * cellStrideY + (z - 1) * cellStrideZ];
        const c10 = cellVertIndex[x + y * cellStrideY + (z - 1) * cellStrideZ];
        const c11 = cellVertIndex[x + y * cellStrideY + z * cellStrideZ];
        const c01 = cellVertIndex[x + (y - 1) * cellStrideY + z * cellStrideZ];
        emitQuad(c00, c10, c11, c01, v0 < 0);
      }
    }
  }

  // Y-aligned edges (shared by 4 cells in Z-X plane)
  for (let z = 1; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const v0 = field[x + y * strideY + z * strideZ];
        const v1 = field[x + (y + 1) * strideY + z * strideZ];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = cellVertIndex[x - 1 + y * cellStrideY + (z - 1) * cellStrideZ];
        const c01 = cellVertIndex[x - 1 + y * cellStrideY + z * cellStrideZ];
        const c11 = cellVertIndex[x + y * cellStrideY + z * cellStrideZ];
        const c10 = cellVertIndex[x + y * cellStrideY + (z - 1) * cellStrideZ];
        emitQuad(c00, c01, c11, c10, v0 < 0);
      }
    }
  }

  // Z-aligned edges (shared by 4 cells in X-Y plane)
  for (let z = 0; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const v0 = field[x + y * strideY + z * strideZ];
        const v1 = field[x + y * strideY + (z + 1) * strideZ];
        if ((v0 < 0) === (v1 < 0)) continue;

        const c00 = cellVertIndex[x - 1 + (y - 1) * cellStrideY + z * cellStrideZ];
        const c10 = cellVertIndex[x + (y - 1) * cellStrideY + z * cellStrideZ];
        const c11 = cellVertIndex[x + y * cellStrideY + z * cellStrideZ];
        const c01 = cellVertIndex[x - 1 + y * cellStrideY + z * cellStrideZ];
        emitQuad(c00, c10, c11, c01, v0 < 0);
      }
    }
  }

  const positions = new Float32Array(verts);
  const indices = new Uint32Array(tris);

  // 3. Volume-preserving Taubin smoothing
  if (taubinPasses > 0 && positions.length > 0 && indices.length > 0) {
    applyTaubinSmoothing(positions, indices, taubinPasses);
  }

  const normals = computeVertexNormalsFast(positions, indices);
  return { positions, normals, indices };
}

function applyTaubinSmoothing(
  positions: Float32Array,
  indices: Uint32Array,
  passes: number,
): void {
  const vCount = positions.length / 3;
  const accum = new Float32Array(positions.length);
  const counts = new Uint16Array(vCount);

  const laplacianStep = (factor: number) => {
    accum.fill(0);
    counts.fill(0);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];

      const a3 = a * 3,
        b3 = b * 3,
        c3 = c * 3;

      accum[a3] += positions[b3] + positions[c3];
      accum[a3 + 1] += positions[b3 + 1] + positions[c3 + 1];
      accum[a3 + 2] += positions[b3 + 2] + positions[c3 + 2];
      counts[a] += 2;

      accum[b3] += positions[a3] + positions[c3];
      accum[b3 + 1] += positions[a3 + 1] + positions[c3 + 1];
      accum[b3 + 2] += positions[a3 + 2] + positions[c3 + 2];
      counts[b] += 2;

      accum[c3] += positions[a3] + positions[b3];
      accum[c3 + 1] += positions[a3 + 1] + positions[b3 + 1];
      accum[c3 + 2] += positions[a3 + 2] + positions[b3 + 2];
      counts[c] += 2;
    }

    for (let v = 0; v < vCount; v++) {
      const n = counts[v];
      if (n === 0) continue;
      const v3 = v * 3;
      const inv = 1 / n;
      positions[v3] += factor * (accum[v3] * inv - positions[v3]);
      positions[v3 + 1] += factor * (accum[v3 + 1] * inv - positions[v3 + 1]);
      positions[v3 + 2] += factor * (accum[v3 + 2] * inv - positions[v3 + 2]);
    }
  };

  for (let p = 0; p < passes; p++) {
    laplacianStep(0.5);
    laplacianStep(-0.53);
  }
}

export function computeVertexNormalsFast(
  positions: Float32Array,
  indices: Uint32Array,
  outNormals?: Float32Array,
): Float32Array {
  const normals = outNormals ?? new Float32Array(positions.length);
  normals.fill(0);

  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;

    const ax = positions[ia],
      ay = positions[ia + 1],
      az = positions[ia + 2];
    const e1x = positions[ib] - ax,
      e1y = positions[ib + 1] - ay,
      e1z = positions[ib + 2] - az;
    const e2x = positions[ic] - ax,
      e2y = positions[ic + 1] - ay,
      e2z = positions[ic + 2] - az;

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

  for (let i = 0; i < normals.length; i += 3) {
    const nx = normals[i],
      ny = normals[i + 1],
      nz = normals[i + 2];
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
