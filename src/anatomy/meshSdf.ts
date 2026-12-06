/*
 * Purpose: Signed-distance field over a triangle mesh, used for containment tests.
 * Inputs: Mesh positions/indices and a query point Vec3.
 * Outputs: MeshSDF structure, inside/outside tests, and SDF distance queries.
 * To change muscle or skin SDFs, edit muscleSdf.ts / skinSdf.ts; not this file.
 */
import type { Vec3 } from './types';

interface TriGridCell {
  triIndices: number[];
}

export interface MeshSDF {
  min: Vec3;
  max: Vec3;
  positions: Float32Array;
  indices: Uint32Array;
  cellSize: number;
  nx: number;
  ny: number;
  nz: number;
  cells: (number[] | null)[];
  xyColumns: (number[] | null)[];
  triStamp: Int32Array;
  stampCounter: number;
  orientation: number;
}

function pointToTriangleDistSq(
  p: Vec3,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const acx = cx - ax;
  const acy = cy - ay;
  const acz = cz - az;
  const apx = p[0] - ax;
  const apy = p[1] - ay;
  const apz = p[2] - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    return apx * apx + apy * apy + apz * apz;
  }

  const bpx = p[0] - bx;
  const bpy = p[1] - by;
  const bpz = p[2] - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    return bpx * bpx + bpy * bpy + bpz * bpz;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const rx = ax + v * abx - p[0];
    const ry = ay + v * aby - p[1];
    const rz = az + v * abz - p[2];
    return rx * rx + ry * ry + rz * rz;
  }

  const cpx = p[0] - cx;
  const cpy = p[1] - cy;
  const cpz = p[2] - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    return cpx * cpx + cpy * cpy + cpz * cpz;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const rx = ax + w * acx - p[0];
    const ry = ay + w * acy - p[1];
    const rz = az + w * acz - p[2];
    return rx * rx + ry * ry + rz * rz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    const rx = bx + w * (cx - bx) - p[0];
    const ry = by + w * (cy - by) - p[1];
    const rz = bz + w * (cz - bz) - p[2];
    return rx * rx + ry * ry + rz * rz;
  }

  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  const rx = ax + abx * v + acx * w - p[0];
  const ry = ay + aby * v + acy * w - p[1];
  const rz = az + abz * v + acz * w - p[2];
  return rx * rx + ry * ry + rz * rz;
}

/**
 * Builds a spatial hash & 2D Z-ray column accelerator for fast exact signed distance queries
 * against a closed triangle mesh.
 */
export function buildMeshSDF(
  positions: Float32Array,
  indices: Uint32Array,
  cellSize = 0.055,
): MeshSDF {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    if (positions[i] < min[0]) min[0] = positions[i];
    if (positions[i + 1] < min[1]) min[1] = positions[i + 1];
    if (positions[i + 2] < min[2]) min[2] = positions[i + 2];
    if (positions[i] > max[0]) max[0] = positions[i];
    if (positions[i + 1] > max[1]) max[1] = positions[i + 1];
    if (positions[i + 2] > max[2]) max[2] = positions[i + 2];
  }

  const pad = cellSize * 0.5;
  min[0] -= pad;
  min[1] -= pad;
  min[2] -= pad;
  max[0] += pad;
  max[1] += pad;
  max[2] += pad;

  const nx = Math.max(1, Math.ceil((max[0] - min[0]) / cellSize));
  const ny = Math.max(1, Math.ceil((max[1] - min[1]) / cellSize));
  const nz = Math.max(1, Math.ceil((max[2] - min[2]) / cellSize));

  const cells: (number[] | null)[] = new Array(nx * ny * nz).fill(null);
  const xyColumns: (number[] | null)[] = new Array(nx * ny).fill(null);
  const triCount = indices.length / 3;
  let signedVol6 = 0;

  for (let t = 0; t < triCount; t++) {
    const ia = indices[t * 3] * 3;
    const ib = indices[t * 3 + 1] * 3;
    const ic = indices[t * 3 + 2] * 3;

    const ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2];
    const bx = positions[ib], by = positions[ib + 1], bz = positions[ib + 2];
    const cx = positions[ic], cy = positions[ic + 1], cz = positions[ic + 2];
    signedVol6 +=
      ax * (by * cz - bz * cy) -
      ay * (bx * cz - bz * cx) +
      az * (bx * cy - by * cx);

    const tMinX = Math.min(ax, bx, cx);
    const tMaxX = Math.max(ax, bx, cx);
    const tMinY = Math.min(ay, by, cy);
    const tMaxY = Math.max(ay, by, cy);
    const tMinZ = Math.min(az, bz, cz);
    const tMaxZ = Math.max(az, bz, cz);

    const ix0 = Math.max(0, Math.floor((tMinX - min[0]) / cellSize));
    const ix1 = Math.min(nx - 1, Math.floor((tMaxX - min[0]) / cellSize));
    const iy0 = Math.max(0, Math.floor((tMinY - min[1]) / cellSize));
    const iy1 = Math.min(ny - 1, Math.floor((tMaxY - min[1]) / cellSize));
    const iz0 = Math.max(0, Math.floor((tMinZ - min[2]) / cellSize));
    const iz1 = Math.min(nz - 1, Math.floor((tMaxZ - min[2]) / cellSize));

    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        const colIdx = ix + iy * nx;
        let col = xyColumns[colIdx];
        if (!col) {
          col = [];
          xyColumns[colIdx] = col;
        }
        col.push(t);

        for (let iz = iz0; iz <= iz1; iz++) {
          const cellIdx = ix + (iy + iz * ny) * nx;
          let list = cells[cellIdx];
          if (!list) {
            list = [];
            cells[cellIdx] = list;
          }
          list.push(t);
        }
      }
    }
  }

  // Ensure GridCell import-free TS friendliness
  void (null as TriGridCell | null);

  return {
    min,
    max,
    positions,
    indices,
    cellSize,
    nx,
    ny,
    nz,
    cells,
    xyColumns,
    triStamp: new Int32Array(triCount),
    stampCounter: 0,
    orientation: signedVol6 >= 0 ? 1 : -1,
  };
}

/** Fast O(column-tris) inside/outside parity check with zero triangle-distance computation. */
export function isPointInsideMeshSDF(p: Vec3, sdf: MeshSDF): boolean {
  const { min, max, positions, indices, cellSize, nx, ny, xyColumns, orientation } = sdf;
  const px = p[0];
  const py = p[1];
  const pz = p[2];

  if (
    px < min[0] || px > max[0] ||
    py < min[1] || py > max[1] ||
    pz < min[2] || pz > max[2]
  ) {
    return false;
  }

  const cix = Math.max(0, Math.min(nx - 1, Math.floor((px - min[0]) / cellSize)));
  const ciy = Math.max(0, Math.min(ny - 1, Math.floor((py - min[1]) / cellSize)));
  const col = xyColumns[cix + ciy * nx];
  if (!col || col.length === 0) return false;

  const rx = px + 1.37e-6;
  const ry = py + 2.11e-6;
  let winding = 0;
  for (let k = 0; k < col.length; k++) {
    const t = col[k] * 3;
    const ia = indices[t] * 3;
    const ib = indices[t + 1] * 3;
    const ic = indices[t + 2] * 3;

    const ax = positions[ia] - rx;
    const ay = positions[ia + 1] - ry;
    const bx = positions[ib] - rx;
    const by = positions[ib + 1] - ry;
    const cx = positions[ic] - rx;
    const cy = positions[ic + 1] - ry;

    const e0 = ax * by - ay * bx;
    const e1 = bx * cy - by * cx;
    const e2 = cx * ay - cy * ax;
    if (!((e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0))) continue;

    const areaSum = e0 + e1 + e2;
    if (Math.abs(areaSum) < 1e-14) continue;
    const hitZ =
      (e1 * positions[ia + 2] + e2 * positions[ib + 2] + e0 * positions[ic + 2]) / areaSum;
    if (hitZ > pz) {
      winding += areaSum > 0 ? orientation : -orientation;
    }
  }
  return winding > 0;
}

function queryNearestTriDistSq(p: Vec3, sdf: MeshSDF, cix: number, ciy: number, ciz: number): number {
  const { positions, indices, nx, ny, nz, cells, triStamp } = sdf;
  let stamp = ++sdf.stampCounter;
  if (stamp >= 0x7ffffff0) {
    triStamp.fill(0);
    sdf.stampCounter = 1;
    stamp = 1;
  }

  let bestDistSq = Infinity;
  for (let radius = 1; radius <= 2 && bestDistSq === Infinity; radius++) {
    const x0 = Math.max(0, cix - radius);
    const x1 = Math.min(nx - 1, cix + radius);
    const y0 = Math.max(0, ciy - radius);
    const y1 = Math.min(ny - 1, ciy + radius);
    const z0 = Math.max(0, ciz - radius);
    const z1 = Math.min(nz - 1, ciz + radius);

    for (let ix = x0; ix <= x1; ix++) {
      for (let iy = y0; iy <= y1; iy++) {
        for (let iz = z0; iz <= z1; iz++) {
          const list = cells[ix + (iy + iz * ny) * nx];
          if (!list) continue;
          for (let k = 0; k < list.length; k++) {
            const triIdx = list[k];
            if (triStamp[triIdx] === stamp) continue;
            triStamp[triIdx] = stamp;
            const t = triIdx * 3;
            const ia = indices[t] * 3;
            const ib = indices[t + 1] * 3;
            const ic = indices[t + 2] * 3;
            const dSq = pointToTriangleDistSq(
              p,
              positions[ia], positions[ia + 1], positions[ia + 2],
              positions[ib], positions[ib + 1], positions[ib + 2],
              positions[ic], positions[ic + 1], positions[ic + 2],
            );
            if (dSq < bestDistSq) bestDistSq = dSq;
          }
        }
      }
    }
  }
  return bestDistSq;
}

/**
 * Evaluates signed distance to the closed mesh (`< 0` inside, `> 0` outside).
 * Uses +Z ray-triangle parity in the pre-binned XY column + deduplicated 3D spatial hash neighborhood distance.
 */
export function evaluateMeshSDF(p: Vec3, sdf: MeshSDF): number {
  const { min, max, cellSize, nx, ny, nz } = sdf;
  const px = p[0];
  const py = p[1];
  const pz = p[2];

  if (
    px < min[0] || px > max[0] ||
    py < min[1] || py > max[1] ||
    pz < min[2] || pz > max[2]
  ) {
    const cx = Math.max(min[0], Math.min(max[0], px));
    const cy = Math.max(min[1], Math.min(max[1], py));
    const cz = Math.max(min[2], Math.min(max[2], pz));
    return Math.hypot(px - cx, py - cy, pz - cz) + 0.01;
  }

  const inside = isPointInsideMeshSDF(p, sdf);
  const cix = Math.max(0, Math.min(nx - 1, Math.floor((px - min[0]) / cellSize)));
  const ciy = Math.max(0, Math.min(ny - 1, Math.floor((py - min[1]) / cellSize)));
  const ciz = Math.max(0, Math.min(nz - 1, Math.floor((pz - min[2]) / cellSize)));

  const bestDistSq = queryNearestTriDistSq(p, sdf, cix, ciy, ciz);
  if (bestDistSq === Infinity) {
    return inside ? -cellSize : cellSize;
  }
  const dist = Math.sqrt(bestDistSq);
  return inside ? -dist : dist;
}

/**
 * Fast interior-only signed distance query for voxelization (`< 0` inside, `outsideReturn > 0` outside).
 * Skips spatial-cell triangle distance queries whenever the +Z ray-parity test shows the point is outside.
 */
export function evaluateInteriorMeshSDF(
  p: Vec3,
  sdf: MeshSDF,
  outsideReturn = 1,
  knownInside = false,
): number {
  if (!knownInside && !isPointInsideMeshSDF(p, sdf)) return outsideReturn;
  const { min, cellSize, nx, ny, nz } = sdf;
  const cix = Math.max(0, Math.min(nx - 1, Math.floor((p[0] - min[0]) / cellSize)));
  const ciy = Math.max(0, Math.min(ny - 1, Math.floor((p[1] - min[1]) / cellSize)));
  const ciz = Math.max(0, Math.min(nz - 1, Math.floor((p[2] - min[2]) / cellSize)));
  const bestDistSq = queryNearestTriDistSq(p, sdf, cix, ciy, ciz);
  return bestDistSq === Infinity ? -cellSize : -Math.sqrt(bestDistSq);
}
