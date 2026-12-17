/**
 * Fast uniform-grid nearest-vertex lookup used by the reference-topology skin warp
 * for coverage pulls from target surface vertices onto the fitted template.
 */

export interface ClosestVertexIndex {
  /** Nearest vertex index and squared distance; index is -1 when no vertices exist. */
  closest(px: number, py: number, pz: number): { index: number; distSq: number };
}

export function buildClosestVertexIndex(
  positions: Float32Array,
  cellHint = 0.045,
): ClosestVertexIndex {
  const vCount = positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount; v++) {
    const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const cell = Math.max(0.005, cellHint);
  const nx = Math.max(1, Math.ceil((maxX - minX) / cell) + 1);
  const ny = Math.max(1, Math.ceil((maxY - minY) / cell) + 1);
  const nz = Math.max(1, Math.ceil((maxZ - minZ) / cell) + 1);
  const cellCount = nx * ny * nz;
  const cellStart = new Int32Array(cellCount + 1);
  const cellOf = new Int32Array(vCount);
  for (let v = 0; v < vCount; v++) {
    const ix = Math.max(0, Math.min(nx - 1, Math.floor((positions[v * 3] - minX) / cell)));
    const iy = Math.max(0, Math.min(ny - 1, Math.floor((positions[v * 3 + 1] - minY) / cell)));
    const iz = Math.max(0, Math.min(nz - 1, Math.floor((positions[v * 3 + 2] - minZ) / cell)));
    const ci = ix + iy * nx + iz * nx * ny;
    cellOf[v] = ci;
    cellStart[ci + 1]++;
  }
  for (let c = 0; c < cellCount; c++) cellStart[c + 1] += cellStart[c];
  const cellItems = new Int32Array(vCount);
  const cursor = cellStart.slice(0, cellCount);
  for (let v = 0; v < vCount; v++) cellItems[cursor[cellOf[v]]++] = v;

  const maxRing = Math.max(nx, ny, nz);
  const result = { index: -1, distSq: Infinity };
  function closest(px: number, py: number, pz: number): { index: number; distSq: number } {
    if (vCount === 0) {
      result.index = -1;
      result.distSq = Infinity;
      return result;
    }
    const cx = Math.max(0, Math.min(nx - 1, Math.floor((px - minX) / cell)));
    const cy = Math.max(0, Math.min(ny - 1, Math.floor((py - minY) / cell)));
    const cz = Math.max(0, Math.min(nz - 1, Math.floor((pz - minZ) / cell)));
    let best = Infinity, bestV = -1;
    for (let r = 0; r <= maxRing; r++) {
      const x0 = Math.max(0, cx - r), x1 = Math.min(nx - 1, cx + r);
      const y0 = Math.max(0, cy - r), y1 = Math.min(ny - 1, cy + r);
      const z0 = Math.max(0, cz - r), z1 = Math.min(nz - 1, cz + r);
      for (let iz = z0; iz <= z1; iz++) {
        for (let iy = y0; iy <= y1; iy++) {
          for (let ix = x0; ix <= x1; ix++) {
            if (r > 0 && ix !== x0 && ix !== x1 && iy !== y0 && iy !== y1 && iz !== z0 && iz !== z1) continue;
            const ci = ix + iy * nx + iz * nx * ny;
            for (let e = cellStart[ci]; e < cellStart[ci + 1]; e++) {
              const v = cellItems[e] * 3;
              const dx = px - positions[v], dy = py - positions[v + 1], dz = pz - positions[v + 2];
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < best) {
                best = d2;
                bestV = cellItems[e];
              }
            }
          }
        }
      }
      // Minimum distance from the query to any unscanned cell is at least (r * cell).
      if (bestV >= 0 && Math.sqrt(best) <= r * cell) break;
    }
    result.index = bestV;
    result.distSq = best;
    return result;
  }
  return { closest };
}
