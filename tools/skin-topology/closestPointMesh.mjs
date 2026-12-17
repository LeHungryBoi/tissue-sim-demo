/*
 * Closest-point queries against a static triangle mesh using a uniform grid.
 * Used by the skin-topology prototype spikes (template warp, isotropic remesh).
 */

/**
 * Closest point on triangle ABC to P. Writes point to out[0..2] and barycentric
 * coordinates (wa, wb, wc) to out[3..5].
 */
function closestPtPointTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, out) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) { out[0] = ax; out[1] = ay; out[2] = az; out[3] = 1; out[4] = 0; out[5] = 0; return; }
  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) { out[0] = bx; out[1] = by; out[2] = bz; out[3] = 0; out[4] = 1; out[5] = 0; return; }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    out[0] = ax + abx * v; out[1] = ay + aby * v; out[2] = az + abz * v; out[3] = 1 - v; out[4] = v; out[5] = 0; return;
  }
  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) { out[0] = cx; out[1] = cy; out[2] = cz; out[3] = 0; out[4] = 0; out[5] = 1; return; }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    out[0] = ax + acx * w; out[1] = ay + acy * w; out[2] = az + acz * w; out[3] = 1 - w; out[4] = 0; out[5] = w; return;
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    out[0] = bx + (cx - bx) * w; out[1] = by + (cy - by) * w; out[2] = bz + (cz - bz) * w; out[3] = 0; out[4] = 1 - w; out[5] = w; return;
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  out[0] = ax + abx * v + acx * w;
  out[1] = ay + aby * v + acy * w;
  out[2] = az + abz * v + acz * w;
  out[3] = 1 - v - w; out[4] = v; out[5] = w;
}

export function buildClosestPointIndex(positions, indices, cellHint) {
  const vCount = positions.length / 3;
  const triCount = Math.floor(indices.length / 3);
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount; v++) {
    const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const sx = maxX - minX, sy = maxY - minY, sz = maxZ - minZ;
  const vol = Math.max(1e-9, sx * sy * sz);
  const cell = cellHint || Math.max(0.004, Math.cbrt(vol / Math.max(64, triCount / 4)));
  const nx = Math.max(1, Math.ceil(sx / cell) + 1);
  const ny = Math.max(1, Math.ceil(sy / cell) + 1);
  const nz = Math.max(1, Math.ceil(sz / cell) + 1);
  const cellCount = nx * ny * nz;
  const triRange = (t) => {
    const a = indices[t * 3] * 3, b = indices[t * 3 + 1] * 3, c = indices[t * 3 + 2] * 3;
    const ix0 = Math.max(0, Math.min(nx - 1, Math.floor((Math.min(positions[a], positions[b], positions[c]) - minX) / cell)));
    const ix1 = Math.max(0, Math.min(nx - 1, Math.floor((Math.max(positions[a], positions[b], positions[c]) - minX) / cell)));
    const iy0 = Math.max(0, Math.min(ny - 1, Math.floor((Math.min(positions[a + 1], positions[b + 1], positions[c + 1]) - minY) / cell)));
    const iy1 = Math.max(0, Math.min(ny - 1, Math.floor((Math.max(positions[a + 1], positions[b + 1], positions[c + 1]) - minY) / cell)));
    const iz0 = Math.max(0, Math.min(nz - 1, Math.floor((Math.min(positions[a + 2], positions[b + 2], positions[c + 2]) - minZ) / cell)));
    const iz1 = Math.max(0, Math.min(nz - 1, Math.floor((Math.max(positions[a + 2], positions[b + 2], positions[c + 2]) - minZ) / cell)));
    return [ix0, ix1, iy0, iy1, iz0, iz1];
  };
  // CSR layout: per-cell entry count -> prefix offsets -> triangle ids.
  const cellStart = new Int32Array(cellCount + 1);
  for (let t = 0; t < triCount; t++) {
    const [ix0, ix1, iy0, iy1, iz0, iz1] = triRange(t);
    for (let iz = iz0; iz <= iz1; iz++)
      for (let iy = iy0; iy <= iy1; iy++)
        for (let ix = ix0; ix <= ix1; ix++)
          cellStart[ix + iy * nx + iz * nx * ny + 1]++;
  }
  for (let c = 0; c < cellCount; c++) cellStart[c + 1] += cellStart[c];
  const cellItems = new Int32Array(cellStart[cellCount]);
  const cursor = cellStart.slice(0, cellCount);
  for (let t = 0; t < triCount; t++) {
    const [ix0, ix1, iy0, iy1, iz0, iz1] = triRange(t);
    for (let iz = iz0; iz <= iz1; iz++)
      for (let iy = iy0; iy <= iy1; iy++)
        for (let ix = ix0; ix <= ix1; ix++)
          cellItems[cursor[ix + iy * nx + iz * nx * ny]++] = t;
  }

  const maxRing = Math.max(nx, ny, nz);
  const out = [0, 0, 0, 0, 0, 0];
  const query = { dist: Infinity, x: 0, y: 0, z: 0, tri: -1, b0: 0, b1: 0, b2: 0 };

  function closest(px, py, pz) {
    const cx = Math.max(0, Math.min(nx - 1, Math.floor((px - minX) / cell)));
    const cy = Math.max(0, Math.min(ny - 1, Math.floor((py - minY) / cell)));
    const cz = Math.max(0, Math.min(nz - 1, Math.floor((pz - minZ) / cell)));
    let best = Infinity, bx = px, by = py, bz = pz, bestTri = -1;
    let bb0 = 0, bb1 = 0, bb2 = 0;
    for (let r = 0; r <= maxRing; r++) {
      const x0 = Math.max(0, cx - r), x1 = Math.min(nx - 1, cx + r);
      const y0 = Math.max(0, cy - r), y1 = Math.min(ny - 1, cy + r);
      const z0 = Math.max(0, cz - r), z1 = Math.min(nz - 1, cz + r);
      for (let iz = z0; iz <= z1; iz++) {
        for (let iy = y0; iy <= y1; iy++) {
          for (let ix = x0; ix <= x1; ix++) {
            // only scan shell r
            if (r > 0 && ix !== x0 && ix !== x1 && iy !== y0 && iy !== y1 && iz !== z0 && iz !== z1) continue;
            const ci = ix + iy * nx + iz * nx * ny;
            for (let e = cellStart[ci]; e < cellStart[ci + 1]; e++) {
              const t = cellItems[e];
              const a = indices[t * 3] * 3, b = indices[t * 3 + 1] * 3, c = indices[t * 3 + 2] * 3;
              closestPtPointTriangle(px, py, pz, positions[a], positions[a + 1], positions[a + 2], positions[b], positions[b + 1], positions[b + 2], positions[c], positions[c + 1], positions[c + 2], out);
              const dx = px - out[0], dy = py - out[1], dz = pz - out[2];
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < best) { best = d2; bx = out[0]; by = out[1]; bz = out[2]; bestTri = t; bb0 = out[3]; bb1 = out[4]; bb2 = out[5]; }
            }
          }
        }
      }
      // After scanning Chebyshev shell r, any unscanned cell is at distance > r * cell.
      if (bestTri !== -1 && Math.sqrt(best) <= r * cell) break;
    }
    query.dist = Math.sqrt(best);
    query.x = bx; query.y = by; query.z = bz; query.tri = bestTri;
    query.b0 = bb0; query.b1 = bb1; query.b2 = bb2;
    return query;
  }
  return { closest, cell, nx, ny, nz, min: [minX, minY, minZ] };
}

/** Simple triangle-mesh surface area. */
export function meshArea(positions, indices) {
  let area = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const e1x = positions[b] - positions[a], e1y = positions[b + 1] - positions[a + 1], e1z = positions[b + 2] - positions[a + 2];
    const e2x = positions[c] - positions[a], e2y = positions[c + 1] - positions[a + 1], e2z = positions[c + 2] - positions[a + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    area += 0.5 * Math.hypot(nx, ny, nz);
  }
  return area;
}

/** Signed volume of a closed triangle mesh (positive if outward-oriented). */
export function meshVolume(positions, indices) {
  let vol = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const bx = positions[b], by = positions[b + 1], bz = positions[b + 2];
    const cx = positions[c], cy = positions[c + 1], cz = positions[c + 2];
    vol += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6;
  }
  return vol;
}
