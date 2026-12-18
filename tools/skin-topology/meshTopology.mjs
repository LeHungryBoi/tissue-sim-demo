/*
 * Triangle-mesh topology & quality metrics + minimal GLB reader (zero dependencies).
 * Used by the skin-topology exploration tools to compare reference GLBs against the
 * procedural Surface Nets skin mesh and remeshing prototypes.
 */
import fs from 'node:fs';

/** Reads a .glb (glTF 2.0 binary, non-Draco) and returns primitive accessors. */
export function readGlb(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.readUInt32LE(0) !== 0x46546c67) throw new Error('Not a GLB: ' + filePath);
  const totalLen = buf.readUInt32LE(8);
  let off = 12;
  let json = null;
  let bin = null;
  while (off < totalLen) {
    const len = buf.readUInt32LE(off);
    const type = buf.readUInt32LE(off + 4);
    const data = buf.subarray(off + 8, off + 8 + len);
    if (type === 0x4e4f534a) json = JSON.parse(data.toString('utf8'));
    else if (type === 0x004e4942) bin = data;
    off += 8 + len + ((4 - (len % 4)) % 4) * 0; // chunks are already 4-byte aligned
  }
  if (!json || !bin) throw new Error('Invalid GLB chunks: ' + filePath);

  const COMP = {
    5120: { size: 1, get: (b, o) => b.readInt8(o) },
    5121: { size: 1, get: (b, o) => b.readUInt8(o) },
    5122: { size: 2, get: (b, o) => b.readInt16LE(o) },
    5123: { size: 2, get: (b, o) => b.readUInt16LE(o) },
    5125: { size: 4, get: (b, o) => b.readUInt32LE(o) },
    5126: { size: 4, get: (b, o) => b.readFloatLE(o) },
  };
  const NUM = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

  const readAccessor = (idx) => {
    const acc = json.accessors[idx];
    const view = json.bufferViews[acc.bufferView];
    const comp = COMP[acc.componentType];
    const num = NUM[acc.type];
    const start = (view.byteOffset || 0) + (acc.byteOffset || 0);
    const stride = view.byteStride || comp.size * num;
    const out = new Float64Array(acc.count * num);
    for (let i = 0; i < acc.count; i++) {
      const base = start + i * stride;
      for (let c = 0; c < num; c++) out[i * num + c] = comp.get(bin, base + c * comp.size);
    }
    return out;
  };

  const prim = json.meshes[0].primitives[0];
  const attrs = {};
  for (const [k, v] of Object.entries(prim.attributes)) attrs[k] = readAccessor(v);
  const indices = readAccessor(prim.indices);
  return {
    json,
    primitive: prim,
    attributes: attrs,
    indices: Uint32Array.from(indices),
    vertexCount: json.accessors[prim.attributes.POSITION].count,
    triangleCount: json.accessors[prim.indices].count / 3,
  };
}

function median(sorted) {
  if (!sorted.length) return 0;
  const m = sorted.length >> 1;
  return sorted.length % 2 ? sorted[m] : 0.5 * (sorted[m - 1] + sorted[m]);
}
function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))));
  return sorted[idx];
}
function entropy(hist) {
  let total = 0;
  for (const c of hist.values()) total += c;
  if (!total) return 0;
  let h = 0;
  for (const c of hist.values()) {
    const p = c / total;
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

/** Weld vertices whose positions are identical within tol; returns remap + welded count. */
export function weldByPosition(positions, vertexCount, tol = 1e-6) {
  const inv = 1 / tol;
  const map = new Map();
  const remap = new Int32Array(vertexCount);
  let next = 0;
  for (let v = 0; v < vertexCount; v++) {
    const kx = Math.round(positions[v * 3] * inv);
    const ky = Math.round(positions[v * 3 + 1] * inv);
    const kz = Math.round(positions[v * 3 + 2] * inv);
    const key = kx + ',' + ky + ',' + kz;
    let id = map.get(key);
    if (id === undefined) {
      id = next++;
      map.set(key, id);
    }
    remap[v] = id;
  }
  return { remap, weldedCount: next };
}

/**
 * Computes topology & geometric quality metrics for a triangle mesh.
 * Quad-derived triangulation is detected by consecutive triangle pairs sharing an edge
 * (Blender glTF export and Surface Nets both emit quad (a,b,c,d) as (a,b,c)+(a,c,d)).
 */
export function computeMeshMetrics(positions, indices, options = {}) {
  const vertexCount = positions.length / 3;
  const triCount = Math.floor(indices.length / 3);
  const { remap, weldedCount } = weldByPosition(positions, vertexCount, options.weldTol ?? 1e-6);

  // Weld index array for true topology (duplicate verts collapse).
  const tri = new Uint32Array(triCount * 3);
  for (let i = 0; i < triCount * 3; i++) tri[i] = remap[indices[i]];
  // Representative original vertex for each welded id (geometry of welded quads).
  const weldRep = new Int32Array(weldedCount).fill(-1);
  for (let v = 0; v < vertexCount; v++) if (weldRep[remap[v]] < 0) weldRep[remap[v]] = v;

  // Edge map: key lo * (weldedCount) + hi -> {count, faces:[], dirFwd}
  const edgeMap = new Map();
  const addEdge = (a, b, f, dir) => {
    if (a === b) return;
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = lo * weldedCount + hi;
    let e = edgeMap.get(key);
    if (!e) {
      e = { lo, hi, faces: 0, sameDir: 0 };
      edgeMap.set(key, e);
    }
    e.faces++;
    // dir true if traversed lo -> hi
    const fwd = (a === lo) === dir;
    if (fwd) e.sameDir++;
  };

  const dihedrals = [];
  const triAreas = new Float32Array(triCount);
  const minAngles = new Float32Array(triCount);
  const maxAngles = new Float32Array(triCount);
  const edgeLenSq = new Map();
  let zeroArea = 0;
  let degenerateIndex = 0;
  const acc = (wa, wb, oa, ob) => {
    if (wa === wb) return;
    const lo = wa < wb ? wa : wb;
    const hi = wa < wb ? wb : wa;
    const key = lo * weldedCount + hi;
    if (!edgeLenSq.has(key)) {
      const dx = positions[oa * 3] - positions[ob * 3];
      const dy = positions[oa * 3 + 1] - positions[ob * 3 + 1];
      const dz = positions[oa * 3 + 2] - positions[ob * 3 + 2];
      edgeLenSq.set(key, dx * dx + dy * dy + dz * dz);
    }
  };
  for (let t = 0; t < triCount; t++) {
    const a = tri[t * 3], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
    const oa = indices[t * 3], ob = indices[t * 3 + 1], oc = indices[t * 3 + 2];
    if (a === b || b === c || a === c) degenerateIndex++;
    addEdge(a, b, t, true);
    addEdge(b, c, t, true);
    addEdge(c, a, t, true);
    acc(a, b, oa, ob); acc(b, c, ob, oc); acc(c, a, oc, oa);

    const ax = positions[oa * 3], ay = positions[oa * 3 + 1], az = positions[oa * 3 + 2];
    const e1x = positions[ob * 3] - ax, e1y = positions[ob * 3 + 1] - ay, e1z = positions[ob * 3 + 2] - az;
    const e2x = positions[oc * 3] - ax, e2y = positions[oc * 3 + 1] - ay, e2z = positions[oc * 3 + 2] - az;
    const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
    const area = 0.5 * Math.sqrt(cx * cx + cy * cy + cz * cz);
    triAreas[t] = area;
    if (area < 1e-12) zeroArea++;
    const l1 = Math.hypot(e1x, e1y, e1z);
    const l2 = Math.hypot(e2x, e2y, e2z);
    const l3 = Math.hypot(positions[oc * 3] - positions[ob * 3], positions[oc * 3 + 1] - positions[ob * 3 + 1], positions[oc * 3 + 2] - positions[ob * 3 + 2]);
    const ang = (opp, u, v) => {
      if (u * v < 1e-20) return Math.PI / 2;
      const cs = Math.max(-1, Math.min(1, (u * u + v * v - opp * opp) / (2 * u * v)));
      return Math.acos(cs);
    };
    const A = ang(l3, l1, l2), B = ang(l2, l1, l3), C = ang(l1, l2, l3);
    minAngles[t] = Math.min(A, B, C);
    maxAngles[t] = Math.max(A, B, C);
  }

  let boundaryEdges = 0, nonManifoldEdges = 0, misorientedEdges = 0;
  const edgeLengths = [];
  for (const e of edgeMap.values()) {
    if (e.faces === 1) boundaryEdges++;
    else if (e.faces > 2) nonManifoldEdges++;
    else if (e.faces === 2 && e.sameDir !== 1) misorientedEdges++;
    edgeLengths.push(Math.sqrt(edgeLenSq.get(e.lo * weldedCount + e.hi) || 0));
  }
  edgeLengths.sort((a, b) => a - b);
  const edgeCount = edgeMap.size;

  // Connected components (union-find over welded verts via edges).
  const parent = new Int32Array(weldedCount);
  for (let i = 0; i < weldedCount; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (const e of edgeMap.values()) {
    const ra = find(e.lo), rb = find(e.hi);
    if (ra !== rb) parent[ra] = rb;
  }
  const compIds = new Map();
  const compVerts = [];
  const used = new Uint8Array(weldedCount);
  for (let i = 0; i < tri.length; i++) used[tri[i]] = 1;
  for (let v = 0; v < weldedCount; v++) {
    if (!used[v]) continue;
    const r = find(v);
    let ci = compIds.get(r);
    if (ci === undefined) {
      ci = compIds.size;
      compIds.set(r, ci);
      compVerts.push(0);
    }
    compVerts[ci]++;
  }
  const components = compVerts.length;
  let usedCount = 0;
  for (let v = 0; v < weldedCount; v++) usedCount += used[v];
  const euler = usedCount - edgeCount + triCount;

  // Vertex valence (triangle mesh, welded).
  const val = new Int32Array(weldedCount);
  for (const e of edgeMap.values()) {
    // each edge contributes 1 to each endpoint valence; boundary edges count once
    val[e.lo]++;
    val[e.hi]++;
  }
  // For manifold interior vertex, ring edges = valence (each vertex incident edge count == valence)
  const valHist = new Map();
  const boundaryVertCount = new Int32Array(weldedCount);
  for (const e of edgeMap.values()) {
    if (e.faces === 1) {
      boundaryVertCount[e.lo]++;
      boundaryVertCount[e.hi]++;
    }
  }
  let bVert = 0;
  for (let v = 0; v < weldedCount; v++) {
    if (!used[v]) continue;
    if (boundaryVertCount[v] > 0) bVert++;
    const h = valHist.get(val[v]) || 0;
    valHist.set(val[v], h + 1);
  }
  const valEntropy = entropy(valHist);
  const val6 = valHist.get(6) || 0;
  const val4 = valHist.get(4) || 0;
  let valMin = Infinity, valMax = 0;
  for (const k of valHist.keys()) { if (k < valMin) valMin = k; if (k > valMax) valMax = k; }

  // Quad-derived triangulation detection: consecutive triangle pairs sharing an edge.
  let pairedTris = 0;
  const quadVertQuadCount = new Map(); // quad-graph valence per welded vertex
  const quadEdgeFaces = new Map(); // detects quad-graph non-manifoldness (T-junctions)
  const quadMinCorners = []; // minimum 3D corner angle of each quad (deg) — square = 90
  const quadSkews = []; // |d1 - d2| / max(d1, d2) of the two quad diagonals — shear proxy
  const cornerAngleDeg = (ax, ay, az, bx, by, bz, cx, cy, cz) => {
    const ux = ax - bx, uy = ay - by, uz = az - bz;
    const vx = cx - bx, vy = cy - by, vz = cz - bz;
    const den = Math.hypot(ux, uy, uz) * Math.hypot(vx, vy, vz);
    if (den < 1e-20) return 90;
    return (Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy + uz * vz) / den))) * 180) / Math.PI;
  };
  for (let t = 0; t + 1 < triCount; t += 2) {
    const a0 = tri[t * 3], b0 = tri[t * 3 + 1], c0 = tri[t * 3 + 2];
    const a1 = tri[(t + 1) * 3], b1 = tri[(t + 1) * 3 + 1], c1 = tri[(t + 1) * 3 + 2];
    const set0 = new Set([a0, b0, c0]);
    let shared = 0, d1 = -1;
    for (const x of [a1, b1, c1]) { if (set0.has(x)) shared++; else d1 = x; }
    if (shared !== 2) continue; // not a quad pair
    // find shared edge and lone vertex of t0
    let lone0 = -1;
    for (const x of [a0, b0, c0]) { if (x !== a1 && x !== b1 && x !== c1) lone0 = x; }
    if (lone0 < 0 || d1 < 0) continue;
    pairedTris += 2;
    const quad = [lone0, ...orderQuad(a0, b0, c0, a1, b1, c1, lone0, d1)];
    // Quad-graph valence: unique quads around each vertex.
    for (const v of quad) quadVertQuadCount.set(v, (quadVertQuadCount.get(v) || 0) + 1);
    for (let k = 0; k < 4; k++) {
      const u = quad[k], w = quad[(k + 1) % 4];
      if (u === w) continue;
      const lo = Math.min(u, w), hi = Math.max(u, w);
      const key = lo * weldedCount + hi;
      quadEdgeFaces.set(key, (quadEdgeFaces.get(key) || 0) + 1);
    }
    // Quad geometry quality (corner angles + diagonal skew) on original positions.
    const qv = quad.map((v) => weldRep[v]);
    let minC = Infinity;
    for (let k = 0; k < 4; k++) {
      const b = qv[k] * 3, p = qv[(k + 3) % 4] * 3, n = qv[(k + 1) % 4] * 3;
      const a = cornerAngleDeg(
        positions[p], positions[p + 1], positions[p + 2],
        positions[b], positions[b + 1], positions[b + 2],
        positions[n], positions[n + 1], positions[n + 2],
      );
      if (a < minC) minC = a;
    }
    if (minC < Infinity) quadMinCorners.push(minC);
    const d02 = Math.hypot(
      positions[qv[0] * 3] - positions[qv[2] * 3],
      positions[qv[0] * 3 + 1] - positions[qv[2] * 3 + 1],
      positions[qv[0] * 3 + 2] - positions[qv[2] * 3 + 2],
    );
    const d13 = Math.hypot(
      positions[qv[1] * 3] - positions[qv[3] * 3],
      positions[qv[1] * 3 + 1] - positions[qv[3] * 3 + 1],
      positions[qv[1] * 3 + 2] - positions[qv[3] * 3 + 2],
    );
    const dmax = Math.max(d02, d13);
    if (dmax > 1e-9) quadSkews.push(Math.abs(d02 - d13) / dmax);
  }
  const quadCount = pairedTris / 2;
  let quadIrregularEdges = 0;
  for (const c of quadEdgeFaces.values()) if (c !== 2) quadIrregularEdges++;
  const quadValHist = new Map();
  for (const v of quadVertQuadCount.values()) quadValHist.set(v, (quadValHist.get(v) || 0) + 1);
  let quadRegular = 0;
  for (const [k, c] of quadValHist) if (k === 4) quadRegular += c;
  const quadVertTotal = quadVertQuadCount.size;

  // Edge length stats
  let sumL = 0;
  for (const l of edgeLengths) sumL += l;
  const meanL = edgeLengths.length ? sumL / edgeLengths.length : 0;
  let varL = 0;
  for (const l of edgeLengths) varL += (l - meanL) * (l - meanL);
  const stdL = edgeLengths.length ? Math.sqrt(varL / edgeLengths.length) : 0;
  const medL = median(edgeLengths);

  // Triangle quality stats
  let sumArea = 0;
  for (let t = 0; t < triCount; t++) sumArea += triAreas[t];
  const areaSorted = Array.from(triAreas).sort((a, b) => a - b);
  const minAngleSorted = Array.from(minAngles).sort((a, b) => a - b);
  let skinny15 = 0, skinny10 = 0, obtuse120 = 0;
  for (let t = 0; t < triCount; t++) {
    if (minAngles[t] < (15 * Math.PI) / 180) skinny15++;
    if (minAngles[t] < (10 * Math.PI) / 180) skinny10++;
    if (maxAngles[t] > (120 * Math.PI) / 180) obtuse120++;
  }

  // Normal smoothness: area-weighted vertex normal deviation vs face normals (roughness proxy).
  // Also geometric dihedral stats across interior edges.
  const faceN = new Float32Array(triCount * 3);
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    const e1x = positions[b * 3] - positions[a * 3], e1y = positions[b * 3 + 1] - positions[a * 3 + 1], e1z = positions[b * 3 + 2] - positions[a * 3 + 2];
    const e2x = positions[c * 3] - positions[a * 3], e2y = positions[c * 3 + 1] - positions[a * 3 + 1], e2z = positions[c * 3 + 2] - positions[a * 3 + 2];
    let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const len = Math.hypot(nx, ny, nz) || 1;
    faceN[t * 3] = nx / len; faceN[t * 3 + 1] = ny / len; faceN[t * 3 + 2] = nz / len;
  }
  // Build edge -> faces list index (small arrays) for dihedral.
  const edgeFaces = new Map();
  for (let t = 0; t < triCount; t++) {
    for (let k = 0; k < 3; k++) {
      const a = tri[t * 3 + k], b = tri[t * 3 + ((k + 1) % 3)];
      const lo = Math.min(a, b), hi = Math.max(a, b);
      const key = lo * weldedCount + hi;
      let arr = edgeFaces.get(key);
      if (!arr) { arr = []; edgeFaces.set(key, arr); }
      if (arr.length < 3) arr.push(t);
    }
  }
  // Only sample dihedrals on a subset for speed on huge meshes (stride).
  const dihedralStride = Math.max(1, Math.floor(edgeFaces.size / 60000));
  let ei = 0;
  for (const arr of edgeFaces.values()) {
    if (ei++ % dihedralStride !== 0) continue;
    if (arr.length !== 2) continue;
    const f0 = arr[0], f1 = arr[1];
    const dot = faceN[f0 * 3] * faceN[f1 * 3] + faceN[f0 * 3 + 1] * faceN[f1 * 3 + 1] + faceN[f0 * 3 + 2] * faceN[f1 * 3 + 2];
    dihedrals.push(Math.acos(Math.max(-1, Math.min(1, dot))) * (180 / Math.PI));
  }
  dihedrals.sort((a, b) => a - b);

  return {
    vertexCount,
    weldedVertices: weldedCount,
    usedWeldedVertices: usedCount,
    unusedVertices: weldedCount - usedCount,
    duplicateVertices: vertexCount - weldedCount,
    triangleCount: triCount,
    quadCount,
    quadPairFraction: triCount ? (pairedTris / triCount) : 0,
    quadGraphValence4Fraction: quadVertTotal ? quadRegular / quadVertTotal : 0,
    quadGraphIrregularEdges: quadIrregularEdges,
    edgeCount,
    boundaryEdges,
    nonManifoldEdges,
    misorientedEdges,
    degenerateTriangles: degenerateIndex,
    zeroAreaTriangles: zeroArea,
    boundaryVertices: bVert,
    connectedComponents: components,
    componentVertexCounts: compVerts.sort((a, b) => b - a).slice(0, 8),
    eulerCharacteristic: euler,
    genusIfClosed: boundaryEdges === 0 && nonManifoldEdges === 0 && components === 1 ? (2 - euler) / 2 : null,
    valence: {
      min: valMin, max: valMax, entropyBits: valEntropy,
      fractionValence6: usedCount ? val6 / usedCount : 0,
      fractionValence4: usedCount ? val4 / usedCount : 0,
      histogram: Object.fromEntries(Array.from(valHist.entries()).sort((a, b) => a[0] - b[0])),
    },
    quadGraphValenceHistogram: Object.fromEntries(Array.from(quadValHist.entries()).sort((a, b) => a[0] - b[0])),
    edgeLength: {
      mean: meanL, median: medL, std: stdL, cv: meanL ? stdL / meanL : 0,
      min: edgeLengths[0] ?? 0, max: edgeLengths[edgeLengths.length - 1] ?? 0,
      p01: quantile(edgeLengths, 0.01), p05: quantile(edgeLengths, 0.05),
      p95: quantile(edgeLengths, 0.95), p99: quantile(edgeLengths, 0.99),
      maxOverMin: edgeLengths[0] ? edgeLengths[edgeLengths.length - 1] / edgeLengths[0] : 0,
    },
    triangleArea: {
      total: sumArea, min: areaSorted[0] ?? 0, median: median(areaSorted), max: areaSorted[areaSorted.length - 1] ?? 0,
      maxOverMedian: median(areaSorted) ? (areaSorted[areaSorted.length - 1] / median(areaSorted)) : 0,
    },
    angles: {
      minAngleDegMedian: (median(minAngleSorted) * 180) / Math.PI,
      minAngleDegP01: (quantile(minAngleSorted, 0.01) * 180) / Math.PI,
      minAngleDegP05: (quantile(minAngleSorted, 0.05) * 180) / Math.PI,
      fractionUnder15Deg: triCount ? skinny15 / triCount : 0,
      fractionUnder10Deg: triCount ? skinny10 / triCount : 0,
      fractionOver120Deg: triCount ? obtuse120 / triCount : 0,
    },
    dihedralDeg: {
      median: median(dihedrals), p95: quantile(dihedrals, 0.95), p99: quantile(dihedrals, 0.99), max: dihedrals[dihedrals.length - 1] ?? 0,
      fractionOver30Deg: dihedrals.length ? dihedrals.filter((d) => d > 30).length / dihedrals.length : 0,
    },
    quadQuality: buildQuadQuality(quadMinCorners, quadSkews),
  };
}

function buildQuadQuality(minCorners, skews) {
  const minSorted = minCorners.slice().sort((a, b) => a - b);
  const skewSorted = skews.slice().sort((a, b) => a - b);
  return {
    minCornerDegP05: quantile(minSorted, 0.05),
    minCornerDegMedian: median(minSorted),
    fractionMinCornerUnder45Deg: minSorted.length ? minSorted.filter((a) => a < 45).length / minSorted.length : 0,
    edgeSkewMedian: median(skewSorted),
    edgeSkewP90: quantile(skewSorted, 0.9),
  };
}

/** Orders the four quad corners around a paired-triangle quad. Returns [corner1, corner2, corner3] after lone0. */
function orderQuad(a0, b0, c0, a1, b1, c1, lone0, d1) {
  // Tri0 = (lone0, ?, ?) preserving winding of tri0. Find tri0 cyclic order starting at lone0.
  const t0 = [a0, b0, c0];
  const i0 = t0.indexOf(lone0);
  const n1 = t0[(i0 + 1) % 3];
  const n2 = t0[(i0 + 2) % 3];
  // Quad cyclic order: lone0 -> n1 -> d1 -> n2 (tri1 contains d1, n1, n2 in some order).
  return [n1, d1, n2];
}

/**
 * Keeps only triangles of the largest connected component (welded by position).
 * Returns a filtered index array referencing the original positions.
 */
export function largestComponentIndices(positions, indices, tol = 1e-6) {
  const vertexCount = positions.length / 3;
  const triCount = Math.floor(indices.length / 3);
  const { remap, weldedCount } = weldByPosition(positions, vertexCount, tol);
  const parent = new Int32Array(weldedCount);
  for (let i = 0; i < weldedCount; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  for (let t = 0; t < triCount; t++) {
    const a = remap[indices[t * 3]], b = remap[indices[t * 3 + 1]], c = remap[indices[t * 3 + 2]];
    union(a, b); union(b, c);
  }
  const counts = new Map();
  for (let t = 0; t < triCount; t++) {
    const r = find(remap[indices[t * 3]]);
    counts.set(r, (counts.get(r) || 0) + 1);
  }
  let bestRoot = -1, bestCount = -1;
  for (const [r, c] of counts) if (c > bestCount) { bestCount = c; bestRoot = r; }
  const out = [];
  for (let t = 0; t < triCount; t++) {
    if (find(remap[indices[t * 3]]) !== bestRoot) continue;
    out.push(indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]);
  }
  return { indices: Uint32Array.from(out), triangleCount: bestCount, totalTriangles: triCount };
}

/**
 * Extracts the largest connected component as a compact welded mesh
 * (positions = unique positions of that component, indices remapped into it).
 */
export function extractLargestComponent(positions, indices, tol = 1e-6) {
  const vertexCount = positions.length / 3;
  const triCount = Math.floor(indices.length / 3);
  const { remap, weldedCount } = weldByPosition(positions, vertexCount, tol);
  const parent = new Int32Array(weldedCount);
  for (let i = 0; i < weldedCount; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (let t = 0; t < triCount; t++) {
    const a = find(remap[indices[t * 3]]), b = find(remap[indices[t * 3 + 1]]), c = find(remap[indices[t * 3 + 2]]);
    if (a !== b) parent[a] = b;
    const b2 = find(b);
    if (b2 !== c) parent[find(b2)] = find(c);
  }
  const counts = new Map();
  for (let t = 0; t < triCount; t++) {
    const r = find(remap[indices[t * 3]]);
    counts.set(r, (counts.get(r) || 0) + 1);
  }
  let bestRoot = -1, bestCount = -1;
  for (const [r, c] of counts) if (c > bestCount) { bestCount = c; bestRoot = r; }
  // map welded id -> first original vertex index
  const firstOrig = new Int32Array(weldedCount).fill(-1);
  for (let v = 0; v < vertexCount; v++) if (firstOrig[remap[v]] < 0) firstOrig[remap[v]] = v;
  const compMap = new Int32Array(weldedCount).fill(-1);
  const outPos = [];
  let nextId = 0;
  const outIdx = [];
  for (let t = 0; t < triCount; t++) {
    if (find(remap[indices[t * 3]]) !== bestRoot) continue;
    for (let k = 0; k < 3; k++) {
      const w = remap[indices[t * 3 + k]];
      if (compMap[w] < 0) {
        const o = firstOrig[w];
        compMap[w] = nextId++;
        outPos.push(positions[o * 3], positions[o * 3 + 1], positions[o * 3 + 2]);
      }
      outIdx.push(compMap[w]);
    }
  }
  return {
    positions: Float64Array.from(outPos),
    indices: Uint32Array.from(outIdx),
    vertexCount: nextId,
    triangleCount: outIdx.length / 3,
    totalTriangles: triCount,
    weldedToComp: compMap,
    weldedCount,
    firstOrig,
  };
}

/** Simple OBJ-less compact JSON write helper (positions as base64-free arrays). */
export function summarizeMetrics(label, m, extra = {}) {
  return {
    label,
    vertices: m.vertexCount,
    weldedVertices: m.weldedVertices,
    usedWeldedVertices: m.usedWeldedVertices,
    unusedVertices: m.unusedVertices,
    duplicateVertices: m.duplicateVertices,
    triangles: m.triangleCount,
    quadCount: m.quadCount,
    quadPairFraction: round(m.quadPairFraction, 3),
    quadGraphValence4Fraction: round(m.quadGraphValence4Fraction, 3),
    quadGraphIrregularEdges: m.quadGraphIrregularEdges,
    edges: m.edgeCount,
    boundaryEdges: m.boundaryEdges,
    nonManifoldEdges: m.nonManifoldEdges,
    misorientedEdges: m.misorientedEdges,
    degenerateTriangles: m.degenerateTriangles,
    zeroAreaTriangles: m.zeroAreaTriangles,
    boundaryVertices: m.boundaryVertices,
    connectedComponents: m.connectedComponents,
    componentVertexCounts: m.componentVertexCounts,
    eulerCharacteristic: m.eulerCharacteristic,
    genusIfClosed: m.genusIfClosed,
    valence: {
      min: m.valence.min, max: m.valence.max,
      entropyBits: round(m.valence.entropyBits, 3),
      fractionValence6: round(m.valence.fractionValence6, 3),
      fractionValence4: round(m.valence.fractionValence4, 3),
      histogram: m.valence.histogram,
    },
    quadGraphValenceHistogram: m.quadGraphValenceHistogram,
    edgeLengthMm: {
      mean: round(m.edgeLength.mean * 1000, 2), median: round(m.edgeLength.median * 1000, 2),
      cv: round(m.edgeLength.cv, 3), min: round(m.edgeLength.min * 1000, 2), max: round(m.edgeLength.max * 1000, 2),
      p01: round(m.edgeLength.p01 * 1000, 2), p05: round(m.edgeLength.p05 * 1000, 2),
      p95: round(m.edgeLength.p95 * 1000, 2), p99: round(m.edgeLength.p99 * 1000, 2),
      maxOverMin: round(m.edgeLength.maxOverMin, 1),
    },
    triangleArea: {
      totalCm2: round(m.triangleArea.total * 1e4, 1), minMm2: round(m.triangleArea.min * 1e6, 4),
      medianMm2: round(m.triangleArea.median * 1e6, 2), maxMm2: round(m.triangleArea.max * 1e6, 2),
      maxOverMedian: round(m.triangleArea.maxOverMedian, 1),
    },
    angles: {
      minAngleDegMedian: round(m.angles.minAngleDegMedian, 2),
      minAngleDegP01: round(m.angles.minAngleDegP01, 2),
      minAngleDegP05: round(m.angles.minAngleDegP05, 2),
      fractionUnder15Deg: round(m.angles.fractionUnder15Deg, 3),
      fractionUnder10Deg: round(m.angles.fractionUnder10Deg, 3),
      fractionOver120Deg: round(m.angles.fractionOver120Deg, 3),
    },
    dihedralDeg: {
      median: round(m.dihedralDeg.median, 2), p95: round(m.dihedralDeg.p95, 2), p99: round(m.dihedralDeg.p99, 2),
      max: round(m.dihedralDeg.max, 2), fractionOver30Deg: round(m.dihedralDeg.fractionOver30Deg, 3),
    },
    quadQuality: {
      minCornerDegP05: round(m.quadQuality.minCornerDegP05, 2),
      minCornerDegMedian: round(m.quadQuality.minCornerDegMedian, 2),
      fractionMinCornerUnder45Deg: round(m.quadQuality.fractionMinCornerUnder45Deg, 3),
      edgeSkewMedian: round(m.quadQuality.edgeSkewMedian, 3),
      edgeSkewP90: round(m.quadQuality.edgeSkewP90, 3),
    },
    ...extra,
  };
}

function round(v, d) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return v;
  const p = 10 ** d;
  return Math.round(v * p) / p;
}
