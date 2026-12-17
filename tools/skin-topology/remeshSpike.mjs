#!/usr/bin/env node
/*
 * Feasibility spike: isotropic triangle remeshing (Botsch–Kobbelt split / collapse / flip /
 * tangential smooth + projection onto the original surface) of the current Surface Nets
 * skin mesh. Measures topology/quality before/after and dumps the remeshed surface.
 *
 *   node tools/skin-topology/remeshSpike.mjs [--fat 1 --muscle 1] [--rounds 5] [--out-name NAME]
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeMeshMetrics, summarizeMetrics } from './meshTopology.mjs';
import { buildClosestPointIndex } from './closestPointMesh.mjs';

const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
let fat = 1, muscle = 1, rounds = 5, outName = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--fat') fat = Number(args[++i]);
  else if (args[i] === '--muscle') muscle = Number(args[++i]);
  else if (args[i] === '--rounds') rounds = Number(args[++i]);
  else if (args[i] === '--out-name') outName = args[++i];
}
const outDir = path.join(repoDir, '.playwright-cli/skin-topology');
const label = outName || `remesh_f${Math.round(fat * 100)}_m${Math.round(muscle * 100)}`;
const currentFile = path.join(outDir, `current_fat${Math.round(fat * 100)}_muscle${Math.round(muscle * 100)}.json`);
const dump = JSON.parse(fs.readFileSync(currentFile, 'utf8'));
const origPos = Float64Array.from(dump.positions);
const origIdx = Uint32Array.from(dump.indices);
const origMetrics = computeMeshMetrics(Float32Array.from(origPos), origIdx);
const surfaceIdx = buildClosestPointIndex(Float32Array.from(origPos), origIdx, 0.03);

const KV = 1048573;
const L = origMetrics.edgeLength.mean;
const highLen = (4 / 3) * L;
const lowLen = (4 / 5) * L;
const t0 = performance.now();

// ---- dynamic mesh storage ----
const pos = [];
for (let i = 0; i < origPos.length; i++) pos.push(origPos[i]);
const faces = [];
const alive = [];
const edgeFaces = new Map(); // key -> [faceId, ...]
const vertEdges = new Map(); // vertex -> Set<key>
const keyOf = (a, b) => (a < b ? a * KV + b : b * KV + a);
const edgeA = (kk) => Math.floor(kk / KV);
const edgeB = (kk) => kk % KV;
function otherEnd(kk, v) { return edgeA(kk) === v ? edgeB(kk) : edgeA(kk); }
function vertEdgeSet(v) {
  let s = vertEdges.get(v);
  if (!s) { s = new Set(); vertEdges.set(v, s); }
  return s;
}
function attachFace(f) {
  const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
  for (const [u, v] of [[a, b], [b, c], [c, a]]) {
    const kk = keyOf(u, v);
    let arr = edgeFaces.get(kk);
    if (!arr) { arr = []; edgeFaces.set(kk, arr); }
    arr.push(f);
    vertEdgeSet(u).add(kk);
    vertEdgeSet(v).add(kk);
  }
}
function detachFace(f) {
  const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
  for (const [u, v] of [[a, b], [b, c], [c, a]]) {
    const kk = keyOf(u, v);
    const arr = edgeFaces.get(kk);
    if (!arr) continue;
    const i = arr.indexOf(f);
    if (i >= 0) arr.splice(i, 1);
    if (!arr.length) {
      edgeFaces.delete(kk);
      vertEdgeSet(u).delete(kk);
      vertEdgeSet(v).delete(kk);
    }
  }
}
function addFace(a, b, c) {
  const f = faces.length / 3;
  faces.push(a, b, c);
  alive.push(true);
  attachFace(f);
  return f;
}
function killFace(f) {
  if (!alive[f]) return;
  detachFace(f);
  alive[f] = false;
}
function valence(v) { const s = vertEdges.get(v); return s ? s.size : 0; }
function facesAround(v) {
  const out = new Set();
  const s = vertEdges.get(v);
  if (!s) return out;
  for (const kk of s) { const arr = edgeFaces.get(kk); if (arr) for (const f of arr) out.add(f); }
  return out;
}
function dist(a, b) {
  return Math.hypot(pos[a * 3] - pos[b * 3], pos[a * 3 + 1] - pos[b * 3 + 1], pos[a * 3 + 2] - pos[b * 3 + 2]);
}
function faceVerts(f) { return [faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]]; }
function faceNormal(f) {
  const [a, b, c] = faceVerts(f);
  const e1x = pos[b * 3] - pos[a * 3], e1y = pos[b * 3 + 1] - pos[a * 3 + 1], e1z = pos[b * 3 + 2] - pos[a * 3 + 2];
  const e2x = pos[c * 3] - pos[a * 3], e2y = pos[c * 3 + 1] - pos[a * 3 + 1], e2z = pos[c * 3 + 2] - pos[a * 3 + 2];
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l, l * 0.5];
}

for (let t = 0; t < origIdx.length; t += 3) addFace(origIdx[t], origIdx[t + 1], origIdx[t + 2]);

// ---- operators ----
function splitLongEdges() {
  let count = 0;
  const cand = [];
  for (const [kk, arr] of edgeFaces) {
    if (arr.length !== 2) continue;
    const a = edgeA(kk), b = edgeB(kk);
    const len = dist(a, b);
    if (len > highLen) cand.push({ a, b, len });
  }
  cand.sort((x, y) => y.len - x.len);
  for (const e of cand) {
    const kk = keyOf(e.a, e.b);
    const arr = edgeFaces.get(kk);
    if (!arr || arr.length !== 2) continue;
    if (dist(e.a, e.b) <= highLen) continue;
    const [f1, f2] = arr;
    const opp = (f) => faceVerts(f).find((v) => v !== e.a && v !== e.b);
    const c1 = opp(f1), c2 = opp(f2);
    if (c1 === undefined || c2 === undefined || c1 === c2) continue;
    const splitTri = (f) => {
      const [x, y, z] = faceVerts(f);
      for (const [u, v, w] of [[x, y, z], [y, z, x], [z, x, y]]) {
        if ((u === e.a && v === e.b) || (u === e.b && v === e.a)) return [[u, v], w];
      }
      return null;
    };
    const s1 = splitTri(f1), s2 = splitTri(f2);
    if (!s1 || !s2) continue;
    const pid = pos.length / 3;
    pos.push((pos[e.a * 3] + pos[e.b * 3]) / 2, (pos[e.a * 3 + 1] + pos[e.b * 3 + 1]) / 2, (pos[e.a * 3 + 2] + pos[e.b * 3 + 2]) / 2);
    killFace(f1); killFace(f2);
    addFace(s1[0][0], pid, s1[1]);
    addFace(pid, s1[0][1], s1[1]);
    addFace(s2[0][0], pid, s2[1]);
    addFace(pid, s2[0][1], s2[1]);
    count++;
  }
  return count;
}

function collapseShortEdges() {
  let count = 0;
  const cand = [];
  for (const [kk, arr] of edgeFaces) {
    if (arr.length !== 2) continue;
    const a = edgeA(kk), b = edgeB(kk);
    const len = dist(a, b);
    if (len < lowLen) cand.push({ a, b, len });
  }
  cand.sort((x, y) => x.len - y.len);
  let done = 0;
  const maxCollapses = 12000;
  for (const e of cand) {
    if (done >= maxCollapses) break;
    const { a, b } = e;
    const kk = keyOf(a, b);
    const arr = edgeFaces.get(kk);
    if (!arr || arr.length !== 2) continue;
    if (dist(a, b) >= lowLen) continue;
    const va = valence(a), vb = valence(b);
    if (va <= 3 || vb <= 3) continue;
    // link condition
    const na = new Set(), nb = new Set();
    for (const k2 of vertEdges.get(a) || []) na.add(otherEnd(k2, a));
    for (const k2 of vertEdges.get(b) || []) nb.add(otherEnd(k2, b));
    let common = 0;
    for (const x of na) if (nb.has(x)) common++;
    if (common !== 2) continue;
    const fs = arr.slice();
    const survivors = new Set();
    for (const f of facesAround(a)) if (!fs.includes(f)) survivors.add(f);
    for (const f of facesAround(b)) if (!fs.includes(f)) survivors.add(f);
    const survivorList = [];
    for (const f of survivors) survivorList.push({ f, oldN: faceNormal(f) });
    const keep = a, drop = b;
    const mx = (pos[a * 3] + pos[b * 3]) / 2, my = (pos[a * 3 + 1] + pos[b * 3 + 1]) / 2, mz = (pos[a * 3 + 2] + pos[b * 3 + 2]) / 2;
    const old = [pos[keep * 3], pos[keep * 3 + 1], pos[keep * 3 + 2]];
    pos[keep * 3] = mx; pos[keep * 3 + 1] = my; pos[keep * 3 + 2] = mz;
    let ok = true;
    for (const s of survivorList) {
      const n = faceNormal(s.f);
      const dot = n[0] * s.oldN[0] + n[1] * s.oldN[1] + n[2] * s.oldN[2];
      if (dot < 0.25 || n[3] < 1e-10) { ok = false; break; }
    }
    if (!ok) {
      pos[keep * 3] = old[0]; pos[keep * 3 + 1] = old[1]; pos[keep * 3 + 2] = old[2];
      continue;
    }
    // kill the two faces on edge (a,b)
    killFace(fs[0]); killFace(fs[1]);
    // rewire faces incident to drop
    const bFaces = Array.from(facesAround(b));
    for (const f of bFaces) {
      detachFace(f);
      for (let k = 0; k < 3; k++) if (faces[f * 3 + k] === drop) faces[f * 3 + k] = keep;
      const [x, y, z] = faceVerts(f);
      if (x === y || y === z || x === z) { alive[f] = false; continue; }
      attachFace(f);
    }
    count++; done++;
  }
  return count;
}

function flipEdges(innerRounds = 2) {
  let count = 0;
  for (let r = 0; r < innerRounds; r++) {
    for (const kk of Array.from(edgeFaces.keys())) {
      const arr = edgeFaces.get(kk);
      if (!arr || arr.length !== 2) continue;
      const [f1, f2] = arr;
      const a = edgeA(kk), b = edgeB(kk);
      const t1 = faceVerts(f1), t2 = faceVerts(f2);
      const c = t1.find((v) => v !== a && v !== b);
      const d = t2.find((v) => v !== a && v !== b);
      if (c === undefined || d === undefined || c === d) continue;
      const val = (v) => valence(v);
      const va = val(a), vb = val(b), vc = val(c), vd = val(d);
      if (vc <= 3 || vd <= 3) continue;
      const before = (va - 6) ** 2 + (vb - 6) ** 2 + (vc - 6) ** 2 + (vd - 6) ** 2;
      const after = (va - 7) ** 2 + (vb - 7) ** 2 + (vc - 5) ** 2 + (vd - 5) ** 2;
      if (after >= before - 0.5) continue;
      const n1 = faceNormal(f1), n2 = faceNormal(f2);
      if (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2] < 0.2) continue;
      // orientation: p -> q is the edge direction as traversed in f1
      let p, q, third;
      {
        const [x, y, z] = t1;
        for (const [u, v, w] of [[x, y, z], [y, z, x], [z, x, y]]) {
          if ((u === a && v === b) || (u === b && v === a)) { p = u; q = v; third = w; break; }
        }
      }
      if (p === undefined) continue;
      const c1 = third, c2 = d;
      const tri1 = [p, c2, c1], tri2 = [q, c1, c2];
      let good = true;
      for (const tri of [tri1, tri2]) {
        const [x, y, z] = tri;
        const e1x = pos[y * 3] - pos[x * 3], e1y = pos[y * 3 + 1] - pos[x * 3 + 1], e1z = pos[y * 3 + 2] - pos[x * 3 + 2];
        const e2x = pos[z * 3] - pos[x * 3], e2y = pos[z * 3 + 1] - pos[x * 3 + 1], e2z = pos[z * 3 + 2] - pos[x * 3 + 2];
        const area = 0.5 * Math.hypot(e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x);
        const lmax = Math.max(Math.hypot(e1x, e1y, e1z), Math.hypot(e2x, e2y, e2z), Math.hypot(e2x - e1x, e2y - e1y, e2z - e1z));
        if (area < 1e-9 || lmax > 2.2 * highLen) { good = false; break; }
      }
      if (!good) continue;
      killFace(f1); killFace(f2);
      addFace(tri1[0], tri1[1], tri1[2]);
      addFace(tri2[0], tri2[1], tri2[2]);
      count++;
    }
  }
  return count;
}

function smoothTangential(passes = 1) {
  const vCount = pos.length / 3;
  const normals = new Float64Array(vCount * 3);
  const counts = new Int32Array(vCount);
  const nbrs = new Map();
  for (let f = 0; f < faces.length / 3; f++) {
    if (!alive[f]) continue;
    const [a, b, c] = faceVerts(f);
    const n = faceNormal(f);
    for (const [u, v] of [[a, b], [b, c], [c, a]]) {
      let su = nbrs.get(u); if (!su) { su = new Set(); nbrs.set(u, su); } su.add(v);
      let sv = nbrs.get(v); if (!sv) { sv = new Set(); nbrs.set(v, sv); } sv.add(u);
    }
    for (const v of [a, b, c]) {
      normals[v * 3] += n[0] * n[3]; normals[v * 3 + 1] += n[1] * n[3]; normals[v * 3 + 2] += n[2] * n[3];
      counts[v]++;
    }
  }
  const next = new Float64Array(pos.length);
  for (let p = 0; p < passes; p++) {
    for (let v = 0; v < vCount; v++) {
      if (!counts[v]) { next[v * 3] = pos[v * 3]; next[v * 3 + 1] = pos[v * 3 + 1]; next[v * 3 + 2] = pos[v * 3 + 2]; continue; }
      const ns = nbrs.get(v);
      let ax = 0, ay = 0, az = 0, n = 0;
      for (const u of ns) { ax += pos[u * 3]; ay += pos[u * 3 + 1]; az += pos[u * 3 + 2]; n++; }
      ax /= n; ay /= n; az /= n;
      let dx = ax - pos[v * 3], dy = ay - pos[v * 3 + 1], dz = az - pos[v * 3 + 2];
      let nx = normals[v * 3], ny = normals[v * 3 + 1], nz = normals[v * 3 + 2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const dn = dx * nx + dy * ny + dz * nz;
      dx -= dn * nx; dy -= dn * ny; dz -= dn * nz;
      const q = surfaceIdx.closest(pos[v * 3] + 0.6 * dx, pos[v * 3 + 1] + 0.6 * dy, pos[v * 3 + 2] + 0.6 * dz);
      next[v * 3] = q.x; next[v * 3 + 1] = q.y; next[v * 3 + 2] = q.z;
    }
    for (let i = 0; i < pos.length; i++) pos[i] = next[i];
  }
}

// ---- run outer rounds ----
const log = [];
for (let r = 0; r < rounds; r++) {
  const splits = splitLongEdges();
  const collapses = collapseShortEdges();
  const flips = flipEdges(2);
  smoothTangential(1);
  log.push({ round: r + 1, splits, collapses, flips, ms: Math.round(performance.now() - t0) });
}
const t1 = performance.now();

// ---- compact live faces ----
const remap = new Int32Array(pos.length / 3).fill(-1);
const outPos = [];
const outIdx = [];
for (let f = 0; f < faces.length / 3; f++) {
  if (!alive[f]) continue;
  const vs = faceVerts(f);
  if (vs[0] === vs[1] || vs[1] === vs[2] || vs[0] === vs[2]) continue;
  for (const v of vs) {
    if (remap[v] < 0) {
      remap[v] = outPos.length / 3;
      outPos.push(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]);
    }
    outIdx.push(remap[v]);
  }
}
const newPos = Float32Array.from(outPos);
const newIdx = Uint32Array.from(outIdx);
const newMetrics = computeMeshMetrics(newPos, newIdx);

// Deviation of the remeshed surface from the original: original vertices -> remeshed mesh.
const remeshIdx = buildClosestPointIndex(newPos, newIdx, 0.03);
const oVerts = origPos.length / 3;
let sumSq = 0, maxDev = 0, over2 = 0, over5 = 0;
for (let v = 0; v < oVerts; v++) {
  const q = remeshIdx.closest(origPos[v * 3], origPos[v * 3 + 1], origPos[v * 3 + 2]);
  sumSq += q.dist * q.dist;
  if (q.dist > maxDev) maxDev = q.dist;
  if (q.dist > 0.002) over2++;
  if (q.dist > 0.005) over5++;
}

const result = {
  label, rounds, ms: Math.round(t1 - t0),
  log,
  targetEdgeLengthMm: Math.round(L * 1000 * 100) / 100,
  before: summarizeMetrics('before', origMetrics),
  after: summarizeMetrics('after', newMetrics),
  deviationFromOriginalMm: {
    rms: Math.round(Math.sqrt(sumSq / oVerts) * 1000 * 100) / 100,
    max: Math.round(maxDev * 1000 * 100) / 100,
    fractionOver2mm: Math.round((over2 / oVerts) * 1000) / 1000,
    fractionOver5mm: Math.round((over5 / oVerts) * 1000) / 1000,
  },
};
fs.writeFileSync(path.join(outDir, `${label}.json`), JSON.stringify(result, null, 1));
fs.writeFileSync(path.join(outDir, `${label}-mesh.json`), JSON.stringify({ positions: Array.from(newPos), indices: Array.from(newIdx) }));
console.log(JSON.stringify({
  ms: result.ms, log, targetEdgeLengthMm: result.targetEdgeLengthMm,
  before: { verts: result.before.vertices, tris: result.before.triangles, valenceHist: result.before.valence.histogram, valenceEntropy: result.before.valence.entropyBits, edgeCV: result.before.edgeLengthMm.cv, edges: result.before.edgeLengthMm, angles: result.before.angles },
  after: { verts: result.after.vertices, tris: result.after.triangles, valenceHist: result.after.valence.histogram, valenceEntropy: result.after.valence.entropyBits, edgeCV: result.after.edgeLengthMm.cv, edges: result.after.edgeLengthMm, angles: result.after.angles, boundary: result.after.boundaryEdges, nonManifold: result.after.nonManifoldEdges, components: result.after.connectedComponents },
  deviation: result.deviationFromOriginalMm,
}, null, 1));
console.log('wrote', label + '.json');
