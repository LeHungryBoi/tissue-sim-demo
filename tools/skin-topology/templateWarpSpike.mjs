#!/usr/bin/env node
/*
 * Feasibility spike: warp a clean quad template's topology onto the current procedural
 * SomaForge skin surface (the SDF zero-level mesh dumped by dumpCurrentSkin.ts).
 *
 *   node tools/skin-topology/templateWarpSpike.mjs [--ref "research/body-reference/0% Fat 0% Muscle.glb"]
 *        [--fat 1 --muscle 1] [--iters 16] [--step 0.75] [--out-name NAME]
 *
 * Pipeline:
 *   1. Extract the reference GLB main body (largest component, welded, clean quads), center X.
 *   2. Crop to SomaForge's body domain (no head above neck cut, no hands beyond wrist cut,
 *      no feet below ankle cut) and cap the resulting 5 boundary loops with triangle fans.
 *   3. Non-rigid ICP with a smooth displacement field:
 *        - forward term: every target vertex pulls its closest template surface point;
 *        - backward term: every template vertex is pulled to its closest target surface point;
 *        - the per-vertex displacement field is Laplacian-smoothed on the template graph
 *          before applying, so unmatched regions follow smoothly instead of collapsing.
 *   4. Evaluate two-way surface deviation, topology/quality preservation and dump JSON.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readGlb, computeMeshMetrics, summarizeMetrics, extractLargestComponent } from './meshTopology.mjs';
import { buildClosestPointIndex, meshArea, meshVolume } from './closestPointMesh.mjs';

const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
let refFile = 'research/body-reference/0% Fat 0% Muscle.glb';
let fat = 1, muscle = 1, iterations = 16, step = 0.75, backwardWeight = 1.5, smoothPasses = 3, smoothLambda = 0.5;
let outName = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--ref') refFile = args[++i];
  else if (args[i] === '--fat') fat = Number(args[++i]);
  else if (args[i] === '--muscle') muscle = Number(args[++i]);
  else if (args[i] === '--iters') iterations = Number(args[++i]);
  else if (args[i] === '--step') step = Number(args[++i]);
  else if (args[i] === '--out-name') outName = args[++i];
}
const outDir = path.join(repoDir, '.playwright-cli/skin-topology');
fs.mkdirSync(outDir, { recursive: true });
const label = outName || `warp_ref_to_f${Math.round(fat * 100)}_m${Math.round(muscle * 100)}`;
const currentFile = path.join(outDir, `current_fat${Math.round(fat * 100)}_muscle${Math.round(muscle * 100)}.json`);
if (!fs.existsSync(currentFile)) throw new Error('Missing current dump ' + currentFile + ' — run dumpCurrentSkin.ts first');
const target = JSON.parse(fs.readFileSync(currentFile, 'utf8'));
const tPos = Float32Array.from(target.positions);
const tIdx = Uint32Array.from(target.indices);
const tVerts = tPos.length / 3;
const tBox = bbox(tPos, tVerts);

// ---------- 1. reference main body ----------
const glb = readGlb(path.resolve(repoDir, refFile));
const refRaw = Float32Array.from(glb.attributes.POSITION);
const refComp = extractLargestComponent(refRaw, glb.indices);
const refCenterX = (() => {
  let mn = Infinity, mx = -Infinity;
  for (let v = 0; v < refComp.vertexCount; v++) {
    const x = refComp.positions[v * 3];
    if (x < mn) mn = x; if (x > mx) mx = x;
  }
  return 0.5 * (mn + mx);
})();
const refPos = Float64Array.from(refComp.positions);
for (let v = 0; v < refComp.vertexCount; v++) refPos[v * 3] -= refCenterX;

// ---------- 2. crop to SomaForge body domain + cap boundary loops ----------
const cropPlanes = { yMax: 1.50, yMin: 0.15, absXMax: 0.525 };
const cropped = cropMesh(refPos, refComp.indices, cropPlanes);
const srcPos = cropped.positions;
const srcIdx = cropped.indices;
const srcN = srcPos.length / 3;

const t0 = performance.now();
const tgtIdx = buildClosestPointIndex(tPos, tIdx, 0.03);

// Template vertex adjacency (unique neighbors) for displacement-field smoothing.
const adjSets = Array.from({ length: srcN }, () => new Set());
for (let t = 0; t < srcIdx.length; t += 3) {
  const a = srcIdx[t], b = srcIdx[t + 1], c = srcIdx[t + 2];
  adjSets[a].add(b); adjSets[a].add(c); adjSets[b].add(a); adjSets[b].add(c); adjSets[c].add(a); adjSets[c].add(b);
}
const nbr = adjSets.map((s) => Int32Array.from(s));

let pos = Float64Array.from(srcPos);
const accum = new Float64Array(srcN * 3);
const wsum = new Float64Array(srcN);
const disp = new Float64Array(srcN * 3);
const dispTmp = new Float64Array(srcN * 3);
const iterLog = [];

for (let it = 0; it < iterations; it++) {
  const tplIdx = buildClosestPointIndex(pos, srcIdx, 0.03);
  accum.fill(0); wsum.fill(0);

  // Forward: every target vertex pulls its closest template surface point (barycentric splat).
  for (let tv = 0; tv < tVerts; tv++) {
    const px = tPos[tv * 3], py = tPos[tv * 3 + 1], pz = tPos[tv * 3 + 2];
    const q = tplIdx.closest(px, py, pz);
    if (q.tri < 0) continue;
    const dx = px - q.x, dy = py - q.y, dz = pz - q.z;
    const i0 = srcIdx[q.tri * 3], i1 = srcIdx[q.tri * 3 + 1], i2 = srcIdx[q.tri * 3 + 2];
    accum[i0 * 3] += q.b0 * dx; accum[i0 * 3 + 1] += q.b0 * dy; accum[i0 * 3 + 2] += q.b0 * dz; wsum[i0] += q.b0;
    accum[i1 * 3] += q.b1 * dx; accum[i1 * 3 + 1] += q.b1 * dy; accum[i1 * 3 + 2] += q.b1 * dz; wsum[i1] += q.b1;
    accum[i2 * 3] += q.b2 * dx; accum[i2 * 3 + 1] += q.b2 * dy; accum[i2 * 3 + 2] += q.b2 * dz; wsum[i2] += q.b2;
  }

  // Backward: every template vertex is pulled to its closest target surface point.
  for (let v = 0; v < srcN; v++) {
    const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
    const q = tgtIdx.closest(px, py, pz);
    const dx = q.x - px, dy = q.y - py, dz = q.z - pz;
    accum[v * 3] += backwardWeight * dx;
    accum[v * 3 + 1] += backwardWeight * dy;
    accum[v * 3 + 2] += backwardWeight * dz;
    wsum[v] += backwardWeight;
  }

  // Per-vertex displacement then Laplacian smoothing on the template graph.
  for (let v = 0; v < srcN; v++) {
    const w = wsum[v];
    if (w > 1e-9) {
      disp[v * 3] = accum[v * 3] / w; disp[v * 3 + 1] = accum[v * 3 + 1] / w; disp[v * 3 + 2] = accum[v * 3 + 2] / w;
    } else {
      disp[v * 3] = 0; disp[v * 3 + 1] = 0; disp[v * 3 + 2] = 0;
    }
  }
  for (let p = 0; p < smoothPasses; p++) {
    for (let v = 0; v < srcN; v++) {
      const ns = nbr[v];
      let ax = 0, ay = 0, az = 0;
      for (let k = 0; k < ns.length; k++) {
        const u = ns[k];
        ax += disp[u * 3]; ay += disp[u * 3 + 1]; az += disp[u * 3 + 2];
      }
      const inv = ns.length ? 1 / ns.length : 0;
      dispTmp[v * 3] = (1 - smoothLambda) * disp[v * 3] + smoothLambda * ax * inv;
      dispTmp[v * 3 + 1] = (1 - smoothLambda) * disp[v * 3 + 1] + smoothLambda * ay * inv;
      dispTmp[v * 3 + 2] = (1 - smoothLambda) * disp[v * 3 + 2] + smoothLambda * az * inv;
    }
    disp.set(dispTmp);
  }

  let sumMove = 0, maxMove = 0;
  for (let v = 0; v < srcN; v++) {
    const dx = step * disp[v * 3], dy = step * disp[v * 3 + 1], dz = step * disp[v * 3 + 2];
    const m = Math.hypot(dx, dy, dz);
    sumMove += m; if (m > maxMove) maxMove = m;
    pos[v * 3] += dx; pos[v * 3 + 1] += dy; pos[v * 3 + 2] += dz;
  }
  const meanMove = sumMove / srcN;
  iterLog.push({ it: it + 1, meanMoveMm: round(meanMove * 1000, 3), maxMoveMm: round(maxMove * 1000, 2) });
  if (meanMove < 0.00015 && it >= 3) break;
}
const t1 = performance.now();

// ---------- 4. evaluation ----------
const warped = Float32Array.from(pos);
const warpedMetrics = computeMeshMetrics(warped, srcIdx);
const baseMetrics = computeMeshMetrics(Float32Array.from(srcPos), srcIdx);

// Forward: template vertex -> target surface.
let fSum = 0, fMax = 0;
for (let v = 0; v < srcN; v++) {
  const q = tgtIdx.closest(warped[v * 3], warped[v * 3 + 1], warped[v * 3 + 2]);
  fSum += q.dist; if (q.dist > fMax) fMax = q.dist;
}
// Reverse: target vertex -> warped template surface.
const warpIdx = buildClosestPointIndex(warped, srcIdx, 0.03);
const devs = new Float32Array(tVerts);
let rSum = 0, rMax = 0, over5 = 0, over10 = 0, over20 = 0;
for (let v = 0; v < tVerts; v++) {
  const q = warpIdx.closest(tPos[v * 3], tPos[v * 3 + 1], tPos[v * 3 + 2]);
  const d = q.dist;
  devs[v] = d; rSum += d; if (d > rMax) rMax = d;
  if (d > 0.005) over5++;
  if (d > 0.010) over10++;
  if (d > 0.020) over20++;
}
let rSq = 0;
for (let v = 0; v < tVerts; v++) rSq += devs[v] * devs[v];
const sorted = Array.from(devs).sort((a, b) => a - b);
const qAt = (q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];

const areaT = meshArea(tPos, tIdx);
const areaRef = meshArea(Float64Array.from(srcPos), srcIdx);
const areaWarp = meshArea(warped, srcIdx);
const volT = meshVolume(tPos, tIdx);
const volWarp = meshVolume(warped, srcIdx);

const result = {
  label,
  ref: path.relative(repoDir, path.resolve(repoDir, refFile)).replace(/\\/g, '/'),
  targetDump: path.basename(currentFile),
  referenceBody: {
    vertices: refComp.vertexCount, triangles: refComp.triangleCount,
    metrics: summarizeMetrics('ref-main', computeMeshMetrics(refPos, refComp.indices)),
    bbox: bbox(refPos, refComp.vertexCount),
  },
  crop: {
    planes: cropPlanes,
    croppedOutVertices: refComp.vertexCount - cropped.keptSourceVertices,
    keptSourceVertices: cropped.keptSourceVertices,
    removedTriangles: cropped.removedTriangles,
    boundaryLoopsCapped: cropped.loops,
    capVerticesAdded: cropped.capVertices,
    templateVertices: srcN,
    templateTriangles: srcIdx.length / 3,
    templateMetrics: summarizeMetrics('template-cropped', baseMetrics),
  },
  icp: {
    iterations: iterLog.length, ms: Math.round(t1 - t0), step, backwardWeight, smoothPasses, smoothLambda,
    log: iterLog.filter((_, i) => i === 0 || i === iterLog.length - 1 || i % 4 === 3),
  },
  target: {
    vertices: tVerts, triangles: tIdx.length / 3,
    metrics: summarizeMetrics('current', computeMeshMetrics(tPos, tIdx)),
    bbox: tBox,
  },
  fidelity: {
    forwardTemplateToTargetMm: { mean: round((fSum / srcN) * 1000, 2), max: round(fMax * 1000, 2) },
    reverseTargetToTemplateMm: {
      mean: round((rSum / tVerts) * 1000, 2), rms: round(Math.sqrt(rSq / tVerts) * 1000, 2),
      p50: round(qAt(0.5) * 1000, 2), p95: round(qAt(0.95) * 1000, 2), p99: round(qAt(0.99) * 1000, 2),
      max: round(rMax * 1000, 2),
      fractionOver5mm: round(over5 / tVerts, 3), fractionOver10mm: round(over10 / tVerts, 3), fractionOver20mm: round(over20 / tVerts, 3),
    },
    areaRatioWarpedToTemplate: round(areaWarp / areaRef, 3),
    areaWarpedVsTarget: round(areaWarp / areaT, 3),
    volumeWarpedVsTarget: round(volWarp / volT, 3),
  },
  warpedMetrics: summarizeMetrics('warped', warpedMetrics),
};

fs.writeFileSync(path.join(outDir, `${label}.json`), JSON.stringify(result, null, 1));
fs.writeFileSync(path.join(outDir, `${label}-mesh.json`), JSON.stringify({ positions: Array.from(warped), indices: Array.from(srcIdx) }));
console.log(JSON.stringify({ crop: result.crop, icp: result.icp, fidelity: result.fidelity }, null, 1));
console.log('warped metrics:', JSON.stringify({
  verts: warpedMetrics.vertexCount, tris: warpedMetrics.triangleCount,
  boundaryEdges: warpedMetrics.boundaryEdges, nonManifoldEdges: warpedMetrics.nonManifoldEdges,
  duplicates: warpedMetrics.duplicateVertices, degenerate: warpedMetrics.degenerateTriangles,
  quadValence4: round(warpedMetrics.quadGraphValence4Fraction, 3),
  quadValenceHist: warpedMetrics.quadGraphValenceHistogram,
  edgeMm: summarizeMetrics('x', warpedMetrics).edgeLengthMm,
  angles: summarizeMetrics('x', warpedMetrics).angles,
}));
console.log('wrote', label + '.json', label + '-mesh.json');

// ---------- helpers ----------
function bbox(pos, count) {
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < count; v++) {
    for (let k = 0; k < 3; k++) {
      const c = pos[v * 3 + k];
      if (c < mn[k]) mn[k] = c; if (c > mx[k]) mx[k] = c;
    }
  }
  return { min: mn.map((n) => round(n, 3)), max: mx.map((n) => round(n, 3)), size: [0, 1, 2].map((k) => round(mx[k] - mn[k], 3)) };
}
function round(v, d) { const p = 10 ** d; return Math.round(v * p) / p; }

function cropMesh(positions, indices, planes) {
  const vertexCount = positions.length / 3;
  const triCount = Math.floor(indices.length / 3);
  const inside = (v) => {
    const x = Math.abs(positions[v * 3]);
    const y = positions[v * 3 + 1];
    return y <= planes.yMax && y >= planes.yMin && x <= planes.absXMax;
  };
  const keepVert = new Uint8Array(vertexCount);
  for (let v = 0; v < vertexCount; v++) keepVert[v] = inside(v) ? 1 : 0;
  const remap = new Int32Array(vertexCount).fill(-1);
  const outPos = [];
  const outIdx = [];
  let kept = 0, removedTri = 0;
  const mapVert = (v) => {
    if (remap[v] < 0) {
      remap[v] = outPos.length / 3;
      outPos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    }
    return remap[v];
  };
  // Keep whole quads only (reference is 100% quad-paired), emitting each kept quad's two
  // triangles consecutively so the quad pairing survives in the compacted output.
  for (let t = 0; t + 1 < triCount; t += 2) {
    const a0 = indices[t * 3], b0 = indices[t * 3 + 1], c0 = indices[t * 3 + 2];
    const a1 = indices[(t + 1) * 3], b1 = indices[(t + 1) * 3 + 1], c1 = indices[(t + 1) * 3 + 2];
    const s0 = new Set([a0, b0, c0]);
    let shared = 0, d1 = -1;
    for (const x of [a1, b1, c1]) { if (s0.has(x)) shared++; else d1 = x; }
    if (shared !== 2) continue;
    let lone0 = -1;
    for (const x of [a0, b0, c0]) { if (!s0.has(x) === false && x !== a1 && x !== b1 && x !== c1) lone0 = x; }
    if (lone0 < 0 || d1 < 0) continue;
    if (!keepVert[a0] || !keepVert[b0] || !keepVert[c0] || !keepVert[a1] || !keepVert[b1] || !keepVert[c1]) {
      removedTri += 2;
      continue;
    }
    for (const v of [a0, b0, c0, a1, b1, c1]) outIdx.push(mapVert(v));
  }
  kept = outPos.length / 3;

  // Find boundary edges (directed edge a->b without opposite b->a) and trace loops.
  const directed = new Set();
  const key = (a, b) => a * 1000003 + b;
  for (let t = 0; t < outIdx.length; t += 3) {
    directed.add(key(outIdx[t], outIdx[t + 1]));
    directed.add(key(outIdx[t + 1], outIdx[t + 2]));
    directed.add(key(outIdx[t + 2], outIdx[t]));
  }
  const nextOf = new Map();
  for (let t = 0; t < outIdx.length; t += 3) {
    for (const [a, b] of [[outIdx[t], outIdx[t + 1]], [outIdx[t + 1], outIdx[t + 2]], [outIdx[t + 2], outIdx[t]]]) {
      if (!directed.has(key(b, a))) nextOf.set(a, b);
    }
  }
  const visited = new Set();
  let loops = 0, capVerts = 0;
  for (const start of nextOf.keys()) {
    if (visited.has(start)) continue;
    const loop = [];
    let cur = start;
    let guard = 0;
    while (!visited.has(cur) && nextOf.has(cur) && guard++ < 100000) {
      visited.add(cur);
      loop.push(cur);
      cur = nextOf.get(cur);
    }
    if (loop.length < 3) continue;
    loops++;
    let cx = 0, cy = 0, cz = 0;
    for (const v of loop) { cx += outPos[v * 3]; cy += outPos[v * 3 + 1]; cz += outPos[v * 3 + 2]; }
    cx /= loop.length; cy /= loop.length; cz /= loop.length;
    const center = outPos.length / 3;
    outPos.push(cx, cy, cz);
    capVerts++;
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      // boundary edge traversed a->b by the existing face; cap face must traverse b->a
      outIdx.push(b, a, center);
    }
  }
  return {
    positions: Float64Array.from(outPos),
    indices: Uint32Array.from(outIdx),
    keptSourceVertices: kept,
    removedTriangles: removedTri,
    loops,
    capVertices: capVerts,
  };
}
