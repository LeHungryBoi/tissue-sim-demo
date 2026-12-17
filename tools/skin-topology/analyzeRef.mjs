#!/usr/bin/env node
/*
 * Reference GLB topology probe.
 *   node tools/skin-topology/analyzeRef.mjs [--out .playwright-cli/skin-topology/ref-topology.json]
 * Reads research/*.glb (and research/body-reference/*.glb) and reports topology, quad
 * reconstruction, pose (A/T), skinning influence count, UVs and morph targets.
 */
import fs from 'node:fs';
import path from 'node:path';
import { readGlb, computeMeshMetrics, summarizeMetrics, largestComponentIndices } from './meshTopology.mjs';

const repoDir = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../..');
const args = process.argv.slice(2);
let outFile = '.playwright-cli/skin-topology/ref-topology.json';
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out') outFile = args[++i];
}

function poseInfo(attributes) {
  const pos = attributes.POSITION;
  const n = pos.length / 3;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const cx = 0.5 * (minX + maxX);
  // Estimate arm axis angle: vertices that are far lateral (|x - cx| > 0.38m) belong to arms in A/T pose.
  // Fit y vs |x-cx| by least squares slope.
  let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
  let armMinY = Infinity, armMaxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const dx = Math.abs(pos[i * 3] - cx);
    const y = pos[i * 3 + 1];
    if (dx > 0.38) {
      sx += dx; sy += y; sxx += dx * dx; sxy += dx * y; m++;
      if (y < armMinY) armMinY = y; if (y > armMaxY) armMaxY = y;
    }
  }
  const slope = m > 2 && m * sxx - sx * sx > 1e-12 ? (m * sxy - sx * sy) / (m * sxx - sx * sx) : 0;
  const armDeg = (Math.atan(slope) * 180) / Math.PI; // elevation above horizontal (+ up)
  return {
    bbox: { min: [r(minX), r(minY), r(minZ)], max: [r(maxX), r(maxY), r(maxZ)], size: [r(maxX - minX), r(maxY - minY), r(maxZ - minZ)] },
    armElevationDegFromHorizontal: r(armDeg),
    armVerts: m,
    armYRange: [r(armMinY), r(armMaxY)],
  };
}
function r(v) { return Math.round(v * 1000) / 1000; }

function uvInfo(attributes) {
  const uv = attributes.TEXCOORD_0;
  if (!uv) return null;
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < uv.length; i += 2) {
    if (uv[i] < minU) minU = uv[i]; if (uv[i] > maxU) maxU = uv[i];
    if (uv[i + 1] < minV) minV = uv[i + 1]; if (uv[i + 1] > maxV) maxV = uv[i + 1];
  }
  return { count: uv.length / 2, uRange: [r(minU), r(maxU)], vRange: [r(minV), r(maxV)] };
}

function skinInfo(attributes) {
  const sets = [];
  for (let s = 0; s < 4; s++) {
    const w = attributes[`WEIGHTS_${s}`];
    if (!w) break;
    sets.push({ weights: w, joints: attributes[`JOINTS_${s}`] });
  }
  if (!sets.length) return null;
  const n = sets[0].weights.length / 4;
  const hist = new Map();
  let maxInfl = 0, sumInfl = 0;
  for (let v = 0; v < n; v++) {
    let c = 0;
    for (const s of sets) {
      for (let k = 0; k < 4; k++) if (s.weights[v * 4 + k] > 1e-4) c++;
    }
    if (c > maxInfl) maxInfl = c;
    sumInfl += c;
    hist.set(c, (hist.get(c) || 0) + 1);
  }
  return {
    weightSets: sets.length,
    maxInfluencesPerVertex: maxInfl,
    meanInfluencesPerVertex: r(sumInfl / n),
    influenceHistogram: Object.fromEntries(Array.from(hist.entries()).sort((a, b) => a[0] - b[0])),
  };
}

const files = [
  ...fs.readdirSync(path.join(repoDir, 'research')).filter((f) => f.endsWith('.glb')).sort().map((f) => path.join(repoDir, 'research', f)),
];
const report = { generatedAt: new Date().toISOString(), files: [] };
for (const file of files) {
  const glb = readGlb(file);
  const pos = Float32Array.from(glb.attributes.POSITION);
  const metrics = computeMeshMetrics(pos, glb.indices);
  const mainComp = largestComponentIndices(pos, glb.indices);
  const mainMetrics = computeMeshMetrics(pos, mainComp.indices);
  const json = glb.json;
  const prim = glb.primitive;
  const mesh = json.meshes[0];
  const entry = {
    file: path.relative(repoDir, file).replace(/\\/g, '/'),
    label: path.basename(file),
    bytes: fs.statSync(file).size,
    gltf: {
      extensionsUsed: json.extensionsUsed || [],
      morphtargetsPerPrimitive: prim.targets ? prim.targets.length : 0,
      meshWeights: (mesh.weights || []).length,
      skins: (json.skins || []).map((s) => ({ name: s.name, joints: s.joints.length })),
      animations: (json.animations || []).map((a) => ({ name: a.name, channels: a.channels.length })),
    },
    attributes: Object.keys(glb.attributes),
    uv: uvInfo(glb.attributes),
    skin: skinInfo(glb.attributes),
    pose: poseInfo(glb.attributes),
    metrics: summarizeMetrics(path.basename(file), metrics),
    mainBodyMetrics: summarizeMetrics(path.basename(file) + ' [main body]', mainMetrics, {
      skippedTriangles: mainComp.totalTriangles - mainComp.triangleCount,
    }),
  };
  report.files.push(entry);
  console.log(`\n=== ${entry.file} ===`);
  console.log(JSON.stringify({
    verts: entry.metrics.vertices, usedWelded: entry.metrics.usedWeldedVertices, unused: entry.metrics.unusedVertices,
    duplicates: entry.metrics.duplicateVertices, tris: entry.metrics.triangles,
    quads: entry.metrics.quadCount, quadPairFraction: entry.metrics.quadPairFraction,
    quadGraphValence4: entry.metrics.quadGraphValence4Fraction, quadIrregularEdges: entry.metrics.quadGraphIrregularEdges,
    boundaryEdges: entry.metrics.boundaryEdges, nonManifoldEdges: entry.metrics.nonManifoldEdges,
    misoriented: entry.metrics.misorientedEdges, components: entry.metrics.connectedComponents,
    compTop: entry.metrics.componentVertexCounts, euler: entry.metrics.eulerCharacteristic,
    valenceEntropy: entry.metrics.valence.entropyBits,
    quadValHist: entry.metrics.quadGraphValenceHistogram,
    edgeMm: entry.metrics.edgeLengthMm, angles: entry.metrics.angles, dihedral: entry.metrics.dihedralDeg,
  }));
  console.log(JSON.stringify({ pose: entry.pose, uv: entry.uv, skin: entry.skin, gltf: entry.gltf }));
  const mb = entry.mainBodyMetrics;
  console.log('[main body]', JSON.stringify({
    verts: mb.usedWeldedVertices, tris: mb.triangles, quads: mb.quadCount,
    quadGraphValence4: mb.quadGraphValence4Fraction, quadIrregularEdges: mb.quadGraphIrregularEdges,
    boundaryEdges: mb.boundaryEdges, nonManifoldEdges: mb.nonManifoldEdges, components: mb.connectedComponents,
    euler: mb.eulerCharacteristic, genusIfClosed: mb.genusIfClosed,
    valence: mb.valence, quadValHist: mb.quadGraphValenceHistogram,
    edgeMm: mb.edgeLengthMm, angles: mb.angles, dihedral: mb.dihedralDeg, skippedTris: mb.skippedTriangles,
  }));
}

// Cross-file topology identity (index buffer equality).
if (report.files.length > 1) {
  const glbs = files.map((f) => readGlb(f));
  const same = glbs.every((g) => g.indices.length === glbs[0].indices.length && g.indices.every((v, i) => v === glbs[0].indices[i]));
  const sameCount = glbs.every((g) => g.vertexCount === glbs[0].vertexCount);
  report.sharedTopology = { sameIndexBuffer: same, sameVertexCount: sameCount };
  console.log('\nsharedTopology:', JSON.stringify(report.sharedTopology));
}

fs.mkdirSync(path.dirname(path.resolve(repoDir, outFile)), { recursive: true });
fs.writeFileSync(path.resolve(repoDir, outFile), JSON.stringify(report, null, 1));
console.log('\nwrote', outFile);
