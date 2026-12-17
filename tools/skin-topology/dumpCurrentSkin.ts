/*
 * Builds the current procedural skin mesh (main-editor default options) for several
 * body presets, writes mesh + binding dumps and topology metrics under
 * .playwright-cli/skin-topology/.
 *
 *   bun tools/skin-topology/dumpCurrentSkin.ts [--presets 0,0;1,1;2,2] [--out .playwright-cli/skin-topology]
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildAnatomySnapshot, buildProportionalAnatomy } from '../../src/anatomy/index';
import { computeMeshMetrics, summarizeMetrics } from './meshTopology.mjs';

const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
let outDir = '.playwright-cli/skin-topology';
let presets: [number, number][] = [[0, 0], [1, 1], [2, 2]];
let resolution: [number, number, number] | undefined;
let tag = '';
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out') outDir = args[++i];
  else if (args[i] === '--presets') {
    presets = args[++i].split(';').map((s) => s.split(',').map(Number) as [number, number]);
  } else if (args[i] === '--res') {
    const parts = args[++i].split(',').map(Number);
    resolution = [parts[0], parts[1], parts[2]];
    tag = '_dense';
  }
}
const absOut = path.resolve(repoDir, outDir);
fs.mkdirSync(absOut, { recursive: true });

const report: Record<string, unknown>[] = [];

for (const [fat, muscle] of presets) {
  const t0 = performance.now();
  const prop = buildProportionalAnatomy(fat, muscle, 1.0, 0.85);
  const snap = buildAnatomySnapshot({
    skinBranches: prop.skinBranches,
    muscles: prop.muscles,
    joints: prop.joints,
    bones: prop.bones,
    bodyFat: fat,
    muscleMass: muscle,
    fatRounding: 0.85,
    voxelPitch: 0.02,
    ...(resolution ? { skinOptions: { resolution, skinSamplesPerBranch: 64, muscleSamplesPerBranch: 14 } } : {}),
  });
  const buildMs = performance.now() - t0;
  const skin = snap.unifiedSkin;
  const pos = skin.restPositions;
  const idx = skin.indices;
  const metrics = computeMeshMetrics(pos, idx);

  // Skinning / zone binding statistics.
  const vCount = pos.length / 3;
  let maxBones = 0, sumBones = 0;
  const boneHist = new Map<number, number>();
  const zoneCounts = new Map<number, number>();
  for (let v = 0; v < vCount; v++) {
    let c = 0;
    for (let k = 0; k < 4; k++) if (skin.boneWeights[v * 4 + k] > 0.01) c++;
    if (c > maxBones) maxBones = c;
    sumBones += c;
    boneHist.set(c, (boneHist.get(c) ?? 0) + 1);
    const z = skin.skinZones[v];
    zoneCounts.set(z, (zoneCounts.get(z) ?? 0) + 1);
  }

  // Bounding box.
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount; v++) {
    const x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }

  const label = `current${tag}_fat${Math.round(fat * 100)}_muscle${Math.round(muscle * 100)}`;
  const summary: Record<string, any> = summarizeMetrics(label, metrics, {
    buildMs: Math.round(buildMs),
    bindings: {
      bonesPerVertexHistogram: Object.fromEntries(Array.from(boneHist.entries()).sort((a, b) => a[0] - b[0])),
      meanBonesPerVertex: Math.round((sumBones / vCount) * 100) / 100,
      maxBonesPerVertex: maxBones,
      zoneVertexCounts: Object.fromEntries(Array.from(zoneCounts.entries()).sort((a, b) => a[0] - b[0])),
      voxelBindingsPerVertex: 6,
    },
    bbox: {
      min: [minX, minY, minZ].map((n) => Math.round(n * 1000) / 1000),
      max: [maxX, maxY, maxZ].map((n) => Math.round(n * 1000) / 1000),
      size: [maxX - minX, maxY - minY, maxZ - minZ].map((n) => Math.round(n * 1000) / 1000),
    },
  });

  const dumpFile = path.join(absOut, `${label}.json`);
  fs.writeFileSync(
    dumpFile,
    JSON.stringify({
      label,
      fat,
      muscle,
      positions: Array.from(pos),
      indices: Array.from(idx),
      boneIndices: Array.from(skin.boneIndices),
      boneWeights: Array.from(skin.boneWeights),
      skinZones: Array.from(skin.skinZones),
      fatMobility: Array.from(skin.fatMobility),
      summary,
    }),
  );
  report.push(summary);
  console.log(`\n=== ${label} (build ${Math.round(buildMs)} ms) ===`);
  console.log(JSON.stringify({
    verts: summary.vertices, welded: summary.weldedVertices, dup: summary.duplicateVertices,
    tris: summary.triangles, quads: summary.quadCount, quadPairFraction: summary.quadPairFraction,
    quadGraphValence4: summary.quadGraphValence4Fraction, quadIrregularEdges: summary.quadGraphIrregularEdges,
    boundaryEdges: summary.boundaryEdges, nonManifoldEdges: summary.nonManifoldEdges,
    misoriented: summary.misorientedEdges, degenerate: summary.degenerateTriangles, zeroArea: summary.zeroAreaTriangles,
    components: summary.connectedComponents, euler: summary.eulerCharacteristic,
    valence: summary.valence, quadValHist: summary.quadGraphValenceHistogram,
    edgeMm: summary.edgeLengthMm, angles: summary.angles, dihedral: summary.dihedralDeg,
    bindings: summary.bindings, bbox: summary.bbox,
  }, null, 1));
}

fs.writeFileSync(path.join(absOut, 'current-skin-summary.json'), JSON.stringify(report, null, 1));
console.log('\nwrote', path.join(outDir, 'current-skin-summary.json'));
