#!/usr/bin/env node
/*
 * Prints topology + quad-quality metrics for one or more mesh JSON dumps
 * ({positions:[...], indices:[...]}) — e.g. files written by fitLab.ts under
 * .playwright-cli/skin-topology/lab/meshes/. Built into meshTopology.mjs so ad-hoc
 * metric scripts are not needed.
 *
 * Usage: node tools/skin-topology/meshMetrics.mjs <mesh.json> [...more]
 */
import fs from 'node:fs';
import path from 'node:path';
import { computeMeshMetrics, summarizeMetrics } from './meshTopology.mjs';

const files = process.argv.slice(2);
if (!files.length) {
  console.error('usage: node tools/skin-topology/meshMetrics.mjs <mesh.json> [...]');
  process.exit(2);
}
for (const f of files) {
  const d = JSON.parse(fs.readFileSync(f, 'utf8'));
  const pos = Float32Array.from(d.positions);
  const idx = Uint32Array.from(d.indices);
  const m = computeMeshMetrics(pos, idx);
  const s = summarizeMetrics(d.label || path.basename(f), m);
  const q = s.quadQuality;
  console.log(
    `${s.label.padEnd(42)} v=${s.vertices} q=${s.quadCount} edge=${s.edgeLengthMm.mean}/${s.edgeLengthMm.p95}/${s.edgeLengthMm.max}mm ` +
      `tri<15=${(s.angles.fractionUnder15Deg * 100).toFixed(1)}% >120=${(s.angles.fractionOver120Deg * 100).toFixed(1)}% dih95=${s.dihedralDeg.p95}° ` +
      `| quadMinCorner p05/med=${q.minCornerDegP05}/${q.minCornerDegMedian}° sharp<45=${(q.fractionMinCornerUnder45Deg * 100).toFixed(1)}% ` +
      `skew med/p90=${q.edgeSkewMedian}/${q.edgeSkewP90}`,
  );
}
