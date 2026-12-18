/*
 * Offline lab for the skin topology fit.
 *
 * Caches the procedural skin target (Surface Nets mesh + sampled SDF grid + joints)
 * per body preset, then runs the requested fit stage and writes mesh JSON + metrics:
 *   - target:  raw Surface Nets target surface (pre-fit)
 *   - initial: template after reference-state blend + skeletal LBS only
 *   - current: production fitSkinTopologyTemplate (or `--fit '<json>'` overrides)
 *
 * Usage:
 *   bun tools/skin-topology/fitLab.ts --presets "1,1;0,0;2,2" [--stages target,initial,current]
 *       [--out .playwright-cli/skin-topology/lab] [--fit '{"iterations":12}'] [--tag name] [--rebuild]
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildProportionalAnatomy } from '../../src/anatomy/index';
import { buildEnvelopedSkinSurface } from '../../src/anatomy/skinEnvelope';
import {
  fitSkinTopologyTemplate,
  type SkinFitJoints,
  type SkinTopologyFitOptions,
} from '../../src/anatomy/skinTopologyFit';
import { computeMeshMetrics, summarizeMetrics } from './meshTopology.mjs';

const repoDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
let presets: [number, number][] = [[1, 1]];
let stages = ['target', 'initial', 'current'];
let outDir = '.playwright-cli/skin-topology/lab';
let fitOverride: SkinTopologyFitOptions | null = null;
let tag = '';
let rebuild = false;
let saveMeshes = true;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--presets') presets = args[++i].split(';').map((s) => s.split(',').map(Number) as [number, number]);
  else if (args[i] === '--stages') stages = args[++i].split(',');
  else if (args[i] === '--out') outDir = args[++i];
  else if (args[i] === '--fit') fitOverride = JSON.parse(args[++i]);
  else if (args[i] === '--tag') tag = args[++i];
  else if (args[i] === '--rebuild') rebuild = true;
  else if (args[i] === '--nosave') saveMeshes = false;
}
const absOut = path.resolve(repoDir, outDir);
fs.mkdirSync(path.join(absOut, 'meshes'), { recursive: true });

interface CacheMeta {
  fat: number;
  muscle: number;
  joints: SkinFitJoints;
  nx: number;
  ny: number;
  nz: number;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  targetVerts: number;
  targetTris: number;
}

function loadOrBuildCache(fat: number, muscle: number) {
  const dir = path.join(absOut, `cache_f${Math.round(fat * 100)}_m${Math.round(muscle * 100)}`);
  const metaPath = path.join(dir, 'meta.json');
  if (!rebuild && fs.existsSync(metaPath)) {
    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8')) as CacheMeta;
    const readF = (f: string) => {
      const b = fs.readFileSync(path.join(dir, f));
      return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    };
    const readU = (f: string) => {
      const b = fs.readFileSync(path.join(dir, f));
      return new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    };
    return {
      targetPositions: readF('target_pos.f32'),
      targetIndices: readU('target_idx.u32'),
      field: readF('field.f32'),
      meta,
    };
  }
  fs.mkdirSync(dir, { recursive: true });
  const t0 = performance.now();
  const prop = buildProportionalAnatomy(fat, muscle, 1.0, 0.85);
  const surface = buildEnvelopedSkinSurface(prop.skinBranches, prop.muscles, prop.joints, {
    bodyFat: fat,
    fatRounding: 0.85,
    muscleMass: muscle,
    bones: prop.bones,
    debugTargetMesh: true,
  });
  const jMap = new Map(prop.joints.map((j) => [j.id, j.position] as const));
  const j = (name: string, fallback: [number, number, number]) => [...(jMap.get(name) ?? fallback)] as [number, number, number];
  const joints: SkinFitJoints = {
    neckBase: j('neckBase', [0, 1.448, -0.028]),
    neckCut: j('neckCut', [0, 1.508, -0.012]),
    thorax: j('thorax', [0, 1.288, -0.068]),
    pelvis: j('pelvis', [0, 0.927, -0.056]),
    shoulderL: j('shoulderL', [0.176, 1.364, -0.024]),
    shoulderR: j('shoulderR', [-0.176, 1.364, -0.024]),
    elbowL: j('elbowL', [0.252, 1.088, -0.032]),
    elbowR: j('elbowR', [-0.252, 1.088, -0.032]),
    wristL: j('wristCutL', [0.304, 0.848, 0.014]),
    wristR: j('wristCutR', [-0.304, 0.848, 0.014]),
    hipL: j('hipL', [0.094, 0.868, -0.008]),
    hipR: j('hipR', [-0.094, 0.868, -0.008]),
    kneeL: j('kneeL', [0.084, 0.468, -0.012]),
    kneeR: j('kneeR', [-0.084, 0.468, -0.012]),
    ankleL: j('ankleCutL', [0.082, 0.086, -0.024]),
    ankleR: j('ankleCutR', [-0.082, 0.086, -0.024]),
  };
  if (!surface.targetMesh) throw new Error('debugTargetMesh missing');
  const { positions, indices } = surface.targetMesh;
  // Sample SDF grid used by the fit: reconstruct from the returned field metadata.
  const grid = (surface as unknown as { targetGrid?: { field: Float32Array; nx: number; ny: number; nz: number; boundsMin: [number, number, number]; boundsMax: [number, number, number] } }).targetGrid;
  if (!grid) throw new Error('targetGrid missing (add to skinEnvelope debug capture)');
  const meta: CacheMeta = {
    fat,
    muscle,
    joints,
    nx: grid.nx,
    ny: grid.ny,
    nz: grid.nz,
    boundsMin: grid.boundsMin,
    boundsMax: grid.boundsMax,
    targetVerts: positions.length / 3,
    targetTris: indices.length / 3,
  };
  fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta));
  fs.writeFileSync(path.join(dir, 'target_pos.f32'), Buffer.from(positions.buffer, positions.byteOffset, positions.byteLength));
  fs.writeFileSync(path.join(dir, 'target_idx.u32'), Buffer.from(indices.buffer, indices.byteOffset, indices.byteLength));
  fs.writeFileSync(path.join(dir, 'field.f32'), Buffer.from(grid.field.buffer, grid.field.byteOffset, grid.field.byteLength));
  console.log(`cached f${fat}/m${muscle} in ${Math.round(performance.now() - t0)} ms: target ${meta.targetVerts}v/${meta.targetTris}t, grid ${grid.nx}x${grid.ny}x${grid.nz}`);
  return {
    targetPositions: new Float32Array(positions),
    targetIndices: new Uint32Array(indices),
    field: new Float32Array(grid.field),
    meta,
  };
}

function report(label: string, positions: Float32Array | number[], indices: Uint32Array | number[], save: boolean, extra: Record<string, unknown> = {}) {
  const pos = positions instanceof Float32Array ? positions : Float32Array.from(positions);
  const idx = indices instanceof Uint32Array ? indices : Uint32Array.from(indices);
  const m = computeMeshMetrics(pos, idx);
  const summary = summarizeMetrics(label, m, extra) as any;
  const e = summary.edgeLengthMm, a = summary.angles, d = summary.dihedralDeg, q = summary.quadQuality;
  console.log(
    `${label.padEnd(30)} v=${summary.vertices} t=${summary.triangles} edge mean/p95/max=${e.mean}/${e.p95}/${e.max} cv=${e.cv} ` +
      `minAng med/p05=${a.minAngleDegMedian}/${a.minAngleDegP05} <15=${(a.fractionUnder15Deg * 100).toFixed(1)}% >120=${(a.fractionOver120Deg * 100).toFixed(1)}% ` +
      `dih p95/>30=${d.p95}/${(d.fractionOver30Deg * 100).toFixed(1)}% q4=${(summary.quadGraphValence4Fraction * 100).toFixed(1)}% ` +
      `quad minCorner med/p05=${q.minCornerDegMedian}/${q.minCornerDegP05} sharp<45=${(q.fractionMinCornerUnder45Deg * 100).toFixed(1)}% skew med/p90=${q.edgeSkewMedian}/${q.edgeSkewP90}`,
  );
  if (save && saveMeshes) {
    fs.writeFileSync(
      path.join(absOut, 'meshes', `${label}.json`),
      JSON.stringify({ label, positions: Array.from(pos), indices: Array.from(idx), summary }),
    );
  }
  return summary;
}

for (const [fat, muscle] of presets) {
  const { targetPositions, targetIndices, field, meta } = loadOrBuildCache(fat, muscle);
  const sdfGrid = { field, nx: meta.nx, ny: meta.ny, nz: meta.nz, boundsMin: meta.boundsMin, boundsMax: meta.boundsMax };
  const base = `f${Math.round(fat * 100)}_m${Math.round(muscle * 100)}${tag ? '_' + tag : ''}`;
  for (const stage of stages) {
    if (stage === 'target') {
      report(`${base}_target`, targetPositions, targetIndices, true);
    } else if (stage === 'initial') {
      const r = fitSkinTopologyTemplate(targetPositions, fat, muscle, sdfGrid, meta.joints, { iterations: 0, relaxPasses: 0 });
      report(`${base}_initial`, r.positions, r.indices, true);
    } else if (stage === 'current') {
      const r = fitOverride
        ? fitSkinTopologyTemplate(targetPositions, fat, muscle, sdfGrid, meta.joints, { targetIndices, ...fitOverride })
        : fitSkinTopologyTemplate(targetPositions, fat, muscle, sdfGrid, meta.joints, { targetIndices });
      report(`${base}_current`, r.positions, r.indices, true);
    } else {
      throw new Error('unknown stage ' + stage);
    }
  }
}
