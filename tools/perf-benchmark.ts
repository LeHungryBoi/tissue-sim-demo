#!/usr/bin/env tsx
/**
 * Deterministic CPU performance benchmark for anatomy build & per-frame simulation.
 * Mirrors buildAnatomySnapshot() and stepAnatomyViewportFrame() stage by stage.
 *
 * Usage:
 *   npx tsx tools/perf-benchmark.ts [options]
 *   npm run bench -- --presets all --solver both --frames 50
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  buildProportionalAnatomy,
  computeEffectiveVoxelPitch,
} from '../src/anatomy/anatomyBuilder';
import { calculateBodyWeightFromGeometry } from '../src/anatomy/bodyWeight';
import { buildUnifiedFasciaMesh, deformFasciaMesh } from '../src/anatomy/fascia';
import {
  createLegacyFatSimBuffers,
  DEFAULT_LEGACY_FAT_PHYSICS,
  stepLegacyFatSimulation,
} from '../src/anatomy/legacySoftBody';
import { buildMuscleMeshData } from '../src/anatomy/muscleGeometry';
import {
  createMuscleSimBuffers,
  deformMuscleMeshData,
  prepareMuscleBoneDualQuats,
  stepMuscleSimulation,
} from '../src/anatomy/musclePhysics';
import { createOsteologyProxies } from '../src/anatomy/osteologySdf';
import { createRunRigCache, evaluateRunPose } from '../src/anatomy/runCycle';
import { buildEnvelopedSkinSurface } from '../src/anatomy/skinEnvelope';
import { buildUnifiedHumanSkinMesh } from '../src/anatomy/skinMesh';
import { computeSkinToFatCoupling } from '../src/anatomy/skinStretchCoupling';
import {
  createFatSimBuffers,
  createSelfCollisionContext,
  DEFAULT_FAT_PHYSICS,
  deformSkinMesh,
  stepFatSimulation,
  updateSelfCollisionContext,
} from '../src/anatomy/softBody';
import { generateFatVoxels } from '../src/anatomy/voxelizer';

interface PresetDef {
  name: string;
  bodyFat: number;
  muscleMass: number;
  skeletonScale: number;
  fatRounding: number;
}

const BUILTIN_PRESETS: PresetDef[] = [
  { name: 'lean_10_10', bodyFat: 0.1, muscleMass: 0.1, skeletonScale: 1.0, fatRounding: 0.85 },
  { name: 'zero_0_0', bodyFat: 0.0, muscleMass: 0.0, skeletonScale: 1.0, fatRounding: 0.85 },
  { name: 'avg_100_100', bodyFat: 1.0, muscleMass: 1.0, skeletonScale: 1.0, fatRounding: 0.85 },
  { name: 'heavy_150_180', bodyFat: 1.5, muscleMass: 1.8, skeletonScale: 1.0, fatRounding: 0.85 },
  { name: 'highfat_190_80', bodyFat: 1.9, muscleMass: 0.8, skeletonScale: 1.0, fatRounding: 0.85 },
];

const DEFAULT_PRESET_NAMES = ['lean_10_10', 'avg_100_100', 'highfat_190_80'];

interface StageStats {
  meanMs: number;
  p50Ms: number;
  p95Ms: number;
  maxMs: number;
}

interface CliOptions {
  presets: PresetDef[];
  warmup: number;
  frames: number;
  solver: 'xpbd' | 'legacy' | 'both';
  voxelPitch: number;
  json: boolean;
  out: string | null;
  help: boolean;
}

function parseArgs(argv: string[]): CliOptions {
  let presetFilter: string[] | null = null;
  let customFat: number | null = null;
  let customMuscle: number | null = null;
  let customName = 'custom';
  let warmup = 10;
  let frames = 40;
  let solver: 'xpbd' | 'legacy' | 'both' = 'xpbd';
  let voxelPitch = 0.02;
  let json = false;
  let out: string | null = null;
  let help = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    switch (a) {
      case '-h':
      case '--help':
        help = true;
        break;
      case '--presets': {
        const val = next();
        presetFilter =
          val === 'all'
            ? BUILTIN_PRESETS.map((p) => p.name)
            : val === 'default'
              ? DEFAULT_PRESET_NAMES
              : val.split(',').map((s) => s.trim()).filter(Boolean);
        break;
      }
      case '--fat':
        customFat = Number(next());
        break;
      case '--muscle':
        customMuscle = Number(next());
        break;
      case '--name':
        customName = next();
        break;
      case '--warmup':
        warmup = Math.max(0, Math.floor(Number(next())));
        break;
      case '--frames':
        frames = Math.max(1, Math.floor(Number(next())));
        break;
      case '--solver': {
        const s = next();
        if (s !== 'xpbd' && s !== 'legacy' && s !== 'both') {
          throw new Error(`Invalid --solver: ${s} (expected xpbd|legacy|both)`);
        }
        solver = s;
        break;
      }
      case '--pitch':
        voxelPitch = Number(next());
        break;
      case '--json':
        json = true;
        break;
      case '--out':
        out = next();
        break;
      default:
        throw new Error(`Unknown flag: ${a}`);
    }
  }

  let presets: PresetDef[];
  if (customFat !== null || customMuscle !== null) {
    presets = [
      {
        name: customName,
        bodyFat: customFat ?? 0.1,
        muscleMass: customMuscle ?? 0.1,
        skeletonScale: 1.0,
        fatRounding: 0.85,
      },
    ];
  } else {
    const names = presetFilter ?? DEFAULT_PRESET_NAMES;
    presets = names.map((n) => {
      const found = BUILTIN_PRESETS.find((p) => p.name === n);
      if (!found) {
        throw new Error(
          `Unknown preset "${n}". Available: ${BUILTIN_PRESETS.map((p) => p.name).join(', ')}`,
        );
      }
      return found;
    });
  }

  return { presets, warmup, frames, solver, voxelPitch, json, out, help };
}

function round(v: number, digits = 2): number {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

function summarize(samples: number[]): StageStats {
  const sorted = [...samples].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, x) => acc + x, 0);
  const pick = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))];
  return {
    meanMs: round(sum / sorted.length, 3),
    p50Ms: round(pick(0.5), 3),
    p95Ms: round(pick(0.95), 3),
    maxMs: round(sorted[sorted.length - 1], 3),
  };
}

function benchPreset(preset: PresetDef, opts: CliOptions) {
  const effectivePitch = computeEffectiveVoxelPitch(
    opts.voxelPitch,
    preset.bodyFat,
    preset.muscleMass,
  );

  // --- 1. Static Build Pipeline ---
  const t0 = performance.now();
  const rig = buildProportionalAnatomy(
    preset.bodyFat,
    preset.muscleMass,
    preset.skeletonScale,
    preset.fatRounding,
  );
  const tProp = performance.now();

  const envelopedSkin = buildEnvelopedSkinSurface(rig.skinBranches, rig.muscles, rig.joints, {
    bodyFat: preset.bodyFat,
    fatRounding: preset.fatRounding,
    muscleMass: preset.muscleMass,
    bones: rig.bones,
  });
  const tEnv = performance.now();

  const voxelRes = generateFatVoxels(
    rig.skinBranches,
    rig.muscles,
    rig.joints,
    rig.bones,
    effectivePitch,
    undefined,
    { bodyFat: preset.bodyFat, muscleMass: preset.muscleMass, precomputedSkin: envelopedSkin },
  );
  const tVox = performance.now();

  const unifiedSkin = buildUnifiedHumanSkinMesh(
    rig.skinBranches,
    rig.muscles,
    rig.joints,
    rig.bones,
    voxelRes.voxels,
    {
      bodyFat: preset.bodyFat,
      fatRounding: preset.fatRounding,
      muscleMass: preset.muscleMass,
      precomputedSkin: envelopedSkin,
    },
  );
  const tSkin = performance.now();

  const unifiedFascia = buildUnifiedFasciaMesh(
    rig.muscles,
    rig.skinBranches,
    rig.joints,
    rig.bones,
    voxelRes.voxels,
    {
      bodyFat: preset.bodyFat,
      muscleMass: preset.muscleMass,
      precomputedSkin: envelopedSkin,
    },
  );
  const tFascia = performance.now();

  const bodyWeight = calculateBodyWeightFromGeometry({
    bodyFat: preset.bodyFat,
    muscleMass: preset.muscleMass,
    muscles: rig.muscles,
    voxels: voxelRes.voxels,
    voxelPitch: effectivePitch,
    joints: rig.joints,
    bones: rig.bones,
  });
  const tWeight = performance.now();

  // Viewport uses (14, 10) segments per muscle (src/scene/viewportLayerSync.ts)
  const muscleEntries = rig.muscles.map((m) => {
    const restData = buildMuscleMeshData(m, 14, 10);
    return {
      restData,
      posBuffer: new Float32Array(restData.positions.length),
      normBuffer: new Float32Array(restData.normals.length),
    };
  });
  const tMusMesh = performance.now();

  const rigCache = createRunRigCache(rig.joints, rig.bones);
  const osteoProxies = createOsteologyProxies(rig.joints);
  const selfCollision = createSelfCollisionContext();
  const muscleSim = createMuscleSimBuffers(rig.muscles, rig.bones);
  const fatSim = createFatSimBuffers(voxelRes.voxels, rig.bones);
  const legacyFatSim =
    opts.solver === 'legacy' || opts.solver === 'both'
      ? createLegacyFatSimBuffers(voxelRes.voxels)
      : null;
  const boneIndexById = new Map<string, number>();
  rig.bones.forEach((b, i) => boneIndexById.set(b.id, i));
  const tBuf = performance.now();

  const buildMs = {
    proportional: round(tProp - t0),
    envelopedSkin: round(tEnv - tProp),
    voxels: round(tVox - tEnv),
    unifiedSkin: round(tSkin - tVox),
    unifiedFascia: round(tFascia - tSkin),
    bodyWeight: round(tWeight - tFascia),
    muscleMeshes: round(tMusMesh - tWeight),
    simBuffers: round(tBuf - tMusMesh),
    snapshotTotal: round(tWeight - t0),
    fullInitTotal: round(tBuf - t0),
  };

  const muscleVerts = muscleEntries.reduce((s, e) => s + e.restData.positions.length / 3, 0);
  const geometry = {
    effectivePitch: round(effectivePitch, 4),
    voxels: voxelRes.voxels.length,
    muscles: rig.muscles.length,
    muscleVerts,
    skinVerts: unifiedSkin.restPositions.length / 3,
    skinTris: unifiedSkin.indices.length / 3,
    fasciaVerts: unifiedFascia.restPositions.length / 3,
    fasciaTris: unifiedFascia.indices.length / 3,
    bodyWeightKg: round(bodyWeight.totalBodyWeightKg, 1),
  };

  // --- 2. Per-Frame CPU Simulation Pipeline ---
  const skinPos = new Float32Array(unifiedSkin.restPositions.length);
  const skinNorm = new Float32Array(unifiedSkin.restPositions.length);
  const fasciaPos = new Float32Array(unifiedFascia.restPositions.length);
  const fasciaNorm = new Float32Array(unifiedFascia.restPositions.length);

  const runSolverBench = (mode: 'xpbd' | 'legacy') => {
    const dt = 1 / 60;
    const totalIters = opts.warmup + opts.frames;
    const stageSamples = {
      pose: [] as number[],
      selfCollision: [] as number[],
      muscleSim: [] as number[],
      skinToFat: [] as number[],
      fatSolver: [] as number[],
      deformSkin: [] as number[],
      deformFascia: [] as number[],
      deformMuscles: [] as number[],
      totalNoFascia: [] as number[],
      totalAllLayers: [] as number[],
    };

    let runPhase = 0;
    for (let it = 0; it < totalIters; it++) {
      runPhase += dt * 8.8;
      const f0 = performance.now();
      const pose = evaluateRunPose(rigCache, runPhase, true);
      const fPose = performance.now();

      updateSelfCollisionContext(
        selfCollision,
        pose.jointPositions,
        preset.bodyFat,
        preset.muscleMass,
      );
      const fSelf = performance.now();

      stepMuscleSimulation(
        muscleSim,
        rig.muscles,
        rig.joints,
        rig.bones,
        pose.boneSkinMatrices,
        osteoProxies,
        dt,
        1.0,
        true,
        null,
      );
      const fMusSim = performance.now();

      if (mode === 'xpbd') {
        computeSkinToFatCoupling(unifiedSkin, pose.boneSkinMatrices, fatSim, true);
      }
      const fCouple = performance.now();

      if (mode === 'xpbd') {
        stepFatSimulation(
          fatSim,
          voxelRes.voxels,
          pose.boneSkinMatrices,
          pose.boneCenters,
          dt,
          1.0,
          true,
          DEFAULT_FAT_PHYSICS,
          null,
          muscleSim,
          selfCollision,
        );
      } else {
        stepLegacyFatSimulation(
          legacyFatSim!,
          voxelRes.voxels,
          pose.boneSkinMatrices,
          pose.boneCenters,
          dt,
          1.0,
          true,
          DEFAULT_LEGACY_FAT_PHYSICS,
          null,
        );
      }
      const fFat = performance.now();

      const dispBuf = mode === 'xpbd' ? fatSim.skinDisp : legacyFatSim!.voxelDisp;
      deformSkinMesh(
        unifiedSkin,
        pose.boneSkinMatrices,
        dispBuf,
        skinPos,
        skinNorm,
        true,
        selfCollision,
      );
      const fSkin = performance.now();

      deformFasciaMesh(
        unifiedFascia,
        pose.boneSkinMatrices,
        muscleSim,
        dispBuf,
        fasciaPos,
        fasciaNorm,
        true,
        selfCollision,
      );
      const fFascia = performance.now();

      prepareMuscleBoneDualQuats(pose.boneSkinMatrices);
      for (let i = 0; i < rig.muscles.length; i++) {
        const entry = muscleEntries[i];
        deformMuscleMeshData(
          entry.restData,
          i,
          rig.muscles[i],
          boneIndexById,
          pose.boneSkinMatrices,
          muscleSim,
          entry.posBuffer,
          entry.normBuffer,
          true,
          true,
        );
      }
      const fMusDef = performance.now();

      if (it >= opts.warmup) {
        const dPose = fPose - f0;
        const dSelf = fSelf - fPose;
        const dMusSim = fMusSim - fSelf;
        const dCouple = fCouple - fMusSim;
        const dFat = fFat - fCouple;
        const dSkin = fSkin - fFat;
        const dFascia = fFascia - fSkin;
        const dMusDef = fMusDef - fFascia;
        const all = fMusDef - f0;
        stageSamples.pose.push(dPose);
        stageSamples.selfCollision.push(dSelf);
        stageSamples.muscleSim.push(dMusSim);
        stageSamples.skinToFat.push(dCouple);
        stageSamples.fatSolver.push(dFat);
        stageSamples.deformSkin.push(dSkin);
        stageSamples.deformFascia.push(dFascia);
        stageSamples.deformMuscles.push(dMusDef);
        stageSamples.totalNoFascia.push(all - dFascia);
        stageSamples.totalAllLayers.push(all);
      }
    }

    const stats = Object.fromEntries(
      Object.entries(stageSamples).map(([k, v]) => [k, summarize(v)]),
    ) as Record<keyof typeof stageSamples, StageStats>;

    const cpuFpsAll = stats.totalAllLayers.meanMs > 0 ? round(1000 / stats.totalAllLayers.meanMs, 1) : 0;
    const cpuFpsNoFascia = stats.totalNoFascia.meanMs > 0 ? round(1000 / stats.totalNoFascia.meanMs, 1) : 0;
    const budget60Pct = round((stats.totalAllLayers.meanMs / 16.667) * 100, 1);

    return { cpuFpsNoFascia, cpuFpsAll, budget60Pct, stages: stats };
  };

  const frame: Record<string, ReturnType<typeof runSolverBench>> = {};
  if (opts.solver === 'xpbd' || opts.solver === 'both') frame.xpbd = runSolverBench('xpbd');
  if (opts.solver === 'legacy' || opts.solver === 'both') frame.legacy = runSolverBench('legacy');

  const mem = process.memoryUsage();
  return {
    preset,
    geometry,
    buildMs,
    frame,
    memoryMb: {
      heapUsed: round(mem.heapUsed / 1048576, 1),
      rss: round(mem.rss / 1048576, 1),
    },
  };
}

function printHumanTable(results: ReturnType<typeof benchPreset>[], opts: CliOptions) {
  console.log(
    `\nTissue Sim CPU Benchmark  (node ${process.version}, warmup=${opts.warmup}, frames=${opts.frames}, dt=16.67ms)\n`,
  );
  for (const r of results) {
    const g = r.geometry;
    const b = r.buildMs;
    console.log(
      `=== ${r.preset.name} (fat=${Math.round(r.preset.bodyFat * 100)}%, muscle=${Math.round(r.preset.muscleMass * 100)}%, ${g.bodyWeightKg}kg) ===`,
    );
    console.log(
      `Geometry : ${g.voxels} voxels (pitch ${g.effectivePitch}m) | skin ${g.skinVerts}v/${g.skinTris}t | fascia ${g.fasciaVerts}v | muscles ${g.muscles} (${g.muscleVerts}v)`,
    );
    console.log(
      `Build ms : snapshot=${b.snapshotTotal}ms (fullInit=${b.fullInitTotal}ms)  ` +
        `[prop=${b.proportional}, env=${b.envelopedSkin}, vox=${b.voxels}, skin=${b.unifiedSkin}, fascia=${b.unifiedFascia}, weight=${b.bodyWeight}, musMesh=${b.muscleMeshes}, bufs=${b.simBuffers}]`,
    );
    for (const [solver, f] of Object.entries(r.frame)) {
      const s = f.stages;
      console.log(
        `Frame [${solver}] : all=${s.totalAllLayers.meanMs}ms (p95 ${s.totalAllLayers.p95Ms}ms, ${f.cpuFpsAll} FPS, ${f.budget60Pct}% of 60fps) | ` +
          `noFascia=${s.totalNoFascia.meanMs}ms (${f.cpuFpsNoFascia} FPS)`,
      );
      console.log(
        `  stages mean : pose=${s.pose.meanMs} | selfCol=${s.selfCollision.meanMs} | musSim=${s.muscleSim.meanMs} | ` +
          `skinToFat=${s.skinToFat.meanMs} | fat=${s.fatSolver.meanMs} | skin=${s.deformSkin.meanMs} | ` +
          `fascia=${s.deformFascia.meanMs} | musDef=${s.deformMuscles.meanMs} ms`,
      );
    }
    console.log(`Memory   : heapUsed=${r.memoryMb.heapUsed}MB  rss=${r.memoryMb.rss}MB\n`);
  }
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(`Usage: npx tsx tools/perf-benchmark.ts [options]
  --presets default|all|<list>  Presets: ${BUILTIN_PRESETS.map((p) => p.name).join(', ')}
  --fat <0..2>                  Run a single custom bodyFat value
  --muscle <0..2>               Run a single custom muscleMass value
  --name <label>                Label for custom preset
  --solver xpbd|legacy|both     Fat solver to benchmark (default: xpbd)
  --warmup <n>                  Warmup frames before measuring (default: 10)
  --frames <n>                  Measured frames per solver (default: 40)
  --pitch <m>                   Base voxel pitch (default: 0.02)
  --json                        Output JSON to stdout
  --out <path>                  Save JSON report to file`);
    return;
  }

  const results = opts.presets.map((p) => benchPreset(p, opts));
  const payload = {
    timestamp: new Date().toISOString(),
    node: process.version,
    platform: `${process.platform}/${process.arch}`,
    config: {
      warmup: opts.warmup,
      frames: opts.frames,
      solver: opts.solver,
      baseVoxelPitch: opts.voxelPitch,
    },
    results,
  };

  if (opts.out) {
    const outPath = resolve(opts.out);
    mkdirSync(dirname(outPath), { recursive: true });
    writeFileSync(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf8');
  }

  if (opts.json) {
    console.log(JSON.stringify(payload, null, 2));
  } else {
    printHumanTable(results, opts);
  }
}

main();
