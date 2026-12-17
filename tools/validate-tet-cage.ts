#!/usr/bin/env tsx
/**
 * 离线校验脂肪晶格双层壳四面体笼（tetCage）。
 *
 * 用法：
 *   bun tools/validate-tet-cage.ts                       # 三个体型，表格
 *   bun tools/validate-tet-cage.ts --presets all
 *   bun tools/validate-tet-cage.ts --isolated drop       # 孤立体素改为剔除
 *   bun tools/validate-tet-cage.ts --scheme shell-only   # 只做壳层，不带内部体
 *   bun tools/validate-tet-cage.ts --json --out /tmp/cage.json
 *
 * 退出码：0 = 全部预设 unreferenced=0 / inverted=0 / degenerate=0；1 = 有预设不达标。
 */
import { writeFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { mkdirSync, readFileSync } from 'node:fs';
import { buildProportionalAnatomy, computeEffectiveVoxelPitch } from '../src/anatomy/anatomyBuilder';
import { buildEnvelopedSkinSurface } from '../src/anatomy/skinEnvelope';
import { generateFatVoxels } from '../src/anatomy/voxelizer';
import { canConnectFatVoxels, buildFatConstraintTopology } from '../src/anatomy/softBodyTopology';
import { createFatSimBuffers } from '../src/anatomy/softBody';
import { planAnchorSpawn, verifyAnchorSpawn } from '../src/anatomy/anchorSpawn';
import { buildTetCage } from '../src/anatomy/tetCage';
import { calibrateCage, validateCage } from '../src/anatomy/tetCageValidate';
import type { FatVoxel, SkeletonBone } from '../src/anatomy/types';

interface PresetDef {
  name: string;
  bodyFat: number;
  muscleMass: number;
}

const PRESETS: PresetDef[] = [
  { name: 'lean_10_10', bodyFat: 0.1, muscleMass: 0.1 },
  { name: 'avg_100_100', bodyFat: 1.0, muscleMass: 1.0 },
  { name: 'highfat_190_80', bodyFat: 1.9, muscleMass: 0.8 },
];

interface Cli {
  presets: PresetDef[];
  isolated: 'shard' | 'drop';
  scheme: 'double-shell' | 'shell-only';
  json: boolean;
  out: string | null;
  pitch: number;
  anchor: 'all' | 'connected';
  cacheDir: string | null;
}

function parseArgs(argv: string[]): Cli {
  const cli: Cli = {
    presets: PRESETS,
    isolated: 'shard',
    scheme: 'double-shell',
    json: false,
    out: null,
    // NaN = auto：与生产一致，按体型用 computeEffectiveVoxelPitch(0.02, ...) 求 pitch
    pitch: Number.NaN,
    anchor: 'all',
    cacheDir: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    switch (a) {
      case '--presets': {
        const v = next();
        if (v === 'all') cli.presets = PRESETS;
        else if (v === 'default') cli.presets = PRESETS;
        else {
          const names = v.split(',').map((s) => s.trim());
          cli.presets = names.map((n) => {
            const p = PRESETS.find((x) => x.name === n);
            if (!p) throw new Error(`Unknown preset: ${n}`);
            return p;
          });
        }
        break;
      }
      case '--isolated': {
        const v = next();
        if (v !== 'shard' && v !== 'drop') throw new Error(`Invalid --isolated: ${v}`);
        cli.isolated = v;
        break;
      }
      case '--scheme': {
        const v = next();
        if (v !== 'double-shell' && v !== 'shell-only') throw new Error(`Invalid --scheme: ${v}`);
        cli.scheme = v;
        break;
      }
      case '--pitch': {
        const v = next();
        cli.pitch = v === 'auto' ? Number.NaN : Number(v);
        break;
      }
      case '--anchor': {
        const v = next();
        if (v !== 'all' && v !== 'connected') throw new Error(`Invalid --anchor: ${v}`);
        cli.anchor = v;
        break;
      }
      case '--cache':
        cli.cacheDir = next();
        break;
      case '--json':
        cli.json = true;
        break;
      case '--out':
        cli.out = next();
        break;
      case '--help':
        console.log('see header of tools/validate-tet-cage.ts');
        process.exit(0);
        break;
      default:
        throw new Error(`Unknown argument: ${a}`);
    }
  }
  return cli;
}

function pad(s: string, n: number): string {
  return s.length >= n ? s : s + ' '.repeat(n - s.length);
}
function padL(s: string, n: number): string {
  return s.length >= n ? s : ' '.repeat(n - s.length) + s;
}
function sci(v: number): string {
  return v === 0 ? '0' : v.toExponential(2);
}

interface CachedPreset {
  version: number;
  preset: string;
  pitch: number;
  bones: SkeletonBone[];
  voxels: FatVoxel[];
}

/** 载入或构建（并存盘）某个预设的体素采样，跳过昂贵的解剖装配。 */
function loadOrBuildPreset(
  preset: PresetDef,
  pitch: number,
  cli: Cli,
): { voxels: FatVoxel[]; bones: SkeletonBone[]; cacheHit: boolean } {
  const file = cli.cacheDir ? `${cli.cacheDir}/${preset.name}__pitch${pitch.toFixed(5)}.json` : null;
  if (file) {
    mkdirSync(cli.cacheDir!, { recursive: true });
    try {
      const parsed = JSON.parse(readFileSync(file, 'utf8')) as CachedPreset;
      if (
        parsed.version === 1 &&
        Array.isArray(parsed.voxels) &&
        parsed.voxels.length > 0 &&
        Array.isArray(parsed.bones)
      ) {
        return { voxels: parsed.voxels, bones: parsed.bones, cacheHit: true };
      }
    } catch {
      // 缓存缺失或损坏 → 重建
    }
  }

  const rig = buildProportionalAnatomy(preset.bodyFat, preset.muscleMass, 1.0, 0.85);
  const env = buildEnvelopedSkinSurface(rig.skinBranches, rig.muscles, rig.joints, {
    bodyFat: preset.bodyFat,
    fatRounding: 0.85,
    muscleMass: preset.muscleMass,
    bones: rig.bones,
  });
  const voxelRes = generateFatVoxels(
    rig.skinBranches,
    rig.muscles,
    rig.joints,
    rig.bones,
    pitch,
    undefined,
    { bodyFat: preset.bodyFat, muscleMass: preset.muscleMass, precomputedSkin: env },
  );
  if (file) {
    const payload: CachedPreset = {
      version: 1,
      preset: preset.name,
      pitch,
      bones: rig.bones,
      voxels: voxelRes.voxels,
    };
    writeFileSync(file, JSON.stringify(payload));
  }
  return { voxels: voxelRes.voxels, bones: rig.bones as SkeletonBone[], cacheHit: false };
}

function sameInt32(a: Int32Array, b: Int32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function runPreset(preset: PresetDef, cli: Cli) {
  const t0 = performance.now();
  const pitch = Number.isFinite(cli.pitch)
    ? cli.pitch
    : computeEffectiveVoxelPitch(0.02, preset.bodyFat, preset.muscleMass);

  const { voxels, bones, cacheHit } = loadOrBuildPreset(preset, pitch, cli);
  const connect = (a: number, b: number) => canConnectFatVoxels(voxels[a], voxels[b], bones);

  // ---- P1-1 锚点抽取（纯函数；跑两遍验证确定性）----
  const spawn = planAnchorSpawn(voxels, { pitch, policy: cli.anchor, connect });
  const spawnAgain = planAnchorSpawn(voxels, { pitch, policy: cli.anchor, connect });
  const deterministic = sameInt32(spawn.keep, spawnAgain.keep) && sameInt32(spawn.remap, spawnAgain.remap);
  const spawnProblems = verifyAnchorSpawn(spawn);

  // 基线：现有 CUBE2 拓扑（用于对比 unreferenced 比例）
  const baselineTopo = buildFatConstraintTopology(voxels, bones);
  const baselineReferenced = new Set<number>();
  for (let i = 0; i < baselineTopo.tetrahedra.length; i++) baselineReferenced.add(baselineTopo.tetrahedra[i]);
  const baselineUnreferencedPct = +(((voxels.length - baselineReferenced.size) / voxels.length) * 100).toFixed(1);

  // ---- tetCage 使用同一份 keep，保证锚点与笼对齐 ----
  const cage = buildTetCage(voxels, {
    pitch,
    keep: cli.anchor === 'connected' ? spawn.keep : undefined,
    includeInterior: cli.scheme === 'double-shell',
    coverShell: true,
    isolatedPolicy: cli.isolated,
    connect,
  });

  const anchorVertices = cage.stats.vertexCount - cage.stats.ghostVertices;
  let aligned = anchorVertices === spawn.keep.length;
  if (aligned) {
    for (let i = 0; i < anchorVertices; i++) {
      if (cage.vertexVoxel[i] !== spawn.keep[i]) { aligned = false; break; }
    }
  }

  // 逆质量按 keep 重映射到笼顶点（ghost 记为 1，只影响梯度范数的相对比较）
  const fatSim = createFatSimBuffers(voxels, bones);
  const fullInvMass = fatSim.soa.invMass as Float32Array;
  const invMass = new Float32Array(cage.stats.vertexCount).fill(1);
  for (let i = 0; i < cage.stats.vertexCount; i++) {
    const vox = cage.vertexVoxel[i];
    if (vox >= 0) invMass[i] = fullInvMass[vox];
  }

  const validation = validateCage(cage, { invMass });
  const calibration = calibrateCage(cage, { invMass });
  const elapsed = +(performance.now() - t0).toFixed(0);

  return {
    preset: preset.name,
    pitch: +pitch.toFixed(5),
    voxels: voxels.length,
    cacheHit,
    baseline: {
      tets: baselineTopo.tetrahedra.length / 4,
      edges: baselineTopo.constraintEdges.length / 2,
      unreferencedPct: baselineUnreferencedPct,
    },
    anchor: {
      policy: cli.anchor,
      kept: spawn.keep.length,
      keptPct: spawn.stats.keptPct,
      droppedIsolated: spawn.dropped.isolated,
      droppedLowConnectivity: spawn.dropped.lowConnectivity,
      neighborHistogram: spawn.stats.neighborHistogram,
      planMs: spawn.stats.planMs,
      deterministic,
      problems: spawnProblems,
      alignedToCage: aligned,
    },
    cage: {
      vertices: cage.stats.vertexCount,
      ghostVertices: cage.stats.ghostVertices,
      tets: cage.stats.tetCount,
      familyCounts: cage.stats.familyCounts,
      droppedIsolated: cage.stats.droppedIsolated,
      buildMs: cage.stats.buildMs,
    },
    validation: {
      valid: validation.valid,
      counts: validation.counts,
      volumes: validation.volumes,
      minHeightRatio: +validation.minHeightRatio.toFixed(4),
      medianHeightRatio: +validation.medianHeightRatio.toFixed(4),
      boundaryTriangles: validation.boundaryTriangles,
      families: validation.families.map((f) => ({
        ...f,
        minVolume: +sci(f.minVolume),
        medianVolume: +sci(f.medianVolume),
        maxVolume: +sci(f.maxVolume),
        minHeightRatio: +f.minHeightRatio.toFixed(4),
        medianHeightRatio: +f.medianHeightRatio.toFixed(4),
        medianGradNorm: +sci(f.medianGradNorm),
      })),
    },
    calibration,
    totalMs: elapsed,
  };
}

function printTable(rows: ReturnType<typeof runPreset>[]): void {
  const header = [
    pad('preset', 15),
    pad('voxels', 8),
    pad('baseTets', 9),
    pad('baseUnref%', 11),
    pad('anchors', 8),
    pad('dropIso', 8),
    pad('cageVerts', 10),
    pad('ghosts', 7),
    pad('cageTets', 9),
    pad('interior', 9),
    pad('shell', 7),
    pad('shard', 7),
    pad('unref', 7),
    pad('inv', 5),
    pad('degen', 6),
    pad('align', 6),
    pad('valid', 6),
  ].join(' | ');
  console.log('');
  console.log(header);
  console.log('-'.repeat(header.length));
  for (const r of rows) {
    console.log(
      [
        pad(r.preset, 15),
        padL(String(r.voxels), 8),
        padL(String(r.baseline.tets), 9),
        padL(`${r.baseline.unreferencedPct}`, 11),
        padL(String(r.anchor.kept), 8),
        padL(String(r.anchor.droppedIsolated), 8),
        padL(String(r.cage.vertices), 10),
        padL(String(r.cage.ghostVertices), 7),
        padL(String(r.cage.tets), 9),
        padL(String(r.cage.familyCounts[0]), 9),
        padL(String(r.cage.familyCounts[1]), 7),
        padL(String(r.cage.familyCounts[2]), 7),
        padL(String(r.validation.counts.unreferenced), 7),
        padL(String(r.validation.counts.inverted), 5),
        padL(String(r.validation.counts.degenerate), 6),
        padL(r.anchor.alignedToCage ? 'ok' : 'MIS', 6),
        padL(r.validation.valid ? 'PASS' : 'FAIL', 6),
      ].join(' | '),
    );
  }

  console.log('\nP1-1 锚点抽取（planAnchorSpawn）');
  for (const r of rows) {
    const a = r.anchor;
    console.log(
      `  ${pad(r.preset, 15)} policy=${pad(a.policy, 9)} keep=${padL(String(a.kept), 6)} (${a.keptPct}%)  ` +
        `dropped iso/low=${a.droppedIsolated}/${a.droppedLowConnectivity}  ` +
        `neighbors=${a.neighborHistogram.join('/')}  ` +
        `deterministic=${a.deterministic ? 'yes' : 'NO'}  aligned=${a.alignedToCage ? 'yes' : 'NO'}  ` +
        `${a.planMs}ms${a.problems.length ? `  problems=${a.problems.length}` : ''}`,
    );
  }

  console.log('\n体积 / 形状 / 梯度范数（静止构型）');
  console.log(
    [
      pad('preset', 15),
      pad('family', 9),
      padL('count', 7),
      padL('minVol', 10),
      padL('medVol', 10),
      padL('maxVol', 10),
      padL('minH/L', 8),
      padL('medGrad', 10),
      padL('alphaScale', 11),
    ].join(' | '),
  );
  console.log('-'.repeat(112));
  for (const r of rows) {
    for (const f of r.validation.families) {
      if (f.count === 0) continue;
      console.log(
        [
          pad(r.preset, 15),
          pad(f.familyName, 9),
          padL(String(f.count), 7),
          padL(String(f.minVolume), 10),
          padL(String(f.medianVolume), 10),
          padL(String(f.maxVolume), 10),
          padL(f.minHeightRatio.toFixed(3), 8),
          padL(String(f.medianGradNorm), 10),
          padL(String(r.calibration.stiffFactorByFamily[f.family]), 11),
        ].join(' | '),
      );
    }
  }

  console.log('\n翻面防护标定建议');
  for (const r of rows) {
    const g = r.calibration.guard;
    console.log(
      `  ${pad(r.preset, 15)} minRest6V=${sci(g.minRestSixVolume)}  ` +
        `建议相对 J_min=${g.recommendedRelativeJMin}  ` +
        `建议绝对 eps=${sci(g.recommendedAbsoluteSixVolumeEps)}  ` +
        `最小/中位体积比=${g.minRestVolumeRatio.toFixed(3)}`,
    );
  }
}

function main(): void {
  const cli = parseArgs(process.argv.slice(2));
  const rows = cli.presets.map((p) => runPreset(p, cli));
  const allPass = rows.every(
    (r) =>
      r.validation.counts.unreferenced === 0 &&
      r.validation.counts.inverted === 0 &&
      r.validation.counts.degenerate === 0 &&
      r.anchor.deterministic &&
      r.anchor.alignedToCage &&
      r.anchor.problems.length === 0,
  );

  if (cli.json) {
    const payload = {
      generatedAt: new Date().toISOString(),
      isolated: cli.isolated,
      scheme: cli.scheme,
      anchor: cli.anchor,
      allPass,
      rows,
    };
    const text = JSON.stringify(payload, null, 2);
    if (cli.out) {
      writeFileSync(cli.out, text);
      console.log(`wrote ${cli.out}`);
    } else {
      console.log(text);
    }
  } else {
    printTable(rows);
    console.log(
      `\n结果：${allPass ? 'PASS' : 'FAIL'}（unreferenced=0 / inverted=0 / degenerate=0 / keep 对齐 / 确定性）`,
    );
    if (cli.out) {
      writeFileSync(cli.out, JSON.stringify({ allPass, rows }, null, 2));
      console.log(`wrote ${cli.out}`);
    }
  }
  process.exit(allPass ? 0 : 1);
}

main();
