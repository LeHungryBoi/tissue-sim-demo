#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import {
  ALL_SYSTEMS,
  ANATOMY_ROOT,
  computeMeshStats,
  decodeStructureMeshes,
  loadCatalogData,
  parseGLB,
  sliceMeshesAtY,
} from './glb-draco.mjs';
import { renderOrthographicViews } from './png-render.mjs';

const HIGHLIGHT_PALETTE = [
  [230, 88, 72],
  [76, 175, 224],
  [242, 184, 75],
  [104, 204, 138],
  [196, 126, 235],
  [245, 130, 66],
];
const BONE_COLOR = [194, 188, 174];
const MUSCLE_BG_COLOR = [148, 84, 78];

function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token.startsWith('--')) {
      const key = token.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        args[key] = true;
      } else {
        args[key] = next;
        i++;
      }
    } else {
      args._.push(token);
    }
  }
  return args;
}

function resolveSystems(sysArg, fallback = ['skeletal', 'muscular', 'joints']) {
  if (!sysArg) return fallback;
  return String(sysArg)
    .split(',')
    .map((s) => s.trim())
    .filter((s) => ALL_SYSTEMS.includes(s));
}

function matchesPattern(partId, patLower) {
  const lp = partId.toLowerCase();
  if (lp === patLower || lp.includes(patLower)) return true;
  if (patLower.endsWith('.l') || patLower.endsWith('.r')) {
    const base = patLower.slice(0, -2);
    const side = patLower.slice(-2);
    return lp.endsWith(side) && lp.includes(base);
  }
  return false;
}

function matchStructures(parsedSystems, patterns, excludePatterns = []) {
  const matches = [];
  const lowerPats = patterns.map((p) => p.toLowerCase());
  const lowerExcl = excludePatterns.map((p) => p.toLowerCase());
  for (const [sysId, parsed] of parsedSystems) {
    for (const partId of parsed.structures.keys()) {
      if (lowerPats.some((pat) => matchesPattern(partId, pat))) {
        if (lowerExcl.some((ex) => matchesPattern(partId, ex))) continue;
        matches.push({ sysId, partId, parsed });
      }
    }
  }
  // Exact matches first
  matches.sort((a, b) => {
    const aExact = lowerPats.includes(a.partId.toLowerCase()) ? 0 : 1;
    const bExact = lowerPats.includes(b.partId.toLowerCase()) ? 0 : 1;
    if (aExact !== bExact) return aExact - bExact;
    return a.partId.localeCompare(b.partId);
  });
  return matches;
}

async function cmdSearch(args) {
  const query = (args._[1] || '').toLowerCase();
  const sysList = resolveSystems(args.system, ALL_SYSTEMS);
  const { systems, lexicon } = loadCatalogData();
  const hits = [];
  for (const sysId of sysList) {
    for (const partId of systems[sysId] || []) {
      const la = lexicon[partId]?.la || '';
      if (!query || partId.toLowerCase().includes(query) || la.toLowerCase().includes(query)) {
        hits.push({ system: sysId, partId, latin: la || undefined });
      }
    }
  }
  console.log(JSON.stringify({ count: hits.length, results: hits.slice(0, Number(args.limit || 80)) }, null, 2));
}

async function cmdInfo(args) {
  const patterns = args._.slice(1);
  if (!patterns.length) throw new Error('Usage: info <partPattern...> [--system ...] [--slices N]');
  const sysList = resolveSystems(args.system);
  const { lexicon } = loadCatalogData();
  const parsedSystems = new Map(sysList.map((s) => [s, parseGLB(s)]));
  const exclude = args.exclude ? String(args.exclude).split(',').map((s) => s.trim()) : [];
  const matches = matchStructures(parsedSystems, patterns, exclude);
  const includeChildren = Boolean(args['include-children']);
  const numSlices = Number(args.slices || 0);
  const limit = Number(args.limit || 25);

  const out = [];
  for (const { sysId, partId, parsed } of matches.slice(0, limit)) {
    const meshes = await decodeStructureMeshes(parsed, partId, includeChildren);
    const stats = computeMeshStats(meshes);
    const entry = parsed.structures.get(partId);
    const item = {
      partId,
      system: sysId,
      latin: lexicon[partId]?.la || null,
      parentId: entry.parentId,
      childIds: entry.childIds,
      stats,
    };
    if (numSlices > 0 && stats) {
      const slices = [];
      const [y0, y1] = [stats.min[1], stats.max[1]];
      for (let i = 0; i < numSlices; i++) {
        const t = numSlices === 1 ? 0.5 : i / (numSlices - 1);
        const y = y0 + (y1 - y0) * (0.04 + 0.92 * t);
        const sl = sliceMeshesAtY(meshes, y, 16, stats.centroid[0], stats.centroid[2]);
        if (sl) slices.push(sl);
      }
      item.slices = slices;
    }
    out.push(item);
  }
  console.log(JSON.stringify({ matched: matches.length, returned: out.length, items: out }, null, 2));
}

async function cmdSlice(args) {
  const sysList = resolveSystems(args.system, ['skeletal', 'muscular']);
  const ys = String(args.y || '0.93,1.06,1.25,1.38')
    .split(',')
    .map(Number)
    .filter(Number.isFinite);
  const rays = Number(args.rays || 16);
  const parsedSystems = new Map(sysList.map((s) => [s, parseGLB(s)]));
  const partFilter = args.parts ? String(args.parts).split(',').map((s) => s.trim()) : null;
  const xRange = args['x-range']
    ? String(args['x-range']).split(',').map(Number)
    : null;

  const result = {};
  for (const [sysId, parsed] of parsedSystems) {
    const allMeshes = [];
    const partIds = partFilter
      ? matchStructures(new Map([[sysId, parsed]]), partFilter).map((m) => m.partId)
      : Array.from(parsed.structures.keys());
    for (const partId of partIds) {
      const m = await decodeStructureMeshes(parsed, partId, false);
      allMeshes.push(...m);
    }
    result[sysId] = ys.map((y) => sliceMeshesAtY(allMeshes, y, rays, 0, 0, xRange));
  }
  console.log(JSON.stringify({ rays, angleConvention: '0=+Z_front,90=+X_left,180=-Z_back,270=-X_right', systems: result }, null, 2));
}

async function cmdRender(args) {
  const outPath = args.out || '/tmp/z-anatomy-render.png';
  const views = String(args.views || 'front,side,back').split(',').map((s) => s.trim());
  const width = Number(args.width || 1200);
  const height = Number(args.height || 800);
  const padMeters = Number(args.pad || 0.04);
  const sysList = resolveSystems(args.system, ['skeletal', 'muscular', 'joints']);
  const parsedSystems = new Map(sysList.map((s) => [s, parseGLB(s)]));
  const partPatterns = args.parts ? String(args.parts).split(',').map((s) => s.trim()) : [];
  const bgSystems = args['bg-system'] ? resolveSystems(args['bg-system'], []) : [];

  const exclude = args.exclude ? String(args.exclude).split(',').map((s) => s.trim()) : [];

  const layers = [];
  const focusMeshes = [];
  const highlightedKeys = new Set();

  if (partPatterns.length > 0) {
    const matched = matchStructures(parsedSystems, partPatterns, exclude);
    let colorIdx = 0;
    for (const { sysId, partId, parsed } of matched) {
      const key = `${sysId}:${partId}`;
      if (highlightedKeys.has(key)) continue;
      highlightedKeys.add(key);
      const meshes = await decodeStructureMeshes(parsed, partId, Boolean(args['include-children']));
      for (const m of meshes) highlightedKeys.add(`${sysId}:${m.partId}`);
      const col = sysId === 'skeletal' && matched.length > 4
        ? [235, 228, 208]
        : HIGHLIGHT_PALETTE[colorIdx++ % HIGHLIGHT_PALETTE.length];
      layers.push({ name: partId, color: col, dim: 1.0, meshes });
      focusMeshes.push(...meshes);
    }
  }

  for (const bgSys of bgSystems) {
    const parsed = parsedSystems.get(bgSys) || parseGLB(bgSys);
    const meshes = [];
    for (const partId of parsed.structures.keys()) {
      if (highlightedKeys.has(`${bgSys}:${partId}`)) continue;
      meshes.push(...(await decodeStructureMeshes(parsed, partId, false)));
    }
    layers.unshift({
      name: `bg:${bgSys}`,
      color: bgSys === 'muscular' ? MUSCLE_BG_COLOR : BONE_COLOR,
      dim: 0.65,
      meshes,
    });
  }

  const focusStats = focusMeshes.length ? computeMeshStats(focusMeshes) : null;
  renderOrthographicViews({
    layers,
    views,
    width,
    height,
    padMeters,
    outPath,
    focusBounds: focusStats ? { min: focusStats.min, max: focusStats.max } : null,
  });
  console.log(JSON.stringify({
    outPath,
    views,
    width,
    height,
    highlightedParts: layers.filter((l) => !l.name.startsWith('bg:')).map((l) => l.name),
    focusBounds: focusStats ? { min: focusStats.min, max: focusStats.max, size: focusStats.size } : null,
  }, null, 2));
}

async function cmdExportMetrics(args) {
  const outPath = args.out || path.join(ANATOMY_ROOT, 'z-anatomy-metrics.json');
  const sysList = ['skeletal', 'muscular', 'joints'];
  const { lexicon } = loadCatalogData();

  const structuresOut = {};
  const systemBounds = {};
  const slicesBySystem = {};
  const torsoSlicesBySystem = {};
  const sliceHeights = [
    0.09, 0.25, 0.495, 0.65, 0.80, 0.895, 0.935, 1.00, 1.065,
    1.15, 1.245, 1.31, 1.35, 1.38, 1.425, 1.505, 1.62,
  ];
  const torsoHeights = [0.895, 0.935, 1.00, 1.065, 1.15, 1.245, 1.31, 1.35];

  for (const sysId of sysList) {
    const parsed = parseGLB(sysId);
    const allMeshes = [];
    const list = [];
    for (const partId of parsed.structures.keys()) {
      const meshes = await decodeStructureMeshes(parsed, partId, false);
      allMeshes.push(...meshes);
      const stats = computeMeshStats(meshes);
      if (!stats) continue;
      const entry = parsed.structures.get(partId);
      list.push({
        id: partId,
        la: lexicon[partId]?.la || undefined,
        parent: entry.parentId || undefined,
        min: stats.min,
        max: stats.max,
        center: stats.centroid,
        size: stats.size,
        volCm3: stats.volumeCm3,
        tris: stats.triangles,
      });
    }
    list.sort((a, b) => a.id.localeCompare(b.id));
    structuresOut[sysId] = list;
    const sysStats = computeMeshStats(allMeshes);
    systemBounds[sysId] = sysStats ? { min: sysStats.min, max: sysStats.max, size: sysStats.size } : null;
    if (sysId === 'skeletal' || sysId === 'muscular') {
      slicesBySystem[sysId] = sliceHeights
        .map((y) => sliceMeshesAtY(allMeshes, y, 16, 0, 0))
        .filter(Boolean);
      torsoSlicesBySystem[sysId] = torsoHeights
        .map((y) => sliceMeshesAtY(allMeshes, y, 16, 0, 0, [-0.17, 0.17]))
        .filter(Boolean);
    }
  }

  const payload = {
    source: 'Z-Anatomy (research/anatomy/3d-anatomy/public/models)',
    units: 'meters',
    coordinateFrame: {
      x: '+X = anatomical left, -X = anatomical right',
      y: '+Y = superior (up), ground ~0.006m, crown ~1.708m',
      z: '+Z = anterior (front), -Z = posterior (back)',
      sliceRayAnglesDeg: '0=+Z(front), 90=+X(left), 180=-Z(back), 270=-X(right)',
    },
    systemBounds,
    horizontalSlices: slicesBySystem,
    torsoSlicesX17cm: torsoSlicesBySystem,
    structures: structuresOut,
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 1) + '\n');
  const bytes = fs.statSync(outPath).size;
  console.log(JSON.stringify({ outPath, bytes, counts: Object.fromEntries(sysList.map((s) => [s, structuresOut[s].length])) }, null, 2));
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const cmd = args._[0];
  if (!cmd || cmd === 'help' || args.help) {
    console.log(`Usage: node research/anatomy/tools/inspect-anatomy.mjs <command> [options]
Commands:
  search <query> [--system skeletal,muscular,...] [--limit 80]
  info <partPattern...> [--system skeletal,muscular,joints] [--exclude fascia,bursa] [--slices N] [--include-children]
  slice [--system skeletal,muscular] [--y 0.93,1.06,1.25,1.38] [--rays 16] [--x-range -0.17,0.17] [--parts ...]
  render --parts "deltoid.l,Clavicle.l,Scapula.l" [--exclude fascia,bursa] [--bg-system skeletal] [--views front,side,back] [--out /tmp/out.png]
  export-metrics [--out research/anatomy/z-anatomy-metrics.json]`);
    return;
  }
  if (cmd === 'search') await cmdSearch(args);
  else if (cmd === 'info') await cmdInfo(args);
  else if (cmd === 'slice') await cmdSlice(args);
  else if (cmd === 'render') await cmdRender(args);
  else if (cmd === 'export-metrics') await cmdExportMetrics(args);
  else throw new Error(`Unknown command: ${cmd}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
