#!/usr/bin/env tsx
/**
 * Skin mesh vertex position comparison tool across the running animation.
 * Records a golden baseline (rest positions, rigid DQS positions, deformed skin positions,
 * and stage timings) and compares an updated simulation against it to enforce <=10% deviation.
 *
 * Usage:
 *   npm run compare-skin -- --record tests/baselines/highfat_190_80.sksn
 *   npm run compare-skin -- --compare tests/baselines/highfat_190_80.sksn
 *   npm run compare-skin -- --compare tests/baselines/highfat_190_80.sksn --max-dev-pct 10 --json
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  buildProportionalAnatomy,
  computeEffectiveVoxelPitch,
} from '../src/anatomy/anatomyBuilder';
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
import type { UnifiedSkinMeshData } from '../src/anatomy/types';
import { generateFatVoxels } from '../src/anatomy/voxelizer';

const MAGIC = 'SKSN';
const FORMAT_VERSION = 1;
const DEFAULT_BASELINE = 'tests/baselines/highfat_190_80.sksn';

const PRESETS: Record<string, { bodyFat: number; muscleMass: number; skeletonScale: number; fatRounding: number }> = {
  zero_0_0: { bodyFat: 0.0, muscleMass: 0.0, skeletonScale: 1.0, fatRounding: 0.85 },
  lean_10_10: { bodyFat: 0.1, muscleMass: 0.1, skeletonScale: 1.0, fatRounding: 0.85 },
  avg_100_100: { bodyFat: 1.0, muscleMass: 1.0, skeletonScale: 1.0, fatRounding: 0.85 },
  heavy_150_180: { bodyFat: 1.5, muscleMass: 1.8, skeletonScale: 1.0, fatRounding: 0.85 },
  highfat_190_80: { bodyFat: 1.9, muscleMass: 0.8, skeletonScale: 1.0, fatRounding: 0.85 },
};

const ZONE_LABELS: Record<number, string> = {
  0: 'torso',
  1: 'trapsNeck',
  2: 'shoulderL',
  3: 'shoulderR',
  4: 'upperArmL',
  5: 'upperArmR',
  6: 'forearmL',
  7: 'forearmR',
  8: 'hipCreaseL',
  9: 'hipCreaseR',
  10: 'thighL',
  11: 'thighR',
  12: 'shinL',
  13: 'shinR',
};

interface StageTimings {
  pose: number;
  selfCollision: number;
  muscleSim: number;
  skinToFat: number;
  fatSolver: number;
  deformSkin: number;
  deformFascia: number;
  deformMuscles: number;
  totalNoFascia: number;
  totalAllLayers: number;
}

interface SnapshotHeader {
  version: number;
  timestamp: string;
  presetName: string;
  bodyFat: number;
  muscleMass: number;
  skeletonScale: number;
  fatRounding: number;
  solver: 'xpbd' | 'legacy';
  voxelPitch: number;
  effectivePitch: number;
  dt: number;
  warmup: number;
  frames: number;
  sampleEvery: number;
  sampledFrameIndices: number[];
  sampledPhases: number[];
  vertexCount: number;
  voxelCount: number;
  bboxDiag: number;
  bboxHeight: number;
  buildMs: number;
  timings: StageTimings;
}

interface CapturedRun {
  header: SnapshotHeader;
  restPositions: Float32Array;
  skinZones: Uint8Array;
  deformedFrames: Float32Array[];
  dqsFrames: Float32Array[];
}

interface CliOptions {
  mode: 'record' | 'compare';
  filePath: string;
  presetName: string;
  bodyFat: number;
  muscleMass: number;
  solver: 'xpbd' | 'legacy';
  warmup: number;
  frames: number;
  sampleEvery: number;
  dt: number;
  voxelPitch: number;
  maxDevPct: number;
  json: boolean;
  out: string | null;
  help: boolean;
}

function parseArgs(argv: string[]): CliOptions {
  let mode: 'record' | 'compare' = 'compare';
  let filePath = DEFAULT_BASELINE;
  let presetName = 'highfat_190_80';
  let customFat: number | null = null;
  let customMuscle: number | null = null;
  let solver: 'xpbd' | 'legacy' = 'xpbd';
  let warmup = 15;
  let frames = 44;
  let sampleEvery = 4;
  let dt = 1 / 60;
  let voxelPitch = 0.02;
  let maxDevPct = 10.0;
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
      case '--record':
        mode = 'record';
        if (i + 1 < argv.length && !argv[i + 1].startsWith('-')) filePath = argv[++i];
        break;
      case '--compare':
        mode = 'compare';
        if (i + 1 < argv.length && !argv[i + 1].startsWith('-')) filePath = argv[++i];
        break;
      case '--preset':
        presetName = next();
        break;
      case '--fat':
        customFat = Number(next());
        break;
      case '--muscle':
        customMuscle = Number(next());
        break;
      case '--solver': {
        const s = next();
        if (s !== 'xpbd' && s !== 'legacy') throw new Error(`Invalid --solver: ${s}`);
        solver = s;
        break;
      }
      case '--warmup':
        warmup = Math.max(0, Math.floor(Number(next())));
        break;
      case '--frames':
        frames = Math.max(1, Math.floor(Number(next())));
        break;
      case '--sample-every':
        sampleEvery = Math.max(1, Math.floor(Number(next())));
        break;
      case '--dt':
        dt = Number(next());
        break;
      case '--pitch':
        voxelPitch = Number(next());
        break;
      case '--max-dev-pct':
        maxDevPct = Number(next());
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

  const basePreset = PRESETS[presetName];
  if (!basePreset && customFat === null && customMuscle === null) {
    throw new Error(`Unknown preset "${presetName}". Available: ${Object.keys(PRESETS).join(', ')}`);
  }
  const bodyFat = customFat ?? basePreset.bodyFat;
  const muscleMass = customMuscle ?? basePreset.muscleMass;
  if (customFat !== null || customMuscle !== null) presetName = 'custom';

  return {
    mode,
    filePath,
    presetName,
    bodyFat,
    muscleMass,
    solver,
    warmup,
    frames,
    sampleEvery,
    dt,
    voxelPitch,
    maxDevPct,
    json,
    out,
    help,
  };
}

function evalPureDqs(skin: UnifiedSkinMeshData, boneMats: Float32Array, out: Float32Array): void {
  const boneCount = Math.min(32, (boneMats.length / 16) | 0);
  const dq = new Float32Array(boneCount * 8);
  for (let b = 0; b < boneCount; b++) {
    const m = b * 16;
    const d = b * 8;
    const m0 = boneMats[m], m1 = boneMats[m + 1], m2 = boneMats[m + 2];
    const m4 = boneMats[m + 4], m5 = boneMats[m + 5], m6 = boneMats[m + 6];
    const m8 = boneMats[m + 8], m9 = boneMats[m + 9], m10 = boneMats[m + 10];
    const tx = boneMats[m + 12], ty = boneMats[m + 13], tz = boneMats[m + 14];
    const tr = m0 + m5 + m10;
    let qx = 0, qy = 0, qz = 0, qw = 1;
    if (tr > 0) {
      const s = 0.5 / Math.sqrt(tr + 1);
      qw = 0.25 / s; qx = (m6 - m9) * s; qy = (m8 - m2) * s; qz = (m1 - m4) * s;
    } else if (m0 > m5 && m0 > m10) {
      const s = 2 * Math.sqrt(Math.max(1e-8, 1 + m0 - m5 - m10));
      qw = (m6 - m9) / s; qx = 0.25 * s; qy = (m4 + m1) / s; qz = (m8 + m2) / s;
    } else if (m5 > m10) {
      const s = 2 * Math.sqrt(Math.max(1e-8, 1 + m5 - m0 - m10));
      qw = (m8 - m2) / s; qx = (m4 + m1) / s; qy = 0.25 * s; qz = (m9 + m6) / s;
    } else {
      const s = 2 * Math.sqrt(Math.max(1e-8, 1 + m10 - m0 - m5));
      qw = (m1 - m4) / s; qx = (m8 + m2) / s; qy = (m9 + m6) / s; qz = 0.25 * s;
    }
    const inv = 1 / (Math.hypot(qx, qy, qz, qw) || 1);
    qx *= inv; qy *= inv; qz *= inv; qw *= inv;
    dq[d] = qx; dq[d + 1] = qy; dq[d + 2] = qz; dq[d + 3] = qw;
    dq[d + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    dq[d + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    dq[d + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    dq[d + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }
  const { restPositions, boneIndices, boneWeights } = skin;
  const vCount = restPositions.length / 3;
  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3, v4 = v * 4;
    const rx = restPositions[v3], ry = restPositions[v3 + 1], rz = restPositions[v3 + 2];
    const b0 = boneIndices[v4] * 8;
    const r0x = dq[b0], r0y = dq[b0 + 1], r0z = dq[b0 + 2], r0w = dq[b0 + 3];
    let brx = 0, bry = 0, brz = 0, brw = 0, bdx = 0, bdy = 0, bdz = 0, bdw = 0;
    for (let k = 0; k < 4; k++) {
      const bw = boneWeights[v4 + k];
      if (bw <= 1e-4) continue;
      const o = boneIndices[v4 + k] * 8;
      const s = r0x * dq[o] + r0y * dq[o + 1] + r0z * dq[o + 2] + r0w * dq[o + 3] < 0 ? -bw : bw;
      brx += dq[o] * s; bry += dq[o + 1] * s; brz += dq[o + 2] * s; brw += dq[o + 3] * s;
      bdx += dq[o + 4] * s; bdy += dq[o + 5] * s; bdz += dq[o + 6] * s; bdw += dq[o + 7] * s;
    }
    const nrm = 1 / (Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw) || 1);
    brx *= nrm; bry *= nrm; brz *= nrm; brw *= nrm;
    bdx *= nrm; bdy *= nrm; bdz *= nrm; bdw *= nrm;
    const tx = 2 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);
    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;
    out[v3] = rx + 2 * (bry * uz - brz * uy) + tx;
    out[v3 + 1] = ry + 2 * (brz * ux - brx * uz) + ty;
    out[v3 + 2] = rz + 2 * (brx * uy - bry * ux) + tz;
  }
}

function captureRun(params: {
  presetName: string;
  bodyFat: number;
  muscleMass: number;
  skeletonScale: number;
  fatRounding: number;
  solver: 'xpbd' | 'legacy';
  voxelPitch: number;
  dt: number;
  warmup: number;
  frames: number;
  sampleEvery: number;
}): CapturedRun {
  const tBuild0 = performance.now();
  const effectivePitch = computeEffectiveVoxelPitch(params.voxelPitch, params.bodyFat, params.muscleMass);
  const rig = buildProportionalAnatomy(params.bodyFat, params.muscleMass, params.skeletonScale, params.fatRounding);
  const envelopedSkin = buildEnvelopedSkinSurface(rig.skinBranches, rig.muscles, rig.joints, {
    bodyFat: params.bodyFat,
    fatRounding: params.fatRounding,
    muscleMass: params.muscleMass,
    bones: rig.bones,
  });
  const voxelRes = generateFatVoxels(rig.skinBranches, rig.muscles, rig.joints, rig.bones, effectivePitch, undefined, {
    bodyFat: params.bodyFat,
    muscleMass: params.muscleMass,
    precomputedSkin: envelopedSkin,
  });
  const unifiedSkin = buildUnifiedHumanSkinMesh(rig.skinBranches, rig.muscles, rig.joints, rig.bones, voxelRes.voxels, {
    bodyFat: params.bodyFat,
    fatRounding: params.fatRounding,
    muscleMass: params.muscleMass,
    precomputedSkin: envelopedSkin,
  });
  const unifiedFascia = buildUnifiedFasciaMesh(rig.muscles, rig.skinBranches, rig.joints, rig.bones, voxelRes.voxels, {
    bodyFat: params.bodyFat,
    muscleMass: params.muscleMass,
    precomputedSkin: envelopedSkin,
  });
  const muscleEntries = rig.muscles.map((m) => {
    const restData = buildMuscleMeshData(m, 14, 10);
    return {
      restData,
      posBuffer: new Float32Array(restData.positions.length),
      normBuffer: new Float32Array(restData.normals.length),
    };
  });
  const rigCache = createRunRigCache(rig.joints, rig.bones);
  const osteoProxies = createOsteologyProxies(rig.joints);
  const selfCollision = createSelfCollisionContext();
  const muscleSim = createMuscleSimBuffers(rig.muscles, rig.bones);
  const fatSim = createFatSimBuffers(voxelRes.voxels, rig.bones);
  const legacySim = params.solver === 'legacy' ? createLegacyFatSimBuffers(voxelRes.voxels) : null;
  const boneIndexById = new Map<string, number>();
  rig.bones.forEach((b, i) => boneIndexById.set(b.id, i));
  const buildMs = performance.now() - tBuild0;

  const rest = unifiedSkin.restPositions;
  const vCount = rest.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < rest.length; i += 3) {
    const x = rest[i], y = rest[i + 1], z = rest[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const bboxHeight = maxY - minY;
  const bboxDiag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);

  const skinPos = new Float32Array(rest.length);
  const skinNorm = new Float32Array(rest.length);
  const fasciaPos = new Float32Array(unifiedFascia.restPositions.length);
  const fasciaNorm = new Float32Array(unifiedFascia.restPositions.length);

  const sums: StageTimings = {
    pose: 0, selfCollision: 0, muscleSim: 0, skinToFat: 0,
    fatSolver: 0, deformSkin: 0, deformFascia: 0, deformMuscles: 0,
    totalNoFascia: 0, totalAllLayers: 0,
  };
  const sampledFrameIndices: number[] = [];
  const sampledPhases: number[] = [];
  const deformedFrames: Float32Array[] = [];
  const dqsFrames: Float32Array[] = [];

  const totalIters = params.warmup + params.frames;
  let runPhase = 0;
  for (let it = 0; it < totalIters; it++) {
    runPhase += params.dt * 8.8;
    const t0 = performance.now();
    const pose = evaluateRunPose(rigCache, runPhase, true);
    const t1 = performance.now();
    updateSelfCollisionContext(selfCollision, pose.jointPositions, params.bodyFat, params.muscleMass);
    const t2 = performance.now();
    stepMuscleSimulation(muscleSim, rig.muscles, rig.joints, rig.bones, pose.boneSkinMatrices, osteoProxies, params.dt, 1.0, true, null);
    const t3 = performance.now();
    if (params.solver === 'xpbd') {
      computeSkinToFatCoupling(unifiedSkin, pose.boneSkinMatrices, fatSim, true);
    }
    const t4 = performance.now();
    if (params.solver === 'xpbd') {
      stepFatSimulation(fatSim, voxelRes.voxels, pose.boneSkinMatrices, pose.boneCenters, params.dt, 1.0, true, DEFAULT_FAT_PHYSICS, null, muscleSim, selfCollision);
    } else {
      stepLegacyFatSimulation(legacySim!, voxelRes.voxels, pose.boneSkinMatrices, pose.boneCenters, params.dt, 1.0, true, DEFAULT_LEGACY_FAT_PHYSICS, null);
    }
    const t5 = performance.now();
    const dispBuf = params.solver === 'xpbd' ? fatSim.skinDisp : legacySim!.voxelDisp;
    deformSkinMesh(unifiedSkin, pose.boneSkinMatrices, dispBuf, skinPos, skinNorm, true, selfCollision);
    const t6 = performance.now();
    deformFasciaMesh(unifiedFascia, pose.boneSkinMatrices, muscleSim, dispBuf, fasciaPos, fasciaNorm, true, selfCollision);
    const t7 = performance.now();
    prepareMuscleBoneDualQuats(pose.boneSkinMatrices);
    for (let i = 0; i < rig.muscles.length; i++) {
      const e = muscleEntries[i];
      deformMuscleMeshData(e.restData, i, rig.muscles[i], boneIndexById, pose.boneSkinMatrices, muscleSim, e.posBuffer, e.normBuffer, true, true);
    }
    const t8 = performance.now();

    if (it >= params.warmup) {
      const mIdx = it - params.warmup;
      sums.pose += t1 - t0;
      sums.selfCollision += t2 - t1;
      sums.muscleSim += t3 - t2;
      sums.skinToFat += t4 - t3;
      sums.fatSolver += t5 - t4;
      sums.deformSkin += t6 - t5;
      sums.deformFascia += t7 - t6;
      sums.deformMuscles += t8 - t7;
      sums.totalAllLayers += t8 - t0;
      sums.totalNoFascia += (t8 - t0) - (t7 - t6);

      if (mIdx % params.sampleEvery === 0) {
        sampledFrameIndices.push(mIdx);
        sampledPhases.push(runPhase);
        deformedFrames.push(new Float32Array(skinPos));
        const dqs = new Float32Array(rest.length);
        evalPureDqs(unifiedSkin, pose.boneSkinMatrices, dqs);
        dqsFrames.push(dqs);
      }
    }
  }

  const invF = 1 / params.frames;
  const timings: StageTimings = {
    pose: sums.pose * invF,
    selfCollision: sums.selfCollision * invF,
    muscleSim: sums.muscleSim * invF,
    skinToFat: sums.skinToFat * invF,
    fatSolver: sums.fatSolver * invF,
    deformSkin: sums.deformSkin * invF,
    deformFascia: sums.deformFascia * invF,
    deformMuscles: sums.deformMuscles * invF,
    totalNoFascia: sums.totalNoFascia * invF,
    totalAllLayers: sums.totalAllLayers * invF,
  };

  return {
    header: {
      version: FORMAT_VERSION,
      timestamp: new Date().toISOString(),
      presetName: params.presetName,
      bodyFat: params.bodyFat,
      muscleMass: params.muscleMass,
      skeletonScale: params.skeletonScale,
      fatRounding: params.fatRounding,
      solver: params.solver,
      voxelPitch: params.voxelPitch,
      effectivePitch,
      dt: params.dt,
      warmup: params.warmup,
      frames: params.frames,
      sampleEvery: params.sampleEvery,
      sampledFrameIndices,
      sampledPhases,
      vertexCount: vCount,
      voxelCount: voxelRes.voxels.length,
      bboxDiag,
      bboxHeight,
      buildMs,
      timings,
    },
    restPositions: new Float32Array(rest),
    skinZones: new Uint8Array(unifiedSkin.skinZones),
    deformedFrames,
    dqsFrames,
  };
}

function align4(n: number): number {
  return (n + 3) & ~3;
}

function writeSnapshot(filePath: string, run: CapturedRun): void {
  const headerJson = Buffer.from(JSON.stringify(run.header), 'utf8');
  const headerPadded = align4(headerJson.byteLength);
  const restBytes = run.restPositions.byteLength;
  const zonePadded = align4(run.skinZones.byteLength);
  const frameBytes = run.header.vertexCount * 3 * 4;
  const totalBytes = 12 + headerPadded + restBytes + zonePadded + run.deformedFrames.length * frameBytes * 2;
  const out = Buffer.alloc(totalBytes);

  out.write(MAGIC, 0, 'ascii');
  out.writeUInt32LE(FORMAT_VERSION, 4);
  out.writeUInt32LE(headerJson.byteLength, 8);
  headerJson.copy(out, 12);

  let off = 12 + headerPadded;
  Buffer.from(run.restPositions.buffer, run.restPositions.byteOffset, restBytes).copy(out, off);
  off += restBytes;
  Buffer.from(run.skinZones.buffer, run.skinZones.byteOffset, run.skinZones.byteLength).copy(out, off);
  off += zonePadded;

  for (let f = 0; f < run.deformedFrames.length; f++) {
    const def = run.deformedFrames[f];
    const dqs = run.dqsFrames[f];
    Buffer.from(def.buffer, def.byteOffset, frameBytes).copy(out, off);
    off += frameBytes;
    Buffer.from(dqs.buffer, dqs.byteOffset, frameBytes).copy(out, off);
    off += frameBytes;
  }

  const abs = resolve(filePath);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, out);
}

function readSnapshot(filePath: string): CapturedRun {
  const buf = readFileSync(resolve(filePath));
  if (buf.subarray(0, 4).toString('ascii') !== MAGIC) {
    throw new Error(`Invalid snapshot magic in ${filePath}`);
  }
  const version = buf.readUInt32LE(4);
  if (version !== FORMAT_VERSION) {
    throw new Error(`Unsupported snapshot version ${version}`);
  }
  const headerLen = buf.readUInt32LE(8);
  const header = JSON.parse(buf.subarray(12, 12 + headerLen).toString('utf8')) as SnapshotHeader;
  const vCount = header.vertexCount;
  const readF32 = (offset: number, count: number): Float32Array => {
    const arr = new Float32Array(count);
    buf.copy(Buffer.from(arr.buffer), 0, offset, offset + count * 4);
    return arr;
  };
  let off = 12 + align4(headerLen);
  const restPositions = readF32(off, vCount * 3);
  off += vCount * 3 * 4;
  const skinZones = new Uint8Array(vCount);
  buf.copy(Buffer.from(skinZones.buffer), 0, off, off + vCount);
  off += align4(vCount);

  const deformedFrames: Float32Array[] = [];
  const dqsFrames: Float32Array[] = [];
  const fCount = header.sampledFrameIndices.length;
  for (let f = 0; f < fCount; f++) {
    deformedFrames.push(readF32(off, vCount * 3));
    off += vCount * 3 * 4;
    dqsFrames.push(readF32(off, vCount * 3));
    off += vCount * 3 * 4;
  }
  return { header, restPositions, skinZones, deformedFrames, dqsFrames };
}

function buildSpatialGrid(positions: Float32Array, cellSize: number) {
  const inv = 1 / cellSize;
  const map = new Map<string, number[]>();
  const vCount = positions.length / 3;
  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const key = `${Math.floor(positions[o] * inv)},${Math.floor(positions[o + 1] * inv)},${Math.floor(positions[o + 2] * inv)}`;
    let bucket = map.get(key);
    if (!bucket) { bucket = []; map.set(key, bucket); }
    bucket.push(v);
  }
  return {
    nearestDist(x: number, y: number, z: number): number {
      const cx = Math.floor(x * inv), cy = Math.floor(y * inv), cz = Math.floor(z * inv);
      let bestSq = Infinity;
      for (let rad = 1; rad <= 3; rad++) {
        for (let dx = -rad; dx <= rad; dx++) {
          for (let dy = -rad; dy <= rad; dy++) {
            for (let dz = -rad; dz <= rad; dz++) {
              const bucket = map.get(`${cx + dx},${cy + dy},${cz + dz}`);
              if (!bucket) continue;
              for (let i = 0; i < bucket.length; i++) {
                const o = bucket[i] * 3;
                const ex = positions[o] - x, ey = positions[o + 1] - y, ez = positions[o + 2] - z;
                const dSq = ex * ex + ey * ey + ez * ez;
                if (dSq < bestSq) bestSq = dSq;
              }
            }
          }
        }
        if (bestSq < Infinity) break;
      }
      if (bestSq < Infinity) return Math.sqrt(bestSq);
      for (let v = 0; v < vCount; v++) {
        const o = v * 3;
        const ex = positions[o] - x, ey = positions[o + 1] - y, ez = positions[o + 2] - z;
        const dSq = ex * ex + ey * ey + ez * ez;
        if (dSq < bestSq) bestSq = dSq;
      }
      return Math.sqrt(bestSq);
    },
  };
}

function quantile(sorted: Float32Array, q: number): number {
  const idx = Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)));
  return sorted[idx];
}

function r(v: number, d = 3): number {
  const f = 10 ** d;
  return Math.round(v * f) / f;
}

function compareRuns(ref: CapturedRun, cur: CapturedRun, maxDevPct: number) {
  const exactTopology = ref.header.vertexCount === cur.header.vertexCount;
  const fCount = ref.header.sampledFrameIndices.length;
  const refV = ref.header.vertexCount;

  const perFrame: Array<{
    frame: number;
    phase: number;
    meanMm: number;
    rmsMm: number;
    p95Mm: number;
    p99Mm: number;
    maxMm: number;
    meanSoftDispMm: number;
    rmsSoftDispMm: number;
    maxSoftDispMm: number;
    rmsMotionMm: number;
    maxMotionMm: number;
    devVsSoftRmsPct: number;
    devVsSoftMaxPct: number;
    devVsMotionRmsPct: number;
    devVsMotionMaxPct: number;
    devVsHeightMaxPct: number;
    worstVert: number;
    worstZone: string;
  }> = [];

  let globalSumSqDev = 0;
  let globalSumDev = 0;
  let globalMaxDev = 0;
  let globalSumSqSoft = 0;
  let globalSumSoft = 0;
  let globalMaxSoft = 0;
  let globalSumSqMotion = 0;
  let globalMaxMotion = 0;
  let worstGlobalFrame = 0;
  let worstGlobalVert = 0;
  let worstGlobalZone = 'torso';
  const worstByZone = new Map<string, number>();

  for (let f = 0; f < fCount; f++) {
    const rPos = ref.deformedFrames[f];
    const rDqs = ref.dqsFrames[f];
    const cPos = cur.deformedFrames[f];
    const dists = new Float32Array(refV);
    const grid = exactTopology ? null : buildSpatialGrid(cPos, 0.03);

    let sumDev = 0, sumSqDev = 0, maxDev = 0, worstV = 0;
    let sumSoft = 0, sumSqSoft = 0, maxSoft = 0;
    let sumSqMot = 0, maxMot = 0;

    for (let v = 0; v < refV; v++) {
      const o = v * 3;
      const rx = rPos[o], ry = rPos[o + 1], rz = rPos[o + 2];
      let d: number;
      if (exactTopology) {
        const dx = cPos[o] - rx, dy = cPos[o + 1] - ry, dz = cPos[o + 2] - rz;
        d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      } else {
        d = grid!.nearestDist(rx, ry, rz);
      }
      dists[v] = d;
      sumDev += d;
      sumSqDev += d * d;
      if (d > maxDev) { maxDev = d; worstV = v; }

      const zName = ZONE_LABELS[ref.skinZones[v]] ?? `zone_${ref.skinZones[v]}`;
      if (d > (worstByZone.get(zName) ?? 0)) worstByZone.set(zName, d);

      const sx = rx - rDqs[o], sy = ry - rDqs[o + 1], sz = rz - rDqs[o + 2];
      const sd = Math.sqrt(sx * sx + sy * sy + sz * sz);
      sumSoft += sd;
      sumSqSoft += sd * sd;
      if (sd > maxSoft) maxSoft = sd;

      const mx = rx - ref.restPositions[o], my = ry - ref.restPositions[o + 1], mz = rz - ref.restPositions[o + 2];
      const mdSq = mx * mx + my * my + mz * mz;
      sumSqMot += mdSq;
      if (mdSq > maxMot * maxMot) maxMot = Math.sqrt(mdSq);
    }

    if (maxDev > globalMaxDev) {
      globalMaxDev = maxDev;
      worstGlobalFrame = ref.header.sampledFrameIndices[f];
      worstGlobalVert = worstV;
      worstGlobalZone = ZONE_LABELS[ref.skinZones[worstV]] ?? `zone_${ref.skinZones[worstV]}`;
    }
    globalSumDev += sumDev;
    globalSumSqDev += sumSqDev;
    globalSumSoft += sumSoft;
    globalSumSqSoft += sumSqSoft;
    if (maxSoft > globalMaxSoft) globalMaxSoft = maxSoft;
    globalSumSqMotion += sumSqMot;
    if (maxMot > globalMaxMotion) globalMaxMotion = maxMot;

    dists.sort();
    const rmsDev = Math.sqrt(sumSqDev / refV);
    const rmsSoft = Math.sqrt(sumSqSoft / refV);
    const rmsMot = Math.sqrt(sumSqMot / refV);
    perFrame.push({
      frame: ref.header.sampledFrameIndices[f],
      phase: r(ref.header.sampledPhases[f], 2),
      meanMm: r((sumDev / refV) * 1000, 3),
      rmsMm: r(rmsDev * 1000, 3),
      p95Mm: r(quantile(dists, 0.95) * 1000, 3),
      p99Mm: r(quantile(dists, 0.99) * 1000, 3),
      maxMm: r(maxDev * 1000, 3),
      meanSoftDispMm: r((sumSoft / refV) * 1000, 3),
      rmsSoftDispMm: r(rmsSoft * 1000, 3),
      maxSoftDispMm: r(maxSoft * 1000, 3),
      rmsMotionMm: r(rmsMot * 1000, 2),
      maxMotionMm: r(maxMot * 1000, 2),
      devVsSoftRmsPct: r(rmsSoft > 1e-6 ? (rmsDev / rmsSoft) * 100 : 0, 2),
      devVsSoftMaxPct: r(maxSoft > 1e-6 ? (maxDev / maxSoft) * 100 : 0, 2),
      devVsMotionRmsPct: r(rmsMot > 1e-6 ? (rmsDev / rmsMot) * 100 : 0, 2),
      devVsMotionMaxPct: r(maxMot > 1e-6 ? (maxDev / maxMot) * 100 : 0, 2),
      devVsHeightMaxPct: r((maxDev / ref.header.bboxHeight) * 100, 3),
      worstVert: worstV,
      worstZone: ZONE_LABELS[ref.skinZones[worstV]] ?? `zone_${ref.skinZones[worstV]}`,
    });
  }

  const totalSamples = fCount * refV;
  const globalMeanMm = (globalSumDev / totalSamples) * 1000;
  const globalRmsMm = Math.sqrt(globalSumSqDev / totalSamples) * 1000;
  const globalMaxMm = globalMaxDev * 1000;
  const globalMeanSoftMm = (globalSumSoft / totalSamples) * 1000;
  const globalRmsSoftMm = Math.sqrt(globalSumSqSoft / totalSamples) * 1000;
  const globalMaxSoftMm = globalMaxSoft * 1000;
  const globalRmsMotMm = Math.sqrt(globalSumSqMotion / totalSamples) * 1000;
  const globalMaxMotMm = globalMaxMotion * 1000;

  const softRmsPct = globalRmsSoftMm > 1e-4 ? (globalRmsMm / globalRmsSoftMm) * 100 : 0;
  const softMeanPct = globalMeanSoftMm > 1e-4 ? (globalMeanMm / globalMeanSoftMm) * 100 : 0;
  const softMaxPct = globalMaxSoftMm > 1e-4 ? (globalMaxMm / globalMaxSoftMm) * 100 : 0;
  const motionRmsPct = globalRmsMotMm > 1e-4 ? (globalRmsMm / globalRmsMotMm) * 100 : 0;
  const motionMaxPct = globalMaxMotMm > 1e-4 ? (globalMaxMm / globalMaxMotMm) * 100 : 0;
  const worstFrameSoftRmsPct = Math.max(...perFrame.map((f) => f.devVsSoftRmsPct));
  const worstFrameMotionMaxPct = Math.max(...perFrame.map((f) => f.devVsMotionMaxPct));

  const speedupAll = cur.header.timings.totalAllLayers > 0
    ? ref.header.timings.totalAllLayers / cur.header.timings.totalAllLayers : 0;
  const speedupNoFascia = cur.header.timings.totalNoFascia > 0
    ? ref.header.timings.totalNoFascia / cur.header.timings.totalNoFascia : 0;

  const pass =
    softRmsPct <= maxDevPct &&
    softMeanPct <= maxDevPct &&
    motionMaxPct <= maxDevPct &&
    worstFrameSoftRmsPct <= maxDevPct;

  const zoneBreakdown = [...worstByZone.entries()]
    .map(([zone, m]) => ({ zone, maxMm: r(m * 1000, 3) }))
    .sort((a, b) => b.maxMm - a.maxMm);

  return {
    pass,
    maxDevPctThreshold: maxDevPct,
    comparisonMode: exactTopology ? 'exact-1to1' : 'nearest-vertex',
    baseline: {
      preset: ref.header.presetName,
      voxels: ref.header.voxelCount,
      skinVerts: ref.header.vertexCount,
      effectivePitch: r(ref.header.effectivePitch, 4),
      buildMs: r(ref.header.buildMs, 1),
      allMs: r(ref.header.timings.totalAllLayers, 2),
      noFasciaMs: r(ref.header.timings.totalNoFascia, 2),
      timings: ref.header.timings,
    },
    current: {
      preset: cur.header.presetName,
      voxels: cur.header.voxelCount,
      skinVerts: cur.header.vertexCount,
      effectivePitch: r(cur.header.effectivePitch, 4),
      buildMs: r(cur.header.buildMs, 1),
      allMs: r(cur.header.timings.totalAllLayers, 2),
      noFasciaMs: r(cur.header.timings.totalNoFascia, 2),
      timings: cur.header.timings,
    },
    speedup: {
      allLayers: r(speedupAll, 2),
      noFascia: r(speedupNoFascia, 2),
      build: r(cur.header.buildMs > 0 ? ref.header.buildMs / cur.header.buildMs : 0, 2),
    },
    summary: {
      meanDevMm: r(globalMeanMm, 3),
      rmsDevMm: r(globalRmsMm, 3),
      maxDevMm: r(globalMaxMm, 3),
      meanSoftDispMm: r(globalMeanSoftMm, 3),
      rmsSoftDispMm: r(globalRmsSoftMm, 3),
      maxSoftDispMm: r(globalMaxSoftMm, 3),
      devVsSoftMeanPct: r(softMeanPct, 2),
      devVsSoftRmsPct: r(softRmsPct, 2),
      devVsSoftMaxPct: r(softMaxPct, 2),
      worstFrameSoftRmsPct: r(worstFrameSoftRmsPct, 2),
      devVsMotionRmsPct: r(motionRmsPct, 2),
      devVsMotionMaxPct: r(motionMaxPct, 2),
      worstFrameMotionMaxPct: r(worstFrameMotionMaxPct, 2),
      devVsBodyHeightMaxPct: r((globalMaxDev / ref.header.bboxHeight) * 100, 3),
      worstFrame: worstGlobalFrame,
      worstVert: worstGlobalVert,
      worstZone: worstGlobalZone,
    },
    zoneBreakdown,
    perFrame,
  };
}

function printReport(rep: ReturnType<typeof compareRuns>): void {
  const s = rep.summary;
  const b = rep.baseline;
  const c = rep.current;
  console.log('\n================================================================================');
  console.log(` SKIN MESH RUN COMPARISON | ${b.preset} | mode=${rep.comparisonMode} | limit=${rep.maxDevPctThreshold}%`);
  console.log('================================================================================');
  console.log(
    ` Geometry : voxels ${b.voxels} -> ${c.voxels} | skinVerts ${b.skinVerts} -> ${c.skinVerts} | pitch ${b.effectivePitch} -> ${c.effectivePitch}`,
  );
  console.log(
    ` Timing   : all ${b.allMs.toFixed(2)}ms -> ${c.allMs.toFixed(2)}ms (${rep.speedup.allLayers.toFixed(2)}x) | noFascia ${b.noFasciaMs.toFixed(2)}ms -> ${c.noFasciaMs.toFixed(2)}ms (${rep.speedup.noFascia.toFixed(2)}x) | build ${rep.speedup.build.toFixed(2)}x`,
  );
  const bt = b.timings;
  const ct = c.timings;
  const st = (label: string, bv: number, cv: number) =>
    `${label}: ${bv.toFixed(2)}->${cv.toFixed(2)}ms (${cv > 0.001 ? (bv / cv).toFixed(1) : 'inf'}x)`;
  console.log(
    ` Stages   : ${st('fat', bt.fatSolver, ct.fatSolver)} | ${st('skin', bt.deformSkin, ct.deformSkin)} | ${st('fascia', bt.deformFascia, ct.deformFascia)}`,
  );
  console.log(
    `            ${st('skin>fat', bt.skinToFat, ct.skinToFat)} | ${st('musDef', bt.deformMuscles, ct.deformMuscles)} | ${st('musSim', bt.muscleSim, ct.muscleSim)}`,
  );
  console.log('\n Deviation Summary:');
  console.log(`   Euclidean (mm)         : mean=${s.meanDevMm}mm  rms=${s.rmsDevMm}mm  max=${s.maxDevMm}mm  (worst f${s.worstFrame} v${s.worstVert} ${s.worstZone})`);
  console.log(`   Baseline soft-disp(mm) : mean=${s.meanSoftDispMm}mm  rms=${s.rmsSoftDispMm}mm  max=${s.maxSoftDispMm}mm`);
  console.log(`   vs Soft-Tissue Disp    : mean=${s.devVsSoftMeanPct}%  rms=${s.devVsSoftRmsPct}%  worstFrameRms=${s.worstFrameSoftRmsPct}%  max/maxSoft=${s.devVsSoftMaxPct}%`);
  console.log(`   vs Full Run Motion     : rms=${s.devVsMotionRmsPct}%  max=${s.devVsMotionMaxPct}%  vsBodyHeightMax=${s.devVsBodyHeightMaxPct}%`);
  console.log('\n Per-Frame Breakdown:');
  console.log('  Frame | Phase | Mean(mm) | RMS(mm) | p95(mm) | Max(mm) | SoftRMS% | SoftMax% | MotMax% | WorstZone');
  console.log(' -------+-------+----------+---------+---------+---------+----------+----------+---------+-----------');
  for (const f of rep.perFrame) {
    console.log(
      ` ${String(f.frame).padStart(6)} | ${f.phase.toFixed(2).padStart(5)} | ${f.meanMm.toFixed(3).padStart(8)} | ${f.rmsMm.toFixed(3).padStart(7)} | ${f.p95Mm.toFixed(3).padStart(7)} | ${f.maxMm.toFixed(3).padStart(7)} | ${(f.devVsSoftRmsPct.toFixed(2) + '%').padStart(8)} | ${(f.devVsSoftMaxPct.toFixed(2) + '%').padStart(8)} | ${(f.devVsMotionMaxPct.toFixed(2) + '%').padStart(7)} | ${f.worstZone}`,
    );
  }
  console.log('\n Top Zones (max mm): ' + rep.zoneBreakdown.slice(0, 6).map((z) => `${z.zone}=${z.maxMm}mm`).join(', '));
  console.log(`\n VERDICT: ${rep.pass ? 'PASS' : 'FAIL'} (threshold <= ${rep.maxDevPctThreshold}%)\n`);
}

function main(): void {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(`Usage: npx tsx tools/compare-skin-run.ts [--record [path] | --compare [path]] [options]
  --record [path]      Record golden skin baseline (default: ${DEFAULT_BASELINE})
  --compare [path]     Compare current sim against baseline (default: ${DEFAULT_BASELINE})
  --preset <name>      Preset: ${Object.keys(PRESETS).join(', ')} (default: highfat_190_80)
  --fat <0..2>         Custom bodyFat override
  --muscle <0..2>      Custom muscleMass override
  --solver xpbd|legacy Fat solver (default: xpbd)
  --warmup <n>         Warmup frames (default: 15)
  --frames <n>         Measured run frames (default: 44, ~1 full stride cycle)
  --sample-every <n>   Sample interval in frames (default: 4)
  --max-dev-pct <n>    Acceptance deviation % threshold (default: 10)
  --json               Print JSON report
  --out <path>         Write JSON report to file`);
    return;
  }

  if (opts.mode === 'record') {
    const basePreset = PRESETS[opts.presetName] ?? { skeletonScale: 1.0, fatRounding: 0.85 };
    const run = captureRun({
      presetName: opts.presetName,
      bodyFat: opts.bodyFat,
      muscleMass: opts.muscleMass,
      skeletonScale: basePreset.skeletonScale,
      fatRounding: basePreset.fatRounding,
      solver: opts.solver,
      voxelPitch: opts.voxelPitch,
      dt: opts.dt,
      warmup: opts.warmup,
      frames: opts.frames,
      sampleEvery: opts.sampleEvery,
    });
    writeSnapshot(opts.filePath, run);
    const h = run.header;
    console.log(
      `Recorded baseline -> ${opts.filePath} | preset=${h.presetName} verts=${h.vertexCount} voxels=${h.voxelCount} samples=${h.sampledFrameIndices.length} all=${h.timings.totalAllLayers.toFixed(2)}ms noFascia=${h.timings.totalNoFascia.toFixed(2)}ms`,
    );
    return;
  }

  const ref = readSnapshot(opts.filePath);
  const rh = ref.header;
  const cur = captureRun({
    presetName: rh.presetName,
    bodyFat: rh.bodyFat,
    muscleMass: rh.muscleMass,
    skeletonScale: rh.skeletonScale,
    fatRounding: rh.fatRounding,
    solver: rh.solver,
    voxelPitch: rh.voxelPitch,
    dt: rh.dt,
    warmup: rh.warmup,
    frames: rh.frames,
    sampleEvery: rh.sampleEvery,
  });

  const report = compareRuns(ref, cur, opts.maxDevPct);
  if (opts.out) {
    const abs = resolve(opts.out);
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, JSON.stringify(report, null, 2) + '\n', 'utf8');
  }
  if (opts.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    printReport(report);
  }
  if (!report.pass) process.exit(1);
}

main();
