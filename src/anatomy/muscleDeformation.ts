/*
 * Purpose: Dual-quaternion skinning of muscle meshes with joint-zone weighting.
 * Inputs: MuscleDef, MuscleMeshData, MuscleSimBuffers, and bone skin matrices.
 * Outputs: Displaced muscle vertex positions/normals plus prepared dual-quat table.
 * To change muscle simulation stepping, edit musclePhysics.ts; not this file.
 */
import { clamp, getSharedBoneDualQuats } from './math';
import type { MuscleMeshData } from './muscleGeometry';
import type { MuscleSimBuffers } from './musclePhysics';
import { SimWasmArena } from './simWasmKernels';
import { MUSCLE_VERT_STRIDE } from './simWasmMuscleKernel';
import type { MuscleDef } from './types';

let _dqRef: Float32Array = new Float32Array(32 * 8);

const MUSCLE_WASM_MAX_SCRATCH_VERTS = 4096;
const MUSCLE_WASM_POOL_BYTES = 8 * 1024 * 1024;

interface MuscleWasmPool {
  generation: number;
  arena: SimWasmArena;
  paramsPtr: number;
  paramsF32: Float32Array;
  posOutPtr: number;
  posOutF32: Float32Array;
  normOutPtr: number;
  normOutF32: Float32Array;
  usedBytes: number;
  capacityBytes: number;
}

let _muscleWasmPool: MuscleWasmPool | null | undefined;
let _muscleWasmGen = 1;

function createMuscleWasmPool(): MuscleWasmPool | null {
  const scratchBytes = MUSCLE_WASM_MAX_SCRATCH_VERTS * 12 * 2 + 160;
  const totalBytes = scratchBytes + MUSCLE_WASM_POOL_BYTES;
  const arena = SimWasmArena.create(totalBytes);
  if (!arena) return null;
  const paramsPtr = arena.allocBytes(96);
  const posOutPtr = arena.allocBytes(MUSCLE_WASM_MAX_SCRATCH_VERTS * 12 + 16);
  const normOutPtr = arena.allocBytes(MUSCLE_WASM_MAX_SCRATCH_VERTS * 12 + 16);
  return {
    generation: _muscleWasmGen++,
    arena,
    paramsPtr,
    paramsF32: arena.f32(paramsPtr, 24),
    posOutPtr,
    posOutF32: arena.f32(posOutPtr, MUSCLE_WASM_MAX_SCRATCH_VERTS * 3),
    normOutPtr,
    normOutF32: arena.f32(normOutPtr, MUSCLE_WASM_MAX_SCRATCH_VERTS * 3),
    usedBytes: 0,
    capacityBytes: MUSCLE_WASM_POOL_BYTES,
  };
}

function getMuscleWasmPool(needBytes: number): MuscleWasmPool | null {
  if (_muscleWasmPool === null) return null;
  if (!_muscleWasmPool) {
    _muscleWasmPool = createMuscleWasmPool();
    return _muscleWasmPool;
  }
  if (_muscleWasmPool.usedBytes + needBytes + 16 > _muscleWasmPool.capacityBytes) {
    if (needBytes + 16 > MUSCLE_WASM_POOL_BYTES) return null;
    _muscleWasmPool = createMuscleWasmPool();
  }
  return _muscleWasmPool;
}

const SHORT_CROSS_JOINT_LIMB_KEYS = new Set([
  'coracobrachialis',
  'anconeus',
  'popliteus',
  'pronatorTeres',
  'adductor',
  'adductorLong',
  'adductorBrev',
  'pectineus',
]);

interface MuscleMeshCache {
  vCount: number;
  axialT: Float32Array;
  sinPiAxialT: Float32Array;
  distalWeight: Float32Array;
  /** Flat Catmull-Rom control points used to keep long muscle bridges taut under stretch. */
  stationCenters: Float32Array;
  posedStationCenters: Float32Array;
  stationCount: number;
  crossJoint: boolean;
  wasmGen: number;
  wasmVertsPtr: number;
  posSub: Float32Array | null;
  normSub: Float32Array | null;
}

const _muscleMeshCache = new WeakMap<MuscleMeshData, MuscleMeshCache>();

/**
 * Long limb muscles (`arm`, `forearm`, `thigh`, `calf`) run parallel to their primary shaft bone
 * (`boneId`) and only cross a hinge joint near their distal tendon (`axialT > 0.72`). Concentrating
 * DQS blending into that terminal joint zone prevents mid-belly bowing during deep elbow/knee bends.
 */
export function isShaftHuggingLimbMuscle(mus: MuscleDef): boolean {
  const reg = mus.region;
  if (reg !== 'arm' && reg !== 'forearm' && reg !== 'thigh' && reg !== 'calf') return false;
  const baseKey = mus.id.replace(/_[LRC]$/, '');
  return !SHORT_CROSS_JOINT_LIMB_KEYS.has(baseKey);
}

function getMuscleMeshCache(
  restMesh: MuscleMeshData,
  muscle: MuscleDef,
  crossJoint: boolean,
): MuscleMeshCache {
  const existing = _muscleMeshCache.get(restMesh);
  const vCount = restMesh.positions.length / 3;
  if (existing && existing.vCount === vCount && existing.crossJoint === crossJoint) {
    return existing;
  }

  const uvs = restMesh.uvs;
  const axialT = new Float32Array(vCount);
  const sinPiAxialT = new Float32Array(vCount);
  const distalWeight = new Float32Array(crossJoint ? vCount : 0);
  const stationCount = muscle.stations.length;
  const stationCenters = new Float32Array(stationCount * 3);
  const posedStationCenters = new Float32Array(stationCount * 3);
  for (let i = 0; i < stationCount; i++) {
    stationCenters.set(muscle.stations[i].center, i * 3);
  }

  let blendStart = 0.20;
  let blendSpan = 0.68;
  let maxDistalWeight = 1.0;
  if (crossJoint) {
    const shaftHugging = isShaftHuggingLimbMuscle(muscle);
    const distalIsUpperArm =
      muscle.distalBoneId === 'b_upperArmL' || muscle.distalBoneId === 'b_upperArmR';
    const proximalIsUpperArm =
      muscle.boneId === 'b_upperArmL' || muscle.boneId === 'b_upperArmR';
    const isProximalShoulderBridge =
      distalIsUpperArm && !proximalIsUpperArm && muscle.region !== 'arm' && muscle.region !== 'forearm';
    const isScapularCuffBridge = isProximalShoulderBridge && muscle.region === 'shoulder';
    const isMidShaftShoulderBridge =
      distalIsUpperArm && !proximalIsUpperArm && muscle.region === 'arm';
    const isShoulderCap = proximalIsUpperArm && muscle.region === 'shoulder';

    blendStart = isScapularCuffBridge
      ? 0.45
      : isProximalShoulderBridge
        ? 0.52
        : isMidShaftShoulderBridge
          ? 0.35
          : isShoulderCap
            ? 0.22
            : shaftHugging
              ? 0.72
              : 0.20;
    blendSpan = isScapularCuffBridge
      ? 0.55
      : isProximalShoulderBridge
        ? 0.48
        : isMidShaftShoulderBridge
          ? 0.65
          : isShoulderCap
            ? 0.60
            : shaftHugging
              ? 0.26
              : 0.68;
    maxDistalWeight = isScapularCuffBridge
      ? 0.94
      : isProximalShoulderBridge
        ? 0.85
        : isMidShaftShoulderBridge
          ? 0.92
          : 1.0;
  }

  for (let v = 0; v < vCount; v++) {
    const t = clamp((uvs[v * 2 + 1] ?? 0) / 3.0, 0, 1);
    axialT[v] = t;
    sinPiAxialT[v] = Math.sin(Math.PI * t);
    if (crossJoint) {
      const st = clamp((t - blendStart) / blendSpan, 0, 1);
      distalWeight[v] = st * st * (3 - 2 * st) * maxDistalWeight;
    }
  }

  const cache: MuscleMeshCache = {
    vCount,
    axialT,
    sinPiAxialT,
    distalWeight,
    stationCenters,
    posedStationCenters,
    stationCount,
    crossJoint,
    wasmGen: -1,
    wasmVertsPtr: 0,
    posSub: null,
    normSub: null,
  };
  _muscleMeshCache.set(restMesh, cache);
  return cache;
}

const _muscleCenterlineScratch = new Float32Array(3);
const _musclePosedCenterlineScratch = new Float32Array(3);

function evalMuscleCenterlineInto(
  points: Float32Array,
  pointCount: number,
  t: number,
  out: Float32Array,
): void {
  if (pointCount <= 0) { out[0] = 0; out[1] = 0; out[2] = 0; return; }
  if (pointCount === 1) {
    out[0] = points[0]; out[1] = points[1]; out[2] = points[2];
    return;
  }
  const scaled = clamp(t, 0, 1) * (pointCount - 1);
  const idx = Math.min(Math.floor(scaled), pointCount - 2);
  const u = scaled - idx;
  const i0 = Math.max(0, idx - 1) * 3;
  const i1 = idx * 3;
  const i2 = (idx + 1) * 3;
  const i3 = Math.min(pointCount - 1, idx + 2) * 3;
  const u2 = u * u;
  const u3 = u2 * u;
  for (let axis = 0; axis < 3; axis++) {
    const p0 = points[i0 + axis];
    const p1 = points[i1 + axis];
    const p2 = points[i2 + axis];
    const p3 = points[i3 + axis];
    out[axis] = 0.5 * (
      2 * p1 + (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3
    );
  }
}

function transformBonePointFromFlat(
  matrices: Float32Array,
  boneIndex: number,
  points: Float32Array,
  pointOffset: number,
  axis: 0 | 1 | 2,
): number {
  const o = boneIndex * 16;
  return matrices[o + axis] * points[pointOffset] +
    matrices[o + 4 + axis] * points[pointOffset + 1] +
    matrices[o + 8 + axis] * points[pointOffset + 2] +
    matrices[o + 12 + axis];
}

function ensureMuscleWasmVerts(
  cache: MuscleMeshCache,
  restPos: Float32Array,
  restNorm: Float32Array,
): MuscleWasmPool | null {
  const vCount = cache.vCount;
  if (vCount <= 0 || vCount > MUSCLE_WASM_MAX_SCRATCH_VERTS) return null;
  if (_muscleWasmPool && cache.wasmGen === _muscleWasmPool.generation) {
    return _muscleWasmPool;
  }
  const paddedVCount = (vCount + 3) & ~3;
  const bytes = paddedVCount * MUSCLE_VERT_STRIDE;
  const pool = getMuscleWasmPool(bytes);
  if (!pool) return null;
  const ptr = pool.arena.allocBytes(bytes);
  pool.usedBytes += bytes + 16;
  const dst = pool.arena.f32(ptr, paddedVCount * 9);
  const { axialT, sinPiAxialT, distalWeight, crossJoint } = cache;
  for (let v = 0; v < paddedVCount; v++) {
    const block = (v >> 2) * 36;
    const lane = v & 3;
    if (v < vCount) {
      const v3 = v * 3;
      dst[block + lane] = restPos[v3];
      dst[block + 4 + lane] = restPos[v3 + 1];
      dst[block + 8 + lane] = restPos[v3 + 2];
      dst[block + 12 + lane] = restNorm[v3];
      dst[block + 16 + lane] = restNorm[v3 + 1];
      dst[block + 20 + lane] = restNorm[v3 + 2];
      dst[block + 24 + lane] = axialT[v];
      dst[block + 28 + lane] = sinPiAxialT[v];
      dst[block + 32 + lane] = crossJoint ? distalWeight[v] : 0;
    } else {
      dst[block + lane] = 0;
      dst[block + 4 + lane] = 0;
      dst[block + 8 + lane] = 0;
      dst[block + 12 + lane] = 0;
      dst[block + 16 + lane] = 1;
      dst[block + 20 + lane] = 0;
      dst[block + 24 + lane] = 0;
      dst[block + 28 + lane] = 0;
      dst[block + 32 + lane] = 0;
    }
  }
  cache.wasmGen = pool.generation;
  cache.wasmVertsPtr = ptr;
  const n3 = vCount * 3;
  cache.posSub = pool.posOutF32.subarray(0, n3);
  cache.normSub = pool.normOutF32.subarray(0, n3);
  return pool;
}

/**
 * Prepares the shared unit dual-quaternion table once per frame so
 * `deformMuscleMeshData(..., skipDqBuild = true)` avoids repeated matrix conversion.
 */
export function prepareMuscleBoneDualQuats(boneSkinMatrices: Float32Array): number {
  const { dq, boneCount } = getSharedBoneDualQuats(boneSkinMatrices);
  _dqRef = dq;
  return boneCount;
}

/**
 * Deforms a single procedural muscle mesh in real time with zero per-frame allocation:
 * - Dual-quaternion blends proximal & distal bone matrices across multi-joint muscles
 * - Applies mid-belly Poisson radial bulge, inertial lag wobble, bone-wrap clearance & poke indent
 * - Writes smoothed normals directly into `outNormals`.
 */
export function deformMuscleMeshData(
  restMesh: MuscleMeshData,
  muscleIndex: number,
  muscle: MuscleDef,
  boneIdxById: Map<string, number>,
  boneSkinMatrices: Float32Array,
  sim: MuscleSimBuffers | null,
  outPositions: Float32Array,
  outNormals: Float32Array,
  active: boolean,
  skipDqBuild = false,
): void {
  if (!active || !sim) {
    outPositions.set(restMesh.positions);
    outNormals.set(restMesh.normals);
    return;
  }

  if (!skipDqBuild) {
    prepareMuscleBoneDualQuats(boneSkinMatrices);
  }
  const dq = _dqRef;

  const pIdx =
    muscleIndex < sim.proxBoneIndices.length
      ? sim.proxBoneIndices[muscleIndex]
      : (boneIdxById.get(muscle.boneId) ?? 0);
  const dIdx =
    muscleIndex < sim.distBoneIndices.length
      ? sim.distBoneIndices[muscleIndex]
      : (boneIdxById.get(muscle.distalBoneId ?? muscle.boneId) ?? pIdx);
  const crossJoint = dIdx !== pIdx;
  const baseMuscleId = muscle.id.replace(/_[LRC]$/, '');
  const tensionBridge = crossJoint && (baseMuscleId === 'lat' || baseMuscleId === 'latLat');

  const bulge = sim.contractionBulges[muscleIndex] ?? 0;
  const pokeIn = sim.pokeIndent[muscleIndex] ?? 0;
  const radialScale = bulge * 0.024 - pokeIn;
  const hasRadial = radialScale > 1e-6 || radialScale < -1e-6;
  const flexBiasShift = bulge > 0 ? bulge * 0.14 : 0;
  const m3 = muscleIndex * 3;
  const shiftX = (sim.bellyLag[m3] ?? 0) + (sim.boneWrapPush[m3] ?? 0);
  const shiftY = (sim.bellyLag[m3 + 1] ?? 0) + (sim.boneWrapPush[m3 + 1] ?? 0);
  const shiftZ = (sim.bellyLag[m3 + 2] ?? 0) + (sim.boneWrapPush[m3 + 2] ?? 0);

  const restPos = restMesh.positions;
  const restNorm = restMesh.normals;
  const cache = getMuscleMeshCache(restMesh, muscle, crossJoint);
  const { vCount, axialT, sinPiAxialT, distalWeight } = cache;

  const pOff = pIdx * 8;
  const r0x = dq[pOff];
  const r0y = dq[pOff + 1];
  const r0z = dq[pOff + 2];
  const r0w = dq[pOff + 3];
  const d0x = dq[pOff + 4];
  const d0y = dq[pOff + 5];
  const d0z = dq[pOff + 6];
  const d0w = dq[pOff + 7];
  const hasBias = flexBiasShift > 1e-4;
  if (tensionBridge) {
    // Latissimus stations 0..N-2 are thoracic/fascial path guides; only the final
    // station is the humeral insertion. Transforming those anchors independently
    // preserves the anatomical wrap while letting the muscle lengthen with the arm.
    for (let station = 0; station < cache.stationCount; station++) {
      const pointOffset = station * 3;
      const anchorBone = station === cache.stationCount - 1 ? dIdx : pIdx;
      cache.posedStationCenters[pointOffset] = transformBonePointFromFlat(
        boneSkinMatrices, anchorBone, cache.stationCenters, pointOffset, 0,
      );
      cache.posedStationCenters[pointOffset + 1] = transformBonePointFromFlat(
        boneSkinMatrices, anchorBone, cache.stationCenters, pointOffset, 1,
      );
      cache.posedStationCenters[pointOffset + 2] = transformBonePointFromFlat(
        boneSkinMatrices, anchorBone, cache.stationCenters, pointOffset, 2,
      );
    }
  }

  const wasmPool = tensionBridge ? null : ensureMuscleWasmVerts(cache, restPos, restNorm);
  if (wasmPool) {
    const pf = wasmPool.paramsF32;
    pf[0] = r0x; pf[1] = r0y; pf[2] = r0z; pf[3] = r0w;
    pf[4] = d0x; pf[5] = d0y; pf[6] = d0z; pf[7] = d0w;
    if (crossJoint) {
      const dOff = dIdx * 8;
      const qrxD = dq[dOff];
      const qryD = dq[dOff + 1];
      const qrzD = dq[dOff + 2];
      const qrwD = dq[dOff + 3];
      const s = r0x * qrxD + r0y * qryD + r0z * qrzD + r0w * qrwD < 0 ? -1 : 1;
      pf[8] = qrxD * s; pf[9] = qryD * s; pf[10] = qrzD * s; pf[11] = qrwD * s;
      pf[12] = dq[dOff + 4] * s; pf[13] = dq[dOff + 5] * s; pf[14] = dq[dOff + 6] * s; pf[15] = dq[dOff + 7] * s;
    }
    pf[16] = flexBiasShift;
    pf[17] = radialScale;
    pf[18] = shiftX;
    pf[19] = shiftY;
    pf[20] = shiftZ;
    const flags = (crossJoint ? 1 : 0) | (hasBias ? 2 : 0) | (hasRadial ? 4 : 0);
    wasmPool.arena.exports.deformMuscle(
      cache.wasmVertsPtr,
      wasmPool.posOutPtr,
      wasmPool.normOutPtr,
      wasmPool.paramsPtr,
      vCount,
      flags,
    );
    outPositions.set(cache.posSub!);
    outNormals.set(cache.normSub!);
    return;
  }

  const xx = r0x * r0x, yy = r0y * r0y, zz = r0z * r0z;
  const xy = r0x * r0y, xz = r0x * r0z, yz = r0y * r0z;
  const wx0 = r0w * r0x, wy0 = r0w * r0y, wz0 = r0w * r0z;
  const m00 = 1 - 2 * (yy + zz), m01 = 2 * (xy - wz0), m02 = 2 * (xz + wy0);
  const m10 = 2 * (xy + wz0), m11 = 1 - 2 * (xx + zz), m12 = 2 * (yz - wx0);
  const m20 = 2 * (xz - wy0), m21 = 2 * (yz + wx0), m22 = 1 - 2 * (xx + yy);
  const t0x = 2.0 * (-d0w * r0x + d0x * r0w - d0y * r0z + d0z * r0y);
  const t0y = 2.0 * (-d0w * r0y + d0x * r0z + d0y * r0w - d0z * r0x);
  const t0z = 2.0 * (-d0w * r0z - d0x * r0y + d0y * r0x + d0z * r0w);

  if (!crossJoint) {
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const rx = restPos[v3], ry = restPos[v3 + 1], rz = restPos[v3 + 2];
      const nx = restNorm[v3], ny = restNorm[v3 + 1], nz = restNorm[v3 + 2];
      const rnx = m00 * nx + m01 * ny + m02 * nz;
      const rny = m10 * nx + m11 * ny + m12 * nz;
      const rnz = m20 * nx + m21 * ny + m22 * nz;
      outNormals[v3] = rnx;
      outNormals[v3 + 1] = rny;
      outNormals[v3 + 2] = rnz;

      const sEnv = sinPiAxialT[v];
      let env = sEnv;
      if (hasBias) {
        let tShaped = axialT[v] - flexBiasShift * sEnv;
        if (tShaped < 0) tShaped = 0;
        else if (tShaped > 1) tShaped = 1;
        const u = tShaped * (1 - tShaped);
        env = (16 * u) / (5 - 4 * u);
      }

      let wx = m00 * rx + m01 * ry + m02 * rz + t0x + shiftX * env;
      let wy = m10 * rx + m11 * ry + m12 * rz + t0y + shiftY * env;
      let wz = m20 * rx + m21 * ry + m22 * rz + t0z + shiftZ * env;
      if (hasRadial) {
        const ro = env * radialScale;
        wx += rnx * ro;
        wy += rny * ro;
        wz += rnz * ro;
      }
      outPositions[v3] = wx;
      outPositions[v3 + 1] = wy;
      outPositions[v3 + 2] = wz;
    }
  } else {
    const dOff = dIdx * 8;
    const qrxD = dq[dOff];
    const qryD = dq[dOff + 1];
    const qrzD = dq[dOff + 2];
    const qrwD = dq[dOff + 3];
    const d1x = dq[dOff + 4];
    const d1y = dq[dOff + 5];
    const d1z = dq[dOff + 6];
    const d1w = dq[dOff + 7];
    const dqSign = r0x * qrxD + r0y * qryD + r0z * qrzD + r0w * qrwD < 0 ? -1 : 1;

    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const rx = restPos[v3], ry = restPos[v3 + 1], rz = restPos[v3 + 2];
      const nx = restNorm[v3], ny = restNorm[v3 + 1], nz = restNorm[v3 + 2];
      const wD = distalWeight[v];
      let brx = r0x, bry = r0y, brz = r0z, brw = r0w;
      let bdx = d0x, bdy = d0y, bdz = d0z, bdw = d0w;
      if (wD > 1e-6) {
        const wP = 1 - wD;
        const wDs = wD * dqSign;
        brx = r0x * wP + qrxD * wDs;
        bry = r0y * wP + qryD * wDs;
        brz = r0z * wP + qrzD * wDs;
        brw = r0w * wP + qrwD * wDs;
        bdx = d0x * wP + d1x * wDs;
        bdy = d0y * wP + d1y * wDs;
        bdz = d0z * wP + d1z * wDs;
        bdw = d0w * wP + d1w * wDs;
        const len = Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw);
        const invLen = len > 0 ? 1.0 / len : 1.0;
        brx *= invLen; bry *= invLen; brz *= invLen; brw *= invLen;
        bdx *= invLen; bdy *= invLen; bdz *= invLen; bdw *= invLen;
      }

      const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
      const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
      const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);
      const ux = bry * rz - brz * ry + brw * rx;
      const uy = brz * rx - brx * rz + brw * ry;
      const uz = brx * ry - bry * rx + brw * rz;
      let wx = rx + 2.0 * (bry * uz - brz * uy) + tx;
      let wy = ry + 2.0 * (brz * ux - brx * uz) + ty;
      let wz = rz + 2.0 * (brx * uy - bry * ux) + tz;

      const nux = bry * nz - brz * ny + brw * nx;
      const nuy = brz * nx - brx * nz + brw * ny;
      const nuz = brx * ny - bry * nx + brw * nz;
      const rnx = nx + 2.0 * (bry * nuz - brz * nuy);
      const rny = ny + 2.0 * (brz * nux - brx * nuz);
      const rnz = nz + 2.0 * (brx * nuy - bry * nux);

      // For latissimus, drive the centerline from its actual station anchors:
      // torso-side stations follow the thorax, while only the terminal insertion
      // follows the humerus. DQS is retained for cross-section orientation, but
      // its interpolated translation is not allowed to invent an outward belly arc.
      if (tensionBridge) {
        const t = axialT[v];
        evalMuscleCenterlineInto(cache.stationCenters, cache.stationCount, t, _muscleCenterlineScratch);
        evalMuscleCenterlineInto(cache.posedStationCenters, cache.stationCount, t, _musclePosedCenterlineScratch);
        const ox = rx - _muscleCenterlineScratch[0];
        const oy = ry - _muscleCenterlineScratch[1];
        const oz = rz - _muscleCenterlineScratch[2];
        const ux = bry * oz - brz * oy + brw * ox;
        const uy = brz * ox - brx * oz + brw * oy;
        const uz = brx * oy - bry * ox + brw * oz;
        wx = _musclePosedCenterlineScratch[0] + ox + 2.0 * (bry * uz - brz * uy);
        wy = _musclePosedCenterlineScratch[1] + oy + 2.0 * (brz * ux - brx * uz);
        wz = _musclePosedCenterlineScratch[2] + oz + 2.0 * (brx * uy - bry * ux);
      }

      outNormals[v3] = rnx;
      outNormals[v3 + 1] = rny;
      outNormals[v3 + 2] = rnz;

      const sEnv = sinPiAxialT[v];
      let env = sEnv;
      if (hasBias) {
        let tShaped = axialT[v] - flexBiasShift * sEnv;
        if (tShaped < 0) tShaped = 0;
        else if (tShaped > 1) tShaped = 1;
        const u = tShaped * (1 - tShaped);
        env = (16 * u) / (5 - 4 * u);
      }
      if (hasRadial) {
        const ro = env * radialScale;
        wx += rnx * ro;
        wy += rny * ro;
        wz += rnz * ro;
      }
      outPositions[v3] = wx + shiftX * env;
      outPositions[v3 + 1] = wy + shiftY * env;
      outPositions[v3 + 2] = wz + shiftZ * env;
    }
  }
}
