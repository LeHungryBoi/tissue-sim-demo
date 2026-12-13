/*
 * Purpose: XPBD fat solver internals: fused SoA viscoelastic integration and degree-weighted
 *          Jacobi XPBD constraint projection (WebAssembly f32 accelerated with JS fallback).
 * Inputs: FatSimBuffers, MuscleSimBuffers, FatVoxel[], subDt, physics scales, poke input.
 * Outputs: Mutated voxel positions/velocities in the fat simulation buffers.
 * To change buffer layout or frame order, edit softBody.ts; not this solver file.
 */
import type { MuscleSimBuffers } from './musclePhysics';
import { computeFatDampingRatio, type ActivePokeInput } from './pokeProbe';
import type { SelfCollisionContext } from './selfCollision';
import { FAT_MUS_STRIDE, FAT_STATE_STRIDE, FAT_STATIC_STRIDE } from './simWasmFatKernels';
import { SimWasmArena } from './simWasmKernels';
import {
  computeRawInnerCap,
  DEFAULT_FAT_SWING_TUNING,
  type FatSwingTuning,
} from './skinSwingHeatmap';
import type { FatSimBuffers } from './softBody';
import type { FatVoxel } from './types';

const MAX_WASM_FAT_BONES = 32;
const DEFAULT_WASM_FAT_MUSCLES = 256;

/** Shared calibrated Jacobi XPBD parameters (used by both CPU WASM/JS and WebGPU paths). */
export const FAT_XPBD_SOLVER_ITERS = 3;
export const FAT_XPBD_JACOBI_D_SCALE = 0.42;
export const FAT_XPBD_EDGE_ALPHA_SCALE = 0.80;
/**
 * Each central stella-octangula tet has 2x the volume of a Freudenthal tet, so its volume
 * gradient squared norm ||g||^2 is 0.25x as large and there are 3x fewer tets per cube cell.
 */
export const FAT_XPBD_TET_ALPHA_SCALE = 0.25;
export const FAT_XPBD_TET_SCALE = 3.0;
export const FAT_XPBD_VEL_TRANSFER = 0.24;
export const FAT_XPBD_MAX_ITER_CORR = 0.014;

/**
 * Integrates voxel viscoelastic spring-damper state with in-loop muscle-wall floor clamping.
 * Running `repeatCount = 2` with `subDt = dt / 2` preserves the exact implicit-Euler stability
 * and damping profile of a 2-substep loop in a single cache-local pass over the SoA arrays.
 */
export function integrateViscoelasticVoxels(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  subDt: number,
  softScale: number,
  dampRatioBase: number,
  couplingStrength: number,
  jScale: number,
  running: boolean,
  poke: ActivePokeInput | null,
  muscleSim: MuscleSimBuffers | null,
  fasciaBiasScale = 0.55,
  repeatCount = 1,
  tuning: FatSwingTuning = DEFAULT_FAT_SWING_TUNING,
): void {
  const n = voxels.length;
  const soa = sim.soa;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);
  const pokeR = poke ? Math.max(0.02, poke.radius) : 0.08;
  const pokeRSq = pokeR * pokeR;
  const invPokeR = 1 / pokeR;
  const pokeX = poke ? poke.worldPos[0] : 0;
  const pokeY = poke ? poke.worldPos[1] : 0;
  const pokeZ = poke ? poke.worldPos[2] : 0;
  const pokeDx = poke ? poke.dir[0] : 0;
  const pokeDy = poke ? poke.dir[1] : 0;
  const pokeDz = poke ? poke.dir[2] : 0;
  const pokeDepth = poke ? poke.depth : 0;
  const kPoke = 11500.0 * (0.65 + 0.35 * softScale);

  const omegaScale =
    (1.0 + tuning.couplingStiff * couplingStrength) / Math.sqrt(0.55 + 0.45 * softScale);
  const runDampScale = running ? tuning.runDamping : 1.0;
  const pullCoupling = (0.35 + 0.40 * couplingStrength) * tuning.skinPullScale;
  const inertiaXZ = tuning.inertiaXZ;
  const inertiaY = tuning.inertiaY;
  const depthSwing = tuning.depthSwing;
  const depthAnchorDrop = tuning.depthAnchorDrop;
  const subDtSq = subDt * subDt;

  const {
    stiffness,
    fasciaBias,
    muscleDist,
    floorClearScaled,
    nearestMuscleIndex,
    muscleInfluence,
  } = soa;
  const accelX = sim.accelX;
  const accelY = sim.accelY;
  const accelZ = sim.accelZ;
  const skinPullForce = sim.skinPullForce;
  const voxelDisp = sim.voxelDisp;
  const voxelVel = sim.voxelVel;
  const anchorWorldPos = sim.anchorWorldPos;
  const worldNormal = sim.worldNormal;
  const mCount = muscleSim ? muscleSim.muscleCount : 0;
  const mPoke = muscleSim ? muscleSim.pokeIndent : null;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let stiff = stiffness[i] + fasciaBias[i] * fasciaBiasScale;
    if (stiff > 0.96) stiff = 0.96;
    const rawT = (muscleDist[i] - 0.004) / 0.11;
    const tNorm = rawT <= 0 ? 0 : rawT >= 1 ? 1 : rawT;
    const dGain = 0.18 + depthSwing * tNorm;
    const tAnchor = 1.0 - depthAnchorDrop * tNorm;
    const complianceGain = (1.0 - stiff * 0.88) * jScale * dGain;
    const omega = (28.0 + stiff * 48.0) * omegaScale * tAnchor;
    const omegaSq = omega * omega;
    const zeta = computeFatDampingRatio(dampRatioBase, stiff) * runDampScale;
    const damping = 2.0 * zeta * omega;
    const skinPullGain = omegaSq * pullCoupling * (1.0 - stiff * 0.68);
    const baseFx = -accelX[i] * complianceGain * inertiaXZ + skinPullForce[i3] * skinPullGain;
    const baseFy = -accelY[i] * complianceGain * inertiaY + skinPullForce[i3 + 1] * skinPullGain;
    const baseFz = -accelZ[i] * complianceGain * inertiaXZ + skinPullForce[i3 + 2] * skinPullGain;
    const invDenom = 1.0 / (1.0 + damping * subDt + omegaSq * subDtSq);

    let dx = voxelDisp[i3];
    let dy = voxelDisp[i3 + 1];
    let dz = voxelDisp[i3 + 2];
    let vx = voxelVel[i3];
    let vy = voxelVel[i3 + 1];
    let vz = voxelVel[i3 + 2];

    const nx = worldNormal[i3];
    const ny = worldNormal[i3 + 1];
    const nz = worldNormal[i3 + 2];
    let floorScaled = floorClearScaled[i];
    if (mPoke) {
      const mIdx = nearestMuscleIndex[i];
      if (mIdx >= 0 && mIdx < mCount) {
        floorScaled += mPoke[mIdx] * 0.55 * muscleInfluence[i];
      }
    }
    const minOffset = -(floorScaled > 0.003 ? floorScaled : 0.003);

    let targetIndent = 0;
    if (pokeActive) {
      const px = anchorWorldPos[i3] - pokeX;
      const py = anchorWorldPos[i3 + 1] - pokeY;
      const pz = anchorWorldPos[i3 + 2] - pokeZ;
      const dSq = px * px + py * py + pz * pz;
      if (dSq < pokeRSq) {
        const t = Math.sqrt(dSq) * invPokeR;
        const falloff = 0.5 * (1 + Math.cos(Math.PI * t));
        targetIndent = pokeDepth * falloff * (1.0 - stiff * 0.72);
      }
    }

    for (let rep = 0; rep < repeatCount; rep++) {
      let fx = baseFx;
      let fy = baseFy;
      let fz = baseFz;
      if (targetIndent > 0) {
        const curProj = dx * pokeDx + dy * pokeDy + dz * pokeDz;
        const gap = targetIndent - curProj;
        if (gap > 0) {
          const pk = gap * kPoke;
          fx += pokeDx * pk;
          fy += pokeDy * pk;
          fz += pokeDz * pk;
        }
      }

      vx = (vx + (fx - omegaSq * dx) * subDt) * invDenom;
      vy = (vy + (fy - omegaSq * dy) * subDt) * invDenom;
      vz = (vz + (fz - omegaSq * dz) * subDt) * invDenom;
      dx += vx * subDt;
      dy += vy * subDt;
      dz += vz * subDt;

      const normalOffset = dx * nx + dy * ny + dz * nz;
      if (normalOffset < minOffset) {
        const correction = minOffset - normalOffset;
        dx += correction * nx;
        dy += correction * ny;
        dz += correction * nz;
        const normalVelocity = vx * nx + vy * ny + vz * nz;
        if (normalVelocity < 0) {
          const dampVn = normalVelocity * 0.96;
          vx -= dampVn * nx;
          vy -= dampVn * ny;
          vz -= dampVn * nz;
        }
      }
    }

    voxelDisp[i3] = dx;
    voxelDisp[i3 + 1] = dy;
    voxelDisp[i3 + 2] = dz;
    voxelVel[i3] = vx;
    voxelVel[i3 + 1] = vy;
    voxelVel[i3 + 2] = vz;
  }
}

interface FatJacobiCache {
  vCount: number;
  edgeCount: number;
  tetCount: number;
  paddedEdgeCount: number;
  paddedTetCount: number;
  stiffVersion: number;
  jacobiWeights: Float32Array;
  arena: SimWasmArena | null;
  posPtr: number;
  corrPtr: number;
  jwPtr: number;
  edgesPtr: number;
  tetsPtr: number;
  eLamPtr: number;
  tLamPtr: number;
  // Full-step WASM buffers (Stage 1 + integrate + post-XPBD + self-collision + Stage 3)
  staticPtr: number;
  statePtr: number;
  dqPtr: number;
  musStatePtr: number;
  musCapacity: number;
  pullPtr: number;
  skinDispPtr: number;
  dispOutPtr: number;
  capPtr: number;
  partOffPtr: number;
  partListPtr: number;
  jointsPtr: number;
  paramsPtr: number;
  canFullWasm: boolean;
  packedBoneCount: number;
  stateSynced: boolean;
  lastStepCounter: number;
  posView: Float32Array;
  worldPosView: Float32Array;
  corrView: Float32Array;
  eLamView: Float32Array;
  tLamView: Float32Array;
  edgesI32: Int32Array;
  edgesF32: Float32Array;
  tetsI32: Int32Array;
  tetsF32: Float32Array;
  staticF32: Float32Array;
  staticI32: Int32Array;
  staticU8: Uint8Array;
  stateF32: Float32Array;
  dqView: Float32Array;
  musStateView: Float32Array;
  pullView: Float32Array;
  skinDispView: Float32Array;
  dispOutView: Float32Array;
  capView: Float32Array;
  partOffView: Uint8Array;
  partListView: Uint8Array;
  jointsView: Float32Array;
  paramsF32: Float32Array;
  paramsI32: Int32Array;
}

const _fatJacobiCache = new WeakMap<FatSimBuffers, FatJacobiCache>();
let _fallbackWorldPos = new Float32Array(0);

function syncWasmBoneIndices(cache: FatJacobiCache, sim: FatSimBuffers, boneCount: number): void {
  const maxBone = Math.max(0, boneCount - 1);
  const { boneIndex1, boneIndex2 } = sim.soa;
  const u8 = cache.staticU8;
  for (let i = 0; i < cache.vCount; i++) {
    const o = i * FAT_STATIC_STRIDE;
    const r1 = boneIndex1[i];
    const r2 = boneIndex2[i];
    u8[o + 28] = r1 < 0 ? 0 : r1 > maxBone ? maxBone : r1;
    u8[o + 29] = r2 < 0 ? 0 : r2 > maxBone ? maxBone : r2;
  }
  cache.packedBoneCount = boneCount;
}

function syncWasmConstraints(cache: FatJacobiCache, sim: FatSimBuffers): void {
  if (!cache.arena) {
    cache.stiffVersion = sim.soa.stiffVersion;
    return;
  }
  const soa = sim.soa;
  if (cache.canFullWasm) {
    const stF32 = cache.staticF32;
    const stiff = soa.stiffness;
    const strideF = FAT_STATIC_STRIDE >> 2;
    for (let i = 0; i < cache.vCount; i++) {
      stF32[i * strideF + 11] = stiff[i];
    }
  }
  const restLen = sim.edgeRestLengths;
  const edges = sim.constraintEdges;
  const eI32 = cache.edgesI32;
  const eF32 = cache.edgesF32;
  const eBlocks = cache.paddedEdgeCount >> 2;
  for (let b = 0; b < eBlocks; b++) {
    const o = b * 24;
    const base = b * 4;
    for (let k = 0; k < 4; k++) {
      const e = base + k;
      if (e < cache.edgeCount) {
        const e2 = e * 2;
        eI32[o + k] = edges[e2] * 16;
        eI32[o + 4 + k] = edges[e2 + 1] * 16;
        eF32[o + 8 + k] = restLen[e];
        eF32[o + 12 + k] = soa.edgeInvMassA[e];
        eF32[o + 16 + k] = soa.edgeInvMassB[e];
        eF32[o + 20 + k] = soa.edgeStiffFactor[e];
      } else {
        eI32[o + k] = 0;
        eI32[o + 4 + k] = 0;
        eF32[o + 8 + k] = 1;
        eF32[o + 12 + k] = 0;
        eF32[o + 16 + k] = 0;
        eF32[o + 20 + k] = 0;
      }
    }
  }

  const tets = sim.tetrahedra;
  const tI32 = cache.tetsI32;
  const tF32 = cache.tetsF32;
  const tBlocks = cache.paddedTetCount >> 2;
  for (let b = 0; b < tBlocks; b++) {
    const o = b * 40;
    const base = b * 4;
    for (let k = 0; k < 4; k++) {
      const t = base + k;
      if (t < cache.tetCount) {
        const t4 = t * 4;
        tI32[o + k] = tets[t4] * 16;
        tI32[o + 4 + k] = tets[t4 + 1] * 16;
        tI32[o + 8 + k] = tets[t4 + 2] * 16;
        tI32[o + 12 + k] = tets[t4 + 3] * 16;
        tF32[o + 16 + k] = soa.tetInvSixRest[t];
        tF32[o + 20 + k] = soa.tetW0[t];
        tF32[o + 24 + k] = soa.tetW1[t];
        tF32[o + 28 + k] = soa.tetW2[t];
        tF32[o + 32 + k] = soa.tetW3[t];
        tF32[o + 36 + k] = soa.tetStiffFactor[t];
      } else {
        tI32[o + k] = 0;
        tI32[o + 4 + k] = 0;
        tI32[o + 8 + k] = 0;
        tI32[o + 12 + k] = 0;
        tF32[o + 16 + k] = 0;
        tF32[o + 20 + k] = 0;
        tF32[o + 24 + k] = 0;
        tF32[o + 28 + k] = 0;
        tF32[o + 32 + k] = 0;
        tF32[o + 36 + k] = 0;
      }
    }
  }
  cache.stiffVersion = soa.stiffVersion;
}

function getFatJacobiCache(sim: FatSimBuffers): FatJacobiCache {
  const vCount = sim.voxelCount;
  const edgeCount = sim.edgeRestLengths.length;
  const tetCount = sim.tetraRestVolumes.length;
  const existing = _fatJacobiCache.get(sim);
  if (
    existing &&
    existing.vCount === vCount &&
    existing.edgeCount === edgeCount &&
    existing.tetCount === tetCount
  ) {
    if (existing.stiffVersion !== sim.soa.stiffVersion) {
      syncWasmConstraints(existing, sim);
    }
    return existing;
  }

  const deg = new Uint32Array(vCount);
  const edges = sim.constraintEdges;
  for (let e = 0; e < edgeCount; e++) {
    deg[edges[e * 2]]++;
    deg[edges[e * 2 + 1]]++;
  }
  const tets = sim.tetrahedra;
  for (let t = 0; t < tetCount; t++) {
    const t4 = t * 4;
    deg[tets[t4]]++;
    deg[tets[t4 + 1]]++;
    deg[tets[t4 + 2]]++;
    deg[tets[t4 + 3]]++;
  }

  const soa = sim.soa;
  let maxM = -1;
  for (let i = 0; i < vCount; i++) {
    if (soa.nearestMuscleIndex[i] > maxM) maxM = soa.nearestMuscleIndex[i];
  }
  const musCapacity = Math.max(DEFAULT_WASM_FAT_MUSCLES, maxM + 1);
  const paddedEdgeCount = (edgeCount + 3) & ~3;
  const paddedTetCount = (tetCount + 3) & ~3;

  const totalBytes =
    vCount * 16 + // pos (16B strided during XPBD -> 12B packed in-place)
    vCount * 16 + // corr (16B strided)
    vCount * 4 + // jw
    paddedEdgeCount * 24 + // edges (96B AoSoA-4 blocks)
    paddedTetCount * 40 + // tets (160B AoSoA-4 blocks)
    paddedEdgeCount * 4 + // eLam
    paddedTetCount * 4 + // tLam
    vCount * FAT_STATIC_STRIDE + // static
    vCount * FAT_STATE_STRIDE + // state
    MAX_WASM_FAT_BONES * 32 + // dq
    musCapacity * FAT_MUS_STRIDE + // musState
    (vCount * 12 + 16) + // pull (+tail pad for v128Load)
    (vCount * 12 + 16) + // skinDisp (+tail pad for v128Store)
    (vCount * 12 + 16) + // dispOut (+tail pad for v128Store)
    12 * 16 * 4 + // capData
    16 + 112 + // partOff + partList
    64 + // joints
    128 + // params
    1024;
  const arena = SimWasmArena.create(totalBytes);

  if (arena) {
    const posPtr = arena.allocBytes(vCount * 16);
    const corrPtr = arena.allocBytes(vCount * 16);
    const jwPtr = arena.allocBytes(vCount * 4);
    const edgesPtr = arena.allocBytes(paddedEdgeCount * 24);
    const tetsPtr = arena.allocBytes(paddedTetCount * 40);
    const eLamPtr = arena.allocBytes(paddedEdgeCount * 4);
    const tLamPtr = arena.allocBytes(paddedTetCount * 4);
    const staticPtr = arena.allocBytes(vCount * FAT_STATIC_STRIDE);
    const statePtr = arena.allocBytes(vCount * FAT_STATE_STRIDE);
    const dqPtr = arena.allocBytes(MAX_WASM_FAT_BONES * 32);
    const musStatePtr = arena.allocBytes(musCapacity * FAT_MUS_STRIDE);
    const pullPtr = arena.allocBytes(vCount * 12 + 16);
    const skinDispPtr = arena.allocBytes(vCount * 12 + 16);
    const dispOutPtr = arena.allocBytes(vCount * 12 + 16);
    const capPtr = arena.allocBytes(12 * 16 * 4);
    const partOffPtr = arena.allocBytes(16);
    const partListPtr = arena.allocBytes(112);
    const jointsPtr = arena.allocBytes(64);
    const paramsPtr = arena.allocBytes(128);

    const jw = arena.f32(jwPtr, vCount);
    for (let i = 0; i < vCount; i++) {
      const d = deg[i] * FAT_XPBD_JACOBI_D_SCALE;
      jw[i] = d > 1 ? 1 / d : 1;
    }

    const staticF32 = arena.f32(staticPtr, vCount * (FAT_STATIC_STRIDE >> 2));
    const staticI32 = arena.i32(staticPtr, vCount * (FAT_STATIC_STRIDE >> 2));
    const staticU8 = arena.u8(staticPtr, vCount * FAT_STATIC_STRIDE);
    const strideF = FAT_STATIC_STRIDE >> 2;
    for (let i = 0; i < vCount; i++) {
      const i3 = i * 3;
      const o = i * strideF;
      const ob = i * FAT_STATIC_STRIDE;
      staticF32[o] = soa.restPos[i3];
      staticF32[o + 1] = soa.restPos[i3 + 1];
      staticF32[o + 2] = soa.restPos[i3 + 2];
      staticF32[o + 3] = soa.muscleNormal[i3];
      staticF32[o + 4] = soa.muscleNormal[i3 + 1];
      staticF32[o + 5] = soa.muscleNormal[i3 + 2];
      staticF32[o + 6] = soa.primaryBoneWeight[i];
      staticU8[ob + 28] = Math.max(0, Math.min(MAX_WASM_FAT_BONES - 1, soa.boneIndex1[i]));
      staticU8[ob + 29] = Math.max(0, Math.min(MAX_WASM_FAT_BONES - 1, soa.boneIndex2[i]));
      staticU8[ob + 30] = soa.compartmentId[i];
      staticU8[ob + 31] = 0;
      staticF32[o + 8] = soa.muscleEnvInf[i];
      staticI32[o + 9] = soa.nearestMuscleIndex[i];
      staticF32[o + 10] = soa.muscleInfluence[i];
      staticF32[o + 11] = soa.stiffness[i];
      staticF32[o + 12] = soa.fasciaBias[i];
      staticF32[o + 13] = soa.thicknessAnchorScale[i];
      staticF32[o + 14] = soa.depthGain[i];
      staticF32[o + 15] = soa.floorClearScaled[i];
      staticF32[o + 16] = soa.muscleDist[i];
    }

    const cache: FatJacobiCache = {
      vCount,
      edgeCount,
      tetCount,
      paddedEdgeCount,
      paddedTetCount,
      stiffVersion: -1,
      jacobiWeights: jw,
      arena,
      posPtr,
      corrPtr,
      jwPtr,
      edgesPtr,
      tetsPtr,
      eLamPtr,
      tLamPtr,
      staticPtr,
      statePtr,
      dqPtr,
      musStatePtr,
      musCapacity,
      pullPtr,
      skinDispPtr,
      dispOutPtr,
      capPtr,
      partOffPtr,
      partListPtr,
      jointsPtr,
      paramsPtr,
      canFullWasm: true,
      packedBoneCount: -1,
      stateSynced: false,
      lastStepCounter: -1,
      posView: arena.f32(posPtr, vCount * 4),
      worldPosView: arena.f32(posPtr, vCount * 3),
      corrView: arena.f32(corrPtr, vCount * 4),
      eLamView: arena.f32(eLamPtr, paddedEdgeCount),
      tLamView: arena.f32(tLamPtr, paddedTetCount),
      edgesI32: arena.i32(edgesPtr, paddedEdgeCount * 6),
      edgesF32: arena.f32(edgesPtr, paddedEdgeCount * 6),
      tetsI32: arena.i32(tetsPtr, paddedTetCount * 10),
      tetsF32: arena.f32(tetsPtr, paddedTetCount * 10),
      staticF32,
      staticI32,
      staticU8,
      stateF32: arena.f32(statePtr, vCount * (FAT_STATE_STRIDE >> 2)),
      dqView: arena.f32(dqPtr, MAX_WASM_FAT_BONES * 8),
      musStateView: arena.f32(musStatePtr, musCapacity * (FAT_MUS_STRIDE >> 2)),
      pullView: arena.f32(pullPtr, vCount * 3),
      skinDispView: arena.f32(skinDispPtr, vCount * 3),
      dispOutView: arena.f32(dispOutPtr, vCount * 3),
      capView: arena.f32(capPtr, 12 * 16),
      partOffView: arena.u8(partOffPtr, 16),
      partListView: arena.u8(partListPtr, 112),
      jointsView: arena.f32(jointsPtr, 16),
      paramsF32: arena.f32(paramsPtr, 32),
      paramsI32: arena.i32(paramsPtr, 32),
    };
    syncWasmConstraints(cache, sim);
    _fatJacobiCache.set(sim, cache);
    return cache;
  }

  const jw = new Float32Array(vCount);
  for (let i = 0; i < vCount; i++) {
    const d = deg[i] * FAT_XPBD_JACOBI_D_SCALE;
    jw[i] = d > 1 ? 1 / d : 1;
  }
  const emptyF = new Float32Array(0);
  const emptyI = new Int32Array(0);
  const emptyU = new Uint8Array(0);
  const cache: FatJacobiCache = {
    vCount,
    edgeCount,
    tetCount,
    paddedEdgeCount: 0,
    paddedTetCount: 0,
    stiffVersion: sim.soa.stiffVersion,
    jacobiWeights: jw,
    arena: null,
    posPtr: 0,
    corrPtr: 0,
    jwPtr: 0,
    edgesPtr: 0,
    tetsPtr: 0,
    eLamPtr: 0,
    tLamPtr: 0,
    staticPtr: 0,
    statePtr: 0,
    dqPtr: 0,
    musStatePtr: 0,
    musCapacity: 0,
    pullPtr: 0,
    skinDispPtr: 0,
    dispOutPtr: 0,
    capPtr: 0,
    partOffPtr: 0,
    partListPtr: 0,
    jointsPtr: 0,
    paramsPtr: 0,
    canFullWasm: false,
    packedBoneCount: -1,
    stateSynced: false,
    lastStepCounter: -1,
    posView: emptyF,
    worldPosView: emptyF,
    corrView: emptyF,
    eLamView: emptyF,
    tLamView: emptyF,
    edgesI32: emptyI,
    edgesF32: emptyF,
    tetsI32: emptyI,
    tetsF32: emptyF,
    staticF32: emptyF,
    staticI32: emptyI,
    staticU8: emptyU,
    stateF32: emptyF,
    dqView: emptyF,
    musStateView: emptyF,
    pullView: emptyF,
    skinDispView: emptyF,
    dispOutView: emptyF,
    capView: emptyF,
    partOffView: emptyU,
    partListView: emptyU,
    jointsView: emptyF,
    paramsF32: emptyF,
    paramsI32: emptyI,
  };
  _fatJacobiCache.set(sim, cache);
  return cache;
}

/** Copies resident WASM dynamic state back into JS `sim` buffers before running a JS fallback step. */
export function syncFatWasmStateToJs(sim: FatSimBuffers): void {
  const cache = _fatJacobiCache.get(sim);
  if (!cache || !cache.stateSynced || cache.lastStepCounter !== sim.stepCounter) return;
  const st = cache.stateF32;
  const stride = FAT_STATE_STRIDE >> 2;
  const { prevAnchorPos, prevAnchorVel, voxelDisp, voxelVel } = sim;
  for (let i = 0; i < cache.vCount; i++) {
    const o = i * stride;
    const i3 = i * 3;
    prevAnchorPos[i3] = st[o];
    prevAnchorPos[i3 + 1] = st[o + 1];
    prevAnchorPos[i3 + 2] = st[o + 2];
    prevAnchorVel[i3] = st[o + 4];
    prevAnchorVel[i3 + 1] = st[o + 5];
    prevAnchorVel[i3 + 2] = st[o + 6];
    voxelDisp[i3] = st[o + 8];
    voxelDisp[i3 + 1] = st[o + 9];
    voxelDisp[i3 + 2] = st[o + 10];
    voxelVel[i3] = st[o + 12];
    voxelVel[i3 + 1] = st[o + 13];
    voxelVel[i3 + 2] = st[o + 14];
  }
  cache.stateSynced = false;
}

/**
 * Full-step WebAssembly f32 fat simulation (Stage 1 DQS + muscle coupling + inertial accel +
 * 2x implicit-Euler integration + Jacobi XPBD + capsule self-collision + Stage 3 safety envelope).
 * Returns max displacement in meters, or `-1` when the caller should run the JS path (e.g. active poke).
 */
export function stepFatSimulationWasm(
  sim: FatSimBuffers,
  dq: Float32Array,
  dqBoneCount: number,
  dt: number,
  subDt: number,
  softScale: number,
  dampRatioBase: number,
  couplingStrength: number,
  fasciaBiasScale: number,
  jScale: number,
  running: boolean,
  muscleSim: MuscleSimBuffers | null,
  selfCollision: SelfCollisionContext | null,
  tuning: FatSwingTuning = DEFAULT_FAT_SWING_TUNING,
): number {
  if (dqBoneCount > MAX_WASM_FAT_BONES) return -1;
  const cache = getFatJacobiCache(sim);
  if (!cache.arena || !cache.canFullWasm) return -1;
  const mCount = muscleSim ? muscleSim.muscleCount : 0;
  if (mCount > cache.musCapacity) return -1;

  if (cache.packedBoneCount !== dqBoneCount) {
    syncWasmBoneIndices(cache, sim, dqBoneCount);
  }

  const firstFrame = !sim.hasPrevFrame;
  if (!cache.stateSynced || firstFrame || cache.lastStepCounter !== sim.stepCounter) {
    const st = cache.stateF32;
    const stride = FAT_STATE_STRIDE >> 2;
    const { prevAnchorPos, prevAnchorVel, voxelDisp, voxelVel } = sim;
    for (let i = 0; i < cache.vCount; i++) {
      const o = i * stride;
      const i3 = i * 3;
      st[o] = prevAnchorPos[i3];
      st[o + 1] = prevAnchorPos[i3 + 1];
      st[o + 2] = prevAnchorPos[i3 + 2];
      st[o + 3] = 0;
      st[o + 4] = prevAnchorVel[i3];
      st[o + 5] = prevAnchorVel[i3 + 1];
      st[o + 6] = prevAnchorVel[i3 + 2];
      st[o + 7] = 0;
      st[o + 8] = voxelDisp[i3];
      st[o + 9] = voxelDisp[i3 + 1];
      st[o + 10] = voxelDisp[i3 + 2];
      st[o + 11] = 0;
      st[o + 12] = voxelVel[i3];
      st[o + 13] = voxelVel[i3 + 1];
      st[o + 14] = voxelVel[i3 + 2];
      st[o + 15] = 0;
    }
  }

  cache.dqView.set(dq.subarray(0, dqBoneCount * 8));
  cache.pullView.set(sim.skinPullForce);

  let hasMuscle = 0;
  if (muscleSim && mCount > 0) {
    const mBulges = muscleSim.contractionBulges;
    const mLag = muscleSim.bellyLag;
    const mWrap = muscleSim.boneWrapPush;
    const mPoke = muscleSim.pokeIndent;
    const mv = cache.musStateView;
    for (let m = 0; m < mCount; m++) {
      const o5 = m * 5;
      const m3 = m * 3;
      mv[o5] = mBulges[m] * 0.024;
      mv[o5 + 1] = mLag[m3] + mWrap[m3];
      mv[o5 + 2] = mLag[m3 + 1] + mWrap[m3 + 1];
      mv[o5 + 3] = mLag[m3 + 2] + mWrap[m3 + 2];
      mv[o5 + 4] = mPoke[m] * 0.55;
    }
    hasMuscle = 1;
  }

  const velAlpha = 1.0 - Math.exp(-dt / 0.035);
  const pf = cache.paramsF32;
  const pi = cache.paramsI32;
  pf[0] = 1 / dt;
  pf[1] = subDt;
  pf[2] = subDt * subDt;
  pf[3] = velAlpha;
  pf[4] = 1.0 - velAlpha;
  pf[5] = fasciaBiasScale;
  pf[6] = jScale;
  pf[7] = (1.0 + tuning.couplingStiff * couplingStrength) / Math.sqrt(0.55 + 0.45 * softScale);
  pf[8] = dampRatioBase;
  pf[9] = running ? tuning.runDamping : 1.0;
  pf[10] = (0.35 + 0.40 * couplingStrength) * tuning.skinPullScale;
  pi[11] = 2;
  pf[12] = tuning.accelLimitXZ;
  pf[13] = tuning.accelLimitY;
  pf[14] = tuning.inertiaXZ;
  pf[15] = tuning.inertiaY;
  pf[16] = tuning.depthSwing;
  pf[17] = tuning.depthAnchorDrop;

  const ex = cache.arena.exports;
  const flags = (firstFrame || !running ? 1 : 0) | (hasMuscle << 1);
  ex.fatStage1AndIntegrate(
    cache.staticPtr,
    cache.statePtr,
    cache.dqPtr,
    cache.musStatePtr,
    cache.pullPtr,
    cache.posPtr,
    cache.paramsPtr,
    cache.vCount,
    mCount,
    flags,
  );

  const doXpbd = couplingStrength > 1e-4 ? 1 : 0;
  const iters = FAT_XPBD_SOLVER_ITERS;
  if (doXpbd) {
    const invSubDtSq = 1 / (subDt * subDt);
    const denomCoupling = 0.03 + couplingStrength * couplingStrength * 2.1;
    const edgeAlpha =
      ((0.00065 * (0.75 + softScale * 0.25)) / denomCoupling) * invSubDtSq * FAT_XPBD_EDGE_ALPHA_SCALE;
    const volAlpha =
      ((0.00065 * (0.85 + softScale * 0.15)) / denomCoupling) * invSubDtSq * FAT_XPBD_TET_ALPHA_SCALE;
    // corrView is zeroed in-place at the end of every xpbdApplyJacobi call (and starts zero-initialized).
    for (let iter = 0; iter < iters; iter++) {
      const lamMode = iters > 1 ? (iter === 0 ? 2 : 1) : 0;
      ex.xpbdEdgeJacobi(
        cache.posPtr, cache.edgesPtr, cache.eLamPtr, cache.corrPtr,
        cache.paddedEdgeCount, edgeAlpha, lamMode,
      );
      ex.xpbdTetJacobi(
        cache.posPtr, cache.tetsPtr, cache.tLamPtr, cache.corrPtr,
        cache.paddedTetCount, volAlpha, FAT_XPBD_TET_SCALE, lamMode,
      );
      ex.xpbdApplyJacobi(cache.posPtr, cache.corrPtr, cache.jwPtr, cache.vCount, FAT_XPBD_MAX_ITER_CORR);
    }
  }

  const doSelfCol = selfCollision && selfCollision.activeCount > 0 ? 1 : 0;
  if (doSelfCol && selfCollision) {
    const src = selfCollision.capData;
    const dst = cache.capView;
    const cnt = selfCollision.activeCount;
    for (let c = 0; c < cnt; c++) {
      const o = c * 16;
      const minR = src[o + 14] + 0.011;
      dst[o] = src[o + 8] - 0.011;
      dst[o + 1] = src[o + 10] - 0.011;
      dst[o + 2] = src[o + 12] - 0.011;
      dst[o + 3] = src[o + 7];
      dst[o + 4] = src[o + 9] + 0.011;
      dst[o + 5] = src[o + 11] + 0.011;
      dst[o + 6] = src[o + 13] + 0.011;
      dst[o + 7] = src[o];
      dst[o + 8] = src[o + 1];
      dst[o + 9] = src[o + 2];
      dst[o + 10] = src[o + 3];
      dst[o + 11] = minR;
      dst[o + 12] = src[o + 4];
      dst[o + 13] = src[o + 5];
      dst[o + 14] = src[o + 6];
      dst[o + 15] = src[o + 15];
    }
    cache.partOffView.set(selfCollision.partCapOffsets);
    cache.partListView.set(selfCollision.partCapList);
    const jv = cache.jointsView;
    jv[0] = selfCollision.hipL[0]; jv[1] = selfCollision.hipL[1]; jv[2] = selfCollision.hipL[2];
    jv[3] = selfCollision.hipR[0]; jv[4] = selfCollision.hipR[1]; jv[5] = selfCollision.hipR[2];
    jv[6] = selfCollision.shoulderL[0]; jv[7] = selfCollision.shoulderL[1]; jv[8] = selfCollision.shoulderL[2];
    jv[9] = selfCollision.shoulderR[0]; jv[10] = selfCollision.shoulderR[1]; jv[11] = selfCollision.shoulderR[2];
  }

  const reachScale = Math.max(0.4 * Math.min(1, softScale / 0.25), jScale);
  const reachCap = Math.min(1.35, 0.55 + 0.55 * reachScale);
  pf[0] = 0.022 * Math.max(1, iters);
  pf[1] = FAT_XPBD_VEL_TRANSFER / dt;
  pf[2] = 0.85;
  pf[3] = fasciaBiasScale * 0.9;
  pf[4] = reachCap * (1.0 - tuning.couplingCapDrop * couplingStrength);
  pi[5] = doXpbd;
  pi[6] = doSelfCol;
  pf[7] = computeRawInnerCap(tuning.maxSwingCap);
  pf[8] = tuning.maxSwingCap;
  pf[9] = tuning.tetherKnee;

  const maxDispSq = ex.fatPostXpbdAndFinish(
    cache.staticPtr,
    cache.statePtr,
    cache.posPtr,
    cache.skinDispPtr,
    cache.dispOutPtr,
    cache.capPtr,
    cache.partOffPtr,
    cache.partListPtr,
    cache.jointsPtr,
    cache.paramsPtr,
    cache.vCount,
  );

  sim.voxelDisp.set(cache.dispOutView);
  sim.skinDisp.set(cache.skinDispView);
  sim.voxelWorldPos.set(cache.worldPosView);
  sim.hasPrevFrame = true;
  sim.stepCounter++;
  cache.lastStepCounter = sim.stepCounter;
  cache.stateSynced = true;
  return Math.sqrt(maxDispSq);
}

function solveJacobiFallbackJs(
  sim: FatSimBuffers,
  worldPos: Float32Array,
  jw: Float32Array,
  edgeComplianceAlpha: number,
  volumeComplianceAlpha: number,
  solverIterations: number,
): void {
  const n = sim.voxelCount;
  const soa = sim.soa;
  const corr = sim.constraintCorrection;
  const edgeRestLengths = sim.edgeRestLengths;
  const edgeLambda = sim.edgeLambda;
  const tetraLambda = sim.tetraLambda;
  const edgeCount = edgeRestLengths.length;
  const tetraCount = soa.tetInvSixRest.length;
  const useLambda = solverIterations > 1;
  if (useLambda) {
    edgeLambda.fill(0);
    tetraLambda.fill(0);
  }
  corr.fill(0);
  const maxIterSq = FAT_XPBD_MAX_ITER_CORR * FAT_XPBD_MAX_ITER_CORR;

  for (let iter = 0; iter < solverIterations; iter++) {
    for (let e = 0; e < edgeCount; e++) {
      const a3 = soa.edgeA3[e];
      const b3 = soa.edgeB3[e];
      const dx = worldPos[a3] - worldPos[b3];
      const dy = worldPos[a3 + 1] - worldPos[b3 + 1];
      const dz = worldPos[a3 + 2] - worldPos[b3 + 2];
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq < 1e-14) continue;
      const length = Math.sqrt(lenSq);
      const wA = soa.edgeInvMassA[e];
      const wB = soa.edgeInvMassB[e];
      const alpha = edgeComplianceAlpha * soa.edgeStiffFactor[e];
      const c = length - edgeRestLengths[e];
      let dl: number;
      if (useLambda) {
        const prev = edgeLambda[e];
        dl = (-c - alpha * prev) / (wA + wB + alpha);
        edgeLambda[e] = prev + dl;
      } else {
        dl = -c / (wA + wB + alpha);
      }
      const s = dl / length;
      const cx = dx * s, cy = dy * s, cz = dz * s;
      corr[a3] += wA * cx; corr[a3 + 1] += wA * cy; corr[a3 + 2] += wA * cz;
      corr[b3] -= wB * cx; corr[b3 + 1] -= wB * cy; corr[b3 + 2] -= wB * cz;
    }

    for (let t = 0; t < tetraCount; t++) {
      const invSix = soa.tetInvSixRest[t];
      if (invSix === 0) continue;
      const o0 = soa.tetO0[t], o1 = soa.tetO1[t], o2 = soa.tetO2[t], o3 = soa.tetO3[t];
      const x0 = worldPos[o0], y0 = worldPos[o0 + 1], z0 = worldPos[o0 + 2];
      const e1x = worldPos[o1] - x0, e1y = worldPos[o1 + 1] - y0, e1z = worldPos[o1 + 2] - z0;
      const e2x = worldPos[o2] - x0, e2y = worldPos[o2 + 1] - y0, e2z = worldPos[o2 + 2] - z0;
      const e3x = worldPos[o3] - x0, e3y = worldPos[o3 + 1] - y0, e3z = worldPos[o3 + 2] - z0;
      const c23x = e2y * e3z - e2z * e3y;
      const c23y = e2z * e3x - e2x * e3z;
      const c23z = e2x * e3y - e2y * e3x;
      const sixVol = e1x * c23x + e1y * c23y + e1z * c23z;
      if (sixVol <= 6e-10) continue;
      let c = sixVol * invSix - 1;
      if (c > 0.65) c = 0.65; else if (c < -0.65) c = -0.65;
      if (c > -2e-5 && c < 2e-5) continue;
      const g1x = c23x * invSix, g1y = c23y * invSix, g1z = c23z * invSix;
      const g2x = (e3y * e1z - e3z * e1y) * invSix;
      const g2y = (e3z * e1x - e3x * e1z) * invSix;
      const g2z = (e3x * e1y - e3y * e1x) * invSix;
      const g3x = (e1y * e2z - e1z * e2y) * invSix;
      const g3y = (e1z * e2x - e1x * e2z) * invSix;
      const g3z = (e1x * e2y - e1y * e2x) * invSix;
      const g0x = -(g1x + g2x + g3x), g0y = -(g1y + g2y + g3y), g0z = -(g1z + g2z + g3z);
      const w0 = soa.tetW0[t], w1 = soa.tetW1[t], w2 = soa.tetW2[t], w3 = soa.tetW3[t];
      const denom =
        w0 * (g0x * g0x + g0y * g0y + g0z * g0z) +
        w1 * (g1x * g1x + g1y * g1y + g1z * g1z) +
        w2 * (g2x * g2x + g2y * g2y + g2z * g2z) +
        w3 * (g3x * g3x + g3y * g3y + g3z * g3z);
      const alpha = volumeComplianceAlpha * soa.tetStiffFactor[t];
      let dl: number;
      if (useLambda) {
        const prev = tetraLambda[t];
        dl = (-c - alpha * prev) / (denom + alpha);
        tetraLambda[t] = prev + dl;
      } else {
        dl = -c / (denom + alpha);
      }
      const scaled = dl * FAT_XPBD_TET_SCALE;
      const s0 = w0 * scaled, s1 = w1 * scaled, s2 = w2 * scaled, s3 = w3 * scaled;
      corr[o0] += s0 * g0x; corr[o0 + 1] += s0 * g0y; corr[o0 + 2] += s0 * g0z;
      corr[o1] += s1 * g1x; corr[o1 + 1] += s1 * g1y; corr[o1 + 2] += s1 * g1z;
      corr[o2] += s2 * g2x; corr[o2 + 1] += s2 * g2y; corr[o2 + 2] += s2 * g2z;
      corr[o3] += s3 * g3x; corr[o3 + 1] += s3 * g3y; corr[o3 + 2] += s3 * g3z;
    }

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const w = jw[i];
      let cx = corr[i3] * w, cy = corr[i3 + 1] * w, cz = corr[i3 + 2] * w;
      corr[i3] = 0; corr[i3 + 1] = 0; corr[i3 + 2] = 0;
      const cSq = cx * cx + cy * cy + cz * cz;
      if (cSq > maxIterSq) {
        const s = FAT_XPBD_MAX_ITER_CORR / Math.sqrt(cSq);
        cx *= s; cy *= s; cz *= s;
      }
      worldPos[i3] += cx; worldPos[i3 + 1] += cy; worldPos[i3 + 2] += cz;
    }
  }
}

/**
 * Symmetric degree-weighted Jacobi XPBD stretch and tetrahedral volume solver.
 * Executes in WebAssembly f32 when available (matching the WebGPU shader math 1:1).
 */
export function solveXpbdFatConstraints(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  subDt: number,
  softScale: number,
  couplingStrength: number,
  solverIterations = FAT_XPBD_SOLVER_ITERS,
): void {
  const n = voxels.length;
  const n3 = n * 3;
  const cache = getFatJacobiCache(sim);
  const anchorWorldPos = sim.anchorWorldPos;
  const voxelDisp = sim.voxelDisp;
  const voxelVel = sim.voxelVel;

  const invSubDtSq = 1 / (subDt * subDt);
  const denomCoupling = 0.03 + couplingStrength * couplingStrength * 2.1;
  const edgeComplianceAlpha =
    ((0.00065 * (0.75 + softScale * 0.25)) / denomCoupling) * invSubDtSq * FAT_XPBD_EDGE_ALPHA_SCALE;
  const volumeComplianceAlpha =
    ((0.00065 * (0.85 + softScale * 0.15)) / denomCoupling) * invSubDtSq * FAT_XPBD_TET_ALPHA_SCALE;

  let worldPos: Float32Array;
  const maxStepCorr = 0.022 * Math.max(1, solverIterations);
  const maxStepCorrSq = maxStepCorr * maxStepCorr;
  const invSubDtTransfer = FAT_XPBD_VEL_TRANSFER / (subDt * 2.0);

  if (cache.arena) {
    worldPos = cache.posView;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      worldPos[i4] = anchorWorldPos[i3] + voxelDisp[i3];
      worldPos[i4 + 1] = anchorWorldPos[i3 + 1] + voxelDisp[i3 + 1];
      worldPos[i4 + 2] = anchorWorldPos[i3 + 2] + voxelDisp[i3 + 2];
      worldPos[i4 + 3] = 0;
    }
    const ex = cache.arena.exports;
    for (let iter = 0; iter < solverIterations; iter++) {
      const lamMode = solverIterations > 1 ? (iter === 0 ? 2 : 1) : 0;
      ex.xpbdEdgeJacobi(
        cache.posPtr, cache.edgesPtr, cache.eLamPtr, cache.corrPtr,
        cache.paddedEdgeCount, edgeComplianceAlpha, lamMode,
      );
      ex.xpbdTetJacobi(
        cache.posPtr, cache.tetsPtr, cache.tLamPtr, cache.corrPtr,
        cache.paddedTetCount, volumeComplianceAlpha, FAT_XPBD_TET_SCALE, lamMode,
      );
      ex.xpbdApplyJacobi(cache.posPtr, cache.corrPtr, cache.jwPtr, n, FAT_XPBD_MAX_ITER_CORR);
    }

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      const oldX = voxelDisp[i3];
      const oldY = voxelDisp[i3 + 1];
      const oldZ = voxelDisp[i3 + 2];
      let cx = worldPos[i4] - anchorWorldPos[i3] - oldX;
      let cy = worldPos[i4 + 1] - anchorWorldPos[i3 + 1] - oldY;
      let cz = worldPos[i4 + 2] - anchorWorldPos[i3 + 2] - oldZ;
      const cSq = cx * cx + cy * cy + cz * cz;
      if (cSq > maxStepCorrSq) {
        const s = maxStepCorr / Math.sqrt(cSq);
        cx *= s;
        cy *= s;
        cz *= s;
      }
      voxelDisp[i3] = oldX + cx;
      voxelDisp[i3 + 1] = oldY + cy;
      voxelDisp[i3 + 2] = oldZ + cz;
      voxelVel[i3] += cx * invSubDtTransfer;
      voxelVel[i3 + 1] += cy * invSubDtTransfer;
      voxelVel[i3 + 2] += cz * invSubDtTransfer;
    }
    return;
  }

  if (_fallbackWorldPos.length < n3) {
    _fallbackWorldPos = new Float32Array(n3);
  }
  worldPos = _fallbackWorldPos;
  for (let i = 0; i < n3; i++) {
    worldPos[i] = anchorWorldPos[i] + voxelDisp[i];
  }
  solveJacobiFallbackJs(
    sim, worldPos, cache.jacobiWeights, edgeComplianceAlpha, volumeComplianceAlpha, solverIterations,
  );

  for (let i = 0; i < n3; i += 3) {
    const oldX = voxelDisp[i];
    const oldY = voxelDisp[i + 1];
    const oldZ = voxelDisp[i + 2];
    let cx = worldPos[i] - anchorWorldPos[i] - oldX;
    let cy = worldPos[i + 1] - anchorWorldPos[i + 1] - oldY;
    let cz = worldPos[i + 2] - anchorWorldPos[i + 2] - oldZ;
    const cSq = cx * cx + cy * cy + cz * cz;
    if (cSq > maxStepCorrSq) {
      const s = maxStepCorr / Math.sqrt(cSq);
      cx *= s;
      cy *= s;
      cz *= s;
    }
    voxelDisp[i] = oldX + cx;
    voxelDisp[i + 1] = oldY + cy;
    voxelDisp[i + 2] = oldZ + cz;
    voxelVel[i] += cx * invSubDtTransfer;
    voxelVel[i + 1] += cy * invSubDtTransfer;
    voxelVel[i + 2] += cz * invSubDtTransfer;
  }
}
