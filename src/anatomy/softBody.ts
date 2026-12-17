/*
 * Purpose: Current fat soft-body pipeline: buffer setup, SoA packing, reset, and per-frame stepping.
 * Inputs: FatPhysicsSettings, FatVoxel[], SkeletonBone[], poke input, muscle sim buffers.
 * Outputs: FatSimBuffers and stepped particle state; re-exports poke/skin deform helpers.
 * To change the integration or constraint solve, edit xpbdFatSolver.ts; not this file.
 */
import { clamp, getSharedBoneDualQuats } from './math';
import type { MuscleSimBuffers } from './musclePhysics';
import { DEFAULT_FAT_PHYSICS, type ActivePokeInput } from './pokeProbe';
import {
  computeRawInnerCap,
  resolveFatSwingTuning,
  type FatSwingTuning,
} from './skinSwingHeatmap';
import {
  resolveFatVoxelSelfCollisions,
  type SelfCollisionContext,
} from './selfCollision';
import {
  buildFatConstraintTopology,
  canConnectFatVoxels,
  encodeVoxelGridKey,
  NEIGHBOR_OFFSETS,
} from './softBodyTopology';
import {
  FAT_XPBD_SOLVER_ITERS,
  integrateViscoelasticVoxels,
  solveXpbdFatConstraints,
  stepFatSimulationWasm,
  syncFatWasmStateToJs,
} from './xpbdFatSolver';
import type {
  FatPhysicsSettings,
  FatVoxel,
  SkeletonBone,
} from './types';

export {
  computeCyclePoke,
  computeFatDampingRatio,
  DEFAULT_FAT_PHYSICS,
  type ActivePokeInput,
} from './pokeProbe';
export {
  createSelfCollisionContext,
  updateSelfCollisionContext,
  type SelfCollisionContext,
} from './selfCollision';
export { deformSkinMesh } from './skinDeformation';

/** Pre-packed Structure-of-Arrays cache for zero-indirection per-frame fat stepping. */
export interface FatVoxelSoA {
  populated: boolean;
  stiffVersion: number;
  restPos: Float32Array;
  muscleNormal: Float32Array;
  boneIndex1: Int16Array;
  boneIndex2: Int16Array;
  primaryBoneWeight: Float32Array;
  nearestMuscleIndex: Int32Array;
  muscleInfluence: Float32Array;
  /** Precomputed sin(PI * muscleAxialT) * muscleInfluence. */
  muscleEnvInf: Float32Array;
  stiffness: Float32Array;
  invMass: Float32Array;
  /** Precomputed max(0, (fasciaStiffness ?? 0.30) - 0.30). */
  fasciaBias: Float32Array;
  muscleDist: Float32Array;
  /** Precomputed min(muscleDist, (boneDist ?? muscleDist) + 0.012) * 0.72. */
  floorClearScaled: Float32Array;
  thicknessAnchorScale: Float32Array;
  depthGain: Float32Array;
  compartmentId: Uint8Array;
  edgeA3: Int32Array;
  edgeB3: Int32Array;
  edgeInvMassA: Float32Array;
  edgeInvMassB: Float32Array;
  edgeStiffFactor: Float32Array;
  tetO0: Int32Array;
  tetO1: Int32Array;
  tetO2: Int32Array;
  tetO3: Int32Array;
  tetInvSixRest: Float32Array;
  tetW0: Float32Array;
  tetW1: Float32Array;
  tetW2: Float32Array;
  tetW3: Float32Array;
  tetStiffFactor: Float32Array;
}

export interface FatSimBuffers {
  voxelCount: number;
  /** Per-voxel viscoelastic displacement in world space relative to muscle-coupled anchor (3 * N) */
  voxelDisp: Float32Array;
  /** Per-voxel combined displacement relative to pure bone anchor (voxelDisp + muscleOffset, 3 * N) for skin deformation */
  skinDisp: Float32Array;
  /** Per-voxel muscle-to-fat coupling offset (contraction bulge + belly lag + bone wrap, 3 * N) */
  muscleOffset: Float32Array;
  /** Per-voxel skin-to-fat membrane strain pull target in meters (3 * N) */
  skinPullForce: Float32Array;
  /** Per-voxel viscoelastic velocity in world space (3 * N) */
  voxelVel: Float32Array;
  /** Per-voxel animated world position including displacement (3 * N) */
  voxelWorldPos: Float32Array;
  /** Previous frame animated anchor position per voxel (3 * N) */
  prevAnchorPos: Float32Array;
  /** Previous frame animated anchor velocity per voxel (3 * N) */
  prevAnchorVel: Float32Array;
  /** 6-connected lattice neighbor indices per voxel (6 * N), -1 if boundary */
  neighbors: Int32Array;
  /** Unique stretch edges and their voxel-space rest lengths. */
  constraintEdges: Int32Array;
  edgeRestLengths: Float32Array;
  /** Per-particle CSR adjacency; entries encode edgeIndex * 2 + endpoint. */
  edgeAdjOffsets: Uint32Array;
  edgeAdjIndices: Uint32Array;
  /** Shared XPBD multiplier and per-iteration delta, one value per edge. */
  edgeLambda: Float32Array;
  edgeDeltaLambda: Float32Array;
  /** Tetrahedral volume elements and their signed rest volumes. */
  tetrahedra: Int32Array;
  tetraRestVolumes: Float32Array;
  /** Per-particle CSR adjacency; entries encode tetraIndex * 4 + localVertex. */
  tetraAdjOffsets: Uint32Array;
  tetraAdjIndices: Uint32Array;
  /** XPBD multiplier per tetrahedron incidence. */
  tetraLambda: Float32Array;
  tetraDeltaLambda: Float32Array;
  /** Per-particle correction accumulator (3 * N). */
  constraintCorrection: Float32Array;
  /** Scratch buffer for unconstrained displacement integration (3 * N) */
  scratchDisp: Float32Array;
  /** Scratch buffer for unconstrained velocity integration (3 * N) */
  scratchVel: Float32Array;
  /** Reused acceleration arrays; no per-frame allocation */
  accelX: Float32Array;
  accelY: Float32Array;
  accelZ: Float32Array;
  /** Animated world anchor cache per voxel (3 * N) */
  anchorWorldPos: Float32Array;
  /** Animated outward muscle normal cache per voxel (3 * N) */
  worldNormal: Float32Array;
  /** Flat SoA static voxel & constraint properties for fast CPU stepping */
  soa: FatVoxelSoA;
  /** Monotonic step counter used for throttled low-frequency coupling updates */
  stepCounter: number;
  hasPrevFrame: boolean;
}

function allocateFatVoxelSoA(
  voxelCount: number,
  edgeCount: number,
  tetraCount: number,
): FatVoxelSoA {
  return {
    populated: false,
    stiffVersion: 0,
    restPos: new Float32Array(voxelCount * 3),
    muscleNormal: new Float32Array(voxelCount * 3),
    boneIndex1: new Int16Array(voxelCount),
    boneIndex2: new Int16Array(voxelCount),
    primaryBoneWeight: new Float32Array(voxelCount),
    nearestMuscleIndex: new Int32Array(voxelCount),
    muscleInfluence: new Float32Array(voxelCount),
    muscleEnvInf: new Float32Array(voxelCount),
    stiffness: new Float32Array(voxelCount),
    invMass: new Float32Array(voxelCount),
    fasciaBias: new Float32Array(voxelCount),
    muscleDist: new Float32Array(voxelCount),
    floorClearScaled: new Float32Array(voxelCount),
    thicknessAnchorScale: new Float32Array(voxelCount),
    depthGain: new Float32Array(voxelCount),
    compartmentId: new Uint8Array(voxelCount),
    edgeA3: new Int32Array(edgeCount),
    edgeB3: new Int32Array(edgeCount),
    edgeInvMassA: new Float32Array(edgeCount),
    edgeInvMassB: new Float32Array(edgeCount),
    edgeStiffFactor: new Float32Array(edgeCount),
    tetO0: new Int32Array(tetraCount),
    tetO1: new Int32Array(tetraCount),
    tetO2: new Int32Array(tetraCount),
    tetO3: new Int32Array(tetraCount),
    tetInvSixRest: new Float32Array(tetraCount),
    tetW0: new Float32Array(tetraCount),
    tetW1: new Float32Array(tetraCount),
    tetW2: new Float32Array(tetraCount),
    tetW3: new Float32Array(tetraCount),
    tetStiffFactor: new Float32Array(tetraCount),
  };
}

function packConstraintStiffness(
  soa: FatVoxelSoA,
  constraintEdges: Int32Array,
  tetrahedra: Int32Array,
  tetraRestVolumes: Float32Array,
): void {
  const { stiffness, invMass } = soa;
  const edgeCount = soa.edgeA3.length;
  for (let e = 0; e < edgeCount; e++) {
    const e2 = e * 2;
    const a = constraintEdges[e2];
    const b = constraintEdges[e2 + 1];
    soa.edgeA3[e] = a * 3;
    soa.edgeB3[e] = b * 3;
    soa.edgeInvMassA[e] = invMass[a];
    soa.edgeInvMassB[e] = invMass[b];
    soa.edgeStiffFactor[e] = 1.15 - (stiffness[a] + stiffness[b]) * 0.325;
  }

  const tetraCount = soa.tetO0.length;
  for (let t = 0; t < tetraCount; t++) {
    const t4 = t * 4;
    const i0 = tetrahedra[t4];
    const i1 = tetrahedra[t4 + 1];
    const i2 = tetrahedra[t4 + 2];
    const i3 = tetrahedra[t4 + 3];
    soa.tetO0[t] = i0 * 3;
    soa.tetO1[t] = i1 * 3;
    soa.tetO2[t] = i2 * 3;
    soa.tetO3[t] = i3 * 3;
    const rv = tetraRestVolumes[t];
    soa.tetInvSixRest[t] = rv >= 1e-10 ? 1 / (6 * rv) : 0;
    soa.tetW0[t] = invMass[i0];
    soa.tetW1[t] = invMass[i1];
    soa.tetW2[t] = invMass[i2];
    soa.tetW3[t] = invMass[i3];
    soa.tetStiffFactor[t] =
      1.0 - (stiffness[i0] + stiffness[i1] + stiffness[i2] + stiffness[i3]) * 0.075;
  }
  soa.stiffVersion++;
}

function populateFatVoxelSoA(
  soa: FatVoxelSoA,
  voxels: FatVoxel[],
  constraintEdges: Int32Array,
  tetrahedra: Int32Array,
  tetraRestVolumes: Float32Array,
): void {
  const n = voxels.length;
  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    soa.restPos[i3] = fv.x;
    soa.restPos[i3 + 1] = fv.y;
    soa.restPos[i3 + 2] = fv.z;
    soa.muscleNormal[i3] = fv.muscleNormal[0];
    soa.muscleNormal[i3 + 1] = fv.muscleNormal[1];
    soa.muscleNormal[i3 + 2] = fv.muscleNormal[2];
    const b1 = fv.boneIndex;
    const w1 = fv.primaryBoneWeight;
    soa.boneIndex1[i] = b1;
    soa.boneIndex2[i] = 1.0 - w1 > 0.001 ? fv.secondaryBoneIndex : b1;
    soa.primaryBoneWeight[i] = w1;
    soa.nearestMuscleIndex[i] = fv.nearestMuscleIndex ?? -1;
    const mInf = fv.muscleInfluence ?? 0;
    soa.muscleInfluence[i] = mInf;
    soa.muscleEnvInf[i] = mInf > 0.01 ? Math.sin(Math.PI * (fv.muscleAxialT ?? 0.5)) * mInf : 0;
    const s = fv.stiffness;
    soa.stiffness[i] = s;
    soa.invMass[i] = 1 / (0.6 + s * 1.4);
    const fBias = (fv.fasciaStiffness ?? 0.30) - 0.30;
    soa.fasciaBias[i] = fBias > 0 ? fBias : 0;
    const md = fv.muscleDist;
    soa.muscleDist[i] = md;
    const bd = (fv.boneDist ?? md) + 0.012;
    soa.floorClearScaled[i] = (md < bd ? md : bd) * 0.72;
    const tNorm = clamp((md - 0.004) / 0.11, 0, 1);
    soa.thicknessAnchorScale[i] = 1.0 - 0.34 * tNorm;
    soa.depthGain[i] = 0.18 + 1.25 * tNorm;
    soa.compartmentId[i] = fv.compartmentId ?? 0;
  }
  packConstraintStiffness(soa, constraintEdges, tetrahedra, tetraRestVolumes);
  soa.populated = true;
}

/** Refreshes cached stiffness and inverse-mass SoA arrays after interactive brush painting. */
export function syncFatVoxelStiffness(sim: FatSimBuffers, voxels: FatVoxel[]): void {
  const soa = sim.soa;
  const n = Math.min(sim.voxelCount, voxels.length);
  if (!soa.populated) {
    populateFatVoxelSoA(soa, voxels, sim.constraintEdges, sim.tetrahedra, sim.tetraRestVolumes);
    return;
  }
  for (let i = 0; i < n; i++) {
    const s = voxels[i].stiffness;
    soa.stiffness[i] = s;
    soa.invMass[i] = 1 / (0.6 + s * 1.4);
  }
  packConstraintStiffness(soa, sim.constraintEdges, sim.tetrahedra, sim.tetraRestVolumes);
}

export function createFatSimBuffers(
  voxelsOrCount: FatVoxel[] | number,
  bonesOrCount: SkeletonBone[] | number = 17,
): FatSimBuffers {
  const voxels = Array.isArray(voxelsOrCount) ? voxelsOrCount : null;
  const bones = Array.isArray(bonesOrCount) ? bonesOrCount : null;
  const voxelCount = voxels ? voxels.length : (voxelsOrCount as number);
  const neighbors = new Int32Array(voxelCount * 6).fill(-1);

  if (voxels && voxels.length > 0) {
    const map = new Map<number, number>();
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      map.set(encodeVoxelGridKey(v.ix, v.iy, v.iz), i);
    }
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      const i6 = i * 6;
      for (let k = 0; k < 6; k++) {
        const off = NEIGHBOR_OFFSETS[k];
        const ni = map.get(encodeVoxelGridKey(v.ix + off[0], v.iy + off[1], v.iz + off[2]));
        neighbors[i6 + k] =
          ni !== undefined && canConnectFatVoxels(v, voxels[ni], bones) ? ni : -1;
      }
    }
  }

  const topology = buildFatConstraintTopology(voxels ?? [], bones);
  const edgeCount = topology.constraintEdges.length / 2;
  const tetraCount = topology.tetraRestVolumes.length;
  const soa = allocateFatVoxelSoA(voxelCount, edgeCount, tetraCount);
  const voxelWorldPos = new Float32Array(voxelCount * 3);
  if (voxels) {
    populateFatVoxelSoA(
      soa,
      voxels,
      topology.constraintEdges,
      topology.tetrahedra,
      topology.tetraRestVolumes,
    );
    voxelWorldPos.set(soa.restPos);
  }

  return {
    voxelCount,
    voxelDisp: new Float32Array(voxelCount * 3),
    skinDisp: new Float32Array(voxelCount * 3),
    muscleOffset: new Float32Array(voxelCount * 3),
    skinPullForce: new Float32Array(voxelCount * 3),
    voxelVel: new Float32Array(voxelCount * 3),
    voxelWorldPos,
    prevAnchorPos: new Float32Array(voxelCount * 3),
    prevAnchorVel: new Float32Array(voxelCount * 3),
    neighbors,
    ...topology,
    edgeLambda: new Float32Array(edgeCount),
    edgeDeltaLambda: new Float32Array(edgeCount),
    tetraLambda: new Float32Array(tetraCount),
    tetraDeltaLambda: new Float32Array(tetraCount),
    constraintCorrection: new Float32Array(voxelCount * 3),
    scratchDisp: new Float32Array(voxelCount * 3),
    scratchVel: new Float32Array(voxelCount * 3),
    accelX: new Float32Array(voxelCount),
    accelY: new Float32Array(voxelCount),
    accelZ: new Float32Array(voxelCount),
    anchorWorldPos: new Float32Array(voxelCount * 3),
    worldNormal: new Float32Array(voxelCount * 3),
    soa,
    stepCounter: 0,
    hasPrevFrame: false,
  };
}

export function resetFatSimBuffers(sim: FatSimBuffers): void {
  sim.voxelDisp.fill(0);
  sim.skinDisp.fill(0);
  sim.muscleOffset.fill(0);
  sim.skinPullForce.fill(0);
  sim.voxelVel.fill(0);
  sim.prevAnchorVel.fill(0);
  sim.accelX.fill(0);
  sim.accelY.fill(0);
  sim.accelZ.fill(0);
  sim.edgeLambda.fill(0);
  sim.edgeDeltaLambda.fill(0);
  sim.tetraLambda.fill(0);
  sim.tetraDeltaLambda.fill(0);
  sim.constraintCorrection.fill(0);
  sim.stepCounter = 0;
  sim.hasPrevFrame = false;
}

/**
 * Stage 1 shared by every fat solver path: Bone -> Muscle -> Fat anchors (DQS), rotated
 * muscle normals, muscle bulge offsets and inertial acceleration.
 * Writes `anchorWorldPos`, `muscleOffset`, `worldNormal`, `accel*` and the previous-anchor
 * history. It does not integrate or constrain the soft body, so every fat solver can reuse
 * the exact anchor targets that XPBD would have produced.
 */
export function computeFatAnchorStage(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  boneSkinMatrices: Float32Array,
  muscleSim: MuscleSimBuffers | null,
  dt: number,
  resetMotion: boolean,
  tuning: FatSwingTuning,
): void {
  const n = voxels.length;
  if (n === 0 || n !== sim.voxelCount || !(dt > 0)) return;

  const soa = sim.soa;
  if (!soa.populated) {
    populateFatVoxelSoA(soa, voxels, sim.constraintEdges, sim.tetrahedra, sim.tetraRestVolumes);
  }

  const invDt = 1 / dt;
  const { dq, boneCount: dqBoneCount } = getSharedBoneDualQuats(boneSkinMatrices);
  const maxBoneIdx = dqBoneCount - 1;
  const velocityAlpha = 1.0 - Math.exp(-dt / 0.035);
  const oneMinusVelAlpha = 1.0 - velocityAlpha;

  const {
    restPos,
    muscleNormal,
    boneIndex1,
    boneIndex2,
    primaryBoneWeight,
    nearestMuscleIndex,
    muscleEnvInf,
  } = soa;
  const worldNormal = sim.worldNormal;
  const muscleOffset = sim.muscleOffset;
  const anchorWorldPos = sim.anchorWorldPos;
  const prevAnchorPos = sim.prevAnchorPos;
  const prevAnchorVel = sim.prevAnchorVel;
  const accelX = sim.accelX;
  const accelY = sim.accelY;
  const accelZ = sim.accelZ;
  const mCount = muscleSim ? muscleSim.muscleCount : 0;
  const mBulges = muscleSim ? muscleSim.contractionBulges : null;
  const mLag = muscleSim ? muscleSim.bellyLag : null;
  const mWrap = muscleSim ? muscleSim.boneWrapPush : null;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const rx = restPos[i3];
    const ry = restPos[i3 + 1];
    const rz = restPos[i3 + 2];
    const rawB1 = boneIndex1[i];
    const b1Idx = rawB1 < 0 ? 0 : rawB1 > maxBoneIdx ? maxBoneIdx : rawB1;
    const rawB2 = boneIndex2[i];
    const b2Idx = rawB2 < 0 ? 0 : rawB2 > maxBoneIdx ? maxBoneIdx : rawB2;
    const d1Off = b1Idx * 8;

    let brx: number;
    let bry: number;
    let brz: number;
    let brw: number;
    let bdx: number;
    let bdy: number;
    let bdz: number;
    let bdw: number;

    if (b2Idx === b1Idx) {
      brx = dq[d1Off];
      bry = dq[d1Off + 1];
      brz = dq[d1Off + 2];
      brw = dq[d1Off + 3];
      bdx = dq[d1Off + 4];
      bdy = dq[d1Off + 5];
      bdz = dq[d1Off + 6];
      bdw = dq[d1Off + 7];
    } else {
      const w1 = primaryBoneWeight[i];
      const w2 = 1.0 - w1;
      const d2Off = b2Idx * 8;
      const q1x = dq[d1Off];
      const q1y = dq[d1Off + 1];
      const q1z = dq[d1Off + 2];
      const q1w = dq[d1Off + 3];
      const q2x = dq[d2Off];
      const q2y = dq[d2Off + 1];
      const q2z = dq[d2Off + 2];
      const q2w = dq[d2Off + 3];
      const s2 = q1x * q2x + q1y * q2y + q1z * q2z + q1w * q2w < 0 ? -w2 : w2;
      brx = q1x * w1 + q2x * s2;
      bry = q1y * w1 + q2y * s2;
      brz = q1z * w1 + q2z * s2;
      brw = q1w * w1 + q2w * s2;
      bdx = dq[d1Off + 4] * w1 + dq[d2Off + 4] * s2;
      bdy = dq[d1Off + 5] * w1 + dq[d2Off + 5] * s2;
      bdz = dq[d1Off + 6] * w1 + dq[d2Off + 6] * s2;
      bdw = dq[d1Off + 7] * w1 + dq[d2Off + 7] * s2;
      const rLen = Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw);
      const normR = rLen > 0 ? 1.0 / rLen : 1.0;
      brx *= normR;
      bry *= normR;
      brz *= normR;
      brw *= normR;
      bdx *= normR;
      bdy *= normR;
      bdz *= normR;
      bdw *= normR;
    }

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    let bx = rx + 2.0 * (bry * uz - brz * uy) + tx;
    let by = ry + 2.0 * (brz * ux - brx * uz) + ty;
    let bz = rz + 2.0 * (brx * uy - bry * ux) + tz;

    const mnx = muscleNormal[i3];
    const mny = muscleNormal[i3 + 1];
    const mnz = muscleNormal[i3 + 2];
    const nux = bry * mnz - brz * mny + brw * mnx;
    const nuy = brz * mnx - brx * mnz + brw * mny;
    const nuz = brx * mny - bry * mnx + brw * mnz;
    const wnx = mnx + 2.0 * (bry * nuz - brz * nuy);
    const wny = mny + 2.0 * (brz * nux - brx * nuz);
    const wnz = mnz + 2.0 * (brx * nuy - bry * nux);
    // muscleNormal is unit length and br is a unit quaternion; preserve norm cleanly
    worldNormal[i3] = wnx;
    worldNormal[i3 + 1] = wny;
    worldNormal[i3 + 2] = wnz;

    const envInf = muscleEnvInf[i];
    let mox = 0;
    let moy = 0;
    let moz = 0;
    if (mBulges && envInf > 0) {
      const mIdx = nearestMuscleIndex[i];
      if (mIdx >= 0 && mIdx < mCount) {
        const m3 = mIdx * 3;
        const bulgeOut = mBulges[mIdx] * 0.024 * envInf;
        mox = wnx * bulgeOut + (mLag![m3] + mWrap![m3]) * envInf;
        moy = wny * bulgeOut + (mLag![m3 + 1] + mWrap![m3 + 1]) * envInf;
        moz = wnz * bulgeOut + (mLag![m3 + 2] + mWrap![m3 + 2]) * envInf;
        bx += mox;
        by += moy;
        bz += moz;
      }
    }
    muscleOffset[i3] = mox;
    muscleOffset[i3 + 1] = moy;
    muscleOffset[i3 + 2] = moz;
    anchorWorldPos[i3] = bx;
    anchorWorldPos[i3 + 1] = by;
    anchorWorldPos[i3 + 2] = bz;

    if (resetMotion) {
      accelX[i] = 0;
      accelY[i] = 0;
      accelZ[i] = 0;
      prevAnchorPos[i3] = bx;
      prevAnchorPos[i3 + 1] = by;
      prevAnchorPos[i3 + 2] = bz;
      prevAnchorVel[i3] = 0;
      prevAnchorVel[i3 + 1] = 0;
      prevAnchorVel[i3 + 2] = 0;
    } else {
      const avx = (bx - prevAnchorPos[i3]) * invDt;
      const avy = (by - prevAnchorPos[i3 + 1]) * invDt;
      const avz = (bz - prevAnchorPos[i3 + 2]) * invDt;
      const pvx = prevAnchorVel[i3];
      const pvy = prevAnchorVel[i3 + 1];
      const pvz = prevAnchorVel[i3 + 2];
      const svx = pvx * oneMinusVelAlpha + avx * velocityAlpha;
      const svy = pvy * oneMinusVelAlpha + avy * velocityAlpha;
      const svz = pvz * oneMinusVelAlpha + avz * velocityAlpha;
      const rawAx = (svx - pvx) * invDt;
      const rawAy = (svy - pvy) * invDt;
      const rawAz = (svz - pvz) * invDt;
      const limXZ = tuning.accelLimitXZ;
      const limY = tuning.accelLimitY;
      accelX[i] = (rawAx * limXZ) / Math.sqrt(limXZ * limXZ + rawAx * rawAx);
      accelY[i] = (rawAy * limY) / Math.sqrt(limY * limY + rawAy * rawAy);
      accelZ[i] = (rawAz * limXZ) / Math.sqrt(limXZ * limXZ + rawAz * rawAz);
      prevAnchorPos[i3] = bx;
      prevAnchorPos[i3 + 1] = by;
      prevAnchorPos[i3 + 2] = bz;
      prevAnchorVel[i3] = svx;
      prevAnchorVel[i3 + 1] = svy;
      prevAnchorVel[i3 + 2] = svz;
    }
  }
}

/**
 * Biomechanical Bone -> Muscle -> Fat viscoelastic soft-body simulation:
 * 1. Nearest muscle/bone chain drives each voxel's animated anchor & outward muscle normal (via DQS).
 * 2. Fused 2x implicit-Euler viscoelastic integration + alternating Gauss-Seidel XPBD constraints.
 * 3. Hard muscle-wall contact and capsule self-collision prevent interpenetration.
 */
export function stepFatSimulation(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  boneSkinMatrices: Float32Array,
  _boneCenters: Float32Array,
  dtRaw: number,
  jiggleScale: number,
  running: boolean,
  fatPhysics: FatPhysicsSettings = DEFAULT_FAT_PHYSICS,
  poke: ActivePokeInput | null = null,
  muscleSim: MuscleSimBuffers | null = null,
  selfCollision: SelfCollisionContext | null = null,
): number {
  const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
  const n = voxels.length;
  if (n === 0 || n !== sim.voxelCount) return 0;

  const soa = sim.soa;
  if (!soa.populated) {
    populateFatVoxelSoA(soa, voxels, sim.constraintEdges, sim.tetrahedra, sim.tetraRestVolumes);
  }

  const invDt = 1 / dt;
  const subDt = dt * 0.5;
  const softScale = clamp(fatPhysics.softness, 0, 4.0);
  const dampRatioBase = clamp(fatPhysics.damping, 0.05, 1.6);
  const couplingStrength = clamp(fatPhysics.coupling, 0, 1);
  const fasciaBiasScale = clamp(
    fatPhysics.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness,
    0,
    1.5,
  );
  const fasciaClampScale = fasciaBiasScale * 0.9;
  const jScale = Math.max(0, jiggleScale) * softScale;
  const firstFrame = !sim.hasPrevFrame;
  const tuning = resolveFatSwingTuning(fatPhysics);
  const { dq, boneCount: dqBoneCount } = getSharedBoneDualQuats(boneSkinMatrices);
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);

  if (!pokeActive && softScale > 1e-4 && jScale > 1e-4) {
    const wasmMaxDisp = stepFatSimulationWasm(
      sim,
      dq,
      dqBoneCount,
      dt,
      subDt,
      softScale,
      dampRatioBase,
      couplingStrength,
      fasciaBiasScale,
      jScale,
      running,
      muscleSim,
      selfCollision,
      tuning,
    );
    if (wasmMaxDisp >= 0) return wasmMaxDisp;
  }
  syncFatWasmStateToJs(sim);

  const resetMotion = firstFrame || !running;
  computeFatAnchorStage(sim, voxels, boneSkinMatrices, muscleSim, dt, resetMotion, tuning);

  const {
    nearestMuscleIndex,
    muscleInfluence,
    stiffness,
    fasciaBias,
    muscleDist,
    floorClearScaled,
  } = soa;
  const worldNormal = sim.worldNormal;
  const muscleOffset = sim.muscleOffset;
  const anchorWorldPos = sim.anchorWorldPos;
  const mCount = muscleSim ? muscleSim.muscleCount : 0;
  const mPoke = muscleSim ? muscleSim.pokeIndent : null;

  if (softScale <= 1e-4 || jScale <= 1e-4) {
    sim.voxelDisp.fill(0);
    sim.skinDisp.set(muscleOffset);
    sim.voxelVel.fill(0);
    sim.voxelWorldPos.set(anchorWorldPos);
    sim.hasPrevFrame = true;
    sim.stepCounter++;
    return 0;
  }

  // Stage 2: Fused 2x viscoelastic sub-integration + single-pass Gauss-Seidel XPBD & contact
  integrateViscoelasticVoxels(
    sim,
    voxels,
    subDt,
    softScale,
    dampRatioBase,
    couplingStrength,
    jScale,
    running,
    poke,
    muscleSim,
    fasciaBiasScale,
    2,
    tuning,
  );
  if (couplingStrength > 1e-4) {
    solveXpbdFatConstraints(sim, voxels, subDt, softScale, couplingStrength, FAT_XPBD_SOLVER_ITERS);
  }
  if (selfCollision) {
    resolveFatVoxelSelfCollisions(selfCollision, sim, voxels, 0.85);
  }

  // Stage 3: Final safety envelope & world position writeout
  const voxelDisp = sim.voxelDisp;
  const voxelVel = sim.voxelVel;
  const skinDisp = sim.skinDisp;
  const voxelWorldPos = sim.voxelWorldPos;
  const reachScale = Math.max(0.4 * Math.min(1, softScale / 0.25), jScale);
  const reachCap = Math.min(1.35, 0.55 + 0.55 * reachScale);
  const capFactor = reachCap * (1.0 - tuning.couplingCapDrop * couplingStrength);
  const rawInnerCap = computeRawInnerCap(tuning.maxSwingCap);
  const maxSwingCap = tuning.maxSwingCap;
  const tetherKnee = tuning.tetherKnee;
  let maxDispSq = 0;

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let dx = voxelDisp[i3];
    let dy = voxelDisp[i3 + 1];
    let dz = voxelDisp[i3 + 2];
    const wnx = worldNormal[i3];
    const wny = worldNormal[i3 + 1];
    const wnz = worldNormal[i3 + 2];
    const nProj = dx * wnx + dy * wny + dz * wnz;

    let floorScaled = floorClearScaled[i];
    if (mPoke) {
      const mIdx = nearestMuscleIndex[i];
      if (mIdx >= 0 && mIdx < mCount) {
        floorScaled += mPoke[mIdx] * 0.55 * muscleInfluence[i];
      }
    }
    const minProj = -(floorScaled > 0.003 ? floorScaled : 0.003);
    if (nProj < minProj) {
      const corr = minProj - nProj;
      dx += corr * wnx;
      dy += corr * wny;
      dz += corr * wnz;
    }

    let effStiff = stiffness[i] + fasciaBias[i] * fasciaClampScale;
    if (effStiff > 0.96) effStiff = 0.96;
    const rawCap = 0.006 + muscleDist[i] * 0.78;
    const capped = (rawCap < rawInnerCap ? rawCap : rawInnerCap) * capFactor * (1.0 - effStiff * 0.85);
    const localMaxDisp = capped < maxSwingCap ? capped : maxSwingCap;
    const knee = localMaxDisp * tetherKnee;
    let dSq = dx * dx + dy * dy + dz * dz;
    if (dSq > knee * knee) {
      const len = Math.sqrt(dSq);
      const span = localMaxDisp - knee;
      const over = len - knee;
      const softLen =
        span > 1e-6
          ? Math.min(localMaxDisp, knee + (over * span) / Math.sqrt(span * span + over * over))
          : localMaxDisp;
      const s = softLen / (len > 1e-8 ? len : 1e-8);
      dx *= s;
      dy *= s;
      dz *= s;
      dSq = softLen * softLen;
      if (len > localMaxDisp) {
        voxelVel[i3] *= 0.72;
        voxelVel[i3 + 1] *= 0.72;
        voxelVel[i3 + 2] *= 0.72;
      }
    }
    if (dSq > maxDispSq) maxDispSq = dSq;

    voxelDisp[i3] = dx;
    voxelDisp[i3 + 1] = dy;
    voxelDisp[i3 + 2] = dz;
    skinDisp[i3] = dx + muscleOffset[i3];
    skinDisp[i3 + 1] = dy + muscleOffset[i3 + 1];
    skinDisp[i3 + 2] = dz + muscleOffset[i3 + 2];
    voxelWorldPos[i3] = anchorWorldPos[i3] + dx;
    voxelWorldPos[i3 + 1] = anchorWorldPos[i3 + 1] + dy;
    voxelWorldPos[i3 + 2] = anchorWorldPos[i3 + 2] + dz;
  }

  sim.hasPrevFrame = true;
  sim.stepCounter++;
  return Math.sqrt(maxDispSq);
}
