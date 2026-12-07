/*
 * Purpose: Current fat soft-body pipeline: buffer setup, reset, and per-frame stepping.
 * Inputs: FatPhysicsSettings, FatVoxel[], SkeletonBone[], poke input, muscle sim buffers.
 * Outputs: FatSimBuffers and stepped particle state; re-exports poke/skin deform helpers.
 * To change the integration or constraint solve, edit xpbdFatSolver.ts; not this file.
 */
import { clamp } from './math';
import type { MuscleSimBuffers } from './musclePhysics';
import { DEFAULT_FAT_PHYSICS, type ActivePokeInput } from './pokeProbe';
import {
  resolveFatVoxelSelfCollisions,
  type SelfCollisionContext,
} from './selfCollision';
import { buildFatConstraintTopology, canConnectFatVoxels, NEIGHBOR_OFFSETS } from './softBodyTopology';
import { integrateViscoelasticVoxels, solveXpbdFatConstraints } from './xpbdFatSolver';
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
  /** Unique stretch/shear edges and their voxel-space rest lengths. */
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
  /** Per-particle Jacobi correction accumulator (3 * N). */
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
  hasPrevFrame: boolean;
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
    const map = new Map<string, number>();
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      map.set(`${v.ix},${v.iy},${v.iz}`, i);
    }
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      const i6 = i * 6;
      for (let k = 0; k < 6; k++) {
        const [ox, oy, oz] = NEIGHBOR_OFFSETS[k];
        const ni = map.get(`${v.ix + ox},${v.iy + oy},${v.iz + oz}`);
        neighbors[i6 + k] =
          ni !== undefined && canConnectFatVoxels(v, voxels[ni], bones) ? ni : -1;
      }
    }
  }

  const topology = buildFatConstraintTopology(voxels ?? [], bones);
  const voxelWorldPos = new Float32Array(voxelCount * 3);
  if (voxels) {
    for (let i = 0; i < voxels.length; i++) {
      voxelWorldPos[i * 3] = voxels[i].x;
      voxelWorldPos[i * 3 + 1] = voxels[i].y;
      voxelWorldPos[i * 3 + 2] = voxels[i].z;
    }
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
    edgeLambda: new Float32Array(topology.constraintEdges.length / 2),
    edgeDeltaLambda: new Float32Array(topology.constraintEdges.length / 2),
    tetraLambda: new Float32Array(topology.tetraRestVolumes.length),
    tetraDeltaLambda: new Float32Array(topology.tetraRestVolumes.length),
    constraintCorrection: new Float32Array(voxelCount * 3),
    scratchDisp: new Float32Array(voxelCount * 3),
    scratchVel: new Float32Array(voxelCount * 3),
    accelX: new Float32Array(voxelCount),
    accelY: new Float32Array(voxelCount),
    accelZ: new Float32Array(voxelCount),
    anchorWorldPos: new Float32Array(voxelCount * 3),
    worldNormal: new Float32Array(voxelCount * 3),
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
  sim.hasPrevFrame = false;
}

const _fatDqBones = new Float32Array(32 * 8);

function updateFatDqBones(boneSkinMatrices: Float32Array): number {
  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  for (let b = 0; b < boneCount; b++) {
    const mOff = b * 16;
    const dOff = b * 8;
    const m0 = boneSkinMatrices[mOff + 0],
      m1 = boneSkinMatrices[mOff + 1],
      m2 = boneSkinMatrices[mOff + 2];
    const m4 = boneSkinMatrices[mOff + 4],
      m5 = boneSkinMatrices[mOff + 5],
      m6 = boneSkinMatrices[mOff + 6];
    const m8 = boneSkinMatrices[mOff + 8],
      m9 = boneSkinMatrices[mOff + 9],
      m10 = boneSkinMatrices[mOff + 10];
    const tx = boneSkinMatrices[mOff + 12],
      ty = boneSkinMatrices[mOff + 13],
      tz = boneSkinMatrices[mOff + 14];

    const trace = m0 + m5 + m10;
    let qx = 0,
      qy = 0,
      qz = 0,
      qw = 1;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0);
      qw = 0.25 / s;
      qx = (m6 - m9) * s;
      qy = (m8 - m2) * s;
      qz = (m1 - m4) * s;
    } else if (m0 > m5 && m0 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m0 - m5 - m10));
      qw = (m6 - m9) / s;
      qx = 0.25 * s;
      qy = (m4 + m1) / s;
      qz = (m8 + m2) / s;
    } else if (m5 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m5 - m0 - m10));
      qw = (m8 - m2) / s;
      qx = (m4 + m1) / s;
      qy = 0.25 * s;
      qz = (m9 + m6) / s;
    } else {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m10 - m0 - m5));
      qw = (m1 - m4) / s;
      qx = (m8 + m2) / s;
      qy = (m9 + m6) / s;
      qz = 0.25 * s;
    }

    const qInvLen = 1.0 / (Math.hypot(qx, qy, qz, qw) || 1);
    qx *= qInvLen;
    qy *= qInvLen;
    qz *= qInvLen;
    qw *= qInvLen;

    _fatDqBones[dOff + 0] = qx;
    _fatDqBones[dOff + 1] = qy;
    _fatDqBones[dOff + 2] = qz;
    _fatDqBones[dOff + 3] = qw;
    _fatDqBones[dOff + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    _fatDqBones[dOff + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    _fatDqBones[dOff + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    _fatDqBones[dOff + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }
  return boneCount;
}

/**
 * Biomechanical Bone -> Muscle -> Fat viscoelastic soft-body simulation:
 * 1. Nearest muscle/bone chain drives each voxel's animated anchor & outward muscle normal (via DQS).
 * 2. Viscoelastic tissue response + XPBD stretch/shear and tetrahedral volume constraints.
 * 3. Hard muscle-wall contact prevents fat from collapsing through underlying muscle.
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

  const invDt = 1 / dt;
  const subSteps = 2;
  const subDt = dt / subSteps;
  const softScale = clamp(fatPhysics.softness, 0, 4.0);
  const dampRatioBase = clamp(fatPhysics.damping, 0.05, 1.6);
  const couplingStrength = clamp(fatPhysics.coupling, 0, 1);
  const fasciaBiasScale = clamp(fatPhysics.fasciaStiffness ?? DEFAULT_FAT_PHYSICS.fasciaStiffness, 0, 1.5);
  const fasciaClampScale = fasciaBiasScale * 0.9;
  const jScale = Math.max(0, jiggleScale) * softScale;
  const firstFrame = !sim.hasPrevFrame;
  const dqBoneCount = updateFatDqBones(boneSkinMatrices);

  const accelX = sim.accelX;
  const accelY = sim.accelY;
  const accelZ = sim.accelZ;
  const velocityAlpha = 1.0 - Math.exp(-dt / 0.035);
  const oneMinusVelAlpha = 1.0 - velocityAlpha;
  accelX.fill(0);
  accelY.fill(0);
  accelZ.fill(0);

  // Stage 1: Bone -> Muscle -> Fat anchor positions (DQS-synchronized), rotated muscle normals & inertial forces
  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const w1 = fv.primaryBoneWeight;
    const w2 = 1.0 - w1;
    const rx = fv.x, ry = fv.y, rz = fv.z;
    const b1Idx = Math.min(dqBoneCount - 1, Math.max(0, fv.boneIndex));
    const b2Idx = Math.min(dqBoneCount - 1, Math.max(0, fv.secondaryBoneIndex));
    const d1Off = b1Idx * 8;

    let brx = _fatDqBones[d1Off + 0] * w1;
    let bry = _fatDqBones[d1Off + 1] * w1;
    let brz = _fatDqBones[d1Off + 2] * w1;
    let brw = _fatDqBones[d1Off + 3] * w1;
    let bdx = _fatDqBones[d1Off + 4] * w1;
    let bdy = _fatDqBones[d1Off + 5] * w1;
    let bdz = _fatDqBones[d1Off + 6] * w1;
    let bdw = _fatDqBones[d1Off + 7] * w1;

    if (w2 > 0.001 && b2Idx !== b1Idx) {
      const d2Off = b2Idx * 8;
      const q2x = _fatDqBones[d2Off + 0],
        q2y = _fatDqBones[d2Off + 1],
        q2z = _fatDqBones[d2Off + 2],
        q2w = _fatDqBones[d2Off + 3];
      const dot =
        _fatDqBones[d1Off + 0] * q2x +
        _fatDqBones[d1Off + 1] * q2y +
        _fatDqBones[d1Off + 2] * q2z +
        _fatDqBones[d1Off + 3] * q2w;
      const s2 = dot < 0 ? -w2 : w2;
      brx += q2x * s2;
      bry += q2y * s2;
      brz += q2z * s2;
      brw += q2w * s2;
      bdx += _fatDqBones[d2Off + 4] * s2;
      bdy += _fatDqBones[d2Off + 5] * s2;
      bdz += _fatDqBones[d2Off + 6] * s2;
      bdw += _fatDqBones[d2Off + 7] * s2;
    }

    const normR = 1.0 / (Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw) || 1);
    brx *= normR;
    bry *= normR;
    brz *= normR;
    brw *= normR;
    bdx *= normR;
    bdy *= normR;
    bdz *= normR;
    bdw *= normR;

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    let bx = rx + 2.0 * (bry * uz - brz * uy) + tx;
    let by = ry + 2.0 * (brz * ux - brx * uz) + ty;
    let bz = rz + 2.0 * (brx * uy - bry * ux) + tz;

    const mnx = fv.muscleNormal[0], mny = fv.muscleNormal[1], mnz = fv.muscleNormal[2];
    const nux = bry * mnz - brz * mny + brw * mnx;
    const nuy = brz * mnx - brx * mnz + brw * mny;
    const nuz = brx * mny - bry * mnx + brw * mnz;
    const wnxRaw = mnx + 2.0 * (bry * nuz - brz * nuy);
    const wnyRaw = mny + 2.0 * (brz * nux - brx * nuz);
    const wnzRaw = mnz + 2.0 * (brx * nuy - bry * nux);
    const nLen = Math.sqrt(wnxRaw * wnxRaw + wnyRaw * wnyRaw + wnzRaw * wnzRaw) || 1;
    const wnx = wnxRaw / nLen, wny = wnyRaw / nLen, wnz = wnzRaw / nLen;
    sim.worldNormal[i3] = wnx;
    sim.worldNormal[i3 + 1] = wny;
    sim.worldNormal[i3 + 2] = wnz;

    const mIdx = fv.nearestMuscleIndex ?? -1;
    const mInf = fv.muscleInfluence ?? 0;
    let mox = 0, moy = 0, moz = 0;
    if (muscleSim && mIdx >= 0 && mIdx < muscleSim.muscleCount && mInf > 0.01) {
      const m3 = mIdx * 3;
      // Same belly envelope as muscleDeformation.ts so fat tracks the rendered muscle surface.
      const env = Math.sin(Math.PI * (fv.muscleAxialT ?? 0.5));
      const bulgeOut = (muscleSim.contractionBulges[mIdx] ?? 0) * 0.024 * env * mInf;
      const lagScale = env * mInf;
      mox = wnx * bulgeOut + (muscleSim.bellyLag[m3] + muscleSim.boneWrapPush[m3]) * lagScale;
      moy = wny * bulgeOut + (muscleSim.bellyLag[m3 + 1] + muscleSim.boneWrapPush[m3 + 1]) * lagScale;
      moz = wnz * bulgeOut + (muscleSim.bellyLag[m3 + 2] + muscleSim.boneWrapPush[m3 + 2]) * lagScale;
      bx += mox;
      by += moy;
      bz += moz;
    }
    sim.muscleOffset[i3] = mox;
    sim.muscleOffset[i3 + 1] = moy;
    sim.muscleOffset[i3 + 2] = moz;
    sim.anchorWorldPos[i3] = bx;
    sim.anchorWorldPos[i3 + 1] = by;
    sim.anchorWorldPos[i3 + 2] = bz;

    if (firstFrame || !running) {
      sim.prevAnchorPos[i3] = bx;
      sim.prevAnchorPos[i3 + 1] = by;
      sim.prevAnchorPos[i3 + 2] = bz;
      sim.prevAnchorVel[i3] = 0;
      sim.prevAnchorVel[i3 + 1] = 0;
      sim.prevAnchorVel[i3 + 2] = 0;
    } else {
      const avx = (bx - sim.prevAnchorPos[i3]) * invDt;
      const avy = (by - sim.prevAnchorPos[i3 + 1]) * invDt;
      const avz = (bz - sim.prevAnchorPos[i3 + 2]) * invDt;
      const svx = sim.prevAnchorVel[i3] * oneMinusVelAlpha + avx * velocityAlpha;
      const svy = sim.prevAnchorVel[i3 + 1] * oneMinusVelAlpha + avy * velocityAlpha;
      const svz = sim.prevAnchorVel[i3 + 2] * oneMinusVelAlpha + avz * velocityAlpha;
      const rawAx = (svx - sim.prevAnchorVel[i3]) * invDt;
      const rawAy = (svy - sim.prevAnchorVel[i3 + 1]) * invDt;
      const rawAz = (svz - sim.prevAnchorVel[i3 + 2]) * invDt;
      accelX[i] = (rawAx * 24) / Math.sqrt(576 + rawAx * rawAx);
      accelY[i] = (rawAy * 36) / Math.sqrt(1296 + rawAy * rawAy);
      accelZ[i] = (rawAz * 24) / Math.sqrt(576 + rawAz * rawAz);
      sim.prevAnchorPos[i3] = bx;
      sim.prevAnchorPos[i3 + 1] = by;
      sim.prevAnchorPos[i3 + 2] = bz;
      sim.prevAnchorVel[i3] = svx;
      sim.prevAnchorVel[i3 + 1] = svy;
      sim.prevAnchorVel[i3 + 2] = svz;
    }
  }

  if (softScale <= 1e-4 || jScale <= 1e-4) {
    sim.voxelDisp.fill(0);
    sim.skinDisp.set(sim.muscleOffset);
    sim.voxelVel.fill(0);
    sim.voxelWorldPos.set(sim.anchorWorldPos);
    sim.hasPrevFrame = true;
    return 0;
  }

  // Stage 2: Sub-stepped viscoelastic response, body self-collision contact & XPBD constraints
  for (let s = 0; s < subSteps; s++) {
    integrateViscoelasticVoxels(
      sim, voxels, subDt, softScale, dampRatioBase, couplingStrength, jScale, running, poke, muscleSim, fasciaBiasScale,
    );
    if (selfCollision) {
      resolveFatVoxelSelfCollisions(selfCollision, sim, voxels, 0.72);
    }
    if (couplingStrength > 1e-4) {
      solveXpbdFatConstraints(sim, voxels, subDt, softScale, couplingStrength, 7);
    }
  }
  if (selfCollision) {
    resolveFatVoxelSelfCollisions(selfCollision, sim, voxels, 0.85);
  }

  // Stage 3: Final safety envelope & world position writeout
  let maxDisp = 0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let dx = sim.voxelDisp[i3], dy = sim.voxelDisp[i3 + 1], dz = sim.voxelDisp[i3 + 2];
    const fv = voxels[i];
    const wnx = sim.worldNormal[i3], wny = sim.worldNormal[i3 + 1], wnz = sim.worldNormal[i3 + 2];
    const nProj = dx * wnx + dy * wny + dz * wnz;
    const mIdx = fv.nearestMuscleIndex ?? -1;
    const mPokeAllowance =
      muscleSim && mIdx >= 0 && mIdx < muscleSim.muscleCount
        ? (muscleSim.pokeIndent[mIdx] ?? 0) * 0.55 * (fv.muscleInfluence ?? 0)
        : 0;
    const floorClear = Math.min(fv.muscleDist, (fv.boneDist ?? fv.muscleDist) + 0.012);
    const minProj = -Math.max(0.003, floorClear * 0.72 + mPokeAllowance);
    if (nProj < minProj) {
      const corr = minProj - nProj;
      dx += corr * wnx;
      dy += corr * wny;
      dz += corr * wnz;
    }

    const fasciaBias = Math.max(0, (fv.fasciaStiffness ?? 0.30) - 0.30);
    const effStiff = clamp(fv.stiffness + fasciaBias * fasciaClampScale, 0, 0.96);
    const stiffnessRetention = 1.0 - effStiff * 0.85;
    const reachScale = Math.max(0.4 * Math.min(1, softScale / 0.25), jScale);
    const localMaxDisp = Math.min(0.150, Math.min(0.145, 0.006 + fv.muscleDist * 1.25) * reachScale * stiffnessRetention);
    const dLen = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (dLen > localMaxDisp) {
      const s = localMaxDisp / dLen;
      dx *= s; dy *= s; dz *= s;
      sim.voxelVel[i3] *= 0.75;
      sim.voxelVel[i3 + 1] *= 0.75;
      sim.voxelVel[i3 + 2] *= 0.75;
    }
    if (dLen > maxDisp) maxDisp = dLen;

    sim.voxelDisp[i3] = dx;
    sim.voxelDisp[i3 + 1] = dy;
    sim.voxelDisp[i3 + 2] = dz;
    sim.skinDisp[i3] = dx + sim.muscleOffset[i3];
    sim.skinDisp[i3 + 1] = dy + sim.muscleOffset[i3 + 1];
    sim.skinDisp[i3 + 2] = dz + sim.muscleOffset[i3 + 2];
    sim.voxelWorldPos[i3] = sim.anchorWorldPos[i3] + dx;
    sim.voxelWorldPos[i3 + 1] = sim.anchorWorldPos[i3 + 1] + dy;
    sim.voxelWorldPos[i3 + 2] = sim.anchorWorldPos[i3 + 2] + dz;
  }

  sim.hasPrevFrame = true;
  return maxDisp;
}
