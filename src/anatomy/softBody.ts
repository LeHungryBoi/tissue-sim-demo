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

/**
 * Biomechanical Bone -> Muscle -> Fat viscoelastic soft-body simulation:
 * 1. Nearest muscle/bone chain drives each voxel's animated anchor & outward muscle normal.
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
  const jScale = Math.max(0, jiggleScale) * softScale;
  const firstFrame = !sim.hasPrevFrame;

  const accelX = sim.accelX;
  const accelY = sim.accelY;
  const accelZ = sim.accelZ;
  accelX.fill(0);
  accelY.fill(0);
  accelZ.fill(0);

  // Stage 1: Bone -> Muscle -> Fat anchor positions, rotated muscle normals & inertial forces
  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const b1Off = fv.boneIndex * 16;
    const b2Off = fv.secondaryBoneIndex * 16;
    const w1 = fv.primaryBoneWeight;
    const w2 = 1.0 - w1;
    const rx = fv.x, ry = fv.y, rz = fv.z;

    let bx = boneSkinMatrices[b1Off + 0] * rx + boneSkinMatrices[b1Off + 4] * ry + boneSkinMatrices[b1Off + 8] * rz + boneSkinMatrices[b1Off + 12];
    let by = boneSkinMatrices[b1Off + 1] * rx + boneSkinMatrices[b1Off + 5] * ry + boneSkinMatrices[b1Off + 9] * rz + boneSkinMatrices[b1Off + 13];
    let bz = boneSkinMatrices[b1Off + 2] * rx + boneSkinMatrices[b1Off + 6] * ry + boneSkinMatrices[b1Off + 10] * rz + boneSkinMatrices[b1Off + 14];
    if (w2 > 0.001 && fv.secondaryBoneIndex !== fv.boneIndex) {
      const x2 = boneSkinMatrices[b2Off + 0] * rx + boneSkinMatrices[b2Off + 4] * ry + boneSkinMatrices[b2Off + 8] * rz + boneSkinMatrices[b2Off + 12];
      const y2 = boneSkinMatrices[b2Off + 1] * rx + boneSkinMatrices[b2Off + 5] * ry + boneSkinMatrices[b2Off + 9] * rz + boneSkinMatrices[b2Off + 13];
      const z2 = boneSkinMatrices[b2Off + 2] * rx + boneSkinMatrices[b2Off + 6] * ry + boneSkinMatrices[b2Off + 10] * rz + boneSkinMatrices[b2Off + 14];
      bx = bx * w1 + x2 * w2;
      by = by * w1 + y2 * w2;
      bz = bz * w1 + z2 * w2;
    }

    const mnx = fv.muscleNormal[0], mny = fv.muscleNormal[1], mnz = fv.muscleNormal[2];
    const wnxRaw = boneSkinMatrices[b1Off + 0] * mnx + boneSkinMatrices[b1Off + 4] * mny + boneSkinMatrices[b1Off + 8] * mnz;
    const wnyRaw = boneSkinMatrices[b1Off + 1] * mnx + boneSkinMatrices[b1Off + 5] * mny + boneSkinMatrices[b1Off + 9] * mnz;
    const wnzRaw = boneSkinMatrices[b1Off + 2] * mnx + boneSkinMatrices[b1Off + 6] * mny + boneSkinMatrices[b1Off + 10] * mnz;
    const nLen = Math.hypot(wnxRaw, wnyRaw, wnzRaw) || 1;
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
      const velocityAlpha = 1.0 - Math.exp(-dt / 0.035);
      const svx = sim.prevAnchorVel[i3] * (1.0 - velocityAlpha) + avx * velocityAlpha;
      const svy = sim.prevAnchorVel[i3 + 1] * (1.0 - velocityAlpha) + avy * velocityAlpha;
      const svz = sim.prevAnchorVel[i3 + 2] * (1.0 - velocityAlpha) + avz * velocityAlpha;
      const rawAx = (svx - sim.prevAnchorVel[i3]) * invDt;
      const rawAy = (svy - sim.prevAnchorVel[i3 + 1]) * invDt;
      const rawAz = (svz - sim.prevAnchorVel[i3 + 2]) * invDt;
      accelX[i] = (rawAx * 24) / Math.hypot(24, rawAx);
      accelY[i] = (rawAy * 36) / Math.hypot(36, rawAy);
      accelZ[i] = (rawAz * 24) / Math.hypot(24, rawAz);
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
      sim, voxels, subDt, softScale, dampRatioBase, couplingStrength, jScale, running, poke, muscleSim,
    );
    if (selfCollision) {
      resolveFatVoxelSelfCollisions(selfCollision, sim, voxels, 0.72);
    }
    if (couplingStrength > 1e-4) {
      solveXpbdFatConstraints(sim, voxels, subDt, softScale, couplingStrength, 5);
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
    const effStiff = clamp(fv.stiffness + fasciaBias * 0.25, 0, 0.96);
    const stiffnessRetention = 1.0 - effStiff * 0.85;
    const reachScale = Math.max(0.4 * Math.min(1, softScale / 0.25), jScale);
    const localMaxDisp = Math.min(0.088, Math.min(0.078, 0.006 + fv.muscleDist * 1.15) * reachScale * stiffnessRetention);
    const dLen = Math.hypot(dx, dy, dz);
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
