/*
 * Purpose: Builds the unified fascia sheet mesh over muscles and deforms it per frame.
 * Inputs: UnifiedFasciaBuildOptions (muscles, voxels, skeleton joints/bones, skin branches).
 * Outputs: FasciaMeshData for rendering; deformFasciaMesh writes displaced positions.
 * To change fascia stiffness/tract SDF rules, edit fasciaTracts.ts; not this file.
 */
import { evaluateFasciaTractInfo } from './fasciaTracts';
import { clamp } from './math';
import { buildMeshSDF, evaluateMeshSDF } from './meshSdf';
import type { MuscleSimBuffers } from './musclePhysics';
import { buildMuscleSDFProxies } from './muscleSdf';
import {
  applySurfaceCreaseAndSelfCollision,
  type SelfCollisionContext,
} from './selfCollision';
import { buildSkinSDFProxies, inferAnatomyParams } from './skin';
import {
  buildEnvelopedSkinSurface,
  buildMuscleProxyGrid,
  evaluateCompatibleMuscleSDF,
  type EnvelopedSkinSurface,
} from './skinEnvelope';
import {
  bindSkinMeshVertices,
  SKIN_ZONE_FOREARM_L,
  SKIN_ZONE_FOREARM_R,
  SKIN_ZONE_TRAPS_NECK,
} from './skinMeshVertexBindings';
import { applySkinMembraneStretchCoupling } from './skinStretchCoupling';
import { computeVertexNormalsFast } from './surfaceNets';
import type {
  FasciaMeshData,
  FatVoxel,
  MuscleDef,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  Vec3,
} from './types';

export {
  evaluateFasciaSDF,
  evaluateFasciaTractInfo,
  type FasciaTractInfo,
} from './fasciaTracts';

export interface UnifiedFasciaBuildOptions {
  /** Normalized body fat parameter (0..2). Inferred from branches if omitted. */
  bodyFat?: number;
  /** Normalized muscle mass parameter (0..2). Inferred from muscles if omitted. */
  muscleMass?: number;
  /** Optional precomputed enveloped outer skin surface shared across builders. */
  precomputedSkin?: EnvelopedSkinSurface;
}

const _dqFascia = new Float32Array(32 * 8);

/**
 * Builds the continuous, watertight superficial/subsurface fascia sheath directly beneath the
 * enveloped outer skin surface. Shares the smooth Catmull-Clark skin manifold topology with a clean,
 * tapered inward normal offset and guarantees strict Muscle < Fascia < Skin layering.
 */
export function buildUnifiedFasciaMesh(
  muscles: MuscleDef[],
  skinBranches: SkinBranch[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  voxels: FatVoxel[],
  options: UnifiedFasciaBuildOptions = {},
): FasciaMeshData {
  const inferred = inferAnatomyParams(skinBranches, muscles);
  const bodyFat = options.bodyFat ?? inferred.bodyFat;
  const muscleMass = options.muscleMass ?? inferred.muscleMass;

  // Build directly from the enveloped outer skin surface so fascia always conforms smoothly right underneath skin
  const activeSub =
    options.precomputedSkin ??
    buildEnvelopedSkinSurface(skinBranches, muscles, joints, { bodyFat, muscleMass });
  const activeSkinSdf = buildMeshSDF(activeSub.positions, activeSub.indices, 0.034);

  const positions = new Float32Array(activeSub.positions);
  const indices = new Uint32Array(activeSub.indices);
  const vertexZones = activeSub.vertexZones;
  const vCount = positions.length / 3;

  const neckCutY = joints.find((j) => j.id === 'neckCut')?.position[1] ?? 1.508;
  const shoulderJointL = joints.find((j) => j.id === 'shoulderL');
  const axillaCenterX = shoulderJointL ? Math.max(0.14, Math.abs(shoulderJointL.position[0]) - 0.03) : 0.18;
  const axillaCenterY = shoulderJointL ? shoulderJointL.position[1] - 0.075 : 1.295;

  const posOf = (id: string, fallback: Vec3): Vec3 =>
    joints.find((j) => j.id === id)?.position ?? fallback;
  const unitAxis = (a: Vec3, b: Vec3): Vec3 => {
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    const l = Math.hypot(dx, dy, dz) || 1;
    return [dx / l, dy / l, dz / l];
  };
  const elbowL = posOf('elbowL', [0.252, 1.088, -0.032]);
  const wristL = posOf('wristCutL', [0.304, 0.848, 0.014]);
  const elbowR = posOf('elbowR', [-0.252, 1.088, -0.032]);
  const wristR = posOf('wristCutR', [-0.304, 0.848, 0.014]);
  const wristDirL = unitAxis(elbowL, wristL);
  const wristDirR = unitAxis(elbowR, wristR);

  const kneeL = posOf('kneeL', [0.084, 0.468, -0.012]);
  const ankleL = posOf('ankleCutL', [0.082, 0.086, -0.024]);
  const kneeR = posOf('kneeR', [-0.084, 0.468, -0.012]);
  const ankleR = posOf('ankleCutR', [-0.082, 0.086, -0.024]);
  const shinDirL = unitAxis(kneeL, ankleL);
  const shinDirR = unitAxis(kneeR, ankleR);

  // Precompute cutoff-cap masks so Taubin smoothing preserves crisp flat cut planes
  const initialNormals = new Float32Array(vCount * 3);
  computeVertexNormalsFast(positions, indices, initialNormals);
  const lockPlane = new Uint8Array(vCount);
  const cutoffProximity = new Float32Array(vCount);

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const x = positions[v3];
    const y = positions[v3 + 1];
    const z = positions[v3 + 2];
    const nx = initialNormals[v3];
    const ny = initialNormals[v3 + 1];
    const nz = initialNormals[v3 + 2];
    const nyAbs = Math.abs(ny);
    const zone = vertexZones[v];
    let prox = 0;

    if (zone === SKIN_ZONE_TRAPS_NECK) {
      const d = neckCutY - y;
      if (d < 0.045) prox = Math.max(prox, clamp(1 - d / 0.045, 0, 1));
      if (d < 0.010 && nyAbs > 0.65) lockPlane[v] = 1;
    }
    const isLeftSide = x >= 0;
    const ank = isLeftSide ? ankleL : ankleR;
    const sDir = isLeftSide ? shinDirL : shinDirR;
    const dAnkle = -((x - ank[0]) * sDir[0] + (y - ank[1]) * sDir[1] + (z - ank[2]) * sDir[2]);
    if (dAnkle < 0.045) {
      prox = Math.max(prox, clamp(1 - dAnkle / 0.045, 0, 1));
      const nDotAnkle = Math.abs(nx * sDir[0] + ny * sDir[1] + nz * sDir[2]);
      if (dAnkle < 0.010 && nDotAnkle > 0.65) lockPlane[v] = 1;
    }
    if (zone === SKIN_ZONE_FOREARM_L || zone === SKIN_ZONE_FOREARM_R) {
      const wr = zone === SKIN_ZONE_FOREARM_L ? wristL : wristR;
      const wDir = zone === SKIN_ZONE_FOREARM_L ? wristDirL : wristDirR;
      const dWrist = -((x - wr[0]) * wDir[0] + (y - wr[1]) * wDir[1] + (z - wr[2]) * wDir[2]);
      if (dWrist < 0.045) {
        prox = Math.max(prox, clamp(1 - dWrist / 0.045, 0, 1));
        const nDotWrist = Math.abs(nx * wDir[0] + ny * wDir[1] + nz * wDir[2]);
        if (dWrist < 0.010 && nDotWrist > 0.65) lockPlane[v] = 1;
      }
    }
    cutoffProximity[v] = prox;
  }

  // Scratch buffers for volume-preserving Taubin (lambda / mu) smoothing
  const neighborAccum = new Float32Array(vCount * 3);
  const neighborCounts = new Uint16Array(vCount);

  const laplacianStep = (weight: number) => {
    neighborAccum.fill(0);
    neighborCounts.fill(0);
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t], b = indices[t + 1], c = indices[t + 2];
      const a3 = a * 3, b3 = b * 3, c3 = c * 3;
      neighborAccum[a3] += positions[b3] + positions[c3];
      neighborAccum[a3 + 1] += positions[b3 + 1] + positions[c3 + 1];
      neighborAccum[a3 + 2] += positions[b3 + 2] + positions[c3 + 2];
      neighborCounts[a] += 2;
      neighborAccum[b3] += positions[a3] + positions[c3];
      neighborAccum[b3 + 1] += positions[a3 + 1] + positions[c3 + 1];
      neighborAccum[b3 + 2] += positions[a3 + 2] + positions[c3 + 2];
      neighborCounts[b] += 2;
      neighborAccum[c3] += positions[a3] + positions[b3];
      neighborAccum[c3 + 1] += positions[a3 + 1] + positions[b3 + 1];
      neighborAccum[c3 + 2] += positions[a3 + 2] + positions[b3 + 2];
      neighborCounts[c] += 2;
    }
    for (let v = 0; v < vCount; v++) {
      const cnt = neighborCounts[v];
      if (cnt === 0) continue;
      const v3 = v * 3;
      const inv = 1 / cnt;
      const damp = lockPlane[v] ? 0.25 : 1.0 - cutoffProximity[v] * 0.45;
      const w = weight * damp;
      positions[v3] += (neighborAccum[v3] * inv - positions[v3]) * w;
      if (!lockPlane[v]) {
        positions[v3 + 1] += (neighborAccum[v3 + 1] * inv - positions[v3 + 1]) * w;
      }
      positions[v3 + 2] += (neighborAccum[v3 + 2] * inv - positions[v3 + 2]) * w;
    }
  };

  // 2 gentle pre-offset Taubin passes for a clean, satin-smooth subsurface sheath
  for (let pass = 0; pass < 2; pass++) {
    laplacianStep(0.22);
    laplacianStep(-0.20);
  }

  // Compute smooth outward normals, then offset cleanly inward right beneath outer skin
  const restNormals = new Float32Array(vCount * 3);
  computeVertexNormalsFast(positions, indices, restNormals);

  // Slightly deeper margin (~3.8mm) at lean settings clears intermuscular skin-relief valleys cleanly
  const baseOffset = 0.0038 - clamp(bodyFat, 0, 1.0) * 0.0006;
  const distalOffset = 0.0018;

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const x = positions[v3];
    const absX = Math.abs(x);
    const y = positions[v3 + 1];
    let nx = restNormals[v3];
    let ny = restNormals[v3 + 1];
    let nz = restNormals[v3 + 2];
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-6) {
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;
    }

    let offset = baseOffset * (1 - cutoffProximity[v]) + distalOffset * cutoffProximity[v];

    // Gentle taper inside tight inner-thigh midline crease so opposing surfaces never pinch/invert
    if (y < 0.84 && absX < 0.036) {
      const innerT = clamp(1 - absX / 0.036, 0, 1);
      offset = Math.min(offset, baseOffset * (1 - innerT * 0.48));
    }
    // Gentle taper inside deep axilla crease so shoulder-torso fold stays smooth
    if (Math.abs(y - axillaCenterY) < 0.08 && Math.abs(absX - axillaCenterX) < 0.048) {
      const axT = clamp(1 - Math.abs(absX - axillaCenterX) / 0.048, 0, 1) *
        clamp(1 - Math.abs(y - axillaCenterY) / 0.08, 0, 1);
      offset = Math.min(offset, baseOffset * (1 - axT * 0.34));
    }

    positions[v3] -= nx * offset;
    positions[v3 + 1] -= ny * offset;
    positions[v3 + 2] -= nz * offset;
  }

  // 1 gentle post-offset Taubin pass to polish any tight curvature corners
  laplacianStep(0.16);
  laplacianStep(-0.15);

  // Guarantee strict Muscle < Fascia < Skin containment
  const fasciaMuscleProxies = muscles.length > 0 ? buildMuscleSDFProxies(muscles, 14) : [];
  const fasciaMuscleGrid = fasciaMuscleProxies.length > 0 ? buildMuscleProxyGrid(fasciaMuscleProxies, 0.14) : null;
  const minMuscleMargin = 0.0012;
  const minSkinMargin = 0.0014;
  const p: Vec3 = [0, 0, 0];
  const nVec: Vec3 = [0, 0, 1];
  const mOut: Vec3 = [0, 0, 1];

  computeVertexNormalsFast(positions, indices, restNormals);
  if (fasciaMuscleGrid) {
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      p[0] = positions[v3];
      p[1] = positions[v3 + 1];
      p[2] = positions[v3 + 2];
      nVec[0] = restNormals[v3];
      nVec[1] = restNormals[v3 + 1];
      nVec[2] = restNormals[v3 + 2];
      const dM = evaluateCompatibleMuscleSDF(p, vertexZones[v], fasciaMuscleGrid, mOut, nVec, 0.22);
      if (dM < minMuscleMargin) {
        const align = nVec[0] * mOut[0] + nVec[1] * mOut[1] + nVec[2] * mOut[2];
        if (align > 0.22) {
          const pushOut = clamp(minMuscleMargin - dM + 0.0002, 0.0002, 0.014);
          positions[v3] += nVec[0] * pushOut;
          positions[v3 + 1] += nVec[1] * pushOut;
          positions[v3 + 2] += nVec[2] * pushOut;
        }
      }
    }
  }

  const q: Vec3 = [0, 0, 0];
  for (let pass = 0; pass < 3; pass++) {
    computeVertexNormalsFast(positions, indices, restNormals);
    let anyOutsideSkin = false;
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      p[0] = positions[v3];
      p[1] = positions[v3 + 1];
      p[2] = positions[v3 + 2];
      const dSkin = evaluateMeshSDF(p, activeSkinSdf);
      if (dSkin > -minSkinMargin && Number.isFinite(dSkin)) {
        anyOutsideSkin = true;
        const stepMag = clamp(dSkin + minSkinMargin + 0.0005, 0.0005, 0.04);
        const nx = restNormals[v3];
        const ny = restNormals[v3 + 1];
        const nz = restNormals[v3 + 2];
        q[0] = p[0] - nx * 0.002;
        q[1] = p[1] - ny * 0.002;
        q[2] = p[2] - nz * 0.002;
        const dMinus = evaluateMeshSDF(q, activeSkinSdf);
        q[0] = p[0] + nx * 0.002;
        q[1] = p[1] + ny * 0.002;
        q[2] = p[2] + nz * 0.002;
        const dPlus = evaluateMeshSDF(q, activeSkinSdf);
        if (dMinus <= dPlus && dMinus < dSkin) {
          positions[v3] -= nx * stepMag;
          positions[v3 + 1] -= ny * stepMag;
          positions[v3 + 2] -= nz * stepMag;
        } else if (dPlus < dSkin) {
          positions[v3] += nx * stepMag;
          positions[v3 + 1] += ny * stepMag;
          positions[v3 + 2] += nz * stepMag;
        } else {
          // Fallback: pull gently toward spinal/limb axis inside active skin
          const toOriginLen = Math.hypot(p[0], p[2]) || 1;
          positions[v3] -= (p[0] / toOriginLen) * stepMag;
          positions[v3 + 2] -= (p[2] / toOriginLen) * stepMag;
        }
      }
    }
    if (!anyOutsideSkin) break;
  }
  computeVertexNormalsFast(positions, indices, restNormals);

  // Bind to active skin SDF proxies, DQS skeleton zones, and overlying fat voxels
  const skinProxies = buildSkinSDFProxies(skinBranches, 24);
  const bindings = bindSkinMeshVertices(
    { positions, normals: restNormals, indices, vertexZones },
    skinProxies,
    joints,
    bones,
    voxels,
  );

  // Extract top 4 fat voxels from 6-voxel binding
  const voxelIndices = new Int32Array(vCount * 4).fill(-1);
  const voxelWeights = new Float32Array(vCount * 4);
  for (let v = 0; v < vCount; v++) {
    let sum = 0;
    for (let k = 0; k < 4; k++) {
      const vi = bindings.voxelIndices[v * 6 + k];
      const vw = bindings.voxelWeights[v * 6 + k];
      voxelIndices[v * 4 + k] = vi;
      voxelWeights[v * 4 + k] = vw;
      if (vi >= 0) sum += vw;
    }
    if (sum > 1e-6) {
      for (let k = 0; k < 4; k++) voxelWeights[v * 4 + k] /= sum;
    }
  }

  // Bind each fascia vertex to nearest muscle & encode subtle pearlescent aponeurotic tract shading
  const muscleIndices = new Int16Array(vCount).fill(-1);
  const muscleWeights = new Float32Array(vCount);
  const tractStrength = new Float32Array(vCount);
  const colors = new Float32Array(vCount * 3);

  const midStations = muscles.map((m) => m.stations[Math.floor(m.stations.length / 2)]?.center ?? [0, 1, 0]);

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    p[0] = positions[v3];
    p[1] = positions[v3 + 1];
    p[2] = positions[v3 + 2];

    const info = evaluateFasciaTractInfo(p);
    tractStrength[v] = info.tractStrength;

    let bestM = -1;
    let bestDistSq = Infinity;
    for (let m = 0; m < muscles.length; m++) {
      const mus = muscles[m];
      if (mus.side === 'L' && p[0] < -0.03) continue;
      if (mus.side === 'R' && p[0] > 0.03) continue;
      const c = midStations[m];
      const dx = p[0] - c[0];
      const dy = p[1] - c[1];
      const dz = p[2] - c[2];
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestM = m;
      }
    }
    muscleIndices[v] = bestM;
    const proximityW = bestM >= 0 ? Math.exp(-bestDistSq / (2 * 0.11 * 0.11)) : 0;
    muscleWeights[v] = proximityW * (1.0 - info.tractStrength * 0.45);

    // Smooth pearlescent ivory (#e6ddd0) -> silvery-white aponeurotic sheen (#faf7f2)
    const ts = info.tractStrength;
    colors[v3] = 0.90 + ts * 0.08;
    colors[v3 + 1] = 0.865 + ts * 0.105;
    colors[v3 + 2] = 0.815 + ts * 0.135;
  }

  return {
    restPositions: positions,
    restNormals,
    indices,
    boneIndices: bindings.boneIndices,
    boneWeights: bindings.boneWeights,
    muscleIndices,
    muscleWeights,
    voxelIndices,
    voxelWeights,
    tractStrength,
    colors,
    skinZones: vertexZones,
    fatMobility: bindings.fatMobility,
  };
}

/**
 * Deforms the subsurface fascia sheath via Dual-Quaternion Skinning,
 * tracking overlying outer-skin soft-body displacement closely so it stays tucked just beneath the skin.
 */
export function deformFasciaMesh(
  fasciaData: FasciaMeshData,
  boneSkinMatrices: Float32Array,
  muscleSim: MuscleSimBuffers | null,
  voxelDisp: Float32Array | null,
  outPositions: Float32Array,
  outNormals: Float32Array,
  active: boolean,
  selfCollision: SelfCollisionContext | null = null,
): void {
  if (!active) {
    outPositions.set(fasciaData.restPositions);
    outNormals.set(fasciaData.restNormals);
    return;
  }

  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  for (let b = 0; b < boneCount; b++) {
    const mOff = b * 16;
    const dOff = b * 8;
    const m0 = boneSkinMatrices[mOff + 0], m1 = boneSkinMatrices[mOff + 1], m2 = boneSkinMatrices[mOff + 2];
    const m4 = boneSkinMatrices[mOff + 4], m5 = boneSkinMatrices[mOff + 5], m6 = boneSkinMatrices[mOff + 6];
    const m8 = boneSkinMatrices[mOff + 8], m9 = boneSkinMatrices[mOff + 9], m10 = boneSkinMatrices[mOff + 10];
    const tx = boneSkinMatrices[mOff + 12], ty = boneSkinMatrices[mOff + 13], tz = boneSkinMatrices[mOff + 14];

    const trace = m0 + m5 + m10;
    let qx = 0, qy = 0, qz = 0, qw = 1;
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
    qx *= qInvLen; qy *= qInvLen; qz *= qInvLen; qw *= qInvLen;

    _dqFascia[dOff + 0] = qx;
    _dqFascia[dOff + 1] = qy;
    _dqFascia[dOff + 2] = qz;
    _dqFascia[dOff + 3] = qw;
    _dqFascia[dOff + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    _dqFascia[dOff + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    _dqFascia[dOff + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    _dqFascia[dOff + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }

  const {
    restPositions,
    restNormals,
    indices,
    boneIndices,
    boneWeights,
    muscleIndices,
    muscleWeights,
    voxelIndices,
    voxelWeights,
    tractStrength,
    fatMobility,
  } = fasciaData;
  const vCount = restPositions.length / 3;

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const rx = restPositions[v3];
    const ry = restPositions[v3 + 1];
    const rz = restPositions[v3 + 2];
    const nx = restNormals[v3];
    const ny = restNormals[v3 + 1];
    const nz = restNormals[v3 + 2];

    const v4 = v * 4;
    const b0Off = boneIndices[v4] * 8;
    const r0x = _dqFascia[b0Off + 0], r0y = _dqFascia[b0Off + 1];
    const r0z = _dqFascia[b0Off + 2], r0w = _dqFascia[b0Off + 3];

    let brx = 0, bry = 0, brz = 0, brw = 0;
    let bdx = 0, bdy = 0, bdz = 0, bdw = 0;
    for (let k = 0; k < 4; k++) {
      const bw = boneWeights[v4 + k];
      if (bw <= 0.0001) continue;
      const dOff = boneIndices[v4 + k] * 8;
      const qrx = _dqFascia[dOff + 0], qry = _dqFascia[dOff + 1];
      const qrz = _dqFascia[dOff + 2], qrw = _dqFascia[dOff + 3];
      const sign = r0x * qrx + r0y * qry + r0z * qrz + r0w * qrw < 0 ? -bw : bw;
      brx += qrx * sign; bry += qry * sign; brz += qrz * sign; brw += qrw * sign;
      bdx += _dqFascia[dOff + 4] * sign; bdy += _dqFascia[dOff + 5] * sign;
      bdz += _dqFascia[dOff + 6] * sign; bdw += _dqFascia[dOff + 7] * sign;
    }
    const normR = 1.0 / (Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw) || 1);
    brx *= normR; bry *= normR; brz *= normR; brw *= normR;
    bdx *= normR; bdy *= normR; bdz *= normR; bdw *= normR;

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    let wx = rx + 2.0 * (bry * uz - brz * uy) + tx;
    let wy = ry + 2.0 * (brz * ux - brx * uz) + ty;
    let wz = rz + 2.0 * (brx * uy - bry * ux) + tz;

    // Subtle muscle bulge so subsurface fascia stays tucked cleanly beneath outer skin
    const nux = bry * nz - brz * ny + brw * nx;
    const nuy = brz * nx - brx * nz + brw * ny;
    const nuz = brx * ny - bry * nx + brw * nz;
    const wnx = nx + 2.0 * (bry * nuz - brz * nuy);
    const wny = ny + 2.0 * (brz * nux - brx * nuz);
    const wnz = nz + 2.0 * (brx * nuy - bry * nux);

    const mi = muscleIndices[v];
    if (muscleSim && mi >= 0 && mi < muscleSim.muscleCount) {
      const mw = muscleWeights[v];
      const bulgeShift = (muscleSim.contractionBulges[mi] * 0.0035 - muscleSim.pokeIndent[mi] * 0.25) * mw;
      wx += wnx * bulgeShift + muscleSim.bellyLag[mi * 3] * (mw * 0.14);
      wy += wny * bulgeShift + muscleSim.bellyLag[mi * 3 + 1] * (mw * 0.14);
      wz += wnz * bulgeShift + muscleSim.bellyLag[mi * 3 + 2] * (mw * 0.14);
    }

    if (voxelDisp) {
      // Follow overlying adipose/skin displacement closely to stay flush beneath skin
      let fx = 0, fy = 0, fz = 0;
      for (let k = 0; k < 4; k++) {
        const vi = voxelIndices[v4 + k];
        if (vi < 0) break;
        const vw = voxelWeights[v4 + k];
        const vi3 = vi * 3;
        fx += voxelDisp[vi3] * vw;
        fy += voxelDisp[vi3 + 1] * vw;
        fz += voxelDisp[vi3 + 2] * vw;
      }
      const mob = fatMobility ? fatMobility[v] : 1.0;
      const fasciaFlex = 0.94 * mob * (1.0 - tractStrength[v] * 0.06);
      wx += fx * fasciaFlex;
      wy += fy * fasciaFlex;
      wz += fz * fasciaFlex;
    }

    outPositions[v3] = wx;
    outPositions[v3 + 1] = wy;
    outPositions[v3 + 2] = wz;
  }

  applySkinMembraneStretchCoupling(fasciaData, outPositions, 22);

  if (fasciaData.skinZones) {
    applySurfaceCreaseAndSelfCollision(
      selfCollision,
      fasciaData.skinZones,
      outPositions,
      indices,
      true,
      fasciaData.restPositions,
    );
  }

  applySkinMembraneStretchCoupling(fasciaData, outPositions, 14);

  computeVertexNormalsFast(outPositions, indices, outNormals);
}
