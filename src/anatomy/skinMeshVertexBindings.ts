/*
 * Purpose: Binds skin mesh vertices to bones, skin zones, and fat voxels.
 * Inputs: BindableSkinGeometry, SkeletonBone[]/SkeletonJoint[], FatVoxel[], zone masks.
 * Outputs: SkinMeshVertexBindings (boneIndices/weights, zones, fat mobility).
 * To change skin zone ids or masks, edit skinZoneRules.ts; not this file.
 */
import { closestPointOnSegment, getJointMap } from './skeleton';
import { evalSingleBranchSDF, type SkinBranchSDFProxy } from './skin';
import { smoothSkinBindingsLaplacian } from './skinBindingSmoothing';
import { bindVertexToFatVoxels, buildVoxelSpatialHash } from './skinVoxelBinding';
import {
  buildSkinZoneMasks,
  classifyFallbackSkinZone,
  getHipCreaseY,
  SKIN_ZONE_CHEST_THORAX,
  SKIN_ZONE_COUNT,
  SKIN_ZONE_FOREARM_L,
  SKIN_ZONE_FOREARM_R,
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_NAMES,
  SKIN_ZONE_PELVIS_ABDOMEN,
  SKIN_ZONE_SHIN_L,
  SKIN_ZONE_SHIN_R,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
  SKIN_ZONE_WAIST_MID_TORSO,
  smoothstepZone,
} from './skinZoneRules';
import type { FatVoxel, SkeletonBone, SkeletonJoint, Vec3 } from './types';

export {
  getHipCreaseY,
  SKIN_ZONE_CHEST_THORAX,
  SKIN_ZONE_COUNT,
  SKIN_ZONE_FOREARM_L,
  SKIN_ZONE_FOREARM_R,
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_NAMES,
  SKIN_ZONE_PELVIS_ABDOMEN,
  SKIN_ZONE_SHIN_L,
  SKIN_ZONE_SHIN_R,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
  SKIN_ZONE_WAIST_MID_TORSO,
};

export interface SkinMeshVertexBindings {
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  skinZones: Uint8Array;
  voxelIndices: Int32Array;
  voxelWeights: Float32Array;
  fatMobility: Float32Array;
}

export interface BindableSkinGeometry {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint16Array | Uint32Array;
  vertexZones?: Uint8Array;
}

/**
 * Binds each vertex of the continuous skin mesh to zone-isolated skeleton bones (DQS)
 * and nearby anatomically compatible fat voxels. Uses exact topological `vertexZones`
 * from the subdivided manifold when supplied, preventing cross-limb bleeding.
 */
export function bindSkinMeshVertices(
  extracted: BindableSkinGeometry,
  skinProxies: SkinBranchSDFProxy[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  voxels: FatVoxel[],
): SkinMeshVertexBindings {
  const vCount = extracted.positions.length / 3;
  const boneIndices = new Uint16Array(vCount * 4);
  const boneWeights = new Float32Array(vCount * 4);
  const skinZones = new Uint8Array(vCount);
  const voxelIndices = new Int32Array(vCount * 6).fill(-1);
  const voxelWeights = new Float32Array(vCount * 6);
  const fatMobility = new Float32Array(vCount);

  const jointMap = getJointMap(joints);
  const boneSegments = bones.map((b) => ({
    id: b.id,
    a: jointMap.get(b.from)!.position,
    b: jointMap.get(b.to)!.position,
  }));

  const {
    zoneBoneMask,
    boneZoneByIndex,
  } = buildSkinZoneMasks(bones);

  const voxelHash = buildVoxelSpatialHash(voxels);

  const p: Vec3 = [0, 0, 0];
  const twoSigmaSqBone = 2 * 0.115 * 0.115;
  const rawBoneW = new Float32Array(bones.length);
  const torsoTmpW = new Float32Array(bones.length);

  const boneIdxById = new Map<string, number>();
  bones.forEach((b, idx) => boneIdxById.set(b.id, idx));

  const jShoulderL = jointMap.get('shoulderL')!.position;
  const jElbowL = jointMap.get('elbowL')!.position;
  const jWristL = jointMap.get('wristCutL')!.position;
  const jShoulderR = jointMap.get('shoulderR')!.position;
  const jElbowR = jointMap.get('elbowR')!.position;
  const jWristR = jointMap.get('wristCutR')!.position;
  const jHipL = jointMap.get('hipL')!.position;
  const jKneeL = jointMap.get('kneeL')!.position;
  const jAnkleL = jointMap.get('ankleCutL')!.position;
  const jHipR = jointMap.get('hipR')!.position;
  const jKneeR = jointMap.get('kneeR')!.position;
  const jAnkleR = jointMap.get('ankleCutR')!.position;

  const normDir = (a: Vec3, b: Vec3): Vec3 => {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const l = Math.hypot(dx, dy, dz) || 1;
    return [dx / l, dy / l, dz / l];
  };
  const makeBisector = (d1: Vec3, d2: Vec3): Vec3 => {
    const bx = d1[0] + d2[0];
    const by = d1[1] + d2[1];
    const bz = d1[2] + d2[2];
    const l = Math.hypot(bx, by, bz) || 1;
    return [bx / l, by / l, bz / l];
  };

  const jThorax = jointMap.get('thorax')!.position;
  const jClavicleL = jointMap.get('clavicleL')!.position;
  const jClavicleR = jointMap.get('clavicleR')!.position;

  const clavDirL = normDir(jClavicleL, jShoulderL);
  const upperDirL = normDir(jShoulderL, jElbowL);
  const shBisectL = makeBisector(clavDirL, upperDirL);
  const foreDirL = normDir(jElbowL, jWristL);
  const elbowBisectL = makeBisector(upperDirL, foreDirL);

  const clavDirR = normDir(jClavicleR, jShoulderR);
  const upperDirR = normDir(jShoulderR, jElbowR);
  const shBisectR = makeBisector(clavDirR, upperDirR);
  const foreDirR = normDir(jElbowR, jWristR);
  const elbowBisectR = makeBisector(upperDirR, foreDirR);

  const thighDirL = normDir(jHipL, jKneeL);
  const shinDirL = normDir(jKneeL, jAnkleL);
  const kneeBisectL = makeBisector(thighDirL, shinDirL);

  const thighDirR = normDir(jHipR, jKneeR);
  const shinDirR = normDir(jKneeR, jAnkleR);
  const kneeBisectR = makeBisector(thighDirR, shinDirR);

  const biUpperL = boneIdxById.get('b_upperArmL')!;
  const biForeL = boneIdxById.get('b_forearmL')!;
  const biUpperR = boneIdxById.get('b_upperArmR')!;
  const biForeR = boneIdxById.get('b_forearmR')!;
  const biThighL = boneIdxById.get('b_thighL')!;
  const biShinL = boneIdxById.get('b_shinL')!;
  const biThighR = boneIdxById.get('b_thighR')!;
  const biShinR = boneIdxById.get('b_shinR')!;

  const hasTopoZones = Boolean(extracted.vertexZones && extracted.vertexZones.length === vCount);
  const proxyTorso = skinProxies.find((pr) => pr.id === 'skin_torso');
  const proxyArmL = skinProxies.find((pr) => pr.id === 'skin_arm_L');
  const proxyArmR = skinProxies.find((pr) => pr.id === 'skin_arm_R');
  const proxyLegL = skinProxies.find((pr) => pr.id === 'skin_leg_L');
  const proxyLegR = skinProxies.find((pr) => pr.id === 'skin_leg_R');

  for (let v = 0; v < vCount; v++) {
    p[0] = extracted.positions[v * 3];
    p[1] = extracted.positions[v * 3 + 1];
    p[2] = extracted.positions[v * 3 + 2];

    const isLeftSide = p[0] >= 0;
    const hipCreaseY = getHipCreaseY(p);

    const sh = isLeftSide ? jShoulderL : jShoulderR;
    const el = isLeftSide ? jElbowL : jElbowR;
    const uDir = isLeftSide ? upperDirL : upperDirR;
    const shCreaseAxis = isLeftSide ? shBisectL : shBisectR;
    const elBisect = isLeftSide ? elbowBisectL : elbowBisectR;
    const dShoulder =
      (p[0] - sh[0]) * uDir[0] + (p[1] - sh[1]) * uDir[1] + (p[2] - sh[2]) * uDir[2];
    const dShBisect =
      (p[0] - sh[0]) * shCreaseAxis[0] +
      (p[1] - sh[1]) * shCreaseAxis[1] +
      (p[2] - sh[2]) * shCreaseAxis[2];
    const dElbow =
      (p[0] - el[0]) * elBisect[0] + (p[1] - el[1]) * elBisect[1] + (p[2] - el[2]) * elBisect[2];

    const hp = isLeftSide ? jHipL : jHipR;
    const kn = isLeftSide ? jKneeL : jKneeR;
    const tDir = isLeftSide ? thighDirL : thighDirR;
    const knBisect = isLeftSide ? kneeBisectL : kneeBisectR;
    const dHip =
      (p[0] - hp[0]) * tDir[0] + (p[1] - hp[1]) * tDir[1] + (p[2] - hp[2]) * tDir[2];
    const dKnee =
      (p[0] - kn[0]) * knBisect[0] + (p[1] - kn[1]) * knBisect[1] + (p[2] - kn[2]) * knBisect[2];

    let zoneId: number;
    let armVsTorsoDiff = 0;
    let legVsTorsoDiff = 0;

    if (hasTopoZones) {
      zoneId = extracted.vertexZones![v];
      if (
        zoneId === SKIN_ZONE_SHOULDER_L ||
        zoneId === SKIN_ZONE_SHOULDER_R ||
        zoneId === SKIN_ZONE_UPPER_ARM_L ||
        zoneId === SKIN_ZONE_UPPER_ARM_R
      ) {
        const dT = proxyTorso ? evalSingleBranchSDF(p, proxyTorso) : 1;
        const pArm = isLeftSide ? proxyArmL : proxyArmR;
        const dA = pArm ? evalSingleBranchSDF(p, pArm) : 1;
        armVsTorsoDiff = dT - dA;
      } else if (
        zoneId === SKIN_ZONE_HIP_CREASE_L ||
        zoneId === SKIN_ZONE_HIP_CREASE_R ||
        zoneId === SKIN_ZONE_THIGH_L ||
        zoneId === SKIN_ZONE_THIGH_R
      ) {
        const dT = proxyTorso ? evalSingleBranchSDF(p, proxyTorso) : 1;
        const pLeg = isLeftSide ? proxyLegL : proxyLegR;
        const dL = pLeg ? evalSingleBranchSDF(p, pLeg) : 1;
        legVsTorsoDiff = dT - dL;
      }
    } else {
      const classified = classifyFallbackSkinZone(
        p,
        isLeftSide,
        hipCreaseY,
        dShoulder,
        dElbow,
        dHip,
        dKnee,
        skinProxies,
      );
      zoneId = classified.zoneId;
      armVsTorsoDiff = classified.armVsTorsoDiff;
      legVsTorsoDiff = classified.legVsTorsoDiff;
    }

    skinZones[v] = zoneId;
    const allowedMask = zoneBoneMask[zoneId];

    // Compute continuous weights inside `zoneId` using `allowedMask`
    rawBoneW.fill(0);
    let wTotal = 0;

    const addMaskedTorsoWeights = (mask: number, scale: number, isLimbCollar = false) => {
      if (scale <= 1e-5) return;
      let tSum = 0;
      torsoTmpW.fill(0);
      const isShoulderCollar =
        zoneId === SKIN_ZONE_SHOULDER_L ||
        zoneId === SKIN_ZONE_SHOULDER_R ||
        zoneId === SKIN_ZONE_UPPER_ARM_L ||
        zoneId === SKIN_ZONE_UPPER_ARM_R;

      for (let bi = 0; bi < boneSegments.length; bi++) {
        if ((mask & (1 << bi)) === 0) continue;
        const seg = boneSegments[bi];
        // Strictly keep pelvis/clavicle/scapula ipsilateral and exclude distal limb bones from trunk fallback
        if (seg.id === 'b_upperArmL' || seg.id === 'b_upperArmR' || seg.id === 'b_thighL' || seg.id === 'b_thighR') {
          continue;
        }
        if (seg.id === 'b_pelvisL' && p[0] < -0.025) continue;
        if (seg.id === 'b_pelvisR' && p[0] > 0.025) continue;
        if (seg.id === 'b_clavL' && p[0] < -0.025) continue;
        if (seg.id === 'b_clavR' && p[0] > 0.025) continue;
        if (seg.id === 'b_scapL' && p[0] < -0.025) continue;
        if (seg.id === 'b_scapR' && p[0] > 0.025) continue;

        const { distSq, point } = closestPointOnSegment(p, seg.a, seg.b);

        if (seg.id === 'b_clavL' || seg.id === 'b_clavR' || seg.id === 'b_scapL' || seg.id === 'b_scapR') {
          // Clavicle & scapula own the upper shoulder collar & acromion ridge while sparing front sternum & lower ribcage
          const ax = Math.abs(p[0]);
          const yGate = smoothstepZone(jThorax[1] - 0.01, jShoulderL[1] - 0.02, p[1]);
          const xGate = isShoulderCollar ? smoothstepZone(0.035, 0.125, ax) : smoothstepZone(0.085, 0.195, ax);
          const antBias =
            seg.id === 'b_scapL' || seg.id === 'b_scapR'
              ? 1.0 - smoothstepZone(jThorax[2] + 0.035, jThorax[2] + 0.115, p[2])
              : smoothstepZone(jThorax[2] - 0.045, jThorax[2] + 0.030, p[2]);
          const antGate = Math.max(0.55 * xGate, antBias);
          const gate = yGate * xGate * antGate * (isLimbCollar ? 0.96 : 0.74);
          if (gate <= 1e-4) continue;
          const w = Math.exp(-distSq / (2 * 0.105 * 0.105)) * gate;
          torsoTmpW[bi] = w;
          tSum += w;
          continue;
        }

        if (seg.id === 'b_neckBase' || seg.id === 'b_neckCut') {
          const neckYGate = smoothstepZone(jThorax[1] + 0.08, jThorax[1] + 0.18, p[1]);
          const neckXGate = 1.0 - smoothstepZone(0.055, 0.115, Math.abs(p[0]));
          const neckGate = neckYGate * neckXGate;
          if (neckGate <= 1e-4) continue;
          const w = Math.exp(-distSq / twoSigmaSqBone) * neckGate;
          torsoTmpW[bi] = w;
          tSum += w;
          continue;
        }

        // Axial-weighted spine/trunk distance prevents front-belly/back-fat shear across Z & X thickness
        const dx = p[0] - point[0];
        const dy = p[1] - point[1];
        const dz = p[2] - point[2];
        const spineMetricSq = dy * dy + 0.22 * dx * dx + 0.12 * dz * dz;
        const w = Math.exp(-spineMetricSq / twoSigmaSqBone);
        torsoTmpW[bi] = w;
        tSum += w;
      }
      if (tSum > 1e-8) {
        // Prevent 4-5 spine bones from diluting clavicle/scapula weights down to ~10% on the lateral shoulder ridge
        let clavScapSum = 0;
        let spineSum = 0;
        for (let bi = 0; bi < bones.length; bi++) {
          const w = torsoTmpW[bi];
          if (w <= 0) continue;
          const bid = boneSegments[bi].id;
          if (bid === 'b_clavL' || bid === 'b_clavR' || bid === 'b_scapL' || bid === 'b_scapR') {
            clavScapSum += w;
          } else {
            spineSum += w;
          }
        }
        if (clavScapSum > 1e-6 && spineSum > 1e-6) {
          const ridgeLat = smoothstepZone(0.082, 0.190, Math.abs(p[0]));
          const ridgeHeight = smoothstepZone(jThorax[1] + 0.010, jShoulderL[1] - 0.015, p[1]);
          const targetClavShare = Math.min(0.94, ridgeLat * ridgeHeight * (isLimbCollar ? 0.94 : 0.82));
          if (targetClavShare > clavScapSum / (clavScapSum + spineSum)) {
            const desiredSpineRatio = (1 - targetClavShare) / Math.max(1e-5, targetClavShare);
            const spineGain = (clavScapSum * desiredSpineRatio) / spineSum;
            tSum = 0;
            for (let bi = 0; bi < bones.length; bi++) {
              if (torsoTmpW[bi] <= 0) continue;
              const bid = boneSegments[bi].id;
              if (bid !== 'b_clavL' && bid !== 'b_clavR' && bid !== 'b_scapL' && bid !== 'b_scapR') {
                torsoTmpW[bi] *= spineGain;
              }
              tSum += torsoTmpW[bi];
            }
          }
        }

        for (let bi = 0; bi < bones.length; bi++) {
          if (torsoTmpW[bi] > 0) {
            const addW = (torsoTmpW[bi] / tSum) * scale;
            rawBoneW[bi] += addW;
            wTotal += addW;
          }
        }
      }
    };

    if (
      zoneId === SKIN_ZONE_PELVIS_ABDOMEN ||
      zoneId === SKIN_ZONE_WAIST_MID_TORSO ||
      zoneId === SKIN_ZONE_CHEST_THORAX ||
      zoneId === SKIN_ZONE_TRAPS_NECK
    ) {
      let limbBleed = 0;
      let bleedBone = 0;
      const latMask = smoothstepZone(0.06, 0.22, Math.abs(p[0]));
      if (zoneId === SKIN_ZONE_PELVIS_ABDOMEN && latMask > 1e-4) {
        // Taper thigh weight smoothly up across the lateral hip saddle so wide body types don't form a crease cliff
        const upperSpan = 0.11 + Math.max(0, Math.abs(p[0]) - 0.18) * 0.14;
        const tHip = 1.0 - smoothstepZone(hipCreaseY - 0.03, hipCreaseY + upperSpan, p[1]);
        limbBleed = 0.36 * tHip * latMask;
        bleedBone = isLeftSide ? biThighL : biThighR;
      } else if (
        (zoneId === SKIN_ZONE_CHEST_THORAX || zoneId === SKIN_ZONE_TRAPS_NECK) &&
        latMask > 1e-4
      ) {
        const tArm = 1.0 - smoothstepZone(-0.02, 0.15, -dShoulder);
        // Keep arm weight bleed focused around lateral/axillary shoulder junction so superior trap ridge isn't dragged down when arm lifts
        const vertGate = smoothstepZone(sh[1] - 0.12, sh[1] - 0.015, p[1]) * (1.0 - smoothstepZone(sh[1] - 0.008, sh[1] + 0.032, p[1]));
        const latSideCol = smoothstepZone(0.095, 0.22, Math.abs(p[0]));
        const apAtten = 1.0 - 0.45 * smoothstepZone(0.06, 0.16, Math.abs(p[2] - sh[2]));
        const trapBoost = zoneId === SKIN_ZONE_TRAPS_NECK ? 0.22 : 0.24;
        limbBleed = trapBoost * tArm * vertGate * latMask * (0.48 + 0.52 * latSideCol) * apAtten;
        bleedBone = isLeftSide ? biUpperL : biUpperR;
      }
      if (limbBleed > 0.002) {
        rawBoneW[bleedBone] += limbBleed;
        wTotal += limbBleed;
        addMaskedTorsoWeights(allowedMask, 1.0 - limbBleed, false);
      } else {
        addMaskedTorsoWeights(allowedMask, 1.0, false);
      }
    } else if (
      zoneId === SKIN_ZONE_SHOULDER_L ||
      zoneId === SKIN_ZONE_SHOULDER_R ||
      zoneId === SKIN_ZONE_UPPER_ARM_L ||
      zoneId === SKIN_ZONE_UPPER_ARM_R
    ) {
      const isL = zoneId === SKIN_ZONE_SHOULDER_L || zoneId === SKIN_ZONE_UPPER_ARM_L;
      const isShoulder = zoneId === SKIN_ZONE_SHOULDER_L || zoneId === SKIN_ZONE_SHOULDER_R;
      const infWallT = smoothstepZone(sh[1] - 0.015, sh[1] - 0.10, p[1]);
      const axialStart = -0.036 + 0.016 * infWallT;
      const axialEnd = 0.028 + 0.038 * infWallT;
      const axialTorso = 1.0 - smoothstepZone(axialStart, axialEnd, dShoulder);
      const sdfTorso = 1.0 - smoothstepZone(-0.045, 0.055 + 0.045 * infWallT, armVsTorsoDiff);
      const axillaLatGate = 1.0 - smoothstepZone(Math.abs(sh[0]) + 0.005, Math.abs(sh[0]) + 0.068, Math.abs(p[0]));
      const axillaApGate = smoothstepZone(0.02, 0.08, Math.abs(p[2] - sh[2]));
      const axillaSpanGate = 1.0 - smoothstepZone(-0.015, 0.058, dShoulder);
      const underarmTorso =
        infWallT * axillaLatGate * axillaSpanGate * Math.min(0.62, 0.34 + 0.28 * axillaApGate);
      const blendedTorso = (0.30 * sdfTorso + 0.70 * axialTorso) * (1.0 - 0.12 * (1.0 - infWallT));
      // Medial acromial/clavicular hood stays anchored to clavicle/scapula while lateral deltoid rotates with humerus
      const supHoodY = smoothstepZone(sh[1] - 0.008, sh[1] + 0.038, p[1]);
      const supHoodMedial = 1.0 - smoothstepZone(Math.abs(sh[0]) - 0.028, Math.abs(sh[0]) + 0.010, Math.abs(p[0]));
      const supHoodAxial = 1.0 - smoothstepZone(-0.008, 0.048, dShoulder);
      const supHoodTorso = supHoodY * supHoodAxial * supHoodMedial * 0.72;
      const torsoFrac = Math.min(0.90, Math.max(underarmTorso, Math.max(blendedTorso, supHoodTorso)));
      const limbShare = 1.0 - torsoFrac;
      const foreFrac = !isShoulder ? smoothstepZone(-0.125, 0.125, dElbow) : 0;
      const upperShare = limbShare * (1.0 - foreFrac);
      const foreShare = limbShare * foreFrac;
      rawBoneW[isL ? biUpperL : biUpperR] += upperShare;
      wTotal += upperShare;
      if (foreShare > 0) {
        rawBoneW[isL ? biForeL : biForeR] += foreShare;
        wTotal += foreShare;
      }
      if (torsoFrac > 0.001) {
        addMaskedTorsoWeights(allowedMask, torsoFrac, true);
      }
      void dShBisect;
    } else if (zoneId === SKIN_ZONE_FOREARM_L || zoneId === SKIN_ZONE_FOREARM_R) {
      const isL = zoneId === SKIN_ZONE_FOREARM_L;
      const foreFrac = smoothstepZone(-0.125, 0.125, dElbow);
      const wFore = foreFrac;
      const wUpper = 1.0 - foreFrac;
      rawBoneW[isL ? biForeL : biForeR] += wFore;
      rawBoneW[isL ? biUpperL : biUpperR] += wUpper;
      wTotal += wFore + wUpper;
    } else if (
      zoneId === SKIN_ZONE_HIP_CREASE_L ||
      zoneId === SKIN_ZONE_HIP_CREASE_R ||
      zoneId === SKIN_ZONE_THIGH_L ||
      zoneId === SKIN_ZONE_THIGH_R
    ) {
      const isL = zoneId === SKIN_ZONE_HIP_CREASE_L || zoneId === SKIN_ZONE_THIGH_L;
      const isHipCollar = zoneId === SKIN_ZONE_HIP_CREASE_L || zoneId === SKIN_ZONE_HIP_CREASE_R;
      const sdfTorso = 1.0 - smoothstepZone(-0.045, 0.105, legVsTorsoDiff);
      const axialTorso = 1.0 - smoothstepZone(-0.045, 0.135, dHip);
      const yTorso =
        smoothstepZone(hipCreaseY - 0.070, hipCreaseY + 0.040, p[1]) *
        (1.0 - smoothstepZone(0.035, 0.145, dHip));
      // Protect upper posterior glutes smoothly without freezing the outer lateral thigh below the hip socket
      const postGluteBoost = p[2] < hp[2] - 0.03 ? 0.22 * smoothstepZone(hp[1] - 0.10, hp[1] + 0.02, p[1]) : 0;
      const torsoFrac = isHipCollar
        ? Math.min(0.94, Math.max(yTorso, 0.35 * sdfTorso + 0.65 * axialTorso) + postGluteBoost)
        : 0.24 * (1.0 - smoothstepZone(0.015, 0.145, dHip));
      const limbShare = 1.0 - torsoFrac;
      const shinFrac = !isHipCollar ? smoothstepZone(-0.105, 0.105, dKnee) : 0;
      const thighShare = limbShare * (1.0 - shinFrac);
      const shinShare = limbShare * shinFrac;
      rawBoneW[isL ? biThighL : biThighR] += thighShare;
      wTotal += thighShare;
      if (shinShare > 0) {
        rawBoneW[isL ? biShinL : biShinR] += shinShare;
        wTotal += shinShare;
      }
      if (torsoFrac > 0.001) {
        addMaskedTorsoWeights(allowedMask, torsoFrac, true);
      }
    } else {
      const isL = zoneId === SKIN_ZONE_SHIN_L;
      const shinFrac = smoothstepZone(-0.105, 0.105, dKnee);
      const wShin = shinFrac;
      const wThigh = 1.0 - shinFrac;
      rawBoneW[isL ? biShinL : biShinR] += wShin;
      rawBoneW[isL ? biThighL : biThighR] += wThigh;
      wTotal += wShin + wThigh;
    }

    // Zone-contained nearest-bone fallback (NEVER searches outside allowedMask)
    if (wTotal <= 1e-8) {
      let bestBi = 0;
      let bestD = Infinity;
      for (let bi = 0; bi < boneSegments.length; bi++) {
        if ((allowedMask & (1 << bi)) === 0) continue;
        const { distSq } = closestPointOnSegment(p, boneSegments[bi].a, boneSegments[bi].b);
        if (distSq < bestD) {
          bestD = distSq;
          bestBi = bi;
        }
      }
      rawBoneW[bestBi] = 1;
      wTotal = 1;
    }

    const topBIdx = [0, 0, 0, 0];
    const topBW = [0, 0, 0, 0];
    for (let bi = 0; bi < bones.length; bi++) {
      if ((allowedMask & (1 << bi)) === 0) continue;
      const w = rawBoneW[bi] / wTotal;
      if (w > topBW[3]) {
        topBW[3] = w;
        topBIdx[3] = bi;
        for (let k = 3; k > 0 && topBW[k] > topBW[k - 1]; k--) {
          const tw = topBW[k - 1];
          topBW[k - 1] = topBW[k];
          topBW[k] = tw;
          const ti = topBIdx[k - 1];
          topBIdx[k - 1] = topBIdx[k];
          topBIdx[k] = ti;
        }
      }
    }
    const topSum = topBW[0] + topBW[1] + topBW[2] + topBW[3] || 1;
    for (let k = 0; k < 4; k++) {
      boneIndices[v * 4 + k] = topBIdx[k];
      boneWeights[v * 4 + k] = topBW[k] / topSum;
    }

    bindVertexToFatVoxels(
      v,
      p,
      zoneId,
      boneZoneByIndex,
      voxels,
      voxelHash,
      voxelIndices,
      voxelWeights,
      fatMobility,
    );
  }

  smoothSkinBindingsLaplacian(
    vCount,
    extracted.indices,
    bones.length,
    zoneBoneMask,
    skinZones,
    boneIndices,
    boneWeights,
    fatMobility,
    extracted.positions,
  );

  return { boneIndices, boneWeights, skinZones, voxelIndices, voxelWeights, fatMobility };
}
