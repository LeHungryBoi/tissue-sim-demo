/*
 * Purpose: Generates fat voxels inside the body and applies paint/brush edits.
 * Inputs: MuscleDef[], skin branches, joints/bones, anatomy params, brush settings.
 * Outputs: FatVoxel[], VoxelStats, brush sphere/color helpers.
 * To change how voxels are simulated, edit softBody.ts; not this file.
 */
import { evaluateFasciaTractInfo } from './fascia';
import { clamp } from './math';
import { projectAxialT } from './muscleAxialParam';
import { buildMeshSDF, evaluateInteriorMeshSDF, isPointInsideMeshSDF } from './meshSdf';
import {
  buildMuscleSDFProxies,
  evaluateMuscleProxiesSDF,
  evaluateNearestMuscle,
} from './muscles';
import {
  closestPointOnSegment,
  createOsteologyProxies,
  evaluateOsteologySDF,
  evaluateVisceralCoreSDF,
  getJointMap,
} from './skeleton';
import { buildSkinSDFProxies, evalSingleBranchSDF, inferAnatomyParams } from './skin';
import {
  buildEnvelopedSkinSurface,
  type EnvelopedSkinSurface,
} from './skinEnvelope';
import type {
  BrushSettings,
  FatVoxel,
  MuscleDef,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  Vec3,
  VoxelStats,
} from './types';

export const DEFAULT_VOXEL_STIFFNESS = 0.16;

export function voxelKey(ix: number, iy: number, iz: number): string {
  return `${ix},${iy},${iz}`;
}

/**
 * Generates subcutaneous fat voxels strictly inside the continuous subdivided outer skin manifold
 * and outside all muscles, osteology (ribcage, pelvis, scapulae, long bones), and deep visceral cavity.
 */
export function generateFatVoxels(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  pitch = 0.02,
  stiffnessMemory?: Map<string, number>,
  options?: {
    bodyFat?: number;
    muscleMass?: number;
    precomputedSkin?: EnvelopedSkinSurface;
  },
): { voxels: FatVoxel[]; stats: VoxelStats } {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const inferred = inferAnatomyParams(skinBranches, muscles);
  const bodyFat = options?.bodyFat ?? inferred.bodyFat;
  const muscleMass = options?.muscleMass ?? inferred.muscleMass;
  const skinSurface =
    options?.precomputedSkin ??
    buildEnvelopedSkinSurface(skinBranches, muscles, joints, { bodyFat, muscleMass });
  const meshSdf = buildMeshSDF(skinSurface.positions, skinSurface.indices, 0.055);

  const skinProxies = buildSkinSDFProxies(skinBranches, 24);
  const muscleProxies = buildMuscleSDFProxies(muscles, 12);
  const jointMap = getJointMap(joints);
  const osteoProxies = createOsteologyProxies(joints);

  const boneIdxById = new Map<string, number>();
  bones.forEach((b, idx) => boneIdxById.set(b.id, idx));

  const boneSegments = bones.map((b) => ({
    id: b.id,
    a: jointMap.get(b.from)!.position,
    b: jointMap.get(b.to)!.position,
  }));
  const armLBones = new Set(['b_upperArmL', 'b_forearmL']);
  const armRBones = new Set(['b_upperArmR', 'b_forearmR']);
  const legLBones = new Set(['b_thighL', 'b_shinL']);
  const legRBones = new Set(['b_thighR', 'b_shinR']);

  const shLPos = jointMap.get('shoulderL')!.position;
  const elLPos = jointMap.get('elbowL')!.position;
  const shRPos = jointMap.get('shoulderR')!.position;
  const elRPos = jointMap.get('elbowR')!.position;
  const hipLPos = jointMap.get('hipL')!.position;
  const knLPos = jointMap.get('kneeL')!.position;
  const hipRPos = jointMap.get('hipR')!.position;
  const knRPos = jointMap.get('kneeR')!.position;
  const unitDir = (a: Vec3, b: Vec3): Vec3 => {
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    return [dx / len, dy / len, dz / len];
  };
  const armDirL = unitDir(shLPos, elLPos);
  const armDirR = unitDir(shRPos, elRPos);
  const thighDirL = unitDir(hipLPos, knLPos);
  const thighDirR = unitDir(hipRPos, knRPos);

  const minX = meshSdf.min[0];
  const minY = meshSdf.min[1];
  const minZ = meshSdf.min[2];
  const maxX = meshSdf.max[0];
  const maxY = meshSdf.max[1];
  const maxZ = meshSdf.max[2];

  const ixMin = Math.floor(minX / pitch);
  const ixMax = Math.ceil(maxX / pitch);
  const iyMin = Math.floor(minY / pitch);
  const iyMax = Math.ceil(maxY / pitch);
  const izMin = Math.floor(minZ / pitch);
  const izMax = Math.ceil(maxZ / pitch);

  const voxels: FatVoxel[] = [];
  const p: Vec3 = [0, 0, 0];

  const skinMargin = -pitch * 0.12;
  const muscleMargin = pitch * 0.08;

  let id = 0;
  for (let iy = iyMin; iy <= iyMax; iy++) {
    const y = iy * pitch;
    p[1] = y;
    for (let ix = ixMin; ix <= ixMax; ix++) {
      const x = ix * pitch;
      p[0] = x;
      for (let iz = izMin; iz <= izMax; iz++) {
        const z = iz * pitch;
        p[2] = z;

        if (!isPointInsideMeshSDF(p, meshSdf)) continue;

        const dMuscle = evaluateMuscleProxiesSDF(p, muscleProxies);
        if (dMuscle <= muscleMargin) continue;

        const dBone = evaluateOsteologySDF(p, bones, jointMap, osteoProxies);
        if (dBone <= muscleMargin) continue;

        const dVisceral = evaluateVisceralCoreSDF(p, osteoProxies);
        if (dVisceral <= muscleMargin) continue;

        const dSkin = evaluateInteriorMeshSDF(p, meshSdf, 1, true);
        if (dSkin >= skinMargin) continue;

        // Classify voxel by nearest SkinBranch SDF with strict L/R midline isolation so close inner thighs never cross-bind
        let bestBranchId = 'skin_torso';
        let bestBranchSdf = Infinity;
        for (let pi = 0; pi < skinProxies.length; pi++) {
          const pr = skinProxies[pi];
          if ((pr.id === 'skin_leg_L' || pr.id === 'skin_arm_L') && x < -0.004) continue;
          if ((pr.id === 'skin_leg_R' || pr.id === 'skin_arm_R') && x > 0.004) continue;
          if (
            x < pr.min[0] - 0.12 || x > pr.max[0] + 0.12 ||
            y < pr.min[1] - 0.12 || y > pr.max[1] + 0.12 ||
            z < pr.min[2] - 0.12 || z > pr.max[2] + 0.12
          ) {
            continue;
          }
          const bd = evalSingleBranchSDF(p, pr);
          if (bd < bestBranchSdf) {
            bestBranchSdf = bd;
            bestBranchId = pr.id;
          }
        }

        // Build eligible bone ID set for this anatomical branch
        const allowedSet = new Set<string>();
        let bestBone = 0;
        let secondBone = 0;
        let bestDistSq = Infinity;
        let secondDistSq = Infinity;
        let bestSegPoint: Vec3 = [x, y, z];

        const uArmL = (x - shLPos[0]) * armDirL[0] + (y - shLPos[1]) * armDirL[1] + (z - shLPos[2]) * armDirL[2];
        const uArmR = (x - shRPos[0]) * armDirR[0] + (y - shRPos[1]) * armDirR[1] + (z - shRPos[2]) * armDirR[2];
        const uLegL = (x - hipLPos[0]) * thighDirL[0] + (y - hipLPos[1]) * thighDirL[1] + (z - hipLPos[2]) * thighDirL[2];
        const uLegR = (x - hipRPos[0]) * thighDirR[0] + (y - hipRPos[1]) * thighDirR[1] + (z - hipRPos[2]) * thighDirR[2];

        const torsoBones = new Set(['b_pelvisL', 'b_pelvisR', 'b_lumbar', 'b_thorax', 'b_sternum', 'b_neckBase', 'b_neckCut']);
        const thoraxZ = jointMap.get('thorax')!.position[2];
        const thoraxY = jointMap.get('thorax')!.position[1];

        for (let bi = 0; bi < boneSegments.length; bi++) {
          const seg = boneSegments[bi];
          const bid = seg.id;
          if (bestBranchId === 'skin_arm_L') {
            if (
              !armLBones.has(bid) &&
              !(uArmL < 0.085 && (bid === 'b_clavL' || bid === 'b_scapL' || (bid === 'b_thorax' && uArmL < 0.03)))
            ) {
              continue;
            }
          } else if (bestBranchId === 'skin_arm_R') {
            if (
              !armRBones.has(bid) &&
              !(uArmR < 0.085 && (bid === 'b_clavR' || bid === 'b_scapR' || (bid === 'b_thorax' && uArmR < 0.03)))
            ) {
              continue;
            }
          } else if (bestBranchId === 'skin_leg_L') {
            if (!legLBones.has(bid) && !(uLegL < 0.135 && !armLBones.has(bid) && !armRBones.has(bid) && !legRBones.has(bid))) {
              continue;
            }
          } else if (bestBranchId === 'skin_leg_R') {
            if (!legRBones.has(bid) && !(uLegR < 0.135 && !armLBones.has(bid) && !armRBones.has(bid) && !legLBones.has(bid))) {
              continue;
            }
          } else {
            if (armLBones.has(bid) || armRBones.has(bid)) continue;
            if (legLBones.has(bid) && (x < 0.02 || uLegL < 0.0 || (z < hipLPos[2] - 0.03 && y > hipLPos[1] - 0.03))) continue;
            if (legRBones.has(bid) && (x > -0.02 || uLegR < 0.0 || (z < hipRPos[2] - 0.03 && y > hipRPos[1] - 0.03))) continue;
            if (
              (bid === 'b_clavL' || bid === 'b_clavR' || bid === 'b_scapL' || bid === 'b_scapR') &&
              (y < thoraxY || Math.abs(x) < 0.05 || ((bid === 'b_scapL' || bid === 'b_scapR') && z > thoraxZ + 0.09) || ((bid === 'b_clavL' || bid === 'b_clavR') && z < thoraxZ - 0.06))
            ) {
              continue;
            }
          }
          allowedSet.add(bid);
          const { distSq, point } = closestPointOnSegment(p, seg.a, seg.b);
          const useTorsoMetric =
            bestBranchId === 'skin_torso' &&
            torsoBones.has(bid) &&
            (y < thoraxY + 0.04 || Math.abs(x) < 0.09);
          const metricSq = useTorsoMetric
            ? (y - point[1]) * (y - point[1]) + 0.25 * (x - point[0]) * (x - point[0]) + 0.14 * (z - point[2]) * (z - point[2])
            : distSq;
          if (metricSq < bestDistSq) {
            secondDistSq = bestDistSq;
            secondBone = bestBone;
            bestDistSq = metricSq;
            bestBone = bi;
            bestSegPoint = point;
          } else if (metricSq < secondDistSq) {
            secondDistSq = metricSq;
            secondBone = bi;
          }
        }

        // Link fat voxel to nearest muscle surface (Bone -> Muscle -> Fat)
        const nearestMuscle = evaluateNearestMuscle(p, muscleProxies, allowedSet);
        const muscleBoneIdx =
          nearestMuscle.boneId !== null ? boneIdxById.get(nearestMuscle.boneId) : undefined;

        let primaryBone = bestBone;
        let secondaryBone = secondBone;
        if (muscleBoneIdx !== undefined && dMuscle <= dBone + 0.025) {
          primaryBone = muscleBoneIdx;
          if (primaryBone === secondaryBone) secondaryBone = bestBone;
        }

        // Smooth blend weight between primary muscle bone and secondary adjacent bone
        const wA = Math.exp(-bestDistSq / (2 * 0.095 * 0.095));
        const wB = Math.exp(-secondDistSq / (2 * 0.095 * 0.095));
        const primaryBoneWeight =
          primaryBone === secondaryBone ? 1.0 : Math.max(0.50, wA / (wA + wB + 1e-6));

        // Outward normal from muscle/bone surface into fat
        let muscleNormal: Vec3 = nearestMuscle.normal;
        if (dBone < dMuscle) {
          const bnx = x - bestSegPoint[0];
          const bny = y - bestSegPoint[1];
          const bnz = z - bestSegPoint[2];
          const bnLen = Math.sqrt(bnx * bnx + bny * bny + bnz * bnz);
          if (bnLen > 1e-5) {
            muscleNormal = [bnx / bnLen, bny / bnLen, bnz / bnLen];
          }
        }

        const key = voxelKey(ix, iy, iz);
        const saved = stiffnessMemory?.get(key);
        const stiffness = saved !== undefined ? saved : DEFAULT_VOXEL_STIFFNESS;
        const tractInfo = evaluateFasciaTractInfo(p, bestBranchId);
        const primaryBoneId = bones[primaryBone]?.id ?? '';
        let compartmentId = tractInfo.compartmentId;
        if (bestBranchId === 'skin_arm_L') {
          compartmentId = primaryBoneId === 'b_forearmL' ? 3 : 1;
        } else if (bestBranchId === 'skin_arm_R') {
          compartmentId = primaryBoneId === 'b_forearmR' ? 4 : 2;
        } else if (bestBranchId === 'skin_leg_L') {
          compartmentId = primaryBoneId === 'b_shinL' ? 7 : 5;
        } else if (bestBranchId === 'skin_leg_R') {
          compartmentId = primaryBoneId === 'b_shinR' ? 8 : 6;
        }
        const nearestMuscleIdx = nearestMuscle.muscleIndex;
        const muscleInfluence =
            nearestMuscleIdx >= 0 && dMuscle <= dBone + 0.03
              ? clamp(1 - Math.max(0, dMuscle) / 0.14, 0.15, 1.0)
              : 0.08;
        const muscleAxialT =
          nearestMuscleIdx >= 0 && muscles[nearestMuscleIdx]
            ? projectAxialT(muscles[nearestMuscleIdx], p)
            : 0.5;


        voxels.push({
          id: id++,
          ix,
          iy,
          iz,
          x,
          y,
          z,
          surfaceDepth: -dSkin,
          muscleDist: Math.min(dMuscle, dBone),
          muscleNormal,
          stiffness,
          boneIndex: primaryBone,
          secondaryBoneIndex: secondaryBone,
          primaryBoneWeight,
          localPos: [x, y, z],
          fasciaDist: Math.max(0, Math.min(dMuscle, dBone)),
          fasciaStiffness: tractInfo.stiffness,
          boneDist: Math.max(0, dBone),
          nearestMuscleIndex: nearestMuscleIdx,
          muscleInfluence,
          muscleAxialT,
          compartmentId,
        });
      }
    }
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const stats = computeVoxelStats(voxels, t1 - t0);
  return { voxels, stats };
}

export function computeVoxelStats(voxels: FatVoxel[], buildMs = 0): VoxelStats {
  if (voxels.length === 0) {
    return { count: 0, avgStiffness: 0, softCount: 0, stiffCount: 0, buildMs };
  }
  let sum = 0;
  let soft = 0;
  let stiff = 0;
  for (let i = 0; i < voxels.length; i++) {
    const s = voxels[i].stiffness;
    sum += s;
    if (s < 0.35) soft++;
    else if (s > 0.65) stiff++;
  }
  return {
    count: voxels.length,
    avgStiffness: sum / voxels.length,
    softCount: soft,
    stiffCount: stiff,
    buildMs,
  };
}

export function evaluateBrushFalloff(t: number, falloff: number): number {
  if (t >= 1) return 0;
  if (t <= 0) return 1;
  const f = clamp(falloff, 0, 1);
  if (f <= 0.001) return 1;
  const coreEnd = 1 - f;
  if (t <= coreEnd) return 1;
  const u = (t - coreEnd) / f;
  return 0.5 * (1 + Math.cos(Math.PI * u));
}

export function computeBrushSphereCenter(
  hitPoint: Vec3,
  outwardNormal: Vec3,
  depthMeters: number,
): Vec3 {
  return [
    hitPoint[0] - outwardNormal[0] * depthMeters,
    hitPoint[1] - outwardNormal[1] * depthMeters,
    hitPoint[2] - outwardNormal[2] * depthMeters,
  ];
}

export function paintVoxelsWithSphereBrush(
  voxels: FatVoxel[],
  hitPoint: Vec3,
  outwardNormal: Vec3,
  brush: BrushSettings,
  stiffnessMemory?: Map<string, number>,
): number[] {
  const center = computeBrushSphereCenter(hitPoint, outwardNormal, brush.depthMeters);
  const mirrorCenter: Vec3 = [
    -hitPoint[0] + outwardNormal[0] * brush.depthMeters,
    center[1],
    center[2],
  ];

  const r = Math.max(0.005, brush.radiusMeters);
  const rSq = r * r;
  const changedIndices: number[] = [];

  let smoothAvg = DEFAULT_VOXEL_STIFFNESS;
  if (brush.polarity === 'smooth') {
    let wSum = 0;
    let valSum = 0;
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      const dx = v.x - center[0];
      const dy = v.y - center[1];
      const dz = v.z - center[2];
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq <= rSq) {
        const w = evaluateBrushFalloff(Math.sqrt(dSq) / r, brush.falloff);
        wSum += w;
        valSum += v.stiffness * w;
      }
    }
    if (wSum > 1e-6) smoothAvg = valSum / wSum;
  }

  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    const dx1 = v.x - center[0];
    const dy1 = v.y - center[1];
    const dz1 = v.z - center[2];
    let bestDSq = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;

    if (brush.mirrorX) {
      const dx2 = v.x - mirrorCenter[0];
      const dy2 = v.y - mirrorCenter[1];
      const dz2 = v.z - mirrorCenter[2];
      const d2Sq = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
      if (d2Sq < bestDSq) bestDSq = d2Sq;
    }

    if (bestDSq > rSq) continue;

    const dist = Math.sqrt(bestDSq);
    const weight = evaluateBrushFalloff(dist / r, brush.falloff) * clamp(brush.strength, 0.02, 1);
    if (weight <= 0.0005) continue;

    const target =
      brush.polarity === 'reset'
        ? DEFAULT_VOXEL_STIFFNESS
        : brush.polarity === 'smooth'
          ? smoothAvg
          : brush.targetStiffness;

    const next = clamp(v.stiffness + (target - v.stiffness) * weight, 0, 1);
    if (Math.abs(next - v.stiffness) > 0.0005) {
      v.stiffness = next;
      stiffnessMemory?.set(voxelKey(v.ix, v.iy, v.iz), next);
      changedIndices.push(i);
    }
  }

  return changedIndices;
}

const RAMP_STOPS: [number, [number, number, number]][] = [
  [0.0, [0.91, 0.66, 0.24]],
  [0.35, [0.85, 0.44, 0.22]],
  [0.7, [0.68, 0.14, 0.28]],
  [1.0, [0.34, 0.09, 0.42]],
];

export function stiffnessToRgb(stiffness: number): [number, number, number] {
  const s = clamp(stiffness, 0, 1);
  for (let i = 0; i < RAMP_STOPS.length - 1; i++) {
    const [t0, c0] = RAMP_STOPS[i];
    const [t1, c1] = RAMP_STOPS[i + 1];
    if (s <= t1) {
      const u = (s - t0) / (t1 - t0);
      return [
        c0[0] + (c1[0] - c0[0]) * u,
        c0[1] + (c1[1] - c0[1]) * u,
        c0[2] + (c1[2] - c0[2]) * u,
      ];
    }
  }
  return RAMP_STOPS[RAMP_STOPS.length - 1][1];
}
