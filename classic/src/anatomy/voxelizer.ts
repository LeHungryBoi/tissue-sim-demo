import { clamp } from './math';
import {
  buildMuscleSDFProxies,
  evaluateMuscleProxiesSDF,
  evaluateNearestMuscle,
} from './muscles';
import { closestPointOnSegment, evaluateSkeletonSDF, getJointMap } from './skeleton';
import { buildSkinSDFProxies, evalSingleBranchSDF, evaluateSkinProxiesSDF } from './skin';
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
 * Generates subcutaneous fat voxels strictly inside the outer skin envelope
 * and outside all muscles and skeleton armature bones, storing each voxel's
 * nearest attached muscle driver bone & outward muscle surface normal.
 */
export function generateFatVoxels(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  pitch = 0.02,
  stiffnessMemory?: Map<string, number>,
): { voxels: FatVoxel[]; stats: VoxelStats } {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const skinProxies = buildSkinSDFProxies(skinBranches, 24);
  const muscleProxies = buildMuscleSDFProxies(muscles, 8);
  const jointMap = getJointMap(joints);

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

  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;

  for (const sp of skinProxies) {
    if (sp.min[0] < minX) minX = sp.min[0];
    if (sp.min[1] < minY) minY = sp.min[1];
    if (sp.min[2] < minZ) minZ = sp.min[2];
    if (sp.max[0] > maxX) maxX = sp.max[0];
    if (sp.max[1] > maxY) maxY = sp.max[1];
    if (sp.max[2] > maxZ) maxZ = sp.max[2];
  }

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

        const dSkin = evaluateSkinProxiesSDF(p, skinProxies);
        if (dSkin >= skinMargin) continue;

        const dMuscle = evaluateMuscleProxiesSDF(p, muscleProxies);
        if (dMuscle <= muscleMargin) continue;

        const dBone = evaluateSkeletonSDF(p, bones, jointMap);
        if (dBone <= muscleMargin) continue;

        // Classify voxel by nearest SkinBranch SDF so torso fat never binds to swinging limbs
        let bestBranchId = 'skin_torso';
        let bestBranchSdf = Infinity;
        for (let pi = 0; pi < skinProxies.length; pi++) {
          const bd = evalSingleBranchSDF(p, skinProxies[pi]);
          if (bd < bestBranchSdf) {
            bestBranchSdf = bd;
            bestBranchId = skinProxies[pi].id;
          }
        }

        // Build eligible bone ID set for this anatomical branch
        const allowedSet = new Set<string>();
        let bestBone = 0;
        let secondBone = 0;
        let bestDistSq = Infinity;
        let secondDistSq = Infinity;
        let bestSegPoint: Vec3 = [x, y, z];

        for (let bi = 0; bi < boneSegments.length; bi++) {
          const seg = boneSegments[bi];
          const bid = seg.id;
          if (bestBranchId === 'skin_arm_L') {
            if (!armLBones.has(bid) && !(y > 1.26 && (bid === 'b_clavL' || bid === 'b_thorax'))) {
              continue;
            }
          } else if (bestBranchId === 'skin_arm_R') {
            if (!armRBones.has(bid) && !(y > 1.26 && (bid === 'b_clavR' || bid === 'b_thorax'))) {
              continue;
            }
          } else if (bestBranchId === 'skin_leg_L') {
            if (!legLBones.has(bid) && !(y > 0.74 && !armLBones.has(bid) && !armRBones.has(bid) && !legRBones.has(bid))) {
              continue;
            }
          } else if (bestBranchId === 'skin_leg_R') {
            if (!legRBones.has(bid) && !(y > 0.74 && !armLBones.has(bid) && !armRBones.has(bid) && !legLBones.has(bid))) {
              continue;
            }
          } else {
            if (armLBones.has(bid) || armRBones.has(bid)) continue;
            if (legLBones.has(bid) && (x < -0.01 || y > 0.96)) continue;
            if (legRBones.has(bid) && (x > 0.01 || y > 0.96)) continue;
          }
          allowedSet.add(bid);
          const { distSq, point } = closestPointOnSegment(p, seg.a, seg.b);
          if (distSq < bestDistSq) {
            secondDistSq = bestDistSq;
            secondBone = bestBone;
            bestDistSq = distSq;
            bestBone = bi;
            bestSegPoint = point;
          } else if (distSq < secondDistSq) {
            secondDistSq = distSq;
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
        const wA = Math.exp(-bestDistSq / (2 * 0.075 * 0.075));
        const wB = Math.exp(-secondDistSq / (2 * 0.075 * 0.075));
        const primaryBoneWeight =
          primaryBone === secondaryBone ? 1.0 : Math.max(0.55, wA / (wA + wB + 1e-6));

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
