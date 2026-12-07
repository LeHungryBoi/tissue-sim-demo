/*
 * Purpose: Orchestrates full anatomy snapshot builds (skeleton, muscles, skin, fascia, fat voxels).
 * Inputs: AnatomyBuildInput with bodyFat/muscleMass plus skeleton, muscle, and skin definitions.
 * Outputs: AnatomySnapshot plus proportional rebuild and per-part radius update helpers.
 * To change fat voxel generation, edit voxelizer.ts; this file only assembles the parts.
 */
import { applyStarBindPose } from './bindPose';
import { calculateBodyWeightFromGeometry } from './bodyWeight';
import { buildUnifiedFasciaMesh } from './fascia';
import { clamp } from './math';
import { createDefaultMuscles } from './muscles';
import { createDefaultSkeleton } from './skeleton';
import { createDefaultSkinBranches } from './skin';
import { buildEnvelopedSkinSurface } from './skinEnvelope';
import { buildUnifiedHumanSkinMesh, type UnifiedSkinBuildOptions } from './skinMesh';
import type {
  BodyWeightBreakdown,
  FasciaMeshData,
  FatVoxel,
  MuscleDef,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  UnifiedSkinMeshData,
  VoxelStats,
} from './types';
import { generateFatVoxels } from './voxelizer';

export interface AnatomyBuildInput {
  skinBranches: SkinBranch[];
  muscles: MuscleDef[];
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  bodyFat: number;
  muscleMass: number;
  fatRounding?: number;
  voxelPitch?: number;
  stiffnessMemory?: Map<string, number>;
  skinOptions?: UnifiedSkinBuildOptions;
}

export interface AnatomySnapshot {
  voxels: FatVoxel[];
  voxelStats: VoxelStats;
  effectivePitch: number;
  unifiedSkin: UnifiedSkinMeshData;
  unifiedFascia: FasciaMeshData;
  bodyWeight: BodyWeightBreakdown;
}

export function computeEffectiveVoxelPitch(
  basePitch: number,
  bodyFat: number,
  muscleMass: number,
): number {
  const extraVol = Math.max(0, bodyFat - 0.25) * 0.75 + Math.max(0, muscleMass - 0.4) * 0.45;
  return clamp(basePitch * Math.cbrt(1 + extraVol), basePitch, 0.030);
}

/**
 * Shared domain builder converting active skeleton/muscle/skin curves into synchronized
 * enveloped outer skin manifold, adipose voxels, subdivided outer skin mesh, and subsurface fascia mesh.
 */
export function buildAnatomySnapshot(input: AnatomyBuildInput): AnatomySnapshot {
  const basePitch = input.voxelPitch ?? 0.02;
  const effectivePitch = computeEffectiveVoxelPitch(basePitch, input.bodyFat, input.muscleMass);
  const fatRounding = input.skinOptions?.fatRounding ?? input.fatRounding ?? 0.85;
  const envelopedSkin = buildEnvelopedSkinSurface(
    input.skinBranches,
    input.muscles,
    input.joints,
    {
      bodyFat: input.bodyFat,
      fatRounding,
      muscleMass: input.muscleMass,
      resolution: input.skinOptions?.resolution,
      smoothingIterations: input.skinOptions?.smoothingIterations,
      muscleSamplesPerBranch: input.skinOptions?.muscleSamplesPerBranch,
      includeMuscleRelief: input.skinOptions?.includeMuscleRelief,
      minMuscleClearance: input.skinOptions?.minMuscleClearance,
      bones: input.bones,
    },
  );
  const voxelRes = generateFatVoxels(
    input.skinBranches,
    input.muscles,
    input.joints,
    input.bones,
    effectivePitch,
    input.stiffnessMemory,
    { bodyFat: input.bodyFat, muscleMass: input.muscleMass, precomputedSkin: envelopedSkin },
  );
  const unifiedSkin = buildUnifiedHumanSkinMesh(
    input.skinBranches,
    input.muscles,
    input.joints,
    input.bones,
    voxelRes.voxels,
    {
      bodyFat: input.bodyFat,
      fatRounding,
      muscleMass: input.muscleMass,
      ...input.skinOptions,
      precomputedSkin: envelopedSkin,
    },
  );
  const unifiedFascia = buildUnifiedFasciaMesh(
    input.muscles,
    input.skinBranches,
    input.joints,
    input.bones,
    voxelRes.voxels,
    {
      bodyFat: input.bodyFat,
      muscleMass: input.muscleMass,
      precomputedSkin: envelopedSkin,
    },
  );
  const bodyWeight = calculateBodyWeightFromGeometry({
    bodyFat: input.bodyFat,
    muscleMass: input.muscleMass,
    muscles: input.muscles,
    voxels: voxelRes.voxels,
    voxelPitch: effectivePitch,
    joints: input.joints,
    bones: input.bones,
  });
  return {
    voxels: voxelRes.voxels,
    voxelStats: voxelRes.stats,
    effectivePitch,
    unifiedSkin,
    unifiedFascia,
    bodyWeight,
  };
}

export function buildProportionalAnatomy(
  bodyFat: number,
  muscleMass: number,
  skeletonScale: number,
  fatRounding = 0.85,
): {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  muscles: MuscleDef[];
  skinBranches: SkinBranch[];
} {
  const { joints: aJoints, bones } = createDefaultSkeleton(bodyFat, muscleMass, skeletonScale);
  const aMuscles = createDefaultMuscles(muscleMass, bodyFat, skeletonScale);
  const aSkinBranches = createDefaultSkinBranches(bodyFat, muscleMass, skeletonScale, fatRounding);
  const posed = applyStarBindPose(aJoints, aMuscles, aSkinBranches);
  return {
    joints: posed.joints,
    bones,
    muscles: posed.muscles,
    skinBranches: posed.skinBranches,
  };
}

export function updateMuscleStationRadius(
  muscles: MuscleDef[],
  muscleId: string,
  stationIdx: number,
  nodeIdx: number,
  value: number,
  mirrorX: boolean,
): MuscleDef[] {
  const next = muscles.map((m) => ({
    ...m,
    stations: m.stations.map((s) => ({
      ...s,
      radii: [...s.radii] as [number, number, number, number],
    })),
  }));
  const target = next.find((m) => m.id === muscleId);
  if (!target || !target.stations[stationIdx]) return muscles;
  target.stations[stationIdx].radii[nodeIdx] = value;

  if (mirrorX && target.mirrorId) {
    const mir = next.find((m) => m.id === target.mirrorId);
    if (mir && mir.stations[stationIdx]) {
      const mIdx = nodeIdx === 2 ? 3 : nodeIdx === 3 ? 2 : nodeIdx;
      mir.stations[stationIdx].radii[mIdx] = value;
    }
  }
  return next;
}

export function updateSkinRingRadius(
  branches: SkinBranch[],
  branchId: string,
  ringIdx: number,
  nodeIdx: number,
  value: number,
  mirrorX: boolean,
): SkinBranch[] {
  const next = branches.map((b) => ({
    ...b,
    rings: b.rings.map((r) => ({
      ...r,
      radii: [...r.radii] as [number, number, number, number],
      ...(r.diagRadii
        ? { diagRadii: [...r.diagRadii] as [number, number, number, number] }
        : {}),
    })),
  }));
  const target = next.find((b) => b.id === branchId);
  const ring = target?.rings[ringIdx];
  if (!target || !ring) return branches;

  if (nodeIdx >= 4 && nodeIdx < 8 && ring.diagRadii) {
    const dIdx = nodeIdx - 4;
    ring.diagRadii[dIdx] = value;
    const mirrorDiagIdx = dIdx === 0 ? 1 : dIdx === 1 ? 0 : dIdx === 2 ? 3 : 2;
    if (mirrorX && target.mirrorId) {
      const mir = next.find((b) => b.id === target.mirrorId);
      if (mir?.rings[ringIdx]?.diagRadii) {
        mir.rings[ringIdx].diagRadii![mirrorDiagIdx] = value;
      }
    } else if (mirrorX && target.side === 'C') {
      ring.diagRadii[mirrorDiagIdx] = value;
    }
  } else if (nodeIdx >= 0 && nodeIdx < 4) {
    ring.radii[nodeIdx] = value;
    const mirIdx = nodeIdx === 2 ? 3 : nodeIdx === 3 ? 2 : nodeIdx;
    if (mirrorX && target.mirrorId) {
      const mir = next.find((b) => b.id === target.mirrorId);
      if (mir && mir.rings[ringIdx]) {
        mir.rings[ringIdx].radii[mirIdx] = value;
      }
    } else if (mirrorX && target.side === 'C' && (nodeIdx === 2 || nodeIdx === 3)) {
      ring.radii[mirIdx] = value;
    }
  }
  return next;
}

export function resetSingleMusclePair(
  muscles: MuscleDef[],
  muscleId: string,
  muscleMass: number,
  bodyFat: number,
  skeletonScale: number,
  mirrorX: boolean,
): MuscleDef[] {
  const { muscles: defaults } = buildProportionalAnatomy(bodyFat, muscleMass, skeletonScale);
  const defTarget = defaults.find((m) => m.id === muscleId);
  if (!defTarget) return muscles;
  const defMirror =
    mirrorX && defTarget.mirrorId
      ? defaults.find((m) => m.id === defTarget.mirrorId)
      : undefined;
  return muscles.map((m) => {
    if (m.id === muscleId) return defTarget;
    if (defMirror && m.id === defMirror.id) return defMirror;
    return m;
  });
}
