/*
 * Purpose: Estimates body mass and composition from generated geometry.
 * Inputs: Mesh positions/indices, MuscleDef[], FatVoxel[], and SkeletonBone[].
 * Outputs: Volume helpers, BodyWeightBreakdown masses in kg, and a benchmark report.
 * To change tissue densities, edit this file; for tissue type shapes see types.ts instead.
 */
import { buildMuscleMeshData } from './muscleGeometry';
import { createDefaultMuscles } from './muscles';
import { createDefaultSkeleton, createOsteologyProxies } from './skeleton';
import { createDefaultSkinBranches } from './skin';
import type { FatVoxel, MuscleDef, OsteologyProxy, SkeletonBone, SkeletonJoint } from './types';
import { generateFatVoxels } from './voxelizer';

/**
 * Physical human tissue densities in kg/m^3.
 * Skeletal muscle (~1.060 g/cm^3) and bone (~1.850 g/cm^3) are denser than adipose fat (~0.916 g/cm^3).
 */
export const FAT_DENSITY_KG_M3 = 916;
export const MUSCLE_DENSITY_KG_M3 = 1060;
export const BONE_DENSITY_KG_M3 = 1850;

export interface BodyWeightBreakdown {
  bodyFat: number;
  muscleMass: number;
  muscleVolumeM3: number;
  fatVolumeM3: number;
  boneVolumeM3: number;
  muscleMassKg: number;
  fatMassKg: number;
  boneMassKg: number;
  totalBodyWeightKg: number;
}

/** Computes enclosed geometric volume (m^3) of a closed indexed triangle mesh via the divergence theorem. */
export function computeClosedMeshVolumeM3(
  positions: Float32Array,
  indices: Uint16Array | Uint32Array,
): number {
  let signedSixVol = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;
    const ax = positions[ia];
    const ay = positions[ia + 1];
    const az = positions[ia + 2];
    const bx = positions[ib];
    const by = positions[ib + 1];
    const bz = positions[ib + 2];
    const cx = positions[ic];
    const cy = positions[ic + 1];
    const cz = positions[ic + 2];
    signedSixVol +=
      ax * (by * cz - bz * cy) -
      ay * (bx * cz - bz * cx) +
      az * (bx * cy - by * cx);
  }
  return Math.abs(signedSixVol) / 6;
}

/** Sums geometric mesh volume (m^3) across all generated 3D muscle belly meshes. */
export function computeMusclesVolumeM3(
  muscles: readonly MuscleDef[],
  axialSegments = 24,
  radialSegments = 20,
): number {
  let total = 0;
  for (let i = 0; i < muscles.length; i++) {
    const mesh = buildMuscleMeshData(muscles[i], axialSegments, radialSegments);
    total += computeClosedMeshVolumeM3(mesh.positions, mesh.indices);
  }
  return total;
}

/** Computes total subcutaneous fat volume (m^3) from the generated fat voxel grid. */
export function computeFatVoxelsVolumeM3(
  voxels: readonly FatVoxel[],
  pitchMeters: number,
): number {
  const cellVol = pitchMeters * pitchMeters * pitchMeters;
  return voxels.length * cellVol;
}

/** Computes skeletal armature & osteology volume (m^3) matching `evaluateOsteologySDF`. */
export function computeSkeletonVolumeM3(
  joints: readonly SkeletonJoint[],
  bones: readonly SkeletonBone[],
  proxies?: readonly OsteologyProxy[],
): number {
  const jointById = new Map<string, SkeletonJoint>();
  for (const j of joints) jointById.set(j.id, j);

  let total = 0;
  for (const b of bones) {
    if (b.id === 'b_sternum') continue;
    const ja = jointById.get(b.from);
    const jb = jointById.get(b.to);
    if (!ja || !jb) continue;
    const dx = jb.position[0] - ja.position[0];
    const dy = jb.position[1] - ja.position[1];
    const dz = jb.position[2] - ja.position[2];
    const len = Math.hypot(dx, dy, dz);
    const r = b.radius + 0.008;
    total += Math.PI * r * r * len + (4 / 3) * Math.PI * r * r * r;
  }

  const list = proxies ?? createOsteologyProxies([...joints]);
  for (const pr of list) {
    const solidVol = (4 / 3) * Math.PI * pr.radii[0] * pr.radii[1] * pr.radii[2];
    // Ribcage is a hollow thoracic shell rather than solid bone block
    const fillFactor = pr.kind === 'ribcage' ? 0.22 : 0.72;
    total += solidVol * fillFactor;
  }
  return total;
}

/** Calculates tissue volumes and overall body mass (kg) from generated geometry. */
export function calculateBodyWeightFromGeometry(params: {
  bodyFat: number;
  muscleMass: number;
  muscles: readonly MuscleDef[];
  voxels: readonly FatVoxel[];
  voxelPitch: number;
  joints: readonly SkeletonJoint[];
  bones: readonly SkeletonBone[];
}): BodyWeightBreakdown {
  const muscleVolumeM3 = computeMusclesVolumeM3(params.muscles);
  const fatVolumeM3 = computeFatVoxelsVolumeM3(params.voxels, params.voxelPitch);
  const boneVolumeM3 = computeSkeletonVolumeM3(params.joints, params.bones);

  const muscleMassKg = muscleVolumeM3 * MUSCLE_DENSITY_KG_M3;
  const fatMassKg = fatVolumeM3 * FAT_DENSITY_KG_M3;
  const boneMassKg = boneVolumeM3 * BONE_DENSITY_KG_M3;
  const totalBodyWeightKg = muscleMassKg + fatMassKg + boneMassKg;

  return {
    bodyFat: params.bodyFat,
    muscleMass: params.muscleMass,
    muscleVolumeM3,
    fatVolumeM3,
    boneVolumeM3,
    muscleMassKg,
    fatMassKg,
    boneMassKg,
    totalBodyWeightKg,
  };
}

/** Builds procedural anatomy geometry for normalized (0..1) bodyFat & muscleMass and evaluates body weight. */
export function evaluateBodyWeightBenchmark(
  bodyFat: number,
  muscleMass: number,
  voxelPitch = 0.02,
): BodyWeightBreakdown {
  const { joints, bones } = createDefaultSkeleton();
  const muscles = createDefaultMuscles(muscleMass);
  const skinBranches = createDefaultSkinBranches(bodyFat, muscleMass);
  const { voxels } = generateFatVoxels(skinBranches, muscles, joints, bones, voxelPitch);

  return calculateBodyWeightFromGeometry({
    bodyFat,
    muscleMass,
    muscles,
    voxels,
    voxelPitch,
    joints,
    bones,
  });
}
