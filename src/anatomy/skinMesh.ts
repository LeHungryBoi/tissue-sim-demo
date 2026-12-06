/*
 * Purpose: Assembles the unified human skin mesh with bone bindings attached.
 * Inputs: UnifiedSkinBuildOptions (skin branches, muscles, joints, bones, fat voxels).
 * Outputs: UnifiedSkinMeshData with vertex bindings ready for DQS deformation.
 * To change the underlying envelope geometry, edit skinEnvelope.ts; not this file.
 */
import { buildSkinSDFProxies, inferAnatomyParams } from './skin';
import {
  buildEnvelopedSkinSurface,
  type EnvelopedSkinSurface,
} from './skinEnvelope';
import { bindSkinMeshVertices } from './skinMeshVertexBindings';
import type {
  FatVoxel,
  MuscleDef,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  UnifiedSkinMeshData,
} from './types';

/** Optional detail and diagnostic controls for the unified skin surface builder. */
export interface UnifiedSkinBuildOptions {
  /** Legacy Surface-grid hint; >= 120 maps cleanly to higher Catmull-Clark detail. */
  resolution?: readonly [number, number, number];
  /** Number of Catmull-Clark subdivision levels (default 2 -> ~10.8k vertices / 21.6k triangles). */
  subdivisionLevels?: number;
  /** Normalized body fat parameter (0..2, default 0.10). Inferred from branches if omitted. */
  bodyFat?: number;
  /** How strongly body fat rounds over underlying muscle contours (0..1, default 0.85). */
  fatRounding?: number;
  /** Normalized muscle mass parameter (0..2, default 0.10). Inferred from muscles if omitted. */
  muscleMass?: number;
  /** Number of samples along each skin branch used for voxel/vertex clearance. */
  skinSamplesPerBranch?: number;
  /** Number of samples along each muscle used for sculptural fascia relief. */
  muscleSamplesPerBranch?: number;
  /** Legacy Taubin hint retained for option compatibility. */
  smoothingIterations?: number;
  /** Include superficial muscle relief along vertex normals at low-to-moderate body fat. */
  includeMuscleRelief?: boolean;
  /** Minimum geometric clearance (m) enforced outside all underlying muscles. */
  minMuscleClearance?: number;
  /** Optional precomputed enveloped outer skin surface shared with voxelizer and fascia. */
  precomputedSkin?: EnvelopedSkinSurface;
}

/**
 * Builds a single continuous, 100% watertight, all-quad-derived sculpted human skin mesh
 * from the enveloped Catmull-Clark manifold, and binds every vertex to isolated skeleton zones and fat voxels.
 */
export function buildUnifiedHumanSkinMesh(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  voxels: FatVoxel[],
  options: UnifiedSkinBuildOptions = {},
): UnifiedSkinMeshData {
  const inferred = inferAnatomyParams(skinBranches, muscles);
  const muscleMass = options.muscleMass ?? inferred.muscleMass;
  const bodyFat = options.bodyFat ?? inferred.bodyFat;

  const skinSurface =
    options.precomputedSkin ??
    buildEnvelopedSkinSurface(skinBranches, muscles, joints, {
      resolution: options.resolution,
      smoothingIterations: options.smoothingIterations,
      bodyFat,
      fatRounding: options.fatRounding,
      muscleMass,
      muscleSamplesPerBranch: options.muscleSamplesPerBranch,
      includeMuscleRelief: options.includeMuscleRelief,
      minMuscleClearance: options.minMuscleClearance,
      bones,
    });

  const positions = new Float32Array(skinSurface.positions);
  const normals = new Float32Array(skinSurface.normals);
  const indices = new Uint32Array(skinSurface.indices);

  const skinProxies = buildSkinSDFProxies(skinBranches, options.skinSamplesPerBranch ?? 28);
  const vertexBindings = bindSkinMeshVertices(
    { positions, normals, indices, vertexZones: skinSurface.vertexZones },
    skinProxies,
    joints,
    bones,
    voxels,
  );

  return {
    restPositions: positions,
    restNormals: normals,
    indices,
    ...vertexBindings,
  };
}
