/**
 * Public facade for the soma anatomy, geometry, and soft-tissue simulation engine.
 * UI components, React hooks, and app shells should import domain types and operations
 * from this entry point rather than reaching into internal `src/anatomy/*` modules.
 */

export type {
  ActiveSelection,
  BrushPolarity,
  BrushSettings,
  CameraPreset,
  EditMode,
  FasciaMeshData,
  FatPhysicsSettings,
  FatSolverMode,
  FatVoxel,
  LayerVisibility,
  MuscleDef,
  MuscleRegion,
  MuscleStation,
  OsteologyProxy,
  PokePreset,
  PokeSettings,
  RunSettings,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  SkinInspectMode,
  SkinRing,
  UnifiedSkinMeshData,
  Vec3,
  VoxelStats,
  WheelTarget,
} from './types';

export {
  buildAnatomySnapshot,
  buildProportionalAnatomy,
  computeEffectiveVoxelPitch,
  resetSingleMusclePair,
  updateMuscleStationRadius,
  updateSkinRingRadius,
  type AnatomyBuildInput,
  type AnatomySnapshot,
} from './anatomyBuilder';

export { clamp } from './math';
export { applyMuscleNodeEdit } from './muscles';
export { applySkinNodeEdit, createDefaultSkinBranches } from './skin';
export { buildUnifiedHumanSkinMesh, type UnifiedSkinBuildOptions } from './skinMesh';
export type { MuscleMeshData } from './muscleGeometry';

export {
  computeInspectVertexColors,
  findClosestVertexInTriangle,
  formatBoneLabel,
  getVertexInspectInfo,
  type VertexInspectInfo,
} from './skinWeightInspect';

export { computeVoxelStats, paintVoxelsWithSphereBrush, stiffnessToRgb } from './voxelizer';

export { resetMuscleSimBuffers, type MuscleSimBuffers } from './musclePhysics';
export {
  DEFAULT_FAT_PHYSICS,
  resetFatSimBuffers,
  type ActivePokeInput,
  type FatSimBuffers,
} from './softBody';
export {
  DEFAULT_LEGACY_FAT_PHYSICS,
  createLegacyFatSimBuffers,
  type LegacyFatSimBuffers,
} from './legacySoftBody';
export { createWebGpuFatSimulation, type WebGpuFatSimulation } from './webgpuSoftBody';
export {
  createLegacyWebGpuFatSimulation,
  type LegacyWebGpuFatSimulation,
} from './legacyWebGpuSoftBody';
export type { RunRigCache } from './runCycle';
