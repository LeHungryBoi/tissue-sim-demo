/*
 * Purpose: Public facade re-exporting anatomy types, builders, and simulation entry points.
 * Inputs: None; only re-exports from sibling modules.
 * Outputs: Barrel exports for UI components, React hooks, and app shells.
 * To add a public symbol, edit this file; for the implementation see anatomyBuilder.ts.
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
export {
  buildFatPadPreviewLines,
  compileFatField,
  DEFAULT_ADHESION_LINES,
  DEFAULT_FAT_PADS,
  type AdhesionLineDef,
  type BodyCompartment,
  type CompiledFatField,
  type FatPadDef,
} from './fatDistribution';
export {
  buildFatPadDisplayData,
  FAT_PAD_LEGEND_ITEMS,
  getFatPadBaseId,
  getFatPadDisplayColor,
  type FatPadDisplayMeshData,
  type FatPadLegendItem,
} from './fatPadDisplay';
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
  createSelfCollisionContext,
  DEFAULT_FAT_PHYSICS,
  resetFatSimBuffers,
  updateSelfCollisionContext,
  type ActivePokeInput,
  type FatSimBuffers,
  type SelfCollisionContext,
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
