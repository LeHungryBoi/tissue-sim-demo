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
  NedoUiStatus,
  OsteologyProxy,
  PokePreset,
  PokeSettings,
  RunSettings,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  SkinInspectMode,
  SkinRing,
  StaticPoseId,
  StaticPoseSettings,
  SwingHeatmapMetric,
  SwingLiveStats,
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
export { planAnchorSpawn, verifyAnchorSpawn, type AnchorSpawn, type AnchorSpawnOptions } from './anchorSpawn';
export {
  buildTetCage,
  NEDO_TET_VOLUME_EPS,
  TET_FAMILY,
  type TetCage,
  type TetCageOptions,
  type TetCageStats,
  type TetFamilyId,
} from './tetCage';
export {
  buildNedoSoftCage,
  applySkinPullForces,
  createNedoSoftLayer,
  DEFAULT_MAX_DISPLACEMENT_M,
  DEFAULT_NEDO_FAT_MATERIAL,
  DEFAULT_SKIN_PULL_LIMIT_N,
  disposeNedoSoftLayer,
  inferVoxelPitch,
  scheduleNedoReadback,
  syncNedoPins,
  writeNedoVoxelDisp,
  type CreateNedoSoftLayerOptions,
  type NedoForceOptions,
  type NedoSoftCage,
  type NedoSoftCageOptions,
  type NedoSoftCageStats,
  type NedoSoftLayer,
} from './nedo/nedoSoftLayer';
export type {
  NedoBackend,
  NedoBodyDiagnostics,
  NedoSoftBodyDescriptor,
  NedoSoftBodyHandle,
  NedoSoftMaterial,
} from './nedo/nedoBackend';
export {
  NEDO_SOLVER_ENABLED,
  NEDO_STATUS_LABEL,
  NEDO_STATUS_NOTE,
} from './nedo/nedoStatus';
export { applySkinNodeEdit, createDefaultSkinBranches } from './skin';
export {
  buildAdhesionPreviewLines,
  compileFatField,
  DEFAULT_ADHESION_LINES,
  type AdhesionLineDef,
  type BodyCompartment,
  type CompiledFatField,
} from './fatDistribution';
export { buildUnifiedHumanSkinMesh, type UnifiedSkinBuildOptions } from './skinMesh';
export type { MuscleMeshData } from './muscleGeometry';

export {
  computeInspectVertexColors,
  FASCIA_TRACT_LEGEND,
  findClosestVertexInTriangle,
  formatBoneLabel,
  getVertexInspectInfo,
  type FasciaTractLegendEntry,
  type VertexInspectInfo,
} from './skinWeightInspect';
export {
  computeRawInnerCap,
  DEFAULT_FAT_SWING_TUNING,
  FAT_SWING_PARAM_DOCS,
  FAT_SWING_PRESETS,
  ORIGINAL_FAT_SWING_TUNING,
  resolveFatSwingTuning,
  SWING_CAP_GRADIENT_CSS,
  SWING_HEATMAP_GRADIENT_CSS,
  SWING_PARAM_GROUPS,
  writeSwingHeatmapLinearRgb,
  type FatSwingPreset,
  type FatSwingTuning,
  type SwingParamDoc,
  type SwingParamGroup,
  type SwingParamKey,
} from './skinSwingHeatmap';

export { computeVoxelStats, paintVoxelsWithSphereBrush, stiffnessToRgb } from './voxelizer';

export { resetMuscleSimBuffers, type MuscleSimBuffers } from './musclePhysics';
export {
  computeFatAnchorStage,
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
export {
  ANIMATION_PRESETS,
  VALID_ANIMATION_IDS,
  evaluateAnimationPose,
  getAnimationMeta,
  getShoulderFlexMuscleActivation,
  writeShoulderFlexMuscleActivations,
  type AnimationId,
  type AnimationMeta,
  type RunRigCache,
} from './animations';
export {
  BONE_DENSITY_KG_M3,
  calculateBodyWeightFromGeometry,
  FAT_DENSITY_KG_M3,
  MUSCLE_DENSITY_KG_M3,
  type BodyWeightBreakdown,
} from './bodyWeight';
export {
  evaluateStaticPose,
  STATIC_POSE_PRESETS,
  type StaticPosePresetInfo,
} from './staticPoses';

