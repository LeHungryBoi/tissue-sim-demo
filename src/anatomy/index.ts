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
  NedoPhysicsSettings,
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
export {
  computeNedoBodyTetherScale,
  computeNedoLocalDispCap,
  computeNedoTetherOmega,
  DEFAULT_NEDO_PHYSICS,
  NEDO_PHYSICS_RANGES,
  normalizeNedoPhysics,
  resolveNedoPhysics,
  type NedoPhysicsField,
  type NedoPhysicsRange,
} from './nedoPhysics';
export { applyMuscleNodeEdit } from './muscles';
export {
  buildFatTetCage,
  FAT_CAGE_DEFAULT_PIN_FRACTION,
  FAT_CAGE_DEFAULT_STRIDE,
  FAT_CAGE_INVALID_INDEX,
  type FatTetCage,
  type FatTetCageOptions,
  type FatTetCageStats,
} from './fatTetCage';
export { applyFatCageDisplacement, computeFatCageAnchors } from './fatCageCoupling';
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
  syncFatVoxelStiffness,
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
  ARM_FLEX_META,
  evaluateArmFlexPose,
  evaluateArmFlexAngles,
  ARM_RAISE_META,
  evaluateArmRaisePose,
  evaluateArmRaiseAngles,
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

