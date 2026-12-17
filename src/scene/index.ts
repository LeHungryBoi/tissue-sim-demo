/*
 * Purpose: Public facade for viewport scene setup, stepping, input, and controls.
 * Inputs: None; only re-exports from sibling viewport modules.
 * Outputs: Barrel exports used by React viewport wrappers.
 * To change scene construction, edit viewportSceneSetup.ts; this file only re-exports.
 */

export type { BlenderViewportControls } from './blenderControls';
export { FrameRateTracker } from './frameRateTracker';
export {
  clearNedoCapabilityCache,
  describeNedoUnsupportedReason,
  getCachedNedoCapability,
  probeNedoCapability,
  type NedoCapability,
  type NedoUnsupportedReason,
} from './nedoCapability';
export {
  getNedoLoadTimings,
  loadNedoCore,
  type NedoCoreModule,
  type NedoLoadTimings,
} from './nedoLoader';
export {
  createNedoFatBackend,
  NedoFatBackend,
  type NedoFatBackendInfo,
  type NedoFatBackendOptions,
  type NedoFatDiagnostics,
  type NedoFatFrameResult,
  type NedoFatTrip,
  type NedoFatTripKind,
} from './nedoFatBackend';
export {
  isNedoSoftStepActive,
  releaseNedoSoftLayer,
  stepNedoSoftStage,
  type NedoViewportLayer,
  type StepNedoSoftStageOptions,
} from './viewportNedoStep';
export type { RunnerViewportControls } from './RunnerViewportControls';
export { syncArmatureRuntime } from './syncArmatureRuntime';
export { createFrameStepScratch, stepAnatomyViewportFrame } from './viewportFrameStep';
export {
  rebuildHandleMeshesForRuntime,
  updateBrushGizmoForRuntime,
} from './viewportHandles';
export {
  rebuildFasciaMeshForRuntime,
  rebuildFatVoxelsForRuntime,
  rebuildMuscleMeshesForRuntime,
  rebuildSkinCageLinesForRuntime,
  rebuildSkinMeshForRuntime,
  syncVisibilityAndInspectForRuntime,
} from './viewportLayerSync';
export { attachViewportPointerController } from './viewportPointerController';
export { createAnatomyViewportScene } from './viewportSceneSetup';
