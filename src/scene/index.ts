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
  getCachedNedoCapability,
  probeNedoCapability,
  type NedoAdapterInfo,
  type NedoCapability,
  type NedoUnsupportedReason,
} from './nedoCapability';
export {
  getNedoLoadTimings,
  loadNedoCore,
  loadNedoWeights,
  loadNedoWeightsModule,
  type NedoCoreModule,
  type NedoLoadTimings,
  type NedoWeightsModule,
} from './nedoLoader';
export {
  createNedoViewportBridge,
  type NedoBridgeTrip,
  type NedoViewportBridge,
  type NedoViewportBridgeOptions,
} from './nedoWebGpuBridge';
export {
  NedoBudgetGuard,
  type NedoBudgetGuardOptions,
  type NedoBudgetSnapshot,
  type NedoGuardTrip,
  type NedoGuardTripKind,
} from './nedoBudgetGuard';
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
