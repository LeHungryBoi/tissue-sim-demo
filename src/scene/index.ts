/**
 * Public facade for Three.js viewport scene setup, stepping, input, handles, and camera controls.
 * React viewport wrappers should import scene orchestration from this entry point.
 */

export type { BlenderViewportControls } from './blenderControls';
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
