import { useEffect, useRef } from 'react';
import type { MutableRefObject } from 'react';
import type * as THREE from 'three';
import type { Vec3 } from '../anatomy';
import { writeSwingHeatmapLinearRgb } from '../anatomy/skinSwingHeatmap';
import { resetFatSimBuffers, resetMuscleSimBuffers } from '../anatomy';
import { resetLegacyFatSimBuffers } from '../anatomy/legacySoftBody';
import {
  isNedoSoftStepActive,
  rebuildFasciaMeshForRuntime,
  rebuildFatVoxelsForRuntime,
  rebuildHandleMeshesForRuntime,
  rebuildMuscleMeshesForRuntime,
  rebuildSkinCageLinesForRuntime,
  rebuildSkinMeshForRuntime,
  syncArmatureRuntime,
  syncVisibilityAndInspectForRuntime,
} from '../scene';
import { updateSkinInspectColorBuffer } from './viewportInspectHelpers';
import type { AnatomyViewportSceneRuntime } from './viewportRuntimeTypes';
import type { Viewport3DProps } from './viewportTypes';

export function useViewportSyncEffects(
  props: Viewport3DProps,
  propsRef: MutableRefObject<Viewport3DProps>,
  sceneRefs: MutableRefObject<AnatomyViewportSceneRuntime | null>,
  lastSurfaceHitRef: MutableRefObject<{ point: Vec3; normal: Vec3 } | null>,
  updateBrushGizmo: (hit: { point: Vec3; normal: Vec3 } | null) => void,
): void {
  const syncedArmatureGroupRef = useRef<THREE.Group | null>(null);
  const lastAnimationIdRef = useRef(props.runSettings.animationId ?? 'run');

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    const nextAnim = props.runSettings.animationId ?? 'run';
    if (lastAnimationIdRef.current !== nextAnim) {
      lastAnimationIdRef.current = nextAnim;
      sr.runPhase = 0;
      sr.pokePhase = 0;
      sr.lastManualScrubPhase = null;
      sr.manualScrubPhaseDelta = 0;
      resetFatSimBuffers(sr.simBuffers);
      if (sr.legacySimBuffers) resetLegacyFatSimBuffers(sr.legacySimBuffers);
      resetMuscleSimBuffers(sr.muscleSimBuffers);
      sr.manualScrubStepPending = true;
      sr.poseCheckSettleFrames = 0;
      sr.tissueSettling = true;
    }
    sr.controls.wheelZoomEnabled = props.mode !== 'paint';
    if (!props.runSettings.playing && props.poke.preset !== 'none') {
      sr.pokePhase = Math.max(sr.pokePhase, 1.4);
    }
    if (props.mode === 'poseCheck') {
      sr.poseCheckSettleFrames = Math.max(sr.poseCheckSettleFrames, 12);
      sr.tissueSettling = true;
    } else if (!props.runSettings.playing && nextAnim !== 'static' && sr.manualScrubStepPending) {
      // A newly selected paused animation needs one pose refresh, not a 12-frame
      // zero-velocity settle that would wipe the next scrubbed swing response.
      sr.poseCheckSettleFrames = 0;
      sr.tissueSettling = true;
    } else if (!props.runSettings.playing && nextAnim !== 'static') {
      sr.poseCheckSettleFrames = 0;
      // A paused NeDO pose still needs frames until the first GPU readback has landed and the
      // cage has settled; XPBD keeps its historical pause-freeze behavior.
      const nedoNeedsSettle =
        isNedoSoftStepActive(props) &&
        (sr.tissueSettling || Boolean(sr.nedoLayer && !sr.nedoLayer.readbackReady));
      sr.tissueSettling = nedoNeedsSettle;
    }
    updateBrushGizmo(lastSurfaceHitRef.current);
    sr.requestRender();
  }, [props.mode, props.brush, props.runSettings, props.fatPhysics, props.poke, props.staticPose]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    syncVisibilityAndInspectForRuntime(sr, props);
    sr.requestRender();
  }, [
    props.layers,
    props.skinOpacity,
    props.fatOpacity,
    props.mode,
    props.greySkin,
    props.skinBumpScale,
    props.skinWireframe,
    props.inspectWireframe,
    props.inspectBoneId,
    props.inspectedVertexIdx,
  ]);

  // Must run before muscle/skin/fascia/voxel rebuilds so sr.rigCache matches current joints & bones
  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    if (syncedArmatureGroupRef.current !== sr.armatureGroup) {
      syncedArmatureGroupRef.current = sr.armatureGroup;
      return;
    }
    const { isSoftwareGl } = sr.muscleGroup.userData as { isSoftwareGl: boolean };
    const p = propsRef.current;
    const animId = p.runSettings.animationId ?? 'run';
    const poseActive =
      animId !== 'static' &&
      (p.mode === 'preview' || p.mode === 'swing' || p.mode === 'armature' || p.mode === 'inspect');
    syncArmatureRuntime(
      sr,
      props.joints,
      props.bones,
      poseActive,
      !isSoftwareGl,
      p.mode === 'poseCheck' ? p.staticPose ?? { poseId: 'armUpBack', phase: 0 } : null,
      p.runSettings.animationId ?? 'run',
    );
    sr.requestRender();
  }, [props.joints, props.bones]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    rebuildMuscleMeshesForRuntime(sr, props);
    sr.requestRender();
  }, [props.muscles, props.selectedMuscleId, props.mode, props.layers.showAllLattices]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    rebuildSkinMeshForRuntime(sr, props);
    const p = propsRef.current;
    if (
      !p.runSettings.playing &&
      (p.runSettings.animationId ?? 'run') !== 'static' &&
      (p.mode === 'preview' || p.mode === 'swing' || p.mode === 'armature' || p.mode === 'inspect')
    ) {
      sr.lastPoseCheckKey = '';
      sr.poseCheckSettleFrames = Math.max(sr.poseCheckSettleFrames, 10);
      sr.tissueSettling = true;
    }
    sr.requestRender();
  }, [props.unifiedSkin]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    rebuildFasciaMeshForRuntime(sr, props);
    sr.requestRender();
  }, [props.unifiedFascia]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr || !sr.skinColorAttr || props.mode !== 'inspect') return;
    const boneIdx = Math.max(0, sr.boneIndexById.get(props.inspectBoneId ?? 'b_thighL') ?? 0);
    updateSkinInspectColorBuffer(
      props.unifiedSkin,
      props.inspectMode ?? 'heatmap',
      boneIdx,
      sr.skinColorAttr,
    );
    sr.requestRender();
  }, [props.mode, props.inspectMode, props.inspectBoneId, props.unifiedSkin]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr || !sr.skinColorAttr || props.mode !== 'swing') return;
    const activeBuf =
      props.fatSolver === 'legacy' && sr.legacySimBuffers ? sr.legacySimBuffers : sr.simBuffers;
    const effectiveJiggle =
      sr.variant === 'runner'
        ? props.runSettings.jiggleScale * Math.pow(1 / Math.max(1, props.runSettings.speed), 1.25)
        : props.runSettings.jiggleScale;
    const stats = writeSwingHeatmapLinearRgb(
      props.unifiedSkin,
      activeBuf.voxelDisp,
      props.voxels,
      props.fatPhysics,
      effectiveJiggle,
      props.swingMetric ?? 'displacement',
      props.swingScaleMaxMm ?? 80,
      sr.skinColorAttr.array as Float32Array,
      Boolean(props.onSwingStatsChange),
    );
    sr.skinColorAttr.needsUpdate = true;
    if (stats && props.onSwingStatsChange) {
      props.onSwingStatsChange(stats);
    }
    sr.requestRender();
  }, [
    props.mode,
    props.swingMetric,
    props.swingScaleMaxMm,
    props.unifiedSkin,
    props.voxels,
    props.fatPhysics,
    props.fatSolver,
    props.runSettings.jiggleScale,
    props.runSettings.speed,
  ]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    rebuildSkinCageLinesForRuntime(sr, props);
    sr.requestRender();
  }, [props.joints, props.skinBranches, props.bodyFat, props.muscleMass]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    rebuildHandleMeshesForRuntime(sr, props);
    sr.requestRender();
  }, [props.mode, props.muscles, props.skinBranches, props.selectedMuscleId, props.selection]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    rebuildFatVoxelsForRuntime(sr, props);
    sr.requestRender();
  }, [props.voxels, props.voxelPitch, props.bones.length]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    // NeDO backend creation / guard fallbacks arrive asynchronously; wake the on-demand loop.
    if (props.fatSolver === 'nedo' && props.nedoBackend) sr.tissueSettling = true;
    sr.requestRender();
  }, [
    props.fatSolver,
    props.nedoBackend,
    props.nedoStatus?.mode,
    props.nedoStatus?.lastError,
    props.nedoStatus?.supported,
  ]);

  useEffect(() => {
    const sr = sceneRefs.current;
    if (!sr) return;
    // NeDO physics tuning applies live on the next step (and wakes a settled static pose so
    // the changed stiffness/damping/tether can be observed without pressing play).
    if (props.fatSolver === 'nedo' && props.nedoBackend) sr.tissueSettling = true;
    sr.requestRender();
  }, [props.nedoPhysics, props.fatSolver]);
}
