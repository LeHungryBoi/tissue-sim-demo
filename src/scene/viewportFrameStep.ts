/*
 * Purpose: Steps one viewport frame: poses the rig, runs simulations, and renders.
 * Inputs: StepAnatomyViewportFrameOptions, FrameStepScratch, Viewport3DProps, delta time.
 * Outputs: Mutated runtime buffers/meshes and the rendered frame.
 * To change layer visibility or mesh rebuilds, edit viewportLayerSync.ts; not this file.
 */
import * as THREE from 'three';
import { deformFasciaMesh } from '../anatomy/fascia';
import {
  deformMuscleMeshData,
  prepareMuscleBoneDualQuats,
  resetMuscleSimBuffers,
  stepMuscleSimulation,
} from '../anatomy/musclePhysics';
import {
  evaluateAnimationPose,
  getAnimationMeta,
  writeShoulderFlexMuscleActivations,
} from '../anatomy/animations';
import { evaluateStaticPose } from '../anatomy/staticPoses';
import {
  computeCyclePoke,
  deformSkinMesh,
  resetFatSimBuffers,
  stepFatSimulation,
  syncFatVoxelStiffness,
  updateSelfCollisionContext,
  type ActivePokeInput,
  type FatSimBuffers,
} from '../anatomy/softBody';
import { computeSkinToFatCoupling } from '../anatomy/skinStretchCoupling';
import { writeSwingHeatmapLinearRgb } from '../anatomy/skinSwingHeatmap';
import {
  createLegacyFatSimBuffers,
  DEFAULT_LEGACY_FAT_PHYSICS,
  resetLegacyFatSimBuffers,
  stepLegacyFatSimulation,
  type LegacyFatSimBuffers,
} from '../anatomy/legacySoftBody';
import type { AnatomyViewportSceneRuntime } from '../components/viewportRuntimeTypes';
import {
  rebuildGpuSimulationsForRuntime,
  syncInstancedVoxelsFromBuffers,
} from '../components/viewportSimLifecycle';
import type { Viewport3DProps } from '../components/viewportTypes';

export interface FrameStepScratch {
  tmpVecA: THREE.Vector3;
  tmpVecB: THREE.Vector3;
  tmpDir: THREE.Vector3;
  tmpMid: THREE.Vector3;
  tmpMat4: THREE.Matrix4;
  upVec: THREE.Vector3;
  lastSwingStatsMs: number;
  lastPhaseReportMs: number;
  wasPlayingAnim: boolean;
}

export function createFrameStepScratch(): FrameStepScratch {
  return {
    tmpVecA: new THREE.Vector3(),
    tmpVecB: new THREE.Vector3(),
    tmpDir: new THREE.Vector3(),
    tmpMid: new THREE.Vector3(),
    tmpMat4: new THREE.Matrix4(),
    upVec: new THREE.Vector3(0, 1, 0),
    lastSwingStatsMs: 0,
    lastPhaseReportMs: 0,
    wasPlayingAnim: false,
  };
}

export interface StepAnatomyViewportFrameOptions {
  sr: AnatomyViewportSceneRuntime;
  getProps: () => Viewport3DProps;
  isDisposed: () => boolean;
  interactivePoke: ActivePokeInput | null;
  dt: number;
  isSoftwareGl: boolean;
  scratch: FrameStepScratch;
}

function markSkinGeometryDirty(sr: AnatomyViewportSceneRuntime, p: Viewport3DProps): void {
  if (!sr.skinMesh || !sr.skinPosBuffer) return;
  const geo = sr.skinMesh.geometry;
  (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
  (geo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
  if (
    p.mode === 'inspect' &&
    p.inspectedVertexIdx !== null &&
    p.inspectedVertexIdx !== undefined
  ) {
    const vi = p.inspectedVertexIdx;
    if (vi >= 0 && vi * 3 + 2 < sr.skinPosBuffer.length) {
      sr.inspectMarker.position.set(
        sr.skinPosBuffer[vi * 3],
        sr.skinPosBuffer[vi * 3 + 1],
        sr.skinPosBuffer[vi * 3 + 2],
      );
      sr.inspectMarker.visible = true;
    }
  }
}

export async function stepAnatomyViewportFrame({
  sr,
  getProps,
  isDisposed,
  interactivePoke,
  dt,
  isSoftwareGl,
  scratch,
}: StepAnatomyViewportFrameOptions): Promise<void> {
  const p = getProps();
  const { tmpVecA, tmpVecB, tmpDir, tmpMid, tmpMat4, upVec } = scratch;

  // Switch solvers without mixing simulation histories or retaining the inactive GPU backend.
  if (p.fatSolver !== sr.activeFatSolver) {
    resetFatSimBuffers(sr.simBuffers);
    if (sr.legacySimBuffers) resetLegacyFatSimBuffers(sr.legacySimBuffers);
    rebuildGpuSimulationsForRuntime(sr, p.voxels, p.bones.length, p.fatSolver);
  }

  if (p.fatSolver === 'legacy' && !sr.legacySimBuffers) {
    sr.legacySimBuffers = createLegacyFatSimBuffers(p.voxels);
  }

  let simDt = isSoftwareGl ? 0.032 : Math.min(Math.max(dt, 0.001), 0.05);
  const poseCheckActive = p.mode === 'poseCheck';
  const animationId = p.runSettings.animationId ?? 'run';
  const animMeta = getAnimationMeta(animationId);
  const isShoulderFlexReviewMode =
    animationId === 'shoulderFlex' && (p.mode === 'muscle' || p.mode === 'skin');
  const isAnimMode =
    !poseCheckActive &&
    animationId !== 'static' &&
    (p.mode === 'preview' || p.mode === 'swing' || p.mode === 'armature' ||
      p.mode === 'inspect' || isShoulderFlexReviewMode);
  const runActive = isAnimMode && p.runSettings.playing;
  const holdAnimFrame = isAnimMode && !p.runSettings.playing;
  const manualScrubStep = holdAnimFrame && sr.manualScrubStepPending;
  const phaseRate = Math.max(0.1, p.runSettings.speed * animMeta.basePhaseSpeed);
  const manualScrubAdvance = manualScrubStep && sr.manualScrubPhaseDelta > 1e-4;
  if (manualScrubAdvance) {
    // Match playback's temporal scale. If multiple slider events arrive while a
    // frame is in flight, retain the remainder and replay it over subsequent
    // renders instead of clamping away elapsed time.
    const replayDt = Math.min(Math.max(sr.lastPlaybackStepDt || (1 / 60), 0.004), 0.04);
    const stepPhase = Math.min(sr.manualScrubPhaseDelta, phaseRate * replayDt);
    sr.runPhase = (sr.runPhase + stepPhase) % (Math.PI * 2);
    sr.pokePhase = sr.runPhase;
    sr.manualScrubPhaseDelta = Math.max(0, sr.manualScrubPhaseDelta - stepPhase);
    simDt = stepPhase / phaseRate;
  }
  const simulationRunning = runActive || manualScrubAdvance;

  // Optional runner oval locomotion: track camera alongside the runner in world space (only for Run Cycle)
  if (sr.characterRoot) {
    const recenterRoot =
      poseCheckActive ||
      !animMeta.ovalLocomotion ||
      p.mode === 'muscle' ||
      p.mode === 'skin' ||
      p.mode === 'paint';
    if (runActive && animMeta.ovalLocomotion) {
      sr.travelPhase =
        (sr.travelPhase + simDt * p.runSettings.speed * (animMeta.ovalSpeed ?? 0.22)) %
        (Math.PI * 2);
      const theta = sr.travelPhase;
      const x = 5.5 * (1 - Math.cos(theta));
      const z = -4.4 * Math.sin(theta);
      const deltaX = x - sr.characterRoot.position.x;
      const deltaZ = z - sr.characterRoot.position.z;

      sr.characterRoot.position.set(x, 0, z);
      sr.characterRoot.rotation.y = Math.atan2(
        5.5 * Math.sin(theta),
        -4.4 * Math.cos(theta),
      );
      sr.controls.target.x += deltaX;
      sr.controls.target.z += deltaZ;
      sr.camera.position.x += deltaX;
      sr.camera.position.z += deltaZ;
      sr.camera.lookAt(sr.controls.target);
    } else if (recenterRoot) {
      const deltaX = -sr.characterRoot.position.x;
      const deltaZ = -sr.characterRoot.position.z;
      sr.characterRoot.position.set(0, 0, 0);
      sr.characterRoot.rotation.set(0, 0, 0);
      sr.controls.target.x += deltaX;
      sr.controls.target.z += deltaZ;
      sr.camera.position.x += deltaX;
      sr.camera.position.z += deltaZ;
      sr.camera.lookAt(sr.controls.target);
    }
    sr.characterRoot.updateMatrixWorld(true);
  }

  const cyclePokeActive =
    (p.mode === 'preview' || p.mode === 'swing') && p.poke.preset !== 'none';
  const manualPoke =
    p.mode === 'preview' || p.mode === 'swing' || poseCheckActive ? interactivePoke : null;
  const manualPokeActive = Boolean(manualPoke && manualPoke.active);

  if (poseCheckActive) {
    const poseKey = `pose:${p.staticPose?.poseId ?? 'armUpBack'}:${(p.staticPose?.phase ?? 0).toFixed(4)}:${(p.staticPose?.armDeg ?? 90).toFixed(2)}`;
    if (sr.lastPoseCheckKey !== poseKey) {
      sr.lastPoseCheckKey = poseKey;
      resetFatSimBuffers(sr.simBuffers);
      if (sr.legacySimBuffers) resetLegacyFatSimBuffers(sr.legacySimBuffers);
      resetMuscleSimBuffers(sr.muscleSimBuffers);
      sr.poseCheckSettleFrames = 18;
      sr.tissueSettling = true;
    }
  } else if (holdAnimFrame) {
    const wrapped = ((sr.runPhase % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
    sr.runPhase = wrapped;
    const animKey = `anim:${animationId}:${wrapped.toFixed(4)}:${p.mode}`;
    if (sr.lastPoseCheckKey !== animKey) {
      sr.lastPoseCheckKey = animKey;
      // A held animation only needs one pose refresh. Manual scrub will replay
      // its own time history; a 12-frame paused settle would repeatedly zero
      // velocities and suppress the very swing being inspected.
      sr.poseCheckSettleFrames = 0;
      sr.tissueSettling = true;
    }
    if (scratch.wasPlayingAnim) {
      p.onRunPhaseChange?.(wrapped);
    }
  } else {
    sr.lastPoseCheckKey = '';
    sr.poseCheckSettleFrames = 0;
    if (animationId === 'static' && !cyclePokeActive && !manualPokeActive) {
      sr.tissueSettling = false;
    }
  }
  scratch.wasPlayingAnim = runActive;

  const simActive =
    runActive ||
    poseCheckActive ||
    holdAnimFrame ||
    cyclePokeActive ||
    manualPokeActive ||
    sr.tissueSettling;

  const transitioningToRest = !simActive && sr.wasSimActive;
  if (transitioningToRest) {
    if (p.fatSolver === 'legacy' && sr.legacySimBuffers) {
      resetLegacyFatSimBuffers(sr.legacySimBuffers);
    } else {
      resetFatSimBuffers(sr.simBuffers);
    }
    resetMuscleSimBuffers(sr.muscleSimBuffers);
    sr.tissueSettling = false;
  }

  if (runActive) {
    // Playback starts a fresh manual-scrub sequence; the first subsequent seek
    // resets simulation history once, then forward frame steps preserve it.
    sr.lastManualScrubPhase = null;
    sr.manualScrubPhaseDelta = 0;
    sr.manualScrubStepPending = false;
    sr.lastPlaybackStepDt = simDt;
    const tau = Math.PI * 2;
    sr.runPhase = (((sr.runPhase + simDt * p.runSettings.speed * animMeta.basePhaseSpeed) % tau) + tau) % tau;
    sr.pokePhase = sr.runPhase;
    if (p.onRunPhaseChange) {
      const now = performance.now();
      if (now - scratch.lastPhaseReportMs >= 65) {
        scratch.lastPhaseReportMs = now;
        p.onRunPhaseChange(sr.runPhase);
      }
    }
  } else if (cyclePokeActive) {
    sr.pokePhase += simDt * 5.6;
  } else if (!simActive && !sr.wasSimActive) {
    sr.pokeProbeGroup.visible = false;
    return;
  }
  sr.wasSimActive = simActive;

  // A paused animation already has a fully evaluated pose. Do not keep stepping
  // the soft-body solver with running=false: that intentionally resets anchor
  // velocity and erases the swing history needed by the next manual frame step.
  if (holdAnimFrame && !manualScrubStep && !sr.tissueSettling) return;

  const pose = poseCheckActive
    ? evaluateStaticPose(sr.rigCache, p.staticPose ?? { poseId: 'armUpBack', phase: 0 })
    : evaluateAnimationPose(sr.rigCache, animationId, sr.runPhase, runActive || holdAnimFrame);
  if (animationId === 'shoulderFlex' && isAnimMode && (runActive || holdAnimFrame)) {
    writeShoulderFlexMuscleActivations(
      p.muscles,
      sr.runPhase,
      sr.muscleSimBuffers.activationLevels,
    );
  } else {
    sr.muscleSimBuffers.activationLevels.fill(0);
  }
  updateSelfCollisionContext(
    sr.selfCollisionContext,
    pose.jointPositions,
    p.bodyFat,
    p.muscleMass ?? 0.5,
  );

  const activePoke: ActivePokeInput | null = manualPokeActive
    ? manualPoke
    : cyclePokeActive
      ? computeCyclePoke(
          p.poke.preset,
          sr.pokePhase,
          p.poke.force,
          p.bones,
          pose.boneSkinMatrices,
          p.bodyFat,
        )
      : null;

  if (activePoke) {
    sr.pokeProbeGroup.visible = true;
    sr.pokeProbeGroup.position.set(
      activePoke.probePos[0] - activePoke.dir[0] * 0.022,
      activePoke.probePos[1] - activePoke.dir[1] * 0.022,
      activePoke.probePos[2] - activePoke.dir[2] * 0.022,
    );
    tmpVecA.set(
      activePoke.probePos[0] + activePoke.dir[0],
      activePoke.probePos[1] + activePoke.dir[1],
      activePoke.probePos[2] + activePoke.dir[2],
    );
    sr.pokeProbeGroup.lookAt(tmpVecA);
  } else {
    sr.pokeProbeGroup.visible = false;
  }

  const frameVoxels = p.voxels;
  const frameSimGen = sr.simGeneration;
  const activeSimBuffers: FatSimBuffers | LegacyFatSimBuffers =
    p.fatSolver === 'legacy' ? sr.legacySimBuffers! : sr.simBuffers;
  const effectiveJiggle =
    sr.variant === 'runner'
      ? p.runSettings.jiggleScale * Math.pow(1 / Math.max(1, p.runSettings.speed), 1.25)
      : p.runSettings.jiggleScale;
  const wantSkin = Boolean(sr.skinMesh && sr.skinPosBuffer && sr.skinNormBuffer);
  const wantFascia = Boolean(
    sr.fasciaMesh &&
      sr.fasciaPosBuffer &&
      sr.fasciaNormBuffer &&
      p.unifiedFascia &&
      (p.layers.fascia || transitioningToRest),
  );
  const wantMuscles = Boolean(p.layers.muscles || transitioningToRest);
  const fatVisible =
    p.layers.fat && (p.skinOpacity < 0.98 || !p.layers.skin) && (p.fatOpacity ?? 1) > 0.01;

  let maxDisp = 0;
  let usedGpu = false;

  const gpuPipe = sr.gpuPipelineFailed ? null : await sr.gpuPipeline;
  if (
    isDisposed() ||
    sr.simGeneration !== frameSimGen ||
    getProps().voxels !== frameVoxels ||
    (p.fatSolver === 'legacy'
      ? !sr.legacySimBuffers || sr.legacySimBuffers.voxelCount !== frameVoxels.length
      : sr.simBuffers.voxelCount !== frameVoxels.length)
  ) {
    return;
  }

  if (gpuPipe && gpuPipe.isAvailable) {
    const gpuResult = await gpuPipe.step({
      fatSolver: p.fatSolver,
      simActive,
      running: simulationRunning,
      dt: simDt,
      jiggleScale: effectiveJiggle,
      fatPhysics: p.fatPhysics,
      legacyBulge: p.legacyBulge ?? DEFAULT_LEGACY_FAT_PHYSICS.bulge,
      poke: activePoke,
      bones: p.bones,
      joints: p.joints,
      muscles: p.muscles,
      osteoProxies: sr.osteoProxies,
      boneIndexById: sr.boneIndexById,
      boneSkinMatrices: pose.boneSkinMatrices,
      selfCollision: sr.selfCollisionContext,
      voxels: frameVoxels,
      voxelStiffnessDirty: sr.voxelStiffnessDirty,
      simBuffers: sr.simBuffers,
      legacySimBuffers: sr.legacySimBuffers,
      muscleSimBuffers: sr.muscleSimBuffers,
      unifiedSkin: p.unifiedSkin,
      unifiedFascia: p.unifiedFascia ?? null,
      muscleTargets: sr.muscleMeshes,
      skinPosOut: sr.skinPosBuffer,
      skinNormOut: sr.skinNormBuffer,
      fasciaPosOut: sr.fasciaPosBuffer,
      fasciaNormOut: sr.fasciaNormBuffer,
      wantMuscles,
      wantSkin,
      wantFascia,
      wantFatVoxels: fatVisible || p.mode === 'swing',
      isStale: () =>
        isDisposed() || sr.simGeneration !== frameSimGen || getProps().voxels !== frameVoxels,
    });
    if (gpuResult.aborted) return;
    if (gpuResult.usedGpu) {
      usedGpu = true;
      maxDisp = gpuResult.maxDisp;
      sr.voxelStiffnessDirty = false;
      sr.resolvedComputeBackend = 'webgpu';
      if (wantSkin) markSkinGeometryDirty(sr, p);
      if (wantFascia && sr.fasciaMesh) {
        const fGeo = sr.fasciaMesh.geometry;
        (fGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (fGeo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
      }
      if (wantMuscles) {
        sr.muscleMeshes.forEach((entry) => {
          const mGeo = entry.mesh.geometry;
          (mGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          (mGeo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
        });
      }
      if (fatVisible) {
        syncInstancedVoxelsFromBuffers(
          sr.voxelInstanced,
          activeSimBuffers.voxelWorldPos,
          activeSimBuffers.voxelCount,
          tmpMat4,
        );
      }
    } else if (gpuResult.failed) {
      sr.gpuPipelineFailed = true;
      if (p.fatSolver === 'legacy' && sr.legacySimBuffers) {
        resetLegacyFatSimBuffers(sr.legacySimBuffers);
      } else {
        resetFatSimBuffers(sr.simBuffers);
      }
      resetMuscleSimBuffers(sr.muscleSimBuffers);
    }
  }

  if (!usedGpu) {
    sr.resolvedComputeBackend = 'cpu';
    stepMuscleSimulation(
      sr.muscleSimBuffers,
      p.muscles,
      p.joints,
      p.bones,
      pose.boneSkinMatrices,
      sr.osteoProxies,
      simDt,
      p.runSettings.jiggleScale,
      simulationRunning,
      activePoke,
    );

    if (p.fatSolver === 'legacy' && sr.legacySimBuffers) {
      maxDisp = stepLegacyFatSimulation(
        sr.legacySimBuffers,
        frameVoxels,
        pose.boneSkinMatrices,
        pose.boneCenters,
        simDt,
        effectiveJiggle,
        simulationRunning,
        { ...p.fatPhysics, bulge: p.legacyBulge ?? DEFAULT_LEGACY_FAT_PHYSICS.bulge },
        activePoke,
      );
    } else {
      if (sr.voxelStiffnessDirty) {
        syncFatVoxelStiffness(sr.simBuffers, frameVoxels);
        sr.voxelStiffnessDirty = false;
      }
      computeSkinToFatCoupling(
        p.unifiedSkin,
        pose.boneSkinMatrices,
        sr.simBuffers,
        simActive,
      );
      maxDisp = stepFatSimulation(
        sr.simBuffers,
        frameVoxels,
        pose.boneSkinMatrices,
        pose.boneCenters,
        simDt,
        effectiveJiggle,
        simulationRunning,
        p.fatPhysics,
        activePoke,
        sr.muscleSimBuffers,
        sr.selfCollisionContext,
      );
    }

    if (wantSkin && sr.skinPosBuffer && sr.skinNormBuffer) {
      deformSkinMesh(
        p.unifiedSkin,
        pose.boneSkinMatrices,
        p.fatSolver === 'legacy' ? activeSimBuffers.voxelDisp : sr.simBuffers.skinDisp,
        sr.skinPosBuffer,
        sr.skinNormBuffer,
        simActive,
        sr.selfCollisionContext,
      );
      markSkinGeometryDirty(sr, p);
    }

    if (wantFascia && sr.fasciaMesh && sr.fasciaPosBuffer && sr.fasciaNormBuffer && p.unifiedFascia) {
      deformFasciaMesh(
        p.unifiedFascia,
        pose.boneSkinMatrices,
        sr.muscleSimBuffers,
        p.fatSolver === 'legacy' ? activeSimBuffers.voxelDisp : sr.simBuffers.skinDisp,
        sr.fasciaPosBuffer,
        sr.fasciaNormBuffer,
        simActive,
        sr.selfCollisionContext,
      );
      const fGeo = sr.fasciaMesh.geometry;
      (fGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (fGeo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
    }

    if (wantMuscles) {
      if (simActive) prepareMuscleBoneDualQuats(pose.boneSkinMatrices);
      for (let i = 0; i < p.muscles.length; i++) {
        const mus = p.muscles[i];
        const entry = sr.muscleMeshes.get(mus.id);
        if (!entry) continue;
        deformMuscleMeshData(
          entry.restData,
          i,
          mus,
          sr.boneIndexById,
          pose.boneSkinMatrices,
          sr.muscleSimBuffers,
          entry.posBuffer,
          entry.normBuffer,
          simActive,
          true,
        );
        const mGeo = entry.mesh.geometry;
        (mGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
        (mGeo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
      }
    }

    if (fatVisible) {
      syncInstancedVoxelsFromBuffers(
        sr.voxelInstanced,
        activeSimBuffers.voxelWorldPos,
        activeSimBuffers.voxelCount,
        tmpMat4,
      );
    }
  }

  if (manualScrubStep) {
    const hasRemainingScrubTime = sr.manualScrubPhaseDelta > 1e-4;
    sr.manualScrubStepPending = hasRemainingScrubTime;
    if (!hasRemainingScrubTime) sr.manualScrubPhaseDelta = 0;
    sr.poseCheckSettleFrames = 0;
    sr.tissueSettling = hasRemainingScrubTime;
    if (hasRemainingScrubTime) sr.requestRender();
  }

  if (p.mode === 'swing' && sr.skinColorAttr && wantSkin) {
    const now = performance.now();
    const wantStats =
      Boolean(p.onSwingStatsChange) &&
      (now - scratch.lastSwingStatsMs >= 180 || transitioningToRest);
    const stats = writeSwingHeatmapLinearRgb(
      p.unifiedSkin,
      activeSimBuffers.voxelDisp,
      frameVoxels,
      p.fatPhysics,
      effectiveJiggle,
      p.swingMetric ?? 'displacement',
      p.swingScaleMaxMm ?? 80,
      sr.skinColorAttr.array as Float32Array,
      wantStats,
    );
    sr.skinColorAttr.needsUpdate = true;
    if (stats && p.onSwingStatsChange) {
      scratch.lastSwingStatsMs = now;
      p.onSwingStatsChange(stats);
    }
  }

  if (sr.poseCheckSettleFrames > 0) sr.poseCheckSettleFrames -= 1;
  if (!manualScrubStep) {
    sr.tissueSettling = poseCheckActive
      ? sr.poseCheckSettleFrames > 0 || (maxDisp > 0.0005 && sr.tissueSettling)
      : holdAnimFrame
        ? false
        : maxDisp > 0.0005 && (cyclePokeActive || manualPokeActive || sr.tissueSettling || runActive);
  }

  if (p.layers.skeleton || transitioningToRest) {
    for (const j of p.joints) {
      const pos = pose.jointPositions.get(j.id);
      const jm = sr.jointMeshes.get(j.id);
      if (pos && jm) {
        jm.sphere.position.set(pos[0], pos[1], pos[2]);
        if (jm.cuff) jm.cuff.position.set(pos[0], pos[1], pos[2]);
      }
    }
    for (const bm of sr.boneMeshes) {
      const a = pose.jointPositions.get(bm.bone.from);
      const c = pose.jointPositions.get(bm.bone.to);
      if (!a || !c) continue;
      tmpVecA.set(a[0], a[1], a[2]);
      tmpVecB.set(c[0], c[1], c[2]);
      tmpDir.subVectors(tmpVecB, tmpVecA);
      const len = tmpDir.length();
      if (len > 1e-5) {
        tmpMid.addVectors(tmpVecA, tmpVecB).multiplyScalar(0.5);
        bm.cyl.position.copy(tmpMid);
        bm.cyl.scale.set(bm.bone.radius, len, bm.bone.radius);
        tmpDir.multiplyScalar(1 / len);
        bm.cyl.quaternion.setFromUnitVectors(upVec, tmpDir);
      }
    }
    for (const om of sr.osteoMeshes) {
      om.mesh.matrix.fromArray(pose.boneSkinMatrices, om.boneIndex * 16);
      om.mesh.matrixWorldNeedsUpdate = true;
    }
  }

  if (sr.skinCageGroup.visible || transitioningToRest) {
    for (let i = 0; i < sr.skinCageGroup.children.length; i++) {
      const ch = sr.skinCageGroup.children[i];
      const bi = ch.userData.boneIndex as number | undefined;
      if (bi !== undefined && bi >= 0) {
        ch.matrix.fromArray(pose.boneSkinMatrices, bi * 16);
        ch.matrixWorldNeedsUpdate = true;
      }
    }
  }
}
