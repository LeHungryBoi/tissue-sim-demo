import * as THREE from 'three';
import type { MutableRefObject } from 'react';
import {
  paintVoxelsWithSphereBrush,
  resetFatSimBuffers,
  resetMuscleSimBuffers,
  stiffnessToRgb,
  type ActivePokeInput,
  type Vec3,
} from '../anatomy';
import { resetLegacyFatSimBuffers } from '../anatomy/legacySoftBody';
import type { AnatomyViewportSceneRuntime } from './viewportRuntimeTypes';
import type { Viewport3DProps } from './viewportTypes';

interface PaintAtHitOptions<
  TScene extends { voxelInstanced: THREE.InstancedMesh | null; voxelStiffnessDirty?: boolean },
> {
  propsRef: MutableRefObject<Viewport3DProps>;
  sceneRefs: MutableRefObject<TScene | null>;
  hit: { point: Vec3; normal: Vec3 };
  requestRender: () => void;
  lastPaintStatsTimeRef: { current: number };
}

export function paintVoxelsAtHit<
  TScene extends { voxelInstanced: THREE.InstancedMesh | null; voxelStiffnessDirty?: boolean },
>({
  propsRef, sceneRefs, hit, requestRender, lastPaintStatsTimeRef,
}: PaintAtHitOptions<TScene>): void {
  const sr = sceneRefs.current;
  if (!sr?.voxelInstanced) return;
  const { voxels, brush, stiffnessMemoryRef, onBrushPainted } = propsRef.current;
  const changed = paintVoxelsWithSphereBrush(voxels, hit.point, hit.normal, brush, stiffnessMemoryRef.current);
  if (changed.length === 0) return;
  sr.voxelStiffnessDirty = true;
  const tmpColor = new THREE.Color();
  for (const index of changed) {
    const [r, g, b] = stiffnessToRgb(voxels[index].stiffness);
    tmpColor.setRGB(r, g, b, THREE.SRGBColorSpace);
    sr.voxelInstanced.setColorAt(index, tmpColor);
  }
  if (sr.voxelInstanced.instanceColor) sr.voxelInstanced.instanceColor.needsUpdate = true;
  requestRender();
  const now = performance.now();
  if (now - lastPaintStatsTimeRef.current > 110) {
    lastPaintStatsTimeRef.current = now;
    onBrushPainted();
  }
}

export function setInteractivePoke<TScene extends { tissueSettling: boolean }>(
  hit: { point: Vec3; normal: Vec3 },
  force: number,
  interactivePokeRef: MutableRefObject<ActivePokeInput | null>,
  sceneRefs: MutableRefObject<TScene | null>,
  requestRender: () => void,
): void {
  const dir: Vec3 = [-hit.normal[0], -hit.normal[1], -hit.normal[2]];
  interactivePokeRef.current = {
    active: true, worldPos: hit.point, dir,
    probePos: [
      hit.point[0] + dir[0] * force * 0.75,
      hit.point[1] + dir[1] * force * 0.75,
      hit.point[2] + dir[2] * force * 0.75,
    ],
    radius: 0.085, depth: force,
  };
  if (sceneRefs.current) sceneRefs.current.tissueSettling = true;
  requestRender();
}


/**
 * Manual forward scrubbing is replayed through the same time-based simulation
 * path as playback. Large slider jumps are accumulated and consumed in bounded
 * physics steps by the viewport frame loop; a backward/discontinuous seek resets
 * simulation history and replays from phase zero to the requested pose.
 */
export function setAnimationScrubPhase(
  sr: AnatomyViewportSceneRuntime,
  phase: number,
): void {
  const tau = Math.PI * 2;
  const wrapped = ((phase % tau) + tau) % tau;
  // After playback, the simulated phase is the correct continuity anchor even
  // though the manual-scrub cursor is intentionally cleared every play frame.
  const previousManual = sr.lastManualScrubPhase;
  const previous = previousManual ?? sr.runPhase;
  let delta = wrapped - previous;
  if (delta < -Math.PI) delta += tau;
  else if (delta > Math.PI) delta -= tau;

  const sameFrame = Math.abs(delta) <= 1e-4;
  const hasHistory = sr.muscleSimBuffers.hasPrevFrame &&
    (sr.simBuffers.hasPrevFrame || Boolean(sr.legacySimBuffers?.hasPrevFrame));
  const sequentialForward = delta > 1e-4 && delta < Math.PI &&
    (previousManual !== null || hasHistory);

  if (!sameFrame && !sequentialForward) {
    // A backward or discontinuous seek cannot reuse the previous inertial state.
    // Restart from the animation's phase-zero pose and replay to the requested
    // phase; jumping directly to the destination would produce no swing history.
    resetFatSimBuffers(sr.simBuffers);
    if (sr.legacySimBuffers) resetLegacyFatSimBuffers(sr.legacySimBuffers);
    resetMuscleSimBuffers(sr.muscleSimBuffers);
    void sr.gpuPipeline.then((pipe) => pipe?.resetStates());
    sr.manualScrubPhaseDelta = wrapped;
    sr.runPhase = 0;
  } else if (sequentialForward) {
    // Keep runPhase at the last simulated phase. The frame loop replays all
    // accumulated phase using the same effective timestep as the last playback.
    sr.manualScrubPhaseDelta += delta;
  }

  if (!sameFrame) {
    sr.manualScrubStepPending = true;
    sr.poseCheckSettleFrames = 0;
    sr.lastPoseCheckKey = '';
    sr.tissueSettling = true;
    sr.lastManualScrubPhase = wrapped;
    sr.pokePhase = sr.runPhase;
    sr.requestRender();
  }
}
