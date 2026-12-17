/*
 * Purpose: Per-frame viewport bridge between the CPU fat anchor stage and the NeDO WebGPU fat cage.
 * Inputs: AnatomyViewportSceneRuntime, posed skeleton, fat voxels, viewport props, simulation dt.
 * Outputs: Writes FatSimBuffers.voxelDisp/skinDisp/voxelWorldPos via the cage coupling, reports telemetry.
 * To change NeDO stepping/readback, edit nedoFatBackend.ts; to change skin deformation, edit viewportFrameStep.ts.
 */
import {
  applyFatCageDisplacement,
  buildFatTetCage,
  computeFatAnchorStage,
  computeFatCageAnchors,
  resolveFatSwingTuning,
  resolveNedoPhysics,
  syncFatVoxelStiffness,
  type FatTetCage,
  type FatVoxel,
} from '../anatomy';
import type { AnatomyViewportSceneRuntime } from '../components/viewportRuntimeTypes';
import type { NedoFrameTelemetry, Viewport3DProps } from '../components/viewportTypes';
import type { NedoFatBackend } from './nedoFatBackend';

export interface NedoViewportLayer {
  backend: NedoFatBackend;
  cage: FatTetCage;
  simGeneration: number;
  voxelCount: number;
  voxelsRef: FatVoxel[];
  pitch: number;
  cageAnchors: Float32Array;
  readbackReady: boolean;
  /** Dev-only: what caused the most recent cage/body rebuild (null for the first build). */
  rebuildCause: string;
}

export interface StepNedoSoftStageOptions {
  sr: AnatomyViewportSceneRuntime;
  pose: { boneSkinMatrices: Float32Array };
  props: Viewport3DProps;
  dt: number;
  /** True while the animation/coupling is being actively driven (same meaning as XPBD `running`). */
  running: boolean;
}

/** NeDO drives the skin only when selected, supported, and backed by a live untripped backend. */
export function isNedoSoftStepActive(props: Viewport3DProps): boolean {
  const backend = props.nedoBackend;
  return (
    props.fatSolver === 'nedo' &&
    props.nedoStatus?.supported === true &&
    Boolean(backend) &&
    !backend?.isDisposed &&
    !backend?.isTripped
  );
}

export function releaseNedoSoftLayer(sr: AnatomyViewportSceneRuntime): void {
  sr.nedoLayer = null;
}

/**
 * Shared anchor stage + NeDO cage step for one rendered frame.
 * Returns the max voxel displacement magnitude written into `sim.voxelDisp` (meters).
 */
export function stepNedoSoftStage({
  sr,
  pose,
  props,
  dt,
  running,
}: StepNedoSoftStageOptions): number {
  const backend = props.nedoBackend;
  if (!isNedoSoftStepActive(props) || !backend) return 0;
  // Live UI tuning: material/spring updates apply in place (no World/body rebuild) and are
  // no-ops when unchanged, so rebuilds below and later configureBody calls use current values.
  backend.setPhysics(resolveNedoPhysics(props.nedoPhysics));
  const sim = sr.simBuffers;
  const voxels = props.voxels;
  if (voxels.length === 0 || voxels.length !== sim.voxelCount) return 0;

  if (sr.voxelStiffnessDirty) {
    syncFatVoxelStiffness(sim, voxels);
    sr.voxelStiffnessDirty = false;
  }
  const simWasReset = !sim.hasPrevFrame;
  const resetMotion = simWasReset || !running;
  const tuning = resolveFatSwingTuning(props.fatPhysics);
  computeFatAnchorStage(
    sim,
    voxels,
    pose.boneSkinMatrices,
    sr.muscleSimBuffers,
    dt,
    resetMotion,
    tuning,
  );

  const existing = sr.nedoLayer;
  const staleReason = !existing
    ? 'no-layer'
    : existing.backend !== backend
      ? 'backend'
      : existing.simGeneration !== sr.simGeneration
        ? 'sim-generation'
        : existing.voxelCount !== voxels.length
          ? 'voxel-count'
          : existing.voxelsRef !== voxels
            ? 'voxels'
            : existing.pitch !== props.voxelPitch
              ? 'pitch'
              : null;
  const stale = staleReason !== null;
  let activeLayer: NedoViewportLayer;
  if (stale) {
    const devCageOverrides = import.meta.env.DEV
      ? ((window as unknown as { __nedoOverrides?: { stride?: number; pinFraction?: number } })
          .__nedoOverrides ?? {})
      : {};
    const cage = buildFatTetCage(voxels, props.bones, {
      pitch: props.voxelPitch,
      stride: devCageOverrides.stride,
      pinFraction: devCageOverrides.pinFraction,
    });
    if (cage.vertexCount === 0 || cage.tetCount === 0) return 0;
    const cageAnchors = new Float32Array(cage.vertexCount * 3);
    computeFatCageAnchors(cage, pose.boneSkinMatrices, cageAnchors);
    backend.configureBody(cage, cageAnchors);
    activeLayer = {
      backend,
      cage,
      simGeneration: sr.simGeneration,
      voxelCount: voxels.length,
      voxelsRef: voxels,
      pitch: props.voxelPitch,
      cageAnchors,
      readbackReady: false,
      rebuildCause: `stale:${staleReason}`,
    };
    sr.nedoLayer = activeLayer;
    sr.tissueSettling = true;
  } else {
    const layer = existing as NedoViewportLayer;
    computeFatCageAnchors(layer.cage, pose.boneSkinMatrices, layer.cageAnchors);
    if (simWasReset) {
      // Solver history was reset (animation switch / pose reseat): re-rest the cage at the current pose.
      backend.configureBody(layer.cage, layer.cageAnchors);
      layer.readbackReady = false;
      layer.rebuildCause = 'pose-reset';
      sr.tissueSettling = true;
    }
    activeLayer = layer;
  }

  const result = backend.step(activeLayer.cageAnchors, dt, pose.boneSkinMatrices);
  if (result.appliedReadback) activeLayer.readbackReady = true;
  const maxDisp = applyFatCageDisplacement(
    activeLayer.cage,
    backend.getCageDisplacement(),
    sim,
  );
  if (import.meta.env.DEV) {
    const w = window as unknown as {
      __nedoDebug?: unknown;
      __nedoDebugLog?: unknown[];
      __nedoPrevAnchors?: Float32Array;
      __nedoPrevDisp?: Float32Array;
      __nedoPrevDispCage?: unknown;
      __nedoLastRebuildCount?: number;
      __nedoLastRebuildCause?: string;
    };
    const anchors = activeLayer.cageAnchors;
    let prev = w.__nedoPrevAnchors;
    if (!prev || prev.length !== anchors.length) {
      prev = new Float32Array(anchors);
      w.__nedoPrevAnchors = prev;
    }
    let maxAnchorStep = 0;
    for (let i = 0; i < anchors.length; i += 3) {
      const dx = anchors[i] - prev[i];
      const dy = anchors[i + 1] - prev[i + 1];
      const dz = anchors[i + 2] - prev[i + 2];
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > maxAnchorStep) maxAnchorStep = d;
    }
    prev.set(anchors);
    const disp = backend.getCageDisplacement();
    let maxCageDisp = 0;
    let maxDispDelta = 0;
    let nonFiniteDisp = false;
    let prevDisp = w.__nedoPrevDisp;
    if (
      !prevDisp ||
      prevDisp.length !== disp.length ||
      w.__nedoPrevDispCage !== activeLayer.cage
    ) {
      prevDisp = new Float32Array(disp);
      w.__nedoPrevDisp = prevDisp;
      w.__nedoPrevDispCage = activeLayer.cage;
    }
    for (let i = 0; i < disp.length; i += 3) {
      const x = disp[i];
      const y = disp[i + 1];
      const z = disp[i + 2];
      const d = Math.hypot(x, y, z);
      if (!Number.isFinite(d)) nonFiniteDisp = true;
      if (d > maxCageDisp) maxCageDisp = d;
      if (result.appliedReadback) {
        const ddx = x - prevDisp[i];
        const ddy = y - prevDisp[i + 1];
        const ddz = z - prevDisp[i + 2];
        const dd = Math.hypot(ddx, ddy, ddz);
        if (!Number.isFinite(dd)) nonFiniteDisp = true;
        if (dd > maxDispDelta) maxDispDelta = dd;
      }
    }
    if (result.appliedReadback) prevDisp.set(disp);
    const info = backend.getInfo();
    if (w.__nedoLastRebuildCount !== info.rebuildCount) {
      w.__nedoLastRebuildCount = info.rebuildCount;
      w.__nedoLastRebuildCause = activeLayer.rebuildCause;
    }
    const stats = ((w as unknown as { __nedoStats?: { frames: number; applied: number; intervals: number[]; lastApplied: number } }).__nedoStats ??= {
      frames: 0,
      applied: 0,
      intervals: [],
      lastApplied: 0,
    });
    stats.frames++;
    if (result.appliedReadback) {
      const nowMs = performance.now();
      if (stats.lastApplied > 0) {
        stats.intervals.push(+(nowMs - stats.lastApplied).toFixed(1));
        if (stats.intervals.length > 120) stats.intervals.shift();
      }
      stats.lastApplied = nowMs;
      stats.applied++;
    }
    const log = (w.__nedoDebugLog ??= []);
    log.push({
      t: Math.round(performance.now()),
      phase: +sr.runPhase.toFixed(3),
      substeps: result.substeps,
      applied: result.appliedReadback,
      reinit: result.reinitialized,
      rb: info.rebuildCount,
      maxAnchorStep: +maxAnchorStep.toFixed(4),
      maxDisp: +maxCageDisp.toFixed(4),
      maxVoxDisp: +maxDisp.toFixed(4),
      maxDispDelta: +maxDispDelta.toFixed(5),
      nonFiniteDisp,
      rebuildCause: w.__nedoLastRebuildCause ?? null,
      tripped: backend.isTripped,
      pending: backend.hasPendingReadback,
    });
    if (log.length > 1200) log.shift();
    w.__nedoDebug = {
      cage: activeLayer.cage,
      anchors,
      disp,
      maxCageDisp,
      maxVoxelDisp: maxDisp,
      skinPos: sr.skinPosBuffer,
      skinDisp: sim.skinDisp,
      backend,
      phase: sr.runPhase,
    };
  }
  const telemetry: NedoFrameTelemetry = {
    cpuMs: result.cpuMs,
    substeps: result.substeps,
    readbackReady: activeLayer.readbackReady,
    maxDispM: maxDisp,
  };
  props.onNedoFrame?.(telemetry);
  return maxDisp;
}
