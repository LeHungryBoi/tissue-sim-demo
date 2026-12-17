/*
 * Purpose: P1-5 视口步进——把 NeDO 软体接入现有单帧主循环，同时保持 XPBD 为默认与回退路径。
 * Inputs: runtime、当前帧 pose（boneSkinMatrices）、帧 props（voxels/backend/guard/status）、dt、simActive。
 * Outputs: 写回 FatSimBuffers.voxelDisp/skinDisp/voxelWorldPos，上报 NeDO 步进耗时与诊断，返回本帧最大位移。
 * 调用顺序：锚点阶段 → 消费上一帧回读 → syncNedoPins → advance → scheduleReadback → onNedoFrame。
 * 注意：本文件不渲染、不重建 Three.js 几何；皮肤仍由 CPU `deformSkinMesh` 消费 `skinDisp`。
 */
import {
  applySkinPullForces,
  computeFatAnchorStage,
  createNedoSoftLayer,
  DEFAULT_SKIN_PULL_LIMIT_N,
  disposeNedoSoftLayer,
  NEDO_SOLVER_ENABLED,
  resolveFatSwingTuning,
  scheduleNedoReadback,
  syncNedoPins,
  writeNedoVoxelDisp,
  type FatSimBuffers,
  type NedoBackend,
  type NedoSoftLayer,
} from '../anatomy';
import type { AnatomyViewportSceneRuntime } from '../components/viewportRuntimeTypes';
import type { Viewport3DProps } from '../components/viewportTypes';

export interface NedoSoftStageContext {
  sr: AnatomyViewportSceneRuntime;
  pose: { boneSkinMatrices: Float32Array };
  /** 帧循环已解析的 props 快照；NeDO 选择/后端/守卫都从这里读取。 */
  props: Viewport3DProps;
  dt: number;
  simActive: boolean;
}

/** 无新回读时返回一个大于 settle 阈值的值，避免切换后立即停帧。 */
const PENDING_DISPLACEMENT = 0.001;

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/**
 * 仅当用户选择 NeDO、能力探测通过、桥已就绪且未被预算守卫降级时才驱动皮肤。
 * 其余情况（未支持 / 世界创建中 / trip 后 shadow）继续走 XPBD，保证画面不中断。
 */
export function isNedoSoftStepActive(props: Viewport3DProps): boolean {
  return (
    NEDO_SOLVER_ENABLED &&
    props.fatSolver === 'nedo' &&
    props.nedoStatus?.supported === true &&
    Boolean(props.nedoBackend) &&
    !props.nedoBackend?.isDisposed &&
    !props.nedoStatus?.lastError
  );
}

function clearLayer(sr: AnatomyViewportSceneRuntime): void {
  if (sr.nedoLayer) {
    disposeNedoSoftLayer(sr.nedoLayer);
    sr.nedoLayer = null;
  }
  sr.nedoLayerBackend = null;
  sr.nedoLayerSimGeneration = -1;
  sr.nedoLayerVoxelCount = -1;
  sr.nedoLayerError = null;
}

/** Drop the layer without touching the bridge; used on solver switch/trip and scene teardown. */
export function releaseNedoSoftLayer(sr: AnatomyViewportSceneRuntime): void {
  clearLayer(sr);
}

function ensureLayer(
  sr: AnatomyViewportSceneRuntime,
  props: Viewport3DProps,
  backend: NedoBackend,
): NedoSoftLayer | null {
  const sameInputs =
    sr.nedoLayerBackend === backend &&
    sr.nedoLayerSimGeneration === sr.simGeneration &&
    sr.nedoLayerVoxelCount === props.voxels.length;

  if (sameInputs) {
    if (sr.nedoLayer) return sr.nedoLayer;
    // A rejected mesh is latched until voxels/backend change; do not retry every frame.
    if (sr.nedoLayerError) return null;
  } else {
    clearLayer(sr);
  }

  sr.nedoLayerBackend = backend;
  sr.nedoLayerSimGeneration = sr.simGeneration;
  sr.nedoLayerVoxelCount = props.voxels.length;

  try {
    const layer = createNedoSoftLayer({
      backend,
      sim: sr.simBuffers,
      voxels: props.voxels,
      fatPhysics: props.fatPhysics,
    });
    sr.nedoLayer = layer;
    sr.nedoLayerError = null;

    // NeDO starts from its own rest state; discard any XPBD/shadow history so the
    // first readback cannot inherit a stale displacement.
    sr.simBuffers.voxelDisp.fill(0);
    sr.simBuffers.skinDisp.fill(0);
    sr.simBuffers.voxelVel.fill(0);
    sr.simBuffers.hasPrevFrame = false;
    sr.simBuffers.stepCounter = 0;
    return layer;
  } catch (error) {
    sr.nedoLayerError = error instanceof Error ? error.message : String(error);
    console.error('NeDO soft layer creation failed; falling back to XPBD shadow.', error);
    return null;
  }
}

/**
 * Step the NeDO soft body for one rendered frame.
 * Returns the max soft-body displacement (m) so the caller can keep `tissueSettling`
 * alive exactly like the XPBD path does. Returns 0 when NeDO is not active.
 */
export function stepNedoSoftStage(ctx: NedoSoftStageContext): number {
  const { sr, props, pose, dt, simActive } = ctx;

  if (!isNedoSoftStepActive(props)) {
    clearLayer(sr);
    return 0;
  }

  const backend = props.nedoBackend;
  if (!backend || backend.isDisposed) {
    clearLayer(sr);
    return 0;
  }

  const sim: FatSimBuffers = sr.simBuffers;
  const started = nowMs();

  // 1) Shared bone → muscle → fat anchor stage (identical to the XPBD JS path).
  //    Run it before layer creation so a new NeDO body starts in the current pose,
  //    and force a zero velocity history whenever a fresh layer will be created.
  const willCreateLayer = !(
    sr.nedoLayer &&
    sr.nedoLayerBackend === backend &&
    sr.nedoLayerSimGeneration === sr.simGeneration &&
    sr.nedoLayerVoxelCount === props.voxels.length
  );
  computeFatAnchorStage(
    sim,
    props.voxels,
    pose.boneSkinMatrices,
    sr.muscleSimBuffers,
    dt,
    !simActive || !sim.hasPrevFrame || willCreateLayer,
    resolveFatSwingTuning(props.fatPhysics),
  );

  const layer = ensureLayer(sr, props, backend);
  if (!layer) {
    sim.skinDisp.set(sim.muscleOffset);
    sim.voxelWorldPos.set(sim.anchorWorldPos);
    return 0;
  }

  // 2) Consume the snapshot submitted last frame. It is still aligned to the
  //    previous `anchorAtSubmit`, before we overwrite it below.
  const produced = writeNedoVoxelDisp(layer, sim);
  sim.hasPrevFrame = true;
  sim.stepCounter += 1;

  // 3) Pins must target pure anchors, not the previous NeDO world positions.
  sim.voxelWorldPos.set(sim.anchorWorldPos);
  syncNedoPins(layer, sim);

  // 3b) P1-6: clamped dermal skin traction (anchor tether is handled by NeDO springs).
  applySkinPullForces(layer, sim, DEFAULT_SKIN_PULL_LIMIT_N, { fatPhysics: props.fatPhysics });

  // 4) One batched advance + one readback in flight for the next frame.
  //    Only schedule when at least one substep actually ran: on a 0-substep frame the GPU
  //    state is unchanged, so stamping it with the new anchors would make the next
  //    displacement include one frame of anchor motion.
  const substeps = backend.advance(dt);
  if (substeps > 0) scheduleNedoReadback(layer);

  // 5) Rebase the latest displacement onto this frame's anchors so the CPU skin
  //    pass and the fat voxel renderer see a coherent world position.
  const disp = sim.voxelDisp;
  const muscleOffset = sim.muscleOffset;
  const anchorWorldPos = sim.anchorWorldPos;
  const voxelWorldPos = sim.voxelWorldPos;
  const skinDisp = sim.skinDisp;
  let maxDispSq = 0;

  for (let v = 0; v < sim.voxelCount; v++) {
    const i3 = v * 3;
    const dx = disp[i3];
    const dy = disp[i3 + 1];
    const dz = disp[i3 + 2];

    skinDisp[i3] = dx + muscleOffset[i3];
    skinDisp[i3 + 1] = dy + muscleOffset[i3 + 1];
    skinDisp[i3 + 2] = dz + muscleOffset[i3 + 2];

    voxelWorldPos[i3] = anchorWorldPos[i3] + dx;
    voxelWorldPos[i3 + 1] = anchorWorldPos[i3 + 1] + dy;
    voxelWorldPos[i3 + 2] = anchorWorldPos[i3 + 2] + dz;

    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > maxDispSq) maxDispSq = d2;
  }

  const elapsed = nowMs() - started;
  sr.nedoLastStepMs = elapsed;
  const maxDisp = Math.sqrt(maxDispSq);

  const diagnostics = backend.diagnostics();
  props.onNedoFrame?.(elapsed, {
    nanDetected: diagnostics?.nanDetected ?? false,
    maxSpeed: diagnostics?.maxSpeed ?? 0,
    invertedTetCount: diagnostics?.invertedTetCount ?? 0,
    readbackReady: produced,
    maxDispM: maxDisp,
  });

  return produced ? maxDisp : PENDING_DISPLACEMENT;
}
