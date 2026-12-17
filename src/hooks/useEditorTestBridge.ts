import { useEffect, useRef } from 'react';
import {
  VALID_ANIMATION_IDS,
  getAnimationMeta,
  type AnimationId,
  type BodyWeightBreakdown,
  type CameraPreset,
  type EditMode,
  type FatSolverMode,
  type LayerVisibility,
  type NedoPhysicsSettings,
  type NedoUiStatus,
  type RunSettings,
  type SkinBranch,
  type StaticPoseId,
  type StaticPoseSettings,
} from '../anatomy';
import type { ViewportHandle } from '../components/viewportTypes';
import { ANATOMY_CAMERA_VIEWS } from './useVisualTestBridge';

export interface EditorUrlDefaults {
  bodyFat: number;
  fatRounding: number;
  muscleMass: number;
  skeletonScale: number;
  fatOpacity: number | null;
  skinOpacity: number | null;
  mode: EditMode;
  poseId: StaticPoseId;
  phase: number;
  armDeg: number;
  armRaiseLDeg: number;
  armRaiseRDeg: number;
  armForwardLDeg: number;
  armForwardRDeg: number;
  elbowFlexLDeg: number;
  elbowFlexRDeg: number;
  animationId: AnimationId;
  speed: number | null;
  playing: boolean;
  solver: FatSolverMode | null;
  greySkin: boolean;
  skinWireframe: boolean;
  camera: CameraPreset | null;
  region: string | null;
  target: [number, number, number] | null;
  radius: number | null;
  polarDeg: number | null;
  azimuthDeg: number | null;
  hiddenLayers: (keyof LayerVisibility)[];
}

const VALID_MODES = new Set<EditMode>([
  'preview',
  'swing',
  'armature',
  'muscle',
  'skin',
  'paint',
  'inspect',
  'poseCheck',
]);
const VALID_POSES = new Set<StaticPoseId>([
  'armUpBack',
  'legsDown',
  'armSweep',
  'manualArms',
  'strideLeft',
  'strideRight',
  'armReachBack',
  'legLiftAbduct',
  'customPhase',
]);
const VALID_CAMERAS = new Set<CameraPreset>(['front', 'threeQuarter', 'right', 'top']);
const VALID_SOLVERS = new Set<FatSolverMode>(['xpbd', 'legacy', 'nedo']);
const VALID_LAYERS = new Set<keyof LayerVisibility>(['skeleton', 'muscles', 'fascia', 'skin', 'fat']);

function parseVec3Param(raw: string | null): [number, number, number] | null {
  if (!raw) return null;
  const parts = raw.split(',').map((s) => parseFloat(s.trim()));
  if (parts.length !== 3 || parts.some((n) => !Number.isFinite(n))) return null;
  return [parts[0], parts[1], parts[2]];
}

export function parseEditorUrlDefaults(): EditorUrlDefaults {
  if (typeof window === 'undefined') {
    return {
      bodyFat: 0.10,
      fatRounding: 0.85,
      muscleMass: 0.10,
      skeletonScale: 1.0,
      fatOpacity: null,
      skinOpacity: null,
      mode: 'preview',
      poseId: 'armUpBack',
      phase: 0,
      armDeg: 90,
      armRaiseLDeg: 0,
      armRaiseRDeg: 0,
      armForwardLDeg: 0,
      armForwardRDeg: 0,
      elbowFlexLDeg: 0,
      elbowFlexRDeg: 0,
      animationId: 'run',
      speed: null,
      playing: true,
      solver: null,
      greySkin: false,
      skinWireframe: false,
      camera: null,
      region: null,
      target: null,
      radius: null,
      polarDeg: null,
      azimuthDeg: null,
      hiddenLayers: [],
    };
  }
  const q = new URLSearchParams(window.location.search);
  const num = (key: string, fallback: number, min: number, max: number) => {
    const raw = q.get(key);
    if (raw === null) return fallback;
    const v = parseFloat(raw);
    return Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
  };
  const optNum = (key: string, min: number, max: number) => {
    const raw = q.get(key);
    if (raw === null) return null;
    const v = parseFloat(raw);
    return Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : null;
  };
  const modeParam = q.get('mode') as EditMode | null;
  const solverParam = q.get('solver') as FatSolverMode | null;
  const poseParam = q.get('pose') as StaticPoseId | null;
  const animParam = q.get('animation') as AnimationId | null;
  const camParam = q.get('camera') as CameraPreset | null;
  const regionParam = q.get('region');
  const runParam = q.get('running');
  const hideParam = q.get('hide');
  const hiddenLayers = hideParam
    ? hideParam
        .split(',')
        .map((s) => s.trim() as keyof LayerVisibility)
        .filter((k) => VALID_LAYERS.has(k))
    : [];
  const skelScale =
    q.get('skeletonScale') !== null
      ? num('skeletonScale', 1.0, 0.80, 1.35)
      : num('skelScale', 1.0, 0.80, 1.35);
  return {
    bodyFat: num('fat', 0.10, 0, 2),
    fatRounding: num('fatRounding', 0.85, 0, 1),
    muscleMass: num('muscle', 0.10, 0, 2),
    skeletonScale: skelScale,
    fatOpacity: optNum('fatOpacity', 0, 1),
    skinOpacity: optNum('skinOpacity', 0.08, 1),
    mode: modeParam && VALID_MODES.has(modeParam) ? modeParam : 'preview',
    poseId: poseParam && VALID_POSES.has(poseParam) ? poseParam : 'armUpBack',
    phase: num('phase', 0, 0, Math.PI * 2),
    armDeg: num('armDeg', 90, 0, 180),
    armRaiseLDeg: num('armRaiseL', 0, 0, 180),
    armRaiseRDeg: num('armRaiseR', 0, 0, 180),
    armForwardLDeg: num('armForwardL', 0, -90, 90),
    armForwardRDeg: num('armForwardR', 0, -90, 90),
    elbowFlexLDeg: num('elbowFlexL', 0, 0, 140),
    elbowFlexRDeg: num('elbowFlexR', 0, 0, 140),
    animationId: animParam && VALID_ANIMATION_IDS.has(animParam) ? animParam : 'run',
    speed: optNum('speed', 0, 2.5),
    playing: runParam === null ? true : runParam === '1' || runParam === 'true',
    solver: solverParam && VALID_SOLVERS.has(solverParam) ? solverParam : null,
    greySkin: q.get('grey') === '1' || q.get('grey') === 'true',
    skinWireframe: q.get('wireframe') === '1' || q.get('wireframe') === 'true',
    camera: camParam && VALID_CAMERAS.has(camParam) ? camParam : null,
    region: regionParam && regionParam in ANATOMY_CAMERA_VIEWS ? regionParam : null,
    target: parseVec3Param(q.get('target')),
    radius: optNum('radius', 0.25, 5.5),
    polarDeg: optNum('polar', 8, 172),
    azimuthDeg: optNum('azimuth', -360, 360),
    hiddenLayers,
  };
}

export interface EditorBridgeApi {
  setParams: (opts: {
    bodyFat?: number;
    fatRounding?: number;
    muscleMass?: number;
    skeletonScale?: number;
    fatOpacity?: number;
    mode?: EditMode;
    poseId?: StaticPoseId;
    armDeg?: number;
    armRaiseLDeg?: number;
    armRaiseRDeg?: number;
    armForwardLDeg?: number;
    armForwardRDeg?: number;
    elbowFlexLDeg?: number;
    elbowFlexRDeg?: number;
    animationId?: AnimationId;
    speed?: number;
    running?: boolean;
    greySkin?: boolean;
    skinWireframe?: boolean;
    skinOpacity?: number;
    solver?: FatSolverMode;
    nedoPhysics?: Partial<NedoPhysicsSettings>;
    layers?: Partial<LayerVisibility>;
    camera?: CameraPreset;
    region?: string;
    target?: [number, number, number];
    radius?: number;
    polarDeg?: number;
    azimuthDeg?: number;
    inspectBoneId?: string;
    phase?: number;
  }) => void;
  setCameraView: (opts: {
    target?: [number, number, number];
    radius?: number;
    polarDeg?: number;
    azimuthDeg?: number;
  }) => void;
  setRegionView: (region: string) => void;
  selectSkinRing: (branchId: string, ringIdx: number) => void;
  updateSkinRadius: (branchId: string, ringIdx: number, nodeIdx: number, value: number) => void;
  rebuild: () => void;
  getState: () => {
    mode: EditMode;
    staticPose: StaticPoseSettings;
    runSettings: RunSettings;
    bodyFat: number;
    fatRounding: number;
    muscleMass: number;
    skeletonScale: number;
    fatOpacity: number;
    skinOpacity: number;
    layers: LayerVisibility;
    voxelCount: number;
    vertexCount: number;
    bodyWeight: BodyWeightBreakdown;
    skinBranches: { id: string; rings: number; totalNodes: number }[];
    solver: FatSolverMode;
    nedo: NedoUiStatus;
    nedoPhysics: NedoPhysicsSettings;
  };
}

export function useEditorTestBridge(params: {
  initialCamera: CameraPreset | null;
  initialView?: {
    animationId?: AnimationId;
    region: string | null;
    target: [number, number, number] | null;
    radius: number | null;
    polarDeg: number | null;
    azimuthDeg: number | null;
    phase?: number;
  };
  viewportRef: React.RefObject<ViewportHandle | null>;
  state: {
    mode: EditMode;
    staticPose: StaticPoseSettings;
    runSettings: RunSettings;
    bodyFat: number;
    fatRounding: number;
    muscleMass: number;
    skeletonScale: number;
    fatOpacity: number;
    skinOpacity: number;
    layers: LayerVisibility;
    voxelCount: number;
    vertexCount: number;
    bodyWeight: BodyWeightBreakdown;
    skinBranches: SkinBranch[];
    solver: FatSolverMode;
    nedo: NedoUiStatus;
    nedoPhysics: NedoPhysicsSettings;
  };
  handlers: {
    onSetSolver?: (solver: FatSolverMode) => void;
    onUpdateNedoPhysics?: (patch: Partial<NedoPhysicsSettings>) => void;
    onChangeBodyFat: (v: number) => void;
    onChangeFatRounding: (v: number) => void;
    onChangeMuscleMass: (v: number) => void;
    onChangeSkeletonScale: (v: number) => void;
    onChangeFatOpacity: (v: number) => void;
    onChangeMode: (m: EditMode) => void;
    onUpdateStaticPose: (patch: Partial<StaticPoseSettings>) => void;
    onUpdateRunSettings: (patch: Partial<RunSettings>) => void;
    onSyncAnimPhase?: (phase: number) => void;
    onSetRunning: (playing: boolean) => void;
    onSetGreySkin: (v: boolean) => void;
    onSetSkinWireframe: (v: boolean) => void;
    onSetSkinOpacity: (v: number) => void;
    onSetLayers: (patch: Partial<LayerVisibility>) => void;
    onSetInspectBoneId: (id: string) => void;
    onSelectSkinRing: (bId: string, rIdx: number) => void;
    onUpdateSkinRadius: (bId: string, rIdx: number, nIdx: number, val: number) => void;
    onRebuild: () => void;
  };
}): void {
  const latestRef = useRef(params);
  latestRef.current = params;

  useEffect(() => {
    const iv = params.initialView;
    const isAerial = iv?.animationId ? getAnimationMeta(iv.animationId).aerialFraming : false;
    const hasCustomView =
      iv &&
      (iv.region ||
        iv.target ||
        iv.radius !== null ||
        iv.polarDeg !== null ||
        iv.azimuthDeg !== null);
    if (params.initialCamera || hasCustomView || isAerial || (iv?.phase ?? 0) !== 0) {
      const id = window.setTimeout(() => {
        const vp = latestRef.current.viewportRef.current;
        if (iv?.phase && iv.phase > 0) {
          vp?.setRunPhase?.(iv.phase);
        }
        if (iv?.region && ANATOMY_CAMERA_VIEWS[iv.region]) {
          vp?.setCameraView?.(ANATOMY_CAMERA_VIEWS[iv.region]);
        } else if (hasCustomView && iv) {
          vp?.setCameraView?.({
            target: iv.target ?? (isAerial ? [0, 1.38, 0] : [0, 0.80, 0]),
            radius: iv.radius ?? (isAerial ? 4.55 : 2.35),
            polarDeg: iv.polarDeg ?? 86,
            azimuthDeg: iv.azimuthDeg ?? 0,
          });
        } else if (params.initialCamera) {
          vp?.setCameraPreset(params.initialCamera);
        } else if (isAerial) {
          vp?.setCameraView?.({
            target: [0, 1.38, 0],
            radius: 4.55,
            polarDeg: 86,
            azimuthDeg: 22,
          });
        }
      }, 60);
      return () => window.clearTimeout(id);
    }
  }, [params.initialCamera, params.initialView]);

  useEffect(() => {
    const api: EditorBridgeApi = {
      setParams: (opts) => {
        const cur = latestRef.current;
        if (opts.mode !== undefined) cur.handlers.onChangeMode(opts.mode);
        if (
          opts.poseId !== undefined ||
          opts.phase !== undefined ||
          opts.armDeg !== undefined ||
          opts.armRaiseLDeg !== undefined ||
          opts.armRaiseRDeg !== undefined ||
          opts.armForwardLDeg !== undefined ||
          opts.armForwardRDeg !== undefined ||
          opts.elbowFlexLDeg !== undefined ||
          opts.elbowFlexRDeg !== undefined
        ) {
          cur.handlers.onUpdateStaticPose({
            ...(opts.poseId !== undefined ? { poseId: opts.poseId } : {}),
            ...(opts.phase !== undefined ? { phase: opts.phase } : {}),
            ...(opts.armDeg !== undefined ? { armDeg: opts.armDeg } : {}),
            ...(opts.armRaiseLDeg !== undefined ? { armRaiseLDeg: opts.armRaiseLDeg } : {}),
            ...(opts.armRaiseRDeg !== undefined ? { armRaiseRDeg: opts.armRaiseRDeg } : {}),
            ...(opts.armForwardLDeg !== undefined ? { armForwardLDeg: opts.armForwardLDeg } : {}),
            ...(opts.armForwardRDeg !== undefined ? { armForwardRDeg: opts.armForwardRDeg } : {}),
            ...(opts.elbowFlexLDeg !== undefined ? { elbowFlexLDeg: opts.elbowFlexLDeg } : {}),
            ...(opts.elbowFlexRDeg !== undefined ? { elbowFlexRDeg: opts.elbowFlexRDeg } : {}),
          });
        }
        if (opts.bodyFat !== undefined) cur.handlers.onChangeBodyFat(opts.bodyFat);
        if (opts.fatRounding !== undefined) cur.handlers.onChangeFatRounding(opts.fatRounding);
        if (opts.muscleMass !== undefined) cur.handlers.onChangeMuscleMass(opts.muscleMass);
        if (opts.skeletonScale !== undefined) cur.handlers.onChangeSkeletonScale(opts.skeletonScale);
        if (opts.fatOpacity !== undefined) cur.handlers.onChangeFatOpacity(opts.fatOpacity);
        if (opts.animationId !== undefined || opts.speed !== undefined) {
          cur.handlers.onUpdateRunSettings({
            ...(opts.animationId !== undefined ? { animationId: opts.animationId } : {}),
            ...(opts.speed !== undefined ? { speed: opts.speed } : {}),
          });
        }
        if (opts.running !== undefined) cur.handlers.onSetRunning(opts.running);
        if (opts.solver !== undefined) cur.handlers.onSetSolver?.(opts.solver);
        if (opts.nedoPhysics !== undefined) cur.handlers.onUpdateNedoPhysics?.(opts.nedoPhysics);
        if (opts.greySkin !== undefined) cur.handlers.onSetGreySkin(opts.greySkin);
        if (opts.skinWireframe !== undefined) cur.handlers.onSetSkinWireframe(opts.skinWireframe);
        if (opts.skinOpacity !== undefined) cur.handlers.onSetSkinOpacity(opts.skinOpacity);
        if (opts.layers !== undefined) cur.handlers.onSetLayers(opts.layers);
        if (opts.inspectBoneId !== undefined) cur.handlers.onSetInspectBoneId(opts.inspectBoneId);
        if (opts.region !== undefined && ANATOMY_CAMERA_VIEWS[opts.region]) {
          cur.viewportRef.current?.setCameraView?.(ANATOMY_CAMERA_VIEWS[opts.region]);
        } else if (
          opts.target !== undefined ||
          opts.radius !== undefined ||
          opts.polarDeg !== undefined ||
          opts.azimuthDeg !== undefined
        ) {
          cur.viewportRef.current?.setCameraView?.({
            target: opts.target,
            radius: opts.radius,
            polarDeg: opts.polarDeg,
            azimuthDeg: opts.azimuthDeg,
          });
        } else if (opts.camera !== undefined) {
          cur.viewportRef.current?.setCameraPreset(opts.camera);
        }
        if (opts.phase !== undefined) {
          cur.handlers.onSyncAnimPhase?.(opts.phase);
          cur.viewportRef.current?.setRunPhase?.(opts.phase);
        }
      },
      setCameraView: (opts) => latestRef.current.viewportRef.current?.setCameraView?.(opts),
      setRegionView: (region) => {
        const cfg = ANATOMY_CAMERA_VIEWS[region];
        if (cfg) latestRef.current.viewportRef.current?.setCameraView?.(cfg);
      },
      selectSkinRing: (branchId, ringIdx) => {
        latestRef.current.handlers.onSelectSkinRing(branchId, ringIdx);
      },
      updateSkinRadius: (branchId, ringIdx, nodeIdx, value) => {
        latestRef.current.handlers.onUpdateSkinRadius(branchId, ringIdx, nodeIdx, value);
      },
      rebuild: () => {
        latestRef.current.handlers.onRebuild();
      },
      getState: () => {
        const s = latestRef.current.state;
        return {
          mode: s.mode,
          staticPose: s.staticPose,
          runSettings: s.runSettings,
          bodyFat: s.bodyFat,
          fatRounding: s.fatRounding,
          muscleMass: s.muscleMass,
          skeletonScale: s.skeletonScale,
          fatOpacity: s.fatOpacity,
          skinOpacity: s.skinOpacity,
          layers: s.layers,
          voxelCount: s.voxelCount,
          vertexCount: s.vertexCount,
          bodyWeight: s.bodyWeight,
          skinBranches: s.skinBranches.map((b) => ({
            id: b.id,
            rings: b.rings.length,
            totalNodes: b.rings.reduce((sum, r) => sum + 4 + (r.diagRadii ? 4 : 0), 0),
          })),
          solver: s.solver,
          nedo: s.nedo,
          nedoPhysics: s.nedoPhysics,
        };
      },
    };
    (window as unknown as { __somaEditor?: EditorBridgeApi }).__somaEditor = api;
    return () => {
      delete (window as unknown as { __somaEditor?: EditorBridgeApi }).__somaEditor;
    };
  }, []);
}
