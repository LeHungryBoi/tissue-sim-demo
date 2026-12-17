import { useEffect, useRef } from 'react';
import { clamp, type BodyWeightBreakdown, type CameraPreset, type MuscleDef, type NedoUiStatus } from '../anatomy';
import { probeNedoCapability } from '../scene';
import type { Viewport3DHandle } from '../components/Viewport3D';

export const VALID_VISUAL_VIEWS = new Set([
  'skin',
  'cage',
  'muscles',
  'anatomy',
  'fascia',
  'skeleton',
  'combined',
]);
const VALID_CAMERAS = new Set<CameraPreset>(['front', 'threeQuarter', 'right', 'top']);
export const VISUAL_GAIT_FRAMES = 60;

export const ANATOMY_CAMERA_VIEWS: Record<
  string,
  { target: [number, number, number]; radius: number; polarDeg: number; azimuthDeg: number }
> = {
  fullFront: { target: [0, 0.80, 0], radius: 2.35, polarDeg: 86, azimuthDeg: 0 },
  fullBack: { target: [0, 0.80, 0], radius: 2.35, polarDeg: 86, azimuthDeg: 180 },
  fullLeft: { target: [0, 0.80, 0], radius: 2.35, polarDeg: 86, azimuthDeg: 90 },
  fullRight: { target: [0, 0.80, 0], radius: 2.35, polarDeg: 86, azimuthDeg: -90 },
  torsoFront: { target: [0, 1.18, 0.02], radius: 1.05, polarDeg: 84, azimuthDeg: 14 },
  chestFront: { target: [0, 1.24, 0.08], radius: 0.68, polarDeg: 82, azimuthDeg: 18 },
  torsoBack: { target: [0, 1.18, -0.04], radius: 1.05, polarDeg: 84, azimuthDeg: 166 },
  bellyFront: { target: [0, 0.98, 0.08], radius: 0.92, polarDeg: 86, azimuthDeg: 14 },
  bellySide: { target: [0, 0.98, 0.04], radius: 1.10, polarDeg: 88, azimuthDeg: 88 },
  shoulderAxilla: { target: [0.18, 1.30, -0.02], radius: 0.68, polarDeg: 94, azimuthDeg: 54 },
  armShoulderL: { target: [0.24, 1.34, 0.0], radius: 0.85, polarDeg: 86, azimuthDeg: 22 },
  armOverheadL: { target: [0.16, 1.44, 0.0], radius: 1.15, polarDeg: 84, azimuthDeg: 22 },
  armLeft: { target: [0.42, 1.12, -0.01], radius: 0.80, polarDeg: 85, azimuthDeg: 46 },
  pelvisFront: { target: [0, 0.82, 0.01], radius: 1.02, polarDeg: 85, azimuthDeg: 16 },
  pelvisBack: { target: [0, 0.82, -0.04], radius: 1.02, polarDeg: 85, azimuthDeg: 164 },
  legsFront: { target: [0, 0.48, 0], radius: 1.28, polarDeg: 86, azimuthDeg: 10 },
  legsBack: { target: [0, 0.48, -0.02], radius: 1.28, polarDeg: 86, azimuthDeg: 170 },
  kneeLeft: { target: [0.377, 0.585, -0.012], radius: 0.32, polarDeg: 82, azimuthDeg: 36 },
  calfLeft: { target: [0.51, 0.45, -0.018], radius: 0.72, polarDeg: 86, azimuthDeg: 64 },
};

function parseVec3Param(raw: string | null): [number, number, number] | null {
  if (!raw) return null;
  const parts = raw.split(',').map((s) => parseFloat(s.trim()));
  if (parts.length !== 3 || parts.some((n) => !Number.isFinite(n))) return null;
  return [parts[0], parts[1], parts[2]];
}

export function parseVisualParams() {
  if (typeof window === 'undefined') {
    return {
      fat: 0.10, fatRounding: 0.85, muscle: 0.10, skeletonScale: 1.0, quality: 'standard', relief: true, smoothing: 10,
      bump: 0.0004, grey: false, wireframe: false, view: 'skin', phase: 0.4,
      pose: false, camera: null as CameraPreset | null,
      opacity: null as number | null, fatVoxels: false, fatOpacity: 0.85,
      region: null as string | null,
      target: null as [number, number, number] | null,
      radius: null as number | null,
      polarDeg: null as number | null,
      azimuthDeg: null as number | null,
    };
  }
  const q = new URLSearchParams(window.location.search);
  const num = (key: string, def: number, min: number, max: number) => {
    const raw = q.get(key);
    if (raw === null) return def;
    const v = parseFloat(raw);
    return Number.isFinite(v) ? clamp(v, min, max) : def;
  };
  const optNum = (key: string, min: number, max: number) => {
    const raw = q.get(key);
    if (raw === null) return null;
    const v = parseFloat(raw);
    return Number.isFinite(v) ? clamp(v, min, max) : null;
  };
  const viewRaw = q.get('view');
  const camRaw = q.get('camera') as CameraPreset | null;
  const relRaw = q.get('relief');
  const frameRaw = optNum('frame', 0, VISUAL_GAIT_FRAMES - 1);
  const phase = frameRaw !== null ? (frameRaw / VISUAL_GAIT_FRAMES) * Math.PI * 2 : num('phase', 0.4, 0, 6.283);
  const regionRaw = q.get('region');
  const skeletonScale =
    q.get('skeletonScale') !== null
      ? num('skeletonScale', 1.0, 0.75, 1.35)
      : num('skelScale', 1.0, 0.75, 1.35);
  return {
    fat: num('fat', 0.10, 0, 2),
    fatRounding: num('fatRounding', 0.85, 0, 1),
    muscle: num('muscle', 0.10, 0, 2),
    skeletonScale,
    quality: q.get('quality') === 'dense' ? 'dense' : 'standard',
    relief: relRaw === null ? true : relRaw !== '0' && relRaw !== 'false',
    smoothing: Math.round(num('smoothing', 10, 0, 16)),
    bump: num('bump', 0.0004, 0, 0.004),
    grey: q.get('grey') === '1' || q.get('grey') === 'true',
    wireframe: q.get('wireframe') === '1' || q.get('wireframe') === 'true',
    view: viewRaw && VALID_VISUAL_VIEWS.has(viewRaw) ? viewRaw : 'skin',
    phase,
    pose: q.get('pose') === '1' || q.get('pose') === 'true' || frameRaw !== null,
    camera: camRaw && VALID_CAMERAS.has(camRaw) ? camRaw : null,
    opacity: q.get('opacity') !== null ? num('opacity', 1, 0, 1) : null,
    fatVoxels: q.get('fatVoxels') === '1' || q.get('fatVoxels') === 'true',
    fatOpacity: num('fatOpacity', 0.85, 0, 1),
    region: regionRaw && regionRaw in ANATOMY_CAMERA_VIEWS ? regionRaw : null,
    target: parseVec3Param(q.get('target')),
    radius: optNum('radius', 0.25, 5.5),
    polarDeg: optNum('polar', 8, 172),
    azimuthDeg: optNum('azimuth', -360, 360),
  };
}

export interface VisualBridgeApi {
  setParams: (opts: {
    bodyFat?: number;
    fat?: number;
    fatRounding?: number;
    muscleMass?: number;
    muscle?: number;
    skeletonScale?: number;
    view?: string;
    camera?: CameraPreset;
    region?: string;
    target?: [number, number, number];
    radius?: number;
    polarDeg?: number;
    azimuthDeg?: number;
    pose?: boolean;
    phase?: number;
    frame?: number;
    greySkin?: boolean;
    wireframe?: boolean;
    quality?: string;
    muscleRelief?: boolean;
    smoothing?: number;
    bump?: number;
    opacity?: number | null;
    fatVoxels?: boolean;
    fatOpacity?: number;
    selectedMuscleId?: string;
  }) => void;
  setCamera: (preset: CameraPreset) => void;
  setCameraView: (opts: {
    target?: [number, number, number];
    radius?: number;
    polarDeg?: number;
    azimuthDeg?: number;
  }) => void;
  setRegionView: (region: string) => void;
  setFrame: (frame: number) => void;
  listMuscles: () => Array<{
    id: string;
    name: string;
    group: string;
    region: string | undefined;
    boneId: string;
    distalBoneId: string | undefined;
  }>;
  getStats: () => {
    bodyFat: number;
    fatRounding: number;
    muscleMass: number;
    skeletonScale: number;
    fatOpacity: number;
    view: string;
    pose: boolean;
    phase: number;
    frame: number;
    muscleCount: number;
    vertices: number;
    triangles: number;
    voxels: number;
    bodyWeight: BodyWeightBreakdown;
    status: string;
    solver: 'xpbd';
    nedo: NedoUiStatus;
  };
}

export function useVisualTestBridge(params: {
  initial: ReturnType<typeof parseVisualParams>;
  viewport: React.RefObject<Viewport3DHandle | null>;
  state: {
    bodyFat: number;
    fatRounding: number;
    muscleMass: number;
    skeletonScale: number;
    fatOpacity: number;
    view: string;
    pose: boolean;
    phase: number;
    quality: string;
    muscleRelief: boolean;
    smoothing: number;
    bump: number;
    muscles: MuscleDef[];
    vertices: number;
    triangles: number;
    voxels: number;
    bodyWeight: BodyWeightBreakdown;
    status: string;
  };
  actions: {
    onRebuildWith: (
      fat: number,
      mus: number,
      skel: number,
      qual: string,
      smooth: number,
      rel: boolean,
      rounding?: number,
    ) => void;
    setBodyFat: (v: number) => void;
    setFatRounding: (v: number) => void;
    setMuscleMass: (v: number) => void;
    setSkeletonScale: (v: number) => void;
    setQuality: (v: string) => void;
    setMuscleRelief: (v: boolean) => void;
    setSmoothing: (v: number) => void;
    setView: (v: string) => void;
    setGreySkin: (v: boolean) => void;
    setWireframe: (v: boolean) => void;
    setBump: (v: number) => void;
    setOpacityOverride: (v: number | null) => void;
    setShowFatVoxels: (v: boolean) => void;
    setFatOpacity: (v: number) => void;
    setSelectedMuscleId: (v: string) => void;
    setPhase: (v: number) => void;
    setPose: (v: boolean) => void;
  };
}) {
  const latestRef = useRef(params);
  latestRef.current = params;
  // The visual page always runs XPBD; report NeDO hardware capability so one CLI read covers both pages.
  const nedoRef = useRef<NedoUiStatus>({ mode: 'off', supported: false });

  useEffect(() => {
    let cancelled = false;
    probeNedoCapability().then((cap) => {
      if (!cancelled) {
        nedoRef.current = {
          mode: 'off',
          supported: cap.supported,
          reason: cap.reason,
          adapterLabel: cap.adapterLabel,
        };
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const { initial, viewport } = latestRef.current;
    const hasCustomView =
      initial.region || initial.target || initial.radius !== null ||
      initial.polarDeg !== null || initial.azimuthDeg !== null;
    if (initial.camera || initial.pose || hasCustomView) {
      const id = window.setTimeout(() => {
        if (initial.region && ANATOMY_CAMERA_VIEWS[initial.region]) {
          viewport.current?.setCameraView?.(ANATOMY_CAMERA_VIEWS[initial.region]);
        } else if (hasCustomView) {
          viewport.current?.setCameraView?.({
            target: initial.target ?? [0, 0.80, 0],
            radius: initial.radius ?? 2.35,
            polarDeg: initial.polarDeg ?? 86,
            azimuthDeg: initial.azimuthDeg ?? 0,
          });
        } else if (initial.camera) {
          viewport.current?.setCameraPreset(initial.camera);
        }
        if (initial.pose) viewport.current?.setRunPhase?.(initial.phase);
      }, 60);
      return () => window.clearTimeout(id);
    }
  }, [params.initial]);

  useEffect(() => {
    const applyFrame = (frame: number) => {
      const wrapped = ((Math.round(frame) % VISUAL_GAIT_FRAMES) + VISUAL_GAIT_FRAMES) % VISUAL_GAIT_FRAMES;
      const nextPhase = (wrapped / VISUAL_GAIT_FRAMES) * Math.PI * 2;
      latestRef.current.actions.setPhase(nextPhase);
      latestRef.current.actions.setPose(true);
      latestRef.current.viewport.current?.setRunPhase?.(nextPhase);
    };

    const api: VisualBridgeApi = {
      setParams: (opts) => {
        const { state: cur, actions, viewport } = latestRef.current;
        const reqFat = opts.bodyFat ?? opts.fat;
        const reqMus = opts.muscleMass ?? opts.muscle;
        const nextFat = reqFat !== undefined ? clamp(reqFat, 0, 2) : cur.bodyFat;
        const nextRounding = opts.fatRounding !== undefined ? clamp(opts.fatRounding, 0, 1) : cur.fatRounding;
        const nextMus = reqMus !== undefined ? clamp(reqMus, 0, 2) : cur.muscleMass;
        const nextSkel = opts.skeletonScale !== undefined ? clamp(opts.skeletonScale, 0.75, 1.35) : cur.skeletonScale;
        const nextQual = opts.quality ?? cur.quality;
        const nextRel = opts.muscleRelief ?? cur.muscleRelief;
        const nextSmooth = opts.smoothing ?? cur.smoothing;
        const needsRebuild =
          reqFat !== undefined ||
          opts.fatRounding !== undefined ||
          reqMus !== undefined ||
          opts.skeletonScale !== undefined ||
          opts.quality !== undefined ||
          opts.muscleRelief !== undefined ||
          opts.smoothing !== undefined;

        if (reqFat !== undefined) actions.setBodyFat(nextFat);
        if (opts.fatRounding !== undefined) actions.setFatRounding(nextRounding);
        if (reqMus !== undefined) actions.setMuscleMass(nextMus);
        if (opts.skeletonScale !== undefined) actions.setSkeletonScale(nextSkel);
        if (opts.quality !== undefined) actions.setQuality(nextQual);
        if (opts.muscleRelief !== undefined) actions.setMuscleRelief(nextRel);
        if (opts.smoothing !== undefined) actions.setSmoothing(nextSmooth);
        if (opts.view !== undefined && VALID_VISUAL_VIEWS.has(opts.view)) actions.setView(opts.view);
        if (opts.greySkin !== undefined) actions.setGreySkin(opts.greySkin);
        if (opts.wireframe !== undefined) actions.setWireframe(opts.wireframe);
        if (opts.bump !== undefined) actions.setBump(opts.bump);
        if (opts.opacity !== undefined) {
          actions.setOpacityOverride(opts.opacity === null ? null : clamp(opts.opacity, 0, 1));
        }
        if (opts.fatVoxels !== undefined) actions.setShowFatVoxels(opts.fatVoxels);
        if (opts.fatOpacity !== undefined) actions.setFatOpacity(clamp(opts.fatOpacity, 0, 1));
        if (opts.selectedMuscleId !== undefined) actions.setSelectedMuscleId(opts.selectedMuscleId);

        if (needsRebuild) {
          actions.onRebuildWith(nextFat, nextMus, nextSkel, nextQual, nextSmooth, nextRel, nextRounding);
        }
        if (opts.frame !== undefined) {
          applyFrame(opts.frame);
        } else if (opts.phase !== undefined) {
          actions.setPhase(opts.phase);
          actions.setPose(opts.pose ?? true);
          viewport.current?.setRunPhase?.(opts.phase);
        } else if (opts.pose !== undefined) {
          actions.setPose(opts.pose);
        }
        if (opts.region !== undefined && ANATOMY_CAMERA_VIEWS[opts.region]) {
          viewport.current?.setCameraView?.(ANATOMY_CAMERA_VIEWS[opts.region]);
        } else if (
          opts.target !== undefined ||
          opts.radius !== undefined ||
          opts.polarDeg !== undefined ||
          opts.azimuthDeg !== undefined
        ) {
          viewport.current?.setCameraView?.({
            target: opts.target,
            radius: opts.radius,
            polarDeg: opts.polarDeg,
            azimuthDeg: opts.azimuthDeg,
          });
        } else if (opts.camera !== undefined) {
          viewport.current?.setCameraPreset(opts.camera);
        }
      },
      setCamera: (preset) => latestRef.current.viewport.current?.setCameraPreset(preset),
      setCameraView: (opts) => latestRef.current.viewport.current?.setCameraView?.(opts),
      setRegionView: (region) => {
        const cfg = ANATOMY_CAMERA_VIEWS[region];
        if (cfg) latestRef.current.viewport.current?.setCameraView?.(cfg);
      },
      setFrame: applyFrame,
      listMuscles: () =>
        latestRef.current.state.muscles.map((m) => ({
          id: m.id,
          name: m.name,
          group: m.group,
          region: m.region,
          boneId: m.boneId,
          distalBoneId: m.distalBoneId,
        })),
      getStats: () => {
        const cur = latestRef.current.state;
        return {
          bodyFat: cur.bodyFat,
          fatRounding: cur.fatRounding,
          muscleMass: cur.muscleMass,
          skeletonScale: cur.skeletonScale,
          fatOpacity: cur.fatOpacity,
          view: cur.view,
          pose: cur.pose,
          phase: cur.phase,
          frame: Math.round((cur.phase / (Math.PI * 2)) * VISUAL_GAIT_FRAMES) % VISUAL_GAIT_FRAMES,
          muscleCount: cur.muscles.length,
          vertices: cur.vertices,
          triangles: cur.triangles,
          voxels: cur.voxels,
          bodyWeight: cur.bodyWeight,
          status: cur.status,
          solver: 'xpbd',
          nedo: nedoRef.current,
        };
      },
    };
    (window as unknown as { __somaVisual?: VisualBridgeApi }).__somaVisual = api;
    return () => {
      delete (window as unknown as { __somaVisual?: VisualBridgeApi }).__somaVisual;
    };
  }, []);
}
