import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  applyMuscleNodeEdit,
  applySkinNodeEdit,
  buildAnatomySnapshot,
  buildProportionalAnatomy,
  clamp,
  computeEffectiveVoxelPitch,
  computeVoxelStats,
  createDefaultSkinBranches,
  DEFAULT_FAT_PHYSICS,
  DEFAULT_LEGACY_FAT_PHYSICS,
  DEFAULT_NEDO_PHYSICS,
  getAnimationMeta,
  normalizeNedoPhysics,
  getVertexInspectInfo,
  resetSingleMusclePair,
  updateMuscleStationRadius,
  updateSkinRingRadius,
  type ActiveSelection,
  type BodyWeightBreakdown,
  type BrushSettings,
  type CameraPreset,
  type EditMode,
  type FasciaMeshData,
  type FatPhysicsSettings,
  type FatSolverMode,
  type LayerVisibility,
  type MuscleDef,
  type NedoPhysicsSettings,
  type PokeSettings,
  type RunSettings,
  type SkinBranch,
  type SkinInspectMode,
  type StaticPoseSettings,
  type SwingHeatmapMetric,
  type SwingLiveStats,
  type UnifiedSkinMeshData,
  type Vec3,
  type VoxelStats,
  type WheelTarget,
} from '../anatomy';
import type { ViewportHandle } from '../components/viewportTypes';
import { parseEditorUrlDefaults } from './useEditorTestBridge';

function defaultFatOpacityForMode(mode: EditMode): number {
  if (mode === 'armature') return 0.18;
  if (mode === 'muscle') return 0.22;
  if (mode === 'skin') return 0.38;
  if (mode === 'paint') return 0.90;
  return 0.85;
}

function defaultSkinOpacityForMode(mode: EditMode): number {
  if (mode === 'skin') return 0.46;
  if (mode === 'armature') return 0.18;
  if (mode === 'muscle') return 0.16;
  if (mode === 'paint') return 0.28;
  return 1.0;
}

/** Persisted tissue solver choice; XPBD stays the default when nothing (valid) is stored. */
const FAT_SOLVER_STORAGE_KEY = 'soma.fatSolver';
const VALID_FAT_SOLVERS: readonly FatSolverMode[] = ['xpbd', 'legacy', 'nedo'];

export function isFatSolverMode(value: unknown): value is FatSolverMode {
  return typeof value === 'string' && VALID_FAT_SOLVERS.includes(value as FatSolverMode);
}

function readStoredFatSolver(): FatSolverMode | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(FAT_SOLVER_STORAGE_KEY);
    return isFatSolverMode(raw) ? raw : null;
  } catch {
    return null;
  }
}

/** Persisted NeDO material/anchor-spring tuning; clamped to calibrated spans on read. */
const NEDO_PHYSICS_STORAGE_KEY = 'soma.nedoPhysics';

function readStoredNedoPhysics(): NedoPhysicsSettings {
  if (typeof window === 'undefined') return { ...DEFAULT_NEDO_PHYSICS };
  try {
    const raw = window.localStorage.getItem(NEDO_PHYSICS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_NEDO_PHYSICS };
    return normalizeNedoPhysics(JSON.parse(raw) as Partial<NedoPhysicsSettings>);
  } catch {
    return { ...DEFAULT_NEDO_PHYSICS };
  }
}

export function useAnatomyEditorState() {
  const urlDefaults = useMemo(() => parseEditorUrlDefaults(), []);
  const initialProp = useMemo(
    () =>
      buildProportionalAnatomy(
        urlDefaults.bodyFat,
        urlDefaults.muscleMass,
        urlDefaults.skeletonScale,
        urlDefaults.fatRounding,
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const [muscleMass, setMuscleMass] = useState(urlDefaults.muscleMass);
  const [bodyFat, setBodyFat] = useState(urlDefaults.bodyFat);
  const [fatRounding, setFatRounding] = useState(urlDefaults.fatRounding);
  const [skeletonScale, setSkeletonScale] = useState(urlDefaults.skeletonScale);
  const [skeleton, setSkeleton] = useState({
    joints: initialProp.joints,
    bones: initialProp.bones,
  });
  const [muscles, setMuscles] = useState<MuscleDef[]>(initialProp.muscles);
  const [skinBranches, setSkinBranches] = useState<SkinBranch[]>(initialProp.skinBranches);

  const [mode, setMode] = useState<EditMode>(urlDefaults.mode);
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [mirrorX, setMirrorX] = useState(true);
  const [skinOpacity, setSkinOpacity] = useState(
    urlDefaults.skinOpacity ?? defaultSkinOpacityForMode(urlDefaults.mode),
  );
  const fatOpacityCustomRef = useRef(urlDefaults.fatOpacity !== null);
  const [fatOpacity, setFatOpacity] = useState(
    urlDefaults.fatOpacity ?? defaultFatOpacityForMode(urlDefaults.mode),
  );

  const [runSettings, setRunSettings] = useState<RunSettings>({
    playing: urlDefaults.playing,
    speed: urlDefaults.speed ?? 1.0,
    jiggleScale: 1.05,
    animationId: urlDefaults.animationId,
  });
  const [animPhase, setAnimPhase] = useState<number>(urlDefaults.phase);
  const [staticPose, setStaticPose] = useState<StaticPoseSettings>({
    poseId: urlDefaults.poseId,
    phase: urlDefaults.phase,
    armDeg: urlDefaults.armDeg,
    armRaiseLDeg: urlDefaults.armRaiseLDeg,
    armRaiseRDeg: urlDefaults.armRaiseRDeg,
    armForwardLDeg: urlDefaults.armForwardLDeg,
    armForwardRDeg: urlDefaults.armForwardRDeg,
    elbowFlexLDeg: urlDefaults.elbowFlexLDeg,
    elbowFlexRDeg: urlDefaults.elbowFlexRDeg,
  });
  const [fatPhysics, setFatPhysics] = useState<FatPhysicsSettings>({ ...DEFAULT_FAT_PHYSICS });
  const [fatSolver, setFatSolver] = useState<FatSolverMode>(
    () => urlDefaults.solver ?? readStoredFatSolver() ?? 'xpbd',
  );
  const [nedoPhysics, setNedoPhysics] = useState<NedoPhysicsSettings>(readStoredNedoPhysics);
  const [legacyBulge, setLegacyBulge] = useState(DEFAULT_LEGACY_FAT_PHYSICS.bulge);
  const [poke, setPoke] = useState<PokeSettings>({ preset: 'none', force: 0.058 });

  useEffect(() => {
    try {
      window.localStorage.setItem(FAT_SOLVER_STORAGE_KEY, fatSolver);
    } catch {
      // Private mode / quota errors must not break the editor.
    }
  }, [fatSolver]);

  useEffect(() => {
    try {
      window.localStorage.setItem(NEDO_PHYSICS_STORAGE_KEY, JSON.stringify(nedoPhysics));
    } catch {
      // Private mode / quota errors must not break the editor.
    }
  }, [nedoPhysics]);

  const [layers, setLayers] = useState<LayerVisibility>(() => ({
    skeleton: !urlDefaults.hiddenLayers.includes('skeleton'),
    muscles: !urlDefaults.hiddenLayers.includes('muscles'),
    fascia: !urlDefaults.hiddenLayers.includes('fascia'),
    skin: !urlDefaults.hiddenLayers.includes('skin'),
    fat: !urlDefaults.hiddenLayers.includes('fat'),
    showAllLattices: false,
  }));

  const [selectedMuscleId, setSelectedMuscleId] = useState('pec_L');
  const [selectedSkinBranchId, setSelectedSkinBranchId] = useState('skin_torso');
  const [selectedSkinRingIdx, setSelectedSkinRingIdx] = useState(() =>
    createDefaultSkinBranches(0.10, 0.10)[0].rings.findIndex((ring) => ring.id === 'lowerBelly'),
  );
  const [selection, setSelection] = useState<ActiveSelection | null>(null);

  const [voxelPitch, setVoxelPitch] = useState(0.02);
  const stiffnessMemoryRef = useRef<Map<string, number>>(new Map());
  const volumeDirtyRef = useRef(false);

  const [brush, setBrush] = useState<BrushSettings>({
    depthMeters: 0.016,
    radiusMeters: 0.065,
    falloff: 0.6,
    targetStiffness: 0.9,
    strength: 0.85,
    polarity: 'paint',
    mirrorX: true,
  });
  const [wheelTarget, setWheelTarget] = useState<WheelTarget>('depth');
  const [greySkin, setGreySkin] = useState<boolean>(urlDefaults.greySkin);
  const [skinWireframe, setSkinWireframe] = useState<boolean>(urlDefaults.skinWireframe);
  const [inspectMode, setInspectMode] = useState<SkinInspectMode>('heatmap');
  const [inspectBoneId, setInspectBoneId] = useState<string>('b_thighL');
  const [inspectedVertexIdx, setInspectedVertexIdx] = useState<number | null>(null);
  const [swingMetric, setSwingMetric] = useState<SwingHeatmapMetric>('displacement');
  const [swingScaleMaxMm, setSwingScaleMaxMm] = useState<number>(80);
  const [swingStats, setSwingStats] = useState<SwingLiveStats | null>(null);

  useEffect(() => {
    setBrush((prev) => ({ ...prev, mirrorX }));
  }, [mirrorX]);

  const initialSnapshot = useMemo(
    () =>
      buildAnatomySnapshot({
        skinBranches: initialProp.skinBranches,
        muscles: initialProp.muscles,
        joints: initialProp.joints,
        bones: initialProp.bones,
        bodyFat: urlDefaults.bodyFat,
        muscleMass: urlDefaults.muscleMass,
        fatRounding: urlDefaults.fatRounding,
        voxelPitch: 0.02,
        stiffnessMemory: stiffnessMemoryRef.current,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const [voxels, setVoxels] = useState(initialSnapshot.voxels);
  const [activeVoxelPitch, setActiveVoxelPitch] = useState(initialSnapshot.effectivePitch);
  const [voxelStats, setVoxelStats] = useState<VoxelStats>(initialSnapshot.voxelStats);
  const [unifiedSkin, setUnifiedSkin] = useState<UnifiedSkinMeshData>(initialSnapshot.unifiedSkin);
  const [unifiedFascia, setUnifiedFascia] = useState<FasciaMeshData>(initialSnapshot.unifiedFascia);
  const [bodyWeight, setBodyWeight] = useState<BodyWeightBreakdown>(initialSnapshot.bodyWeight);

  const viewportRef = useRef<ViewportHandle | null>(null);
  const bodyFatTimerRef = useRef<number | null>(null);
  const latestParamsRef = useRef({
    skinBranches,
    muscles,
    joints: skeleton.joints,
    bones: skeleton.bones,
    voxelPitch,
    bodyFat,
    fatRounding,
    muscleMass,
    skeletonScale,
  });
  latestParamsRef.current = {
    skinBranches,
    muscles,
    joints: skeleton.joints,
    bones: skeleton.bones,
    voxelPitch,
    bodyFat,
    fatRounding,
    muscleMass,
    skeletonScale,
  };

  useEffect(() => {
    return () => {
      if (bodyFatTimerRef.current !== null) window.clearTimeout(bodyFatTimerRef.current);
    };
  }, []);

  const rebuildVoxels = useCallback(
    (
      nextSkin = latestParamsRef.current.skinBranches,
      nextMuscles = latestParamsRef.current.muscles,
      nextPitch = latestParamsRef.current.voxelPitch,
      nextFat = latestParamsRef.current.bodyFat,
      nextMuscleMass = latestParamsRef.current.muscleMass,
      nextJoints = latestParamsRef.current.joints,
      nextBones = latestParamsRef.current.bones,
      nextSkeletonScale = latestParamsRef.current.skeletonScale,
      nextFatRounding = latestParamsRef.current.fatRounding,
    ) => {
      latestParamsRef.current = {
        skinBranches: nextSkin,
        muscles: nextMuscles,
        joints: nextJoints,
        bones: nextBones,
        voxelPitch: nextPitch,
        bodyFat: nextFat,
        fatRounding: nextFatRounding,
        muscleMass: nextMuscleMass,
        skeletonScale: nextSkeletonScale,
      };
      const snap = buildAnatomySnapshot({
        skinBranches: nextSkin,
        muscles: nextMuscles,
        joints: nextJoints,
        bones: nextBones,
        bodyFat: nextFat,
        muscleMass: nextMuscleMass,
        fatRounding: nextFatRounding,
        voxelPitch: nextPitch,
        stiffnessMemory: stiffnessMemoryRef.current,
      });
      volumeDirtyRef.current = false;
      setVoxels(snap.voxels);
      setActiveVoxelPitch(
        computeEffectiveVoxelPitch(nextPitch, nextFat, nextMuscleMass),
      );
      setVoxelStats(snap.voxelStats);
      setUnifiedSkin(snap.unifiedSkin);
      setUnifiedFascia(snap.unifiedFascia);
      setBodyWeight(snap.bodyWeight);
      setInspectedVertexIdx(null);
    },
    [],
  );

  const scheduleAnatomyRebuild = useCallback(() => {
    if (bodyFatTimerRef.current !== null) window.clearTimeout(bodyFatTimerRef.current);
    bodyFatTimerRef.current = window.setTimeout(() => {
      bodyFatTimerRef.current = null;
      const l = latestParamsRef.current;
      rebuildVoxels(
        l.skinBranches,
        l.muscles,
        l.voxelPitch,
        l.bodyFat,
        l.muscleMass,
        l.joints,
        l.bones,
        l.skeletonScale,
        l.fatRounding,
      );
    }, 50);
  }, [rebuildVoxels]);

  const inspectedVertexInfo = useMemo(() => {
    if (inspectedVertexIdx === null) return null;
    const boneIdx = Math.max(0, skeleton.bones.findIndex((b) => b.id === inspectBoneId));
    return getVertexInspectInfo(unifiedSkin, inspectedVertexIdx, skeleton.bones, boneIdx);
  }, [inspectedVertexIdx, unifiedSkin, skeleton.bones, inspectBoneId]);

  const applyBodyProportions = useCallback(
    (
      nextFat: number,
      nextMass: number,
      nextSkel: number,
      nextRounding = latestParamsRef.current.fatRounding,
    ) => {
      const bf = clamp(nextFat, 0, 2);
      const mm = clamp(nextMass, 0, 2);
      const sk = clamp(nextSkel, 0.80, 1.35);
      const fr = clamp(nextRounding, 0, 1);
      const prop = buildProportionalAnatomy(bf, mm, sk, fr);
      latestParamsRef.current = {
        ...latestParamsRef.current,
        bodyFat: bf,
        fatRounding: fr,
        muscleMass: mm,
        skeletonScale: sk,
        joints: prop.joints,
        bones: prop.bones,
        muscles: prop.muscles,
        skinBranches: prop.skinBranches,
      };
      setBodyFat(bf);
      setFatRounding(fr);
      setMuscleMass(mm);
      setSkeletonScale(sk);
      setSkeleton({ joints: prop.joints, bones: prop.bones });
      setMuscles(prop.muscles);
      setSkinBranches(prop.skinBranches);
      scheduleAnatomyRebuild();
    },
    [scheduleAnatomyRebuild],
  );

  const handleChangeBodyFat = useCallback(
    (nextFat: number) => applyBodyProportions(nextFat, latestParamsRef.current.muscleMass, latestParamsRef.current.skeletonScale),
    [applyBodyProportions],
  );
  const handleChangeFatRounding = useCallback(
    (nextRounding: number) =>
      applyBodyProportions(
        latestParamsRef.current.bodyFat,
        latestParamsRef.current.muscleMass,
        latestParamsRef.current.skeletonScale,
        nextRounding,
      ),
    [applyBodyProportions],
  );
  const handleChangeMuscleMass = useCallback(
    (nextMass: number) => applyBodyProportions(latestParamsRef.current.bodyFat, nextMass, latestParamsRef.current.skeletonScale),
    [applyBodyProportions],
  );
  const handleChangeSkeletonScale = useCallback(
    (nextScale: number) => applyBodyProportions(latestParamsRef.current.bodyFat, latestParamsRef.current.muscleMass, nextScale),
    [applyBodyProportions],
  );
  const handleApplyBodyPreset = useCallback(
    (nextFat: number, nextMass: number) =>
      applyBodyProportions(
        nextFat,
        nextMass,
        latestParamsRef.current.skeletonScale,
        latestParamsRef.current.fatRounding,
      ),
    [applyBodyProportions],
  );
  const handleChangeFatOpacity = useCallback((nextOpacity: number) => {
    fatOpacityCustomRef.current = true;
    setFatOpacity(clamp(nextOpacity, 0, 1));
  }, []);

  const handleChangeMode = useCallback(
    (nextMode: EditMode) => {
      if (volumeDirtyRef.current && nextMode !== 'muscle' && nextMode !== 'skin') rebuildVoxels();
      setMode(nextMode);
      setSkinOpacity(defaultSkinOpacityForMode(nextMode));
      if (!fatOpacityCustomRef.current) setFatOpacity(defaultFatOpacityForMode(nextMode));
    },
    [rebuildVoxels],
  );

  const handleToggleLayer = useCallback((key: keyof LayerVisibility) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);
  const handleSetLayers = useCallback((patch: Partial<LayerVisibility>) => {
    setLayers((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleMuscleNodeDrag = useCallback(
    (muscleId: string, stationIdx: number, nodeIdx: number, worldPos: Vec3) => {
      setMuscles((prev) => applyMuscleNodeEdit(prev, muscleId, stationIdx, nodeIdx, worldPos, mirrorX));
    },
    [mirrorX],
  );

  const handleSkinNodeDrag = useCallback(
    (branchId: string, ringIdx: number, nodeIdx: number, worldPos: Vec3) => {
      setSelectedSkinBranchId(branchId);
      setSelectedSkinRingIdx(ringIdx);
      setSkinBranches((prev) => applySkinNodeEdit(prev, branchId, ringIdx, nodeIdx, worldPos, mirrorX));
    },
    [mirrorX],
  );

  const handleUpdateMuscleRadius = useCallback(
    (muscleId: string, stationIdx: number, nodeIdx: number, value: number) => {
      volumeDirtyRef.current = true;
      setMuscles((prev) => updateMuscleStationRadius(prev, muscleId, stationIdx, nodeIdx, value, mirrorX));
    },
    [mirrorX],
  );

  const handleUpdateSkinRadius = useCallback(
    (branchId: string, ringIdx: number, nodeIdx: number, value: number) => {
      volumeDirtyRef.current = true;
      setSkinBranches((prev) => updateSkinRingRadius(prev, branchId, ringIdx, nodeIdx, value, mirrorX));
    },
    [mirrorX],
  );

  const handleResetMuscle = useCallback(
    (muscleId: string) => {
      setMuscles((prev) => {
        const next = resetSingleMusclePair(prev, muscleId, muscleMass, bodyFat, skeletonScale, mirrorX);
        rebuildVoxels(skinBranches, next, voxelPitch);
        return next;
      });
    },
    [mirrorX, muscleMass, bodyFat, skeletonScale, rebuildVoxels, skinBranches, voxelPitch],
  );

  const handleResetAll = useCallback(() => {
    const def = buildProportionalAnatomy(0.10, 0.10, 1.0, 0.85);
    stiffnessMemoryRef.current.clear();
    fatOpacityCustomRef.current = false;
    setMuscleMass(0.10);
    setBodyFat(0.10);
    setFatRounding(0.85);
    setSkeletonScale(1.0);
    setFatOpacity(defaultFatOpacityForMode(mode));
    setFatPhysics({ ...DEFAULT_FAT_PHYSICS });
    setNedoPhysics({ ...DEFAULT_NEDO_PHYSICS });
    setPoke({ preset: 'none', force: 0.058 });
    setSkeleton({ joints: def.joints, bones: def.bones });
    setMuscles(def.muscles);
    setSkinBranches(def.skinBranches);
    setSelection(null);
    rebuildVoxels(def.skinBranches, def.muscles, voxelPitch, 0.10, 0.10, def.joints, def.bones, 1.0, 0.85);
  }, [mode, rebuildVoxels, voxelPitch]);

  const handleWheelAdjust = useCallback((target: WheelTarget, deltaSign: number) => {
    setBrush((prev) => {
      if (target === 'depth') return { ...prev, depthMeters: clamp(prev.depthMeters + deltaSign * 0.004, 0, 0.12) };
      if (target === 'radius') return { ...prev, radiusMeters: clamp(prev.radiusMeters + deltaSign * 0.005, 0.015, 0.14) };
      if (target === 'falloff') return { ...prev, falloff: clamp(prev.falloff + deltaSign * 0.05, 0, 1) };
      if (target === 'stiffness') return { ...prev, targetStiffness: clamp(prev.targetStiffness + deltaSign * 0.05, 0, 1) };
      return { ...prev, strength: clamp(prev.strength + deltaSign * 0.05, 0.05, 1) };
    });
  }, []);

  const handleBrushPainted = useCallback(() => {
    setVoxelStats((prev) => computeVoxelStats(voxels, prev.buildMs));
  }, [voxels]);

  const handleChangeVoxelPitch = useCallback(
    (nextPitch: number) => {
      setVoxelPitch(nextPitch);
      rebuildVoxels(skinBranches, muscles, nextPitch);
    },
    [rebuildVoxels, skinBranches, muscles],
  );

  const handleCameraPreset = useCallback((preset: CameraPreset) => {
    viewportRef.current?.setCameraPreset(preset);
  }, []);
  const handleStepZoom = useCallback((dir: -1 | 1) => {
    viewportRef.current?.stepZoom(dir);
  }, []);
  const handleUpdateStaticPose = useCallback((patch: Partial<StaticPoseSettings>) => {
    setStaticPose((prev) => ({ ...prev, ...patch }));
  }, []);
  const handleUpdateRunSettings = useCallback((patch: Partial<RunSettings>) => {
    setRunSettings((prev) => {
      const next = { ...prev, ...patch };
      if (patch.animationId && patch.animationId !== (prev.animationId ?? 'run')) {
        const prevAerial = getAnimationMeta(prev.animationId ?? 'run').aerialFraming;
        const nextAerial = getAnimationMeta(patch.animationId).aerialFraming;
        setAnimPhase(0);
        viewportRef.current?.setRunPhase?.(0);
        if (nextAerial && !prevAerial) {
          viewportRef.current?.setCameraView?.({
            target: [0, 1.38, 0],
            radius: 4.55,
            polarDeg: 86,
            azimuthDeg: 22,
          });
        } else if (!nextAerial && prevAerial) {
          viewportRef.current?.setCameraView?.({
            target: [0, 0.80, 0],
            radius: 2.35,
            polarDeg: 86,
            azimuthDeg: 22,
          });
        }
      }
      return next;
    });
  }, []);

  const handleScrubRunPhase = useCallback((nextPhase: number) => {
    const clamped = clamp(nextPhase, 0, Math.PI * 2);
    setAnimPhase(clamped);
    setRunSettings((prev) => (prev.playing ? { ...prev, playing: false } : prev));
    viewportRef.current?.setRunPhase?.(clamped);
  }, []);

  const handleSettleStaticPose = useCallback(() => {
    viewportRef.current?.settleStaticPose?.();
  }, []);
  const handleResetFatPhysics = useCallback(() => {
    setFatPhysics({ ...DEFAULT_FAT_PHYSICS });
  }, []);
  const handleUpdateNedoPhysics = useCallback((patch: Partial<NedoPhysicsSettings>) => {
    setNedoPhysics((prev) => normalizeNedoPhysics({ ...prev, ...patch }));
  }, []);
  const handleResetNedoPhysics = useCallback(() => {
    setNedoPhysics({ ...DEFAULT_NEDO_PHYSICS });
  }, []);

  return {
    urlDefaults,
    viewportRef,
    stiffnessMemoryRef,
    muscleMass,
    bodyFat,
    fatRounding,
    skeletonScale,
    joints: skeleton.joints,
    bones: skeleton.bones,
    muscles,
    skinBranches,
    mode,
    dockCollapsed,
    setDockCollapsed,
    mirrorX,
    setMirrorX,
    skinOpacity,
    setSkinOpacity,
    fatOpacity,
    runSettings,
    setRunSettings,
    animPhase,
    setAnimPhase,
    handleScrubRunPhase,
    handleUpdateRunSettings,
    staticPose,
    handleUpdateStaticPose,
    handleSettleStaticPose,
    fatPhysics,
    setFatPhysics,
    nedoPhysics,
    setNedoPhysics,
    handleUpdateNedoPhysics,
    handleResetNedoPhysics,
    fatSolver,
    setFatSolver,
    legacyBulge,
    setLegacyBulge,
    poke,
    setPoke,
    layers,
    selectedMuscleId,
    setSelectedMuscleId,
    selectedSkinBranchId,
    setSelectedSkinBranchId,
    selectedSkinRingIdx,
    setSelectedSkinRingIdx,
    selection,
    setSelection,
    voxelPitch,
    activeVoxelPitch,
    voxelStats,
    voxels,
    unifiedSkin,
    unifiedFascia,
    bodyWeight,
    brush,
    setBrush,
    wheelTarget,
    setWheelTarget,
    greySkin,
    setGreySkin,
    skinWireframe,
    setSkinWireframe,
    inspectMode,
    setInspectMode,
    inspectBoneId,
    setInspectBoneId,
    inspectedVertexIdx,
    setInspectedVertexIdx,
    inspectedVertexInfo,
    swingMetric,
    setSwingMetric,
    swingScaleMaxMm,
    setSwingScaleMaxMm,
    swingStats,
    setSwingStats,
    handleResetFatPhysics,
    rebuildVoxels,
    handleChangeBodyFat,
    handleChangeFatRounding,
    handleChangeMuscleMass,
    handleChangeSkeletonScale,
    handleApplyBodyPreset,
    handleChangeFatOpacity,
    handleChangeMode,
    handleToggleLayer,
    handleSetLayers,
    handleMuscleNodeDrag,
    handleSkinNodeDrag,
    handleUpdateMuscleRadius,
    handleUpdateSkinRadius,
    handleResetMuscle,
    handleResetAll,
    handleWheelAdjust,
    handleBrushPainted,
    handleChangeVoxelPitch,
    handleCameraPreset,
    handleStepZoom,
  };
}
