import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { clamp } from './anatomy/math';
import { applyMuscleNodeEdit, createDefaultMuscles } from './anatomy/muscles';
import { createDefaultSkeleton } from './anatomy/skeleton';
import {
  applySkinNodeEdit,
  buildUnifiedHumanSkinMesh,
  createDefaultSkinBranches,
} from './anatomy/skin';
import { DEFAULT_FAT_PHYSICS } from './anatomy/softBody';
import type {
  ActiveSelection,
  BrushSettings,
  CameraPreset,
  EditMode,
  FatPhysicsSettings,
  LayerVisibility,
  MuscleDef,
  PokeSettings,
  RunSettings,
  SkinBranch,
  UnifiedSkinMeshData,
  Vec3,
  VoxelStats,
  WheelTarget,
} from './anatomy/types';
import { computeVoxelStats, generateFatVoxels } from './anatomy/voxelizer';
import { ControlDock } from './components/ControlDock';
import { TopBar } from './components/TopBar';
import { RunnerViewport3D as Viewport3D, type Viewport3DHandle } from './components/RunnerViewport3D';

export default function RunnerApp() {
  const { joints, bones } = useMemo(() => createDefaultSkeleton(), []);
  const [muscleMass, setMuscleMass] = useState(1.0);
  const [muscles, setMuscles] = useState<MuscleDef[]>(() => createDefaultMuscles(1.0));
  const [bodyFat, setBodyFat] = useState(1.0);
  const [skinBranches, setSkinBranches] = useState<SkinBranch[]>(() =>
    createDefaultSkinBranches(1.0, 1.0),
  );

  // Default to Run & Skin mode with opaque outer skin so fat jiggle is immediately visible
  const [mode, setMode] = useState<EditMode>('preview');
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [mirrorX, setMirrorX] = useState(true);
  const [skinOpacity, setSkinOpacity] = useState(1.0);

  const [runSettings, setRunSettings] = useState<RunSettings>({
    playing: true,
    speed: 1.0,
    jiggleScale: 1.05,
  });

  const [fatPhysics, setFatPhysics] = useState<FatPhysicsSettings>({
    ...DEFAULT_FAT_PHYSICS,
  });

  const [poke, setPoke] = useState<PokeSettings>({
    preset: 'none',
    force: 0.058,
  });

  const [layers, setLayers] = useState<LayerVisibility>({
    skeleton: true,
    muscles: true,
    skin: true,
    fat: true,
    showAllLattices: false,
  });

  const [selectedMuscleId, setSelectedMuscleId] = useState('pec_L');
  const [selectedSkinBranchId, setSelectedSkinBranchId] = useState('skin_torso');
  const [selectedSkinRingIdx, setSelectedSkinRingIdx] = useState(2);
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

  // Keep brush mirrorX synced with global mirrorX
  useEffect(() => {
    setBrush((prev) => ({ ...prev, mirrorX }));
  }, [mirrorX]);

  // Initial Fat Voxel + Unified Human Skin Mesh generation
  const initialAnatomy = useMemo(() => {
    const voxelRes = generateFatVoxels(
      skinBranches,
      muscles,
      joints,
      bones,
      voxelPitch,
      stiffnessMemoryRef.current,
    );
    const unified = buildUnifiedHumanSkinMesh(
      skinBranches,
      muscles,
      joints,
      bones,
      voxelRes.voxels,
    );
    return { ...voxelRes, unified };
    // Run only once for initial seed; explicit rebuilds call rebuildVoxels
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const [voxels, setVoxels] = useState(initialAnatomy.voxels);
  const [voxelStats, setVoxelStats] = useState<VoxelStats>(initialAnatomy.stats);
  const [unifiedSkin, setUnifiedSkin] = useState<UnifiedSkinMeshData>(
    initialAnatomy.unified,
  );

  const viewportRef = useRef<Viewport3DHandle | null>(null);
  const bodyFatTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (bodyFatTimerRef.current !== null) {
        window.clearTimeout(bodyFatTimerRef.current);
      }
    };
  }, []);

  const rebuildVoxels = useCallback(
    (nextSkin = skinBranches, nextMuscles = muscles, nextPitch = voxelPitch) => {
      const res = generateFatVoxels(
        nextSkin,
        nextMuscles,
        joints,
        bones,
        nextPitch,
        stiffnessMemoryRef.current,
      );
      const unified = buildUnifiedHumanSkinMesh(
        nextSkin,
        nextMuscles,
        joints,
        bones,
        res.voxels,
      );
      volumeDirtyRef.current = false;
      setVoxels(res.voxels);
      setVoxelStats(res.stats);
      setUnifiedSkin(unified);
    },
    [skinBranches, muscles, joints, bones, voxelPitch],
  );

  const handleChangeBodyFat = useCallback(
    (nextFat: number) => {
      const clamped = clamp(nextFat, 0, 1);
      setBodyFat(clamped);
      const nextSkin = createDefaultSkinBranches(clamped, muscleMass);
      setSkinBranches(nextSkin);
      if (bodyFatTimerRef.current !== null) {
        window.clearTimeout(bodyFatTimerRef.current);
      }
      bodyFatTimerRef.current = window.setTimeout(() => {
        bodyFatTimerRef.current = null;
        rebuildVoxels(nextSkin, muscles, voxelPitch);
      }, 50);
    },
    [muscleMass, muscles, rebuildVoxels, voxelPitch],
  );

  const handleChangeMuscleMass = useCallback(
    (nextMass: number) => {
      const clamped = clamp(nextMass, 0, 1);
      setMuscleMass(clamped);
      const nextMuscles = createDefaultMuscles(clamped);
      const nextSkin = createDefaultSkinBranches(bodyFat, clamped);
      setMuscles(nextMuscles);
      setSkinBranches(nextSkin);
      if (bodyFatTimerRef.current !== null) {
        window.clearTimeout(bodyFatTimerRef.current);
      }
      bodyFatTimerRef.current = window.setTimeout(() => {
        bodyFatTimerRef.current = null;
        rebuildVoxels(nextSkin, nextMuscles, voxelPitch);
      }, 50);
    },
    [bodyFat, rebuildVoxels, voxelPitch],
  );

  // Sync skin opacity and rebuild unified skin if sliders modified muscles/skin before switching
  const handleChangeMode = useCallback(
    (nextMode: EditMode) => {
      if (volumeDirtyRef.current && nextMode !== 'muscle' && nextMode !== 'skin') {
        rebuildVoxels();
      }
      setMode(nextMode);
      if (nextMode === 'preview') {
        setSkinOpacity(1.0);
      } else if (nextMode === 'armature') {
        setSkinOpacity(0.18);
      } else if (nextMode === 'muscle') {
        setSkinOpacity(0.16);
      } else if (nextMode === 'skin') {
        setSkinOpacity(0.46);
      } else if (nextMode === 'paint') {
        setSkinOpacity(0.28);
      }
    },
    [rebuildVoxels],
  );

  const handleToggleLayer = useCallback((key: keyof LayerVisibility) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleMuscleNodeDrag = useCallback(
    (muscleId: string, stationIdx: number, nodeIdx: number, worldPos: Vec3) => {
      setMuscles((prev) =>
        applyMuscleNodeEdit(prev, muscleId, stationIdx, nodeIdx, worldPos, mirrorX),
      );
    },
    [mirrorX],
  );

  const handleSkinNodeDrag = useCallback(
    (branchId: string, ringIdx: number, nodeIdx: number, worldPos: Vec3) => {
      setSelectedSkinBranchId(branchId);
      setSelectedSkinRingIdx(ringIdx);
      setSkinBranches((prev) =>
        applySkinNodeEdit(prev, branchId, ringIdx, nodeIdx, worldPos, mirrorX),
      );
    },
    [mirrorX],
  );

  const handleUpdateMuscleRadius = useCallback(
    (muscleId: string, stationIdx: number, nodeIdx: number, value: number) => {
      volumeDirtyRef.current = true;
      setMuscles((prev) => {
        const next = prev.map((m) => ({
          ...m,
          stations: m.stations.map((s) => ({
            ...s,
            radii: [...s.radii] as [number, number, number, number],
          })),
        }));
        const target = next.find((m) => m.id === muscleId);
        if (!target || !target.stations[stationIdx]) return prev;
        target.stations[stationIdx].radii[nodeIdx] = value;

        if (mirrorX && target.mirrorId) {
          const mir = next.find((m) => m.id === target.mirrorId);
          if (mir && mir.stations[stationIdx]) {
            const mIdx = nodeIdx === 2 ? 3 : nodeIdx === 3 ? 2 : nodeIdx;
            mir.stations[stationIdx].radii[mIdx] = value;
          }
        }
        return next;
      });
    },
    [mirrorX],
  );

  const handleUpdateSkinRadius = useCallback(
    (branchId: string, ringIdx: number, nodeIdx: number, value: number) => {
      volumeDirtyRef.current = true;
      setSkinBranches((prev) => {
        const next = prev.map((b) => ({
          ...b,
          rings: b.rings.map((r) => ({
            ...r,
            radii: [...r.radii] as [number, number, number, number],
          })),
        }));
        const target = next.find((b) => b.id === branchId);
        if (!target || !target.rings[ringIdx]) return prev;
        target.rings[ringIdx].radii[nodeIdx] = value;

        if (mirrorX) {
          if (target.mirrorId) {
            const mir = next.find((b) => b.id === target.mirrorId);
            if (mir && mir.rings[ringIdx]) {
              const mIdx = nodeIdx === 2 ? 3 : nodeIdx === 3 ? 2 : nodeIdx;
              mir.rings[ringIdx].radii[mIdx] = value;
            }
          } else if (target.side === 'C' && (nodeIdx === 2 || nodeIdx === 3)) {
            target.rings[ringIdx].radii[nodeIdx === 2 ? 3 : 2] = value;
          }
        }
        return next;
      });
    },
    [mirrorX],
  );

  const handleResetMuscle = useCallback(
    (muscleId: string) => {
      const defaults = createDefaultMuscles(muscleMass);
      const defTarget = defaults.find((m) => m.id === muscleId);
      if (!defTarget) return;
      setMuscles((prev) => {
        const next = prev.map((m) => {
          if (m.id === muscleId) return defTarget;
          if (mirrorX && defTarget.mirrorId && m.id === defTarget.mirrorId) {
            return defaults.find((d) => d.id === defTarget.mirrorId) ?? m;
          }
          return m;
        });
        rebuildVoxels(skinBranches, next, voxelPitch);
        return next;
      });
    },
    [mirrorX, muscleMass, rebuildVoxels, skinBranches, voxelPitch],
  );

  const handleResetAll = useCallback(() => {
    const defMuscles = createDefaultMuscles(1.0);
    const defSkin = createDefaultSkinBranches(1.0, 1.0);
    stiffnessMemoryRef.current.clear();
    setMuscleMass(1.0);
    setBodyFat(1.0);
    setFatPhysics({ ...DEFAULT_FAT_PHYSICS });
    setPoke({ preset: 'none', force: 0.058 });
    setMuscles(defMuscles);
    setSkinBranches(defSkin);
    setSelection(null);
    rebuildVoxels(defSkin, defMuscles, voxelPitch);
  }, [rebuildVoxels, voxelPitch]);

  const handleWheelAdjust = useCallback((target: WheelTarget, deltaSign: number) => {
    setBrush((prev) => {
      switch (target) {
        case 'depth':
          return {
            ...prev,
            depthMeters: clamp(prev.depthMeters + deltaSign * 0.004, 0, 0.12),
          };
        case 'radius':
          return {
            ...prev,
            radiusMeters: clamp(prev.radiusMeters + deltaSign * 0.005, 0.015, 0.14),
          };
        case 'falloff':
          return {
            ...prev,
            falloff: clamp(prev.falloff + deltaSign * 0.05, 0, 1),
          };
        case 'stiffness':
          return {
            ...prev,
            targetStiffness: clamp(prev.targetStiffness + deltaSign * 0.05, 0, 1),
          };
        case 'strength':
          return {
            ...prev,
            strength: clamp(prev.strength + deltaSign * 0.05, 0.05, 1),
          };
      }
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

  // Global Hotkeys (Blender-inspired + Brush Mode switches)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

      const key = e.key.toLowerCase();
      if (e.key === 'Tab') {
        e.preventDefault();
        const order: EditMode[] = ['preview', 'armature', 'muscle', 'skin', 'paint'];
        const next = order[(order.indexOf(mode) + 1) % order.length];
        handleChangeMode(next);
        return;
      }
      if (key === 'p') {
        setRunSettings((r) => ({ ...r, playing: !r.playing }));
      } else if (key === 'h') {
        setDockCollapsed((c) => !c);
      } else if (key === 'x') {
        setMirrorX((m) => !m);
      } else if (key === 'd') {
        setWheelTarget('depth');
      } else if (key === 'r') {
        setWheelTarget('radius');
      } else if (key === 'f') {
        setWheelTarget('falloff');
      } else if (key === 's') {
        setWheelTarget('stiffness');
      } else if (key === 'i') {
        setWheelTarget('strength');
      } else if (e.key === '1' || e.code === 'Numpad1') {
        viewportRef.current?.setCameraPreset('front');
      } else if (e.key === '3' || e.code === 'Numpad3') {
        viewportRef.current?.setCameraPreset('right');
      } else if (e.key === '7' || e.code === 'Numpad7') {
        viewportRef.current?.setCameraPreset('top');
      } else if (e.key === 'Home') {
        viewportRef.current?.setCameraPreset('threeQuarter');
      } else if (e.key === '[') {
        handleWheelAdjust('radius', -1);
      } else if (e.key === ']') {
        handleWheelAdjust('radius', 1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleChangeMode, handleWheelAdjust, mode]);

  return (
    <main
      data-mode={mode}
      data-running={runSettings.playing ? 'true' : 'false'}
      data-body-fat={bodyFat.toFixed(2)}
      data-muscle-mass={muscleMass.toFixed(2)}
      data-poke-preset={poke.preset}
      data-voxel-count={voxelStats.count}
      className="relative w-screen h-screen overflow-hidden bg-[#14171d]"
    >
      <TopBar
        layers={layers}
        onToggleLayer={handleToggleLayer}
        onRebuildVoxels={() => rebuildVoxels()}
        voxelCount={voxelStats.count}
      />

      <Viewport3D
        ref={viewportRef}
        mode={mode}
        joints={joints}
        bones={bones}
        muscles={muscles}
        skinBranches={skinBranches}
        unifiedSkin={unifiedSkin}
        voxels={voxels}
        voxelPitch={voxelPitch}
        bodyFat={bodyFat}
        layers={layers}
        skinOpacity={skinOpacity}
        runSettings={runSettings}
        fatPhysics={fatPhysics}
        poke={poke}
        selectedMuscleId={selectedMuscleId}
        selection={selection}
        mirrorX={mirrorX}
        brush={brush}
        wheelTarget={wheelTarget}
        stiffnessMemoryRef={stiffnessMemoryRef}
        onSelectMuscle={setSelectedMuscleId}
        onSelectNode={setSelection}
        onMuscleNodeDrag={handleMuscleNodeDrag}
        onSkinNodeDrag={handleSkinNodeDrag}
        onDragEnd={() => rebuildVoxels()}
        onBrushPainted={handleBrushPainted}
        onWheelAdjust={handleWheelAdjust}
      />

      <ControlDock
        collapsed={dockCollapsed}
        onToggleCollapsed={() => setDockCollapsed((c) => !c)}
        mode={mode}
        onChangeMode={handleChangeMode}
        runSettings={runSettings}
        onUpdateRunSettings={(patch) => setRunSettings((r) => ({ ...r, ...patch }))}
        fatPhysics={fatPhysics}
        onUpdateFatPhysics={(patch) => setFatPhysics((fp) => ({ ...fp, ...patch }))}
        poke={poke}
        onUpdatePoke={(patch) => setPoke((pk) => ({ ...pk, ...patch }))}
        mirrorX={mirrorX}
        onToggleMirrorX={() => setMirrorX((m) => !m)}
        skinOpacity={skinOpacity}
        onChangeSkinOpacity={setSkinOpacity}
        bodyFat={bodyFat}
        onChangeBodyFat={handleChangeBodyFat}
        muscleMass={muscleMass}
        onChangeMuscleMass={handleChangeMuscleMass}
        layers={layers}
        onToggleLayer={handleToggleLayer}
        onCameraPreset={handleCameraPreset}
        onStepZoom={handleStepZoom}
        muscles={muscles}
        selectedMuscleId={selectedMuscleId}
        onSelectMuscle={setSelectedMuscleId}
        selection={selection}
        onUpdateMuscleRadius={handleUpdateMuscleRadius}
        onResetMuscle={handleResetMuscle}
        skinBranches={skinBranches}
        selectedSkinBranchId={selectedSkinBranchId}
        selectedSkinRingIdx={selectedSkinRingIdx}
        onSelectSkinRing={(bId, rIdx) => {
          setSelectedSkinBranchId(bId);
          setSelectedSkinRingIdx(rIdx);
        }}
        onUpdateSkinRadius={handleUpdateSkinRadius}
        onResetAll={handleResetAll}
        brush={brush}
        wheelTarget={wheelTarget}
        onChangeWheelTarget={setWheelTarget}
        onUpdateBrush={(patch) => setBrush((prev) => ({ ...prev, ...patch }))}
        voxelPitch={voxelPitch}
        onChangeVoxelPitch={handleChangeVoxelPitch}
        voxelStats={voxelStats}
      />
    </main>
  );
}
