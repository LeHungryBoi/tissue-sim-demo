import {
  ChevronDown,
  ChevronUp,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { ControlDockPreview } from './ControlDockPreview';
import { ControlDockSwing } from './ControlDockSwing';
import { ControlDockArmature } from './ControlDockArmature';
import { ControlDockMuscle } from './ControlDockMuscle';
import { ControlDockSkin } from './ControlDockSkin';
import { ControlDockPaint } from './ControlDockPaint';
import { ControlDockInspect } from './ControlDockInspect';
import { ControlDockPoseCheck } from './ControlDockPoseCheck';
import type {
  ActiveSelection,
  BodyWeightBreakdown,
  BrushSettings,
  CameraPreset,
  EditMode,
  FatPhysicsSettings,
  FatSolverMode,
  LayerVisibility,
  MuscleDef,
  PokeSettings,
  RunSettings,
  SkeletonBone,
  SkinBranch,
  SkinInspectMode,
  StaticPoseSettings,
  SwingHeatmapMetric,
  SwingLiveStats,
  VertexInspectInfo,
  VoxelStats,
  WheelTarget,
} from '../anatomy';

export interface ControlDockProps {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  mode: EditMode;
  onChangeMode: (mode: EditMode) => void;
  runSettings: RunSettings;
  onUpdateRunSettings: (patch: Partial<RunSettings>) => void;
  animPhase: number;
  onScrubRunPhase: (phase: number) => void;
  staticPose: StaticPoseSettings;
  onUpdateStaticPose: (patch: Partial<StaticPoseSettings>) => void;
  onSettleStaticPose: () => void;
  fatPhysics: FatPhysicsSettings;
  onUpdateFatPhysics: (patch: Partial<FatPhysicsSettings>) => void;
  onResetFatPhysics: () => void;
  fatSolver: FatSolverMode;
  onChangeFatSolver: (solver: FatSolverMode) => void;
  legacyBulge: number;
  onChangeLegacyBulge: (value: number) => void;
  poke: PokeSettings;
  onUpdatePoke: (patch: Partial<PokeSettings>) => void;
  mirrorX: boolean;
  onToggleMirrorX: () => void;
  greySkin: boolean;
  onToggleGreySkin: () => void;
  skinWireframe: boolean;
  onToggleSkinWireframe: () => void;
  skinOpacity: number;
  onChangeSkinOpacity: (v: number) => void;
  fatOpacity: number;
  onChangeFatOpacity: (v: number) => void;
  bodyFat: number;
  onChangeBodyFat: (v: number) => void;
  fatRounding: number;
  onChangeFatRounding: (v: number) => void;
  muscleMass: number;
  onChangeMuscleMass: (v: number) => void;
  onApplyBodyPreset: (bodyFat: number, muscleMass: number) => void;
  skeletonScale: number;
  onChangeSkeletonScale: (v: number) => void;
  bodyWeight: BodyWeightBreakdown;
  layers: LayerVisibility;
  onToggleLayer: (key: keyof LayerVisibility) => void;
  onCameraPreset: (preset: CameraPreset) => void;
  onStepZoom: (dir: -1 | 1) => void;
  // Muscle mode
  muscles: MuscleDef[];
  selectedMuscleId: string;
  onSelectMuscle: (id: string) => void;
  selection: ActiveSelection | null;
  onUpdateMuscleRadius: (
    muscleId: string,
    stationIdx: number,
    nodeIdx: number,
    value: number,
  ) => void;
  onResetMuscle: (muscleId: string) => void;
  // Skin mode
  skinBranches: SkinBranch[];
  selectedSkinBranchId: string;
  selectedSkinRingIdx: number;
  onSelectSkinRing: (branchId: string, ringIdx: number) => void;
  onUpdateSkinRadius: (
    branchId: string,
    ringIdx: number,
    nodeIdx: number,
    value: number,
  ) => void;
  onResetAll: () => void;
  // Paint mode
  brush: BrushSettings;
  wheelTarget: WheelTarget;
  onChangeWheelTarget: (t: WheelTarget) => void;
  onUpdateBrush: (patch: Partial<BrushSettings>) => void;
  voxelPitch: number;
  onChangeVoxelPitch: (pitch: number) => void;
  voxelStats: VoxelStats;
  // Inspect mode
  bones: SkeletonBone[];
  inspectMode: SkinInspectMode;
  onChangeInspectMode: (mode: SkinInspectMode) => void;
  inspectBoneId: string;
  onChangeInspectBoneId: (boneId: string) => void;
  inspectWireframe: boolean;
  onToggleInspectWireframe: () => void;
  inspectedVertexInfo: VertexInspectInfo | null;
  // Swing Map mode
  swingMetric: SwingHeatmapMetric;
  onChangeSwingMetric: (metric: SwingHeatmapMetric) => void;
  swingScaleMaxMm: number;
  onChangeSwingScaleMaxMm: (mm: number) => void;
  swingStats: SwingLiveStats | null;
}

const MODE_TABS: { id: EditMode; label: string }[] = [
  { id: 'preview', label: 'Run & Skin' },
  { id: 'swing', label: 'Swing Map' },
  { id: 'poseCheck', label: 'Pose Check' },
  { id: 'armature', label: 'Armature' },
  { id: 'muscle', label: 'Muscle Lattice' },
  { id: 'skin', label: 'Skin Cage' },
  { id: 'paint', label: 'Fat Paint' },
  { id: 'inspect', label: 'Weight Inspect' },
];



export function ControlDock(props: ControlDockProps) {
  const {
  collapsed,
  onToggleCollapsed,
  mode,
  onChangeMode,
  runSettings,
  onUpdateRunSettings,
  fatPhysics,
  onUpdateFatPhysics,
  poke,
  onUpdatePoke,
  mirrorX,
  onToggleMirrorX,
  greySkin,
  onToggleGreySkin,
  skinWireframe,
  onToggleSkinWireframe,
  skinOpacity,
  onChangeSkinOpacity,
  fatOpacity,
  onChangeFatOpacity,
  bodyFat,
  onChangeBodyFat,
  muscleMass,
  onChangeMuscleMass,
  layers,
  onToggleLayer,
  onCameraPreset,
  onStepZoom,
  muscles,
  selectedMuscleId,
  onSelectMuscle,
  selection,
  onUpdateMuscleRadius,
  onResetMuscle,
  skinBranches,
  selectedSkinBranchId,
  selectedSkinRingIdx,
  onSelectSkinRing,
  onUpdateSkinRadius,
  onResetAll,
  brush,
  wheelTarget,
  onChangeWheelTarget,
  onUpdateBrush,
  voxelPitch,
  onChangeVoxelPitch,
  voxelStats,
} = props;

  return (
    <div
      className={`pointer-events-none fixed bottom-4 left-1/2 -translate-x-1/2 z-20 w-[min(1220px,96vw)] transition-transform duration-200 ease-out ${
        collapsed ? 'translate-y-[calc(100%-30px)]' : 'translate-y-0'
      }`}
    >
      {/* Collapse / Expand Handle */}
      <div className="flex justify-center">
        <button
          type="button"
          onClick={onToggleCollapsed}
          aria-expanded={!collapsed}
          className="pointer-events-auto inline-flex items-center gap-1.5 px-3 py-1 rounded-t-lg bg-[#1b1f27] border border-b-0 border-white/12 text-xs font-medium text-slate-300 hover:text-white transition-colors whitespace-nowrap"
        >
          {collapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          <span>{collapsed ? 'Show Controls (H)' : 'Hide Controls (H)'}</span>
        </button>
      </div>

      {/* Main Dock Surface (Solid/High-opacity, no backdrop-filter over WebGL) */}
      <section
        aria-label="Anatomy editor controls"
        className="pointer-events-auto bg-[#1b1f27]/96 border border-white/12 rounded-xl shadow-2xl px-4 py-3 space-y-3"
      >
        {/* Top Row: Edit Modes · Global Options · Camera */}
        <div className="flex flex-wrap items-center justify-between gap-3 pb-2.5 border-b border-white/8">
          {/* Edit Mode Segmented Control */}
          <div className="flex items-center gap-0.5 p-1 rounded-lg bg-[#13161c] border border-white/8 overflow-x-auto max-w-full">
            {MODE_TABS.map((tab) => {
              const active = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => onChangeMode(tab.id)}
                  aria-pressed={active}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#e58a3c] ${
                    active
                      ? 'bg-[#e58a3c] text-[#14171d] font-semibold'
                      : 'text-slate-300 hover:text-white hover:bg-white/5'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {/* Global Display & Symmetry Options */}
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={onToggleMirrorX}
              aria-pressed={mirrorX}
              className={`px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                mirrorX
                  ? 'bg-white/12 border-[#e58a3c]/60 text-slate-100'
                  : 'bg-transparent border-white/10 text-slate-400 hover:text-slate-200'
              }`}
            >
              X-Mirror (X): {mirrorX ? 'On' : 'Off'}
            </button>

            <button
              type="button"
              onClick={onToggleGreySkin}
              aria-pressed={greySkin}
              className={`px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                greySkin
                  ? 'bg-white/12 border-slate-300/60 text-slate-100'
                  : 'bg-transparent border-white/10 text-slate-400 hover:text-slate-200'
              }`}
            >
              Grey Skin: {greySkin ? 'On' : 'Off'}
            </button>

            <button
              type="button"
              onClick={onToggleSkinWireframe}
              aria-pressed={skinWireframe}
              className={`px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                skinWireframe
                  ? 'bg-sky-500/20 border-sky-400/60 text-sky-200'
                  : 'bg-transparent border-white/10 text-slate-400 hover:text-slate-200'
              }`}
            >
              Wireframe: {skinWireframe ? 'On' : 'Off'}
            </button>

            <label className="flex items-center gap-1.5 text-xs text-slate-300 whitespace-nowrap">
              <span>Skin</span>
              <input
                type="range"
                aria-label="Skin Opacity"
                min={0.08}
                max={1}
                step={0.02}
                value={skinOpacity}
                onChange={(e) => onChangeSkinOpacity(parseFloat(e.target.value))}
                className="studio-slider w-14"
              />
              <span className="font-mono-num text-slate-400 w-8 text-right">
                {Math.round(skinOpacity * 100)}%
              </span>
            </label>

            <label className="flex items-center gap-1.5 text-xs text-slate-300 whitespace-nowrap">
              <span>Fat Opacity</span>
              <input
                type="range"
                aria-label="Fat Opacity"
                min={0}
                max={1}
                step={0.01}
                value={fatOpacity}
                onChange={(e) => onChangeFatOpacity(parseFloat(e.target.value))}
                className="studio-slider w-14"
              />
              <span className="font-mono-num text-slate-400 w-8 text-right">
                {Math.round(fatOpacity * 100)}%
              </span>
            </label>
          </div>

          {/* Blender View Presets & Zoom */}
          <div className="flex items-center gap-1">
            {(['front', 'right', 'top', 'threeQuarter'] as CameraPreset[]).map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => onCameraPreset(preset)}
                className="px-2 py-1 text-xs text-slate-300 hover:text-white hover:bg-white/8 rounded transition-colors whitespace-nowrap shrink-0"
              >
                {preset === 'threeQuarter'
                  ? '3/4'
                  : preset.charAt(0).toUpperCase() + preset.slice(1)}
              </button>
            ))}
            <button
              type="button"
              onClick={() => onStepZoom(-1)}
              aria-label="Zoom in"
              className="p-1 text-slate-300 hover:text-white hover:bg-white/8 rounded"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onStepZoom(1)}
              aria-label="Zoom out"
              className="p-1 text-slate-300 hover:text-white hover:bg-white/8 rounded"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Bottom Rows: Mode-Specific Controls */}
        {mode === 'preview' && <ControlDockPreview {...props} />}
        {mode === 'swing' && <ControlDockSwing {...props} />}
        {mode === 'poseCheck' && <ControlDockPoseCheck {...props} />}
        {mode === 'armature' && <ControlDockArmature {...props} />}
        {mode === 'muscle' && <ControlDockMuscle {...props} />}
        {mode === 'skin' && <ControlDockSkin {...props} />}
        {mode === 'paint' && <ControlDockPaint {...props} />}
        {mode === 'inspect' && <ControlDockInspect {...props} />}

      </section>
    </div>
  );
}
