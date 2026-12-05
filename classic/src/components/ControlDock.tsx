import {
  ChevronDown,
  ChevronUp,
  Pause,
  Play,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  ActiveSelection,
  BrushPolarity,
  BrushSettings,
  CameraPreset,
  EditMode,
  FatPhysicsSettings,
  LayerVisibility,
  MuscleDef,
  PokePreset,
  PokeSettings,
  RunSettings,
  SkinBranch,
  VoxelStats,
  WheelTarget,
} from '../anatomy/types';

interface ControlDockProps {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  mode: EditMode;
  onChangeMode: (mode: EditMode) => void;
  runSettings: RunSettings;
  onUpdateRunSettings: (patch: Partial<RunSettings>) => void;
  fatPhysics: FatPhysicsSettings;
  onUpdateFatPhysics: (patch: Partial<FatPhysicsSettings>) => void;
  poke: PokeSettings;
  onUpdatePoke: (patch: Partial<PokeSettings>) => void;
  mirrorX: boolean;
  onToggleMirrorX: () => void;
  skinOpacity: number;
  onChangeSkinOpacity: (v: number) => void;
  bodyFat: number;
  onChangeBodyFat: (v: number) => void;
  muscleMass: number;
  onChangeMuscleMass: (v: number) => void;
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
}

const MODE_TABS: { id: EditMode; label: string }[] = [
  { id: 'preview', label: 'Run & Skin' },
  { id: 'armature', label: 'Armature' },
  { id: 'muscle', label: 'Muscle Lattice' },
  { id: 'skin', label: 'Skin Cage' },
  { id: 'paint', label: 'Fat Paint' },
];

const WHEEL_TARGETS: {
  id: WheelTarget;
  label: string;
  hotkey: string;
  modHint: string;
}[] = [
  { id: 'depth', label: 'Depth', hotkey: 'D', modHint: 'Wheel' },
  { id: 'radius', label: 'Radius', hotkey: 'R', modHint: 'Shift+Wheel' },
  { id: 'falloff', label: 'Falloff', hotkey: 'F', modHint: 'Alt+Wheel' },
  { id: 'stiffness', label: 'Stiffness', hotkey: 'S', modHint: 'Ctrl+Wheel' },
  { id: 'strength', label: 'Strength', hotkey: 'I', modHint: 'Hotkey I' },
];

export function ControlDock({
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
  skinOpacity,
  onChangeSkinOpacity,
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
}: ControlDockProps) {
  const selectedMuscle = muscles.find((m) => m.id === selectedMuscleId) ?? muscles[0];
  const activeStationIdx =
    selection?.kind === 'muscle' && selection.ownerId === selectedMuscle?.id
      ? selection.stationIndex
      : Math.min(1, (selectedMuscle?.stations.length ?? 1) - 1);
  const activeStation = selectedMuscle?.stations[activeStationIdx];

  const selectedBranch =
    skinBranches.find((b) => b.id === selectedSkinBranchId) ?? skinBranches[0];
  const activeRing =
    selectedBranch?.rings[selectedSkinRingIdx] ?? selectedBranch?.rings[0];

  return (
    <div
      className={`pointer-events-none fixed bottom-4 left-1/2 -translate-x-1/2 z-20 w-[min(1160px,96vw)] transition-transform duration-200 ease-out ${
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
          <div className="flex items-center gap-1 p-1 rounded-lg bg-[#13161c] border border-white/8">
            {MODE_TABS.map((tab) => {
              const active = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => onChangeMode(tab.id)}
                  aria-pressed={active}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#e58a3c] ${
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

          {/* Symmetry & Skin Opacity */}
          <div className="flex items-center gap-4">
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

            <label className="flex items-center gap-2 text-xs text-slate-300 whitespace-nowrap">
              <span>Skin Opacity</span>
              <input
                type="range"
                min={0.08}
                max={1}
                step={0.02}
                value={skinOpacity}
                onChange={(e) => onChangeSkinOpacity(parseFloat(e.target.value))}
                className="studio-slider w-20"
              />
              <span className="font-mono-num text-slate-400 w-9 text-right">
                {Math.round(skinOpacity * 100)}%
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
        {mode === 'preview' && (
          <div className="space-y-2.5 text-xs text-slate-300">
            {/* Animation & Cycle Poke Row */}
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={() => onUpdateRunSettings({ playing: !runSettings.playing })}
                  aria-pressed={runSettings.playing}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-medium transition-colors whitespace-nowrap shrink-0 ${
                    runSettings.playing
                      ? 'bg-[#e58a3c] text-[#14171d] font-semibold'
                      : 'bg-white/10 text-slate-200 hover:bg-white/16'
                  }`}
                >
                  {runSettings.playing ? (
                    <Pause className="w-3.5 h-3.5" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                  <span>{runSettings.playing ? 'Pause Run' : 'Play Run'}</span>
                </button>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Body Fat</span>
                  <input
                    type="range"
                    aria-label="Body Fat"
                    min={0}
                    max={1}
                    step={0.02}
                    value={bodyFat}
                    onChange={(e) => onChangeBodyFat(parseFloat(e.target.value))}
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-400 w-8 text-right">
                    {Math.round(bodyFat * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Muscle</span>
                  <input
                    type="range"
                    aria-label="Muscle"
                    min={0}
                    max={1}
                    step={0.02}
                    value={muscleMass}
                    onChange={(e) => onChangeMuscleMass(parseFloat(e.target.value))}
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-400 w-8 text-right">
                    {Math.round(muscleMass * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Run Speed</span>
                  <input
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.05}
                    value={runSettings.speed}
                    onChange={(e) =>
                      onUpdateRunSettings({ speed: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {runSettings.speed.toFixed(2)}x
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Poke Cycle</span>
                  <select
                    aria-label="Poke Cycle"
                    value={poke.preset}
                    onChange={(e) => onUpdatePoke({ preset: e.target.value as PokePreset })}
                    className="bg-[#13161c] border border-white/14 rounded-md px-2 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
                  >
                    <option value="none">None</option>
                    <option value="belly">Belly Poke</option>
                    <option value="chest">Chest Poke</option>
                    <option value="glute">Glute Poke</option>
                    <option value="thigh">Thigh Poke</option>
                  </select>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Poke Force</span>
                  <input
                    type="range"
                    min={0.02}
                    max={0.085}
                    step={0.005}
                    value={poke.force}
                    onChange={(e) => onUpdatePoke({ force: parseFloat(e.target.value) })}
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {(poke.force * 100).toFixed(1)}cm
                  </span>
                </label>
              </div>

              <button
                type="button"
                onClick={onResetAll}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/8 hover:bg-white/14 text-slate-200 transition-colors whitespace-nowrap shrink-0"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset Body</span>
              </button>
            </div>

            {/* Viscoelastic Fat Tissue Physics Row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-white/8">
              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Softness</span>
                  <input
                    type="range"
                    min={0.25}
                    max={1.9}
                    step={0.05}
                    value={fatPhysics.softness}
                    onChange={(e) =>
                      onUpdateFatPhysics({ softness: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {fatPhysics.softness.toFixed(2)}x
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Damping</span>
                  <input
                    type="range"
                    min={0.05}
                    max={1.5}
                    step={0.05}
                    value={fatPhysics.damping}
                    onChange={(e) =>
                      onUpdateFatPhysics({ damping: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-8 text-right">
                    {fatPhysics.damping.toFixed(2)}
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Coupling</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={fatPhysics.coupling}
                    onChange={(e) =>
                      onUpdateFatPhysics({ coupling: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {Math.round(fatPhysics.coupling * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Squish Bulge</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={fatPhysics.bulge}
                    onChange={(e) =>
                      onUpdateFatPhysics({ bulge: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {Math.round(fatPhysics.bulge * 100)}%
                  </span>
                </label>
              </div>

              <span className="text-slate-400 whitespace-nowrap hidden xl:inline">
                LMB Skin Poke · MMB Pan · RMB Orbit
              </span>
            </div>
          </div>
        )}

        {mode === 'armature' && (
          <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-slate-300">
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onUpdateRunSettings({ playing: !runSettings.playing })}
                aria-pressed={runSettings.playing}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/10 hover:bg-white/16 text-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                {runSettings.playing ? (
                  <Pause className="w-3 h-3" />
                ) : (
                  <Play className="w-3 h-3" />
                )}
                <span>{runSettings.playing ? 'Pause Run' : 'Play Run'}</span>
              </button>
              <span className="text-slate-400">
                Armature terminates at neck base, wrists, and ankles (no head, palms, or soles)
              </span>
            </div>
            <div className="flex items-center gap-3">
              <span className="text-slate-400 whitespace-nowrap hidden md:inline">
                MMB Pan · RMB / Shift+MMB Orbit · Ctrl+MMB Zoom · Space+Drag Trackpad
              </span>
              <button
                type="button"
                onClick={onResetAll}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/8 hover:bg-white/14 text-slate-200 transition-colors whitespace-nowrap shrink-0"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset Body</span>
              </button>
            </div>
          </div>
        )}

        {mode === 'muscle' && selectedMuscle && activeStation && (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2.5">
              <label className="flex items-center gap-2 text-xs text-slate-200 whitespace-nowrap">
                <span>Muscle Mass</span>
                <input
                  type="range"
                  aria-label="Muscle Mass"
                  min={0}
                  max={1}
                  step={0.02}
                  value={muscleMass}
                  onChange={(e) => onChangeMuscleMass(parseFloat(e.target.value))}
                  className="studio-slider w-16"
                />
                <span className="font-mono-num text-slate-400 w-8 text-right">
                  {Math.round(muscleMass * 100)}%
                </span>
              </label>

              <label htmlFor="muscle-select" className="text-xs text-slate-400 whitespace-nowrap">
                Muscle
              </label>
              <select
                id="muscle-select"
                value={selectedMuscle.id}
                onChange={(e) => onSelectMuscle(e.target.value)}
                className="bg-[#13161c] border border-white/12 rounded-md px-2.5 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
              >
                {muscles.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.stations.length} stations)
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={() => onToggleLayer('showAllLattices')}
                aria-pressed={layers.showAllLattices}
                className={`px-2.5 py-1 text-xs rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                  layers.showAllLattices
                    ? 'bg-white/12 border-[#e58a3c]/60 text-slate-100'
                    : 'border-white/10 text-slate-400 hover:text-slate-200'
                }`}
              >
                All Lattices
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="text-slate-400 font-mono-num whitespace-nowrap">
                Station {activeStationIdx + 1}/{selectedMuscle.stations.length}
              </span>
              {(['Front', 'Back', 'Outer', 'Inner'] as const).map((axisLabel, nIdx) => (
                <label key={axisLabel} className="flex items-center gap-1.5 text-slate-300">
                  <span>{axisLabel}</span>
                  <input
                    type="range"
                    min={0.01}
                    max={0.14}
                    step={0.002}
                    value={activeStation.radii[nIdx]}
                    onChange={(e) =>
                      onUpdateMuscleRadius(
                        selectedMuscle.id,
                        activeStationIdx,
                        nIdx,
                        parseFloat(e.target.value),
                      )
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {(activeStation.radii[nIdx] * 100).toFixed(1)}
                  </span>
                </label>
              ))}
              <button
                type="button"
                onClick={() => onResetMuscle(selectedMuscle.id)}
                className="px-2.5 py-1 rounded-md bg-white/8 hover:bg-white/14 text-slate-200 transition-colors whitespace-nowrap shrink-0"
              >
                Reset Muscle
              </button>
            </div>
          </div>
        )}

        {mode === 'skin' && selectedBranch && activeRing && (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-2 text-xs text-slate-200 whitespace-nowrap">
                <span>Body Fat</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={bodyFat}
                  onChange={(e) => onChangeBodyFat(parseFloat(e.target.value))}
                  className="studio-slider w-16"
                />
                <span className="font-mono-num text-slate-400 w-8 text-right">
                  {Math.round(bodyFat * 100)}%
                </span>
              </label>

              <label htmlFor="skin-ring-select" className="text-xs text-slate-400 whitespace-nowrap">
                Ring
              </label>
              <select
                id="skin-ring-select"
                value={`${selectedBranch.id}::${selectedSkinRingIdx}`}
                onChange={(e) => {
                  const [bId, rStr] = e.target.value.split('::');
                  onSelectSkinRing(bId, parseInt(rStr, 10));
                }}
                className="bg-[#13161c] border border-white/12 rounded-md px-2.5 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
              >
                {skinBranches.map((b) =>
                  b.rings.map((r, rIdx) => (
                    <option key={`${b.id}::${rIdx}`} value={`${b.id}::${rIdx}`}>
                      {b.label} — {r.label}
                    </option>
                  )),
                )}
              </select>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              {(['Front', 'Back', 'Side+', 'Side-'] as const).map((axisLabel, nIdx) => (
                <label key={axisLabel} className="flex items-center gap-1.5 text-slate-300">
                  <span>{axisLabel}</span>
                  <input
                    type="range"
                    min={0.025}
                    max={0.26}
                    step={0.002}
                    value={activeRing.radii[nIdx]}
                    onChange={(e) =>
                      onUpdateSkinRadius(
                        selectedBranch.id,
                        selectedSkinRingIdx,
                        nIdx,
                        parseFloat(e.target.value),
                      )
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {(activeRing.radii[nIdx] * 100).toFixed(1)}
                  </span>
                </label>
              ))}
              <button
                type="button"
                onClick={onResetAll}
                className="px-2.5 py-1 rounded-md bg-white/8 hover:bg-white/14 text-slate-200 transition-colors whitespace-nowrap shrink-0"
              >
                Reset All
              </button>
            </div>
          </div>
        )}

        {mode === 'paint' && (
          <div className="space-y-2.5">
            {/* Scroll-Wheel Mode Switch (with hotkeys + modifier hints) */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs text-slate-400 mr-1 whitespace-nowrap">
                  Scroll Wheel Target:
                </span>
                {WHEEL_TARGETS.map((wt) => {
                  const active = wheelTarget === wt.id;
                  return (
                    <button
                      key={wt.id}
                      type="button"
                      onClick={() => onChangeWheelTarget(wt.id)}
                      aria-pressed={active}
                      title={`${wt.label} (${wt.modHint} or hotkey ${wt.hotkey})`}
                      className={`px-2.5 py-1 text-xs rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                        active
                          ? 'bg-[#e58a3c]/20 border-[#e58a3c] text-[#fbbf24] font-medium'
                          : 'bg-[#13161c] border-white/10 text-slate-300 hover:text-white'
                      }`}
                    >
                      {wt.label} ({wt.hotkey})
                    </button>
                  );
                })}
              </div>

              {/* Brush Polarity & Voxel Pitch */}
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#13161c] border border-white/8">
                  {(['paint', 'smooth', 'reset'] as BrushPolarity[]).map((pol) => (
                    <button
                      key={pol}
                      type="button"
                      onClick={() => onUpdateBrush({ polarity: pol })}
                      aria-pressed={brush.polarity === pol}
                      className={`px-2 py-0.5 text-xs rounded transition-colors capitalize whitespace-nowrap ${
                        brush.polarity === pol
                          ? 'bg-white/16 text-white font-medium'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {pol}
                    </button>
                  ))}
                </div>

                <label className="flex items-center gap-1.5 text-xs text-slate-400 whitespace-nowrap">
                  <span>Pitch</span>
                  <select
                    aria-label="Voxel pitch"
                    value={voxelPitch}
                    onChange={(e) => onChangeVoxelPitch(parseFloat(e.target.value))}
                    className="bg-[#13161c] border border-white/12 rounded px-2 py-0.5 text-xs text-slate-200 font-mono-num"
                  >
                    <option value={0.026}>2.6 cm</option>
                    <option value={0.02}>2.0 cm</option>
                    <option value={0.016}>1.6 cm</option>
                  </select>
                </label>
              </div>
            </div>

            {/* Precision Parameter Sliders & Stiffness Ramp */}
            <div className="flex flex-wrap items-center justify-between gap-4 text-xs">
              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'depth' ? 'text-[#fbbf24] font-medium' : ''}>
                    Depth
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={0.12}
                    step={0.002}
                    value={brush.depthMeters}
                    onChange={(e) =>
                      onUpdateBrush({ depthMeters: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-20"
                  />
                  <span className="font-mono-num text-slate-300 w-12 text-right">
                    {(brush.depthMeters * 100).toFixed(1)} cm
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'radius' ? 'text-[#fbbf24] font-medium' : ''}>
                    Radius
                  </span>
                  <input
                    type="range"
                    min={0.015}
                    max={0.14}
                    step={0.002}
                    value={brush.radiusMeters}
                    onChange={(e) =>
                      onUpdateBrush({ radiusMeters: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-20"
                  />
                  <span className="font-mono-num text-slate-300 w-12 text-right">
                    {(brush.radiusMeters * 100).toFixed(1)} cm
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'falloff' ? 'text-[#fbbf24] font-medium' : ''}>
                    Falloff
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={brush.falloff}
                    onChange={(e) =>
                      onUpdateBrush({ falloff: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-300 w-9 text-right">
                    {Math.round(brush.falloff * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'stiffness' ? 'text-[#fbbf24] font-medium' : ''}>
                    Stiffness
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={brush.targetStiffness}
                    onChange={(e) =>
                      onUpdateBrush({ targetStiffness: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-300 w-8 text-right">
                    {brush.targetStiffness.toFixed(2)}
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'strength' ? 'text-[#fbbf24] font-medium' : ''}>
                    Strength
                  </span>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={brush.strength}
                    onChange={(e) =>
                      onUpdateBrush({ strength: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-300 w-8 text-right">
                    {Math.round(brush.strength * 100)}%
                  </span>
                </label>
              </div>

              {/* Stiffness Color Legend & Avg */}
              <div className="flex items-center gap-2 text-slate-400 whitespace-nowrap">
                <span>Soft 0.0</span>
                <div
                  className="w-20 h-2.5 rounded-sm border border-white/15"
                  style={{
                    background:
                      'linear-gradient(90deg, #eab655 0%, #e2814b 35%, #b2324b 70%, #5b2358 100%)',
                  }}
                />
                <span>Stiff 1.0</span>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span className="font-mono-num text-slate-300">
                  Avg {voxelStats.avgStiffness.toFixed(2)}
                </span>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
