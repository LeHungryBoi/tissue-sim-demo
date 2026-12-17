import { useEffect, useState, type ReactNode } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, ZoomIn, ZoomOut } from 'lucide-react';
import { ControlDockPreview } from './ControlDockPreview';
import { ControlDockSolver } from './ControlDockSolver';
import { ControlDockSwing } from './ControlDockSwing';
import { ControlDockArmature } from './ControlDockArmature';
import { ControlDockMuscle } from './ControlDockMuscle';
import { ControlDockSkin } from './ControlDockSkin';
import { ControlDockPaint } from './ControlDockPaint';
import { ControlDockInspect } from './ControlDockInspect';
import { ControlDockPoseCheck } from './ControlDockPoseCheck';
import { ControlBottomBar } from './ControlBottomBar';
import { getShoulderFlexMuscleActivation } from '../anatomy';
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
  NedoPhysicsSettings,
  NedoUiStatus,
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
  nedoStatus: NedoUiStatus;
  onRetryNedo: () => void;
  nedoPhysics: NedoPhysicsSettings;
  onUpdateNedoPhysics: (patch: Partial<NedoPhysicsSettings>) => void;
  onResetNedoPhysics: () => void;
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


const BODY_PRESETS: readonly { label: string; fat: number; muscle: number }[] = [
  { label: '0% fat · 0% muscle', fat: 0, muscle: 0 },
  { label: '100% fat · 100% muscle', fat: 1, muscle: 1 },
  { label: '150% fat · 180% muscle', fat: 1.5, muscle: 1.8 },
  { label: '190% fat · 80% muscle', fat: 1.9, muscle: 0.8 },
];

const ACTIVATION_MUSCLE_IDS = new Set([
  'deltoid', 'deltoidAnt', 'deltoidPost', 'supraspinatus', 'infraspinatus',
  'teresMinor', 'teresMajor', 'subscapularis', 'bicep', 'bicepShort',
  'brachialis', 'brachioradialis', 'tricep', 'tricepLat', 'tricepMed',
  'serratus', 'serratusLower', 'trap', 'trapMid', 'trapLower', 'pecClav',
]);

const CONTROL_SECTIONS: { id: EditMode; label: string }[] = [
  { id: 'preview', label: 'Run & Tissue Physics' },
  { id: 'swing', label: 'Skin Swing Map' },
  { id: 'poseCheck', label: 'Pose Check' },
  { id: 'armature', label: 'Armature' },
  { id: 'muscle', label: 'Muscle Lattice' },
  { id: 'skin', label: 'Skin Cage' },
  { id: 'paint', label: 'Fat Paint' },
  { id: 'inspect', label: 'Weight Inspect' },
];

type SectionKey = 'global' | 'activation' | EditMode;

function ControlSection({
  title,
  open,
  active,
  onToggle,
  onActivate,
  children,
}: {
  title: string;
  open: boolean;
  active?: boolean;
  onToggle: () => void;
  onActivate?: () => void;
  children: ReactNode;
}) {
  return (
    <section className="overflow-hidden rounded-lg border border-white/10 bg-[#151922]">
      <div className="flex items-stretch">
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={open}
          aria-label={`${open ? 'Collapse' : 'Expand'} ${title}`}
          className="shrink-0 px-2 text-slate-400 hover:bg-white/5 hover:text-white"
        >
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
        </button>
        <button
          type="button"
          onClick={onActivate ?? onToggle}
          className="flex min-w-0 flex-1 items-center justify-between gap-2 py-2 pr-3 text-left text-xs font-semibold text-slate-100 hover:bg-white/5"
        >
          <span className="truncate">{title}</span>
          {active && <span className="shrink-0 rounded bg-[#e58a3c]/15 px-1.5 py-0.5 text-[10px] text-[#f5b47a]">Active tool</span>}
        </button>
      </div>
      {open && <div className="border-t border-white/8 px-3 py-3">{children}</div>}
    </section>
  );
}

export function ControlDock(props: ControlDockProps) {
  const {
    collapsed,
    onToggleCollapsed,
    mode,
    onChangeMode,
    runSettings,
    bodyFat,
    onChangeBodyFat,
    fatRounding,
    onChangeFatRounding,
    muscleMass,
    onChangeMuscleMass,
    onApplyBodyPreset,
    skeletonScale,
    onChangeSkeletonScale,
    bodyWeight,
    layers,
    onToggleLayer,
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
    onCameraPreset,
    onStepZoom,
    muscles,
    animPhase,
  } = props;

  const [leftCollapsed, setLeftCollapsed] = useState(collapsed);
  const [rightCollapsed, setRightCollapsed] = useState(collapsed);
  const [expanded, setExpanded] = useState<Record<SectionKey, boolean>>({
    global: true,
    activation: true,
    preview: true,
    swing: false,
    poseCheck: false,
    armature: false,
    muscle: false,
    skin: false,
    paint: false,
    inspect: false,
  });

  useEffect(() => {
    setExpanded((current) => (current[mode] ? current : { ...current, [mode]: true }));
  }, [mode]);

  // H remains a global show/hide shortcut; the two edge handles work independently.
  useEffect(() => {
    setLeftCollapsed(collapsed);
    setRightCollapsed(collapsed);
  }, [collapsed]);

  const toggleSection = (key: SectionKey) => {
    setExpanded((current) => ({ ...current, [key]: !current[key] }));
  };

  const activationRows = muscles
    .filter((muscle) => ACTIVATION_MUSCLE_IDS.has(muscle.id.replace(/_[LR]$/, '')))
    .map((muscle) => ({
      id: muscle.id,
      label: `${muscle.side === 'L' ? 'L' : muscle.side === 'R' ? 'R' : 'C'} · ${muscle.name.replace(/^(Left|Right) /, '')}`,
      value: getShoulderFlexMuscleActivation(muscle.id, animPhase),
    }));

  const layerItems: { key: keyof LayerVisibility; label: string }[] = [
    { key: 'skeleton', label: 'Skeleton' },
    { key: 'muscles', label: 'Muscles' },
    { key: 'fascia', label: 'Fascia' },
    { key: 'skin', label: 'Skin' },
    { key: 'fat', label: 'Fat' },
    { key: 'showAllLattices', label: 'Show all lattices' },
  ];

  return (
    <>
      <aside
        data-testid="left-control-panel"
        aria-label="Body composition and global controls"
        className={`pointer-events-auto fixed left-3 top-14 bottom-[140px] z-30 tissue-side-panel-left transition-transform duration-200 ease-out ${
          leftCollapsed ? '-translate-x-[calc(100%-32px)]' : 'translate-x-0'
        }`}
      >
        <section className="relative flex h-full min-h-0 flex-col overflow-hidden rounded-xl border border-white/12 bg-[#1b1f27]/[0.98] shadow-2xl">
          <header className="flex shrink-0 items-center justify-between gap-2 border-b border-white/10 px-3 py-3 pr-10">
            <div className="min-w-0">
              <div className="text-sm font-semibold text-white">Body & Display</div>
              <div className="text-[10px] text-slate-400">Composition, layers and camera</div>
            </div>
            <span className="rounded bg-white/8 px-2 py-1 text-[10px] text-slate-300">Global</span>
          </header>
          <button
            type="button"
            onClick={() => setLeftCollapsed((value) => !value)}
            aria-expanded={!leftCollapsed}
            aria-label={leftCollapsed ? 'Show left panel' : 'Hide left panel'}
            title={leftCollapsed ? 'Show left panel' : 'Hide left panel'}
            className="absolute right-1.5 top-3 z-10 rounded-md p-1 text-slate-300 hover:bg-white/10 hover:text-white"
          >
            <ChevronLeft className={`h-4 w-4 transition-transform ${leftCollapsed ? 'rotate-180' : ''}`} />
          </button>

          {/* This is the only vertical scroller in the left panel. */}
          <div data-testid="left-panel-scroll" className="min-h-0 flex-1 space-y-2 overflow-y-auto overscroll-y-auto px-2.5 py-2.5 text-xs text-slate-300">
            <ControlSection title="Universal Controls" open={expanded.global} onToggle={() => toggleSection('global')}>
              <div className="space-y-3">
                <div>
                  <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">Body composition</div>
                  <div className="space-y-2">
                    <label className="grid grid-cols-[72px_1fr_42px] items-center gap-2">
                      <span>Body fat</span>
                      <input type="range" min={0} max={2} step={0.01} value={bodyFat} onChange={(e) => onChangeBodyFat(Number(e.target.value))} className="studio-slider w-full" aria-label="Body fat" />
                      <span className="font-mono-num text-right text-slate-200">{Math.round(bodyFat * 100)}%</span>
                    </label>
                    <label className="grid grid-cols-[72px_1fr_42px] items-center gap-2">
                      <span>Muscle</span>
                      <input type="range" min={0} max={2} step={0.01} value={muscleMass} onChange={(e) => onChangeMuscleMass(Number(e.target.value))} className="studio-slider w-full" aria-label="Muscle mass" />
                      <span className="font-mono-num text-right text-slate-200">{Math.round(muscleMass * 100)}%</span>
                    </label>
                    <label className="grid grid-cols-[72px_1fr_42px] items-center gap-2">
                      <span>Skeleton</span>
                      <input type="range" min={0.8} max={1.35} step={0.01} value={skeletonScale} onChange={(e) => onChangeSkeletonScale(Number(e.target.value))} className="studio-slider w-full" aria-label="Skeleton scale" />
                      <span className="font-mono-num text-right text-slate-200">{Math.round(skeletonScale * 100)}%</span>
                    </label>
                    <label className="grid grid-cols-[72px_1fr_42px] items-center gap-2">
                      <span>Fat shape</span>
                      <input type="range" min={0} max={1} step={0.01} value={fatRounding} onChange={(e) => onChangeFatRounding(Number(e.target.value))} className="studio-slider w-full" aria-label="Fat rounding" />
                      <span className="font-mono-num text-right text-slate-200">{Math.round(fatRounding * 100)}%</span>
                    </label>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {BODY_PRESETS.map((preset) => {
                      const active = Math.abs(bodyFat - preset.fat) < 0.01 && Math.abs(muscleMass - preset.muscle) < 0.01;
                      return (
                        <button key={preset.label} type="button" aria-pressed={active} onClick={() => onApplyBodyPreset(preset.fat, preset.muscle)} className={`rounded-md border px-2 py-1 text-[10px] ${active ? 'border-[#e58a3c]/70 bg-[#e58a3c]/15 text-[#f5b47a]' : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'}`}>
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                  <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 border-t border-white/8 pt-2 font-mono-num text-[10px]">
                    <span>Bone <b className="text-slate-100">{bodyWeight.boneMassKg.toFixed(1)} kg</b></span>
                    <span>Muscle <b className="text-slate-100">{bodyWeight.muscleMassKg.toFixed(1)} kg</b></span>
                    <span>Fat <b className="text-slate-100">{bodyWeight.fatMassKg.toFixed(1)} kg</b></span>
                    <span className="text-[#f5b47a]">Total <b>{bodyWeight.totalBodyWeightKg.toFixed(1)} kg</b></span>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      onApplyBodyPreset(1, 1);
                      props.onUpdateRunSettings({ animationId: 'shoulderFlex', playing: false });
                      onChangeMode('preview');
                    }}
                    className="mt-2 w-full rounded-md border border-[#e58a3c]/45 bg-[#e58a3c]/10 px-2.5 py-2 text-left text-[11px] font-semibold text-[#f5b47a] hover:bg-[#e58a3c]/20"
                  >
                    Apply shoulder GIF setup · 100% fat / 100% muscle
                  </button>
                </div>

                <div className="border-t border-white/8 pt-3">
                  <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">Display and layers</div>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button type="button" onClick={onToggleMirrorX} aria-pressed={mirrorX} className={`rounded-md border px-2 py-1.5 text-left ${mirrorX ? 'border-[#e58a3c]/60 bg-white/10 text-slate-100' : 'border-white/10 text-slate-400'}`}>X-Mirror · {mirrorX ? 'On' : 'Off'}</button>
                    <button type="button" onClick={onToggleGreySkin} aria-pressed={greySkin} className={`rounded-md border px-2 py-1.5 text-left ${greySkin ? 'border-white/35 bg-white/10 text-slate-100' : 'border-white/10 text-slate-400'}`}>Grey Skin · {greySkin ? 'On' : 'Off'}</button>
                    <button type="button" onClick={onToggleSkinWireframe} aria-pressed={skinWireframe} className={`rounded-md border px-2 py-1.5 text-left ${skinWireframe ? 'border-sky-400/60 bg-sky-500/15 text-sky-200' : 'border-white/10 text-slate-400'}`}>Wireframe · {skinWireframe ? 'On' : 'Off'}</button>
                    <button type="button" onClick={props.onResetAll} className="rounded-md border border-white/10 px-2 py-1.5 text-left text-slate-300 hover:bg-white/8">Reset anatomy</button>
                  </div>
                  <div className="mt-2 space-y-2">
                    <label className="grid grid-cols-[72px_1fr_36px] items-center gap-2"><span>Skin opacity</span><input type="range" min={0.08} max={1} step={0.02} value={skinOpacity} onChange={(e) => onChangeSkinOpacity(Number(e.target.value))} className="studio-slider w-full" /><span className="font-mono-num text-right">{Math.round(skinOpacity * 100)}%</span></label>
                    <label className="grid grid-cols-[72px_1fr_36px] items-center gap-2"><span>Fat opacity</span><input type="range" min={0} max={1} step={0.01} value={fatOpacity} onChange={(e) => onChangeFatOpacity(Number(e.target.value))} className="studio-slider w-full" /><span className="font-mono-num text-right">{Math.round(fatOpacity * 100)}%</span></label>
                  </div>
                  <div className="mt-2 grid grid-cols-2 gap-1.5">
                    {layerItems.map((item) => (
                      <label key={item.key} className="flex items-center gap-2 rounded px-1.5 py-1 hover:bg-white/5">
                        <input type="checkbox" checked={layers[item.key]} onChange={() => onToggleLayer(item.key)} className="accent-[#e58a3c]" />
                        <span>{item.label}</span>
                      </label>
                    ))}
                  </div>
                </div>

                <div className="border-t border-white/8 pt-3">
                  <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">Camera</div>
                  <div className="grid grid-cols-4 gap-1.5">
                    {(['front', 'right', 'top', 'threeQuarter'] as CameraPreset[]).map((preset) => (
                      <button key={preset} type="button" onClick={() => onCameraPreset(preset)} className="rounded-md border border-white/10 bg-white/5 px-1.5 py-1.5 text-[10px] text-slate-300 hover:bg-white/10">
                        {preset === 'threeQuarter' ? '3/4' : preset[0].toUpperCase() + preset.slice(1)}
                      </button>
                    ))}
                  </div>
                  <div className="mt-2 flex gap-1.5">
                    <button type="button" onClick={() => onStepZoom(-1)} className="flex flex-1 items-center justify-center gap-1 rounded-md border border-white/10 py-1.5 text-slate-300 hover:bg-white/8"><ZoomIn className="h-3.5 w-3.5" /> Zoom in</button>
                    <button type="button" onClick={() => onStepZoom(1)} className="flex flex-1 items-center justify-center gap-1 rounded-md border border-white/10 py-1.5 text-slate-300 hover:bg-white/8"><ZoomOut className="h-3.5 w-3.5" /> Zoom out</button>
                  </div>
                </div>
              </div>
            </ControlSection>
          </div>
        </section>
      </aside>

      <aside
        data-testid="right-control-panel"
        aria-label="Muscle activation and editing tools"
        className={`pointer-events-auto fixed right-3 top-14 bottom-[140px] z-30 tissue-side-panel-right transition-transform duration-200 ease-out ${
          rightCollapsed ? 'translate-x-[calc(100%-32px)]' : 'translate-x-0'
        }`}
      >
        <section className="relative flex h-full min-h-0 flex-col overflow-hidden rounded-xl border border-white/12 bg-[#1b1f27]/[0.98] shadow-2xl">
          <header className="flex shrink-0 items-center justify-between gap-2 border-b border-white/10 px-3 py-3 pr-10">
            <div className="min-w-0">
              <div className="text-sm font-semibold text-white">Muscles & Tools</div>
              <div className="text-[10px] text-slate-400">Activation, editing and diagnostics</div>
            </div>
            <span className="rounded bg-[#e58a3c]/12 px-2 py-1 text-[10px] text-[#f5b47a]">{mode}</span>
          </header>
          <button
            type="button"
            onClick={() => setRightCollapsed((value) => !value)}
            aria-expanded={!rightCollapsed}
            aria-label={rightCollapsed ? 'Show right panel' : 'Hide right panel'}
            title={rightCollapsed ? 'Show right panel' : 'Hide right panel'}
            className="absolute right-1.5 top-3 z-10 rounded-md p-1 text-slate-300 hover:bg-white/10 hover:text-white"
          >
            <ChevronRight className={`h-4 w-4 transition-transform ${rightCollapsed ? 'rotate-180' : ''}`} />
          </button>

          {/* One scroll surface: chart rows intentionally do not create a nested scroller. */}
          <div data-testid="right-panel-scroll" className="min-h-0 flex-1 space-y-2 overflow-y-auto overscroll-y-auto px-2.5 py-2.5 text-xs text-slate-300">
            <ControlSection
              title="Shoulder Flex Muscle Activation"
              open={expanded.activation}
              active={runSettings.animationId === 'shoulderFlex'}
              onToggle={() => toggleSection('activation')}
            >
              <div className="space-y-2">
                {runSettings.animationId !== 'shoulderFlex' && (
                  <p className="text-[10px] text-slate-400">Select “Shoulder Flex” in the bottom animation controls to drive this recruitment map.</p>
                )}
                <div className="space-y-1.5 pr-1">
                  {activationRows.map((row) => (
                    <div key={row.id} className="grid grid-cols-[minmax(0,1fr)_82px_30px] items-center gap-2">
                      <span className="truncate text-[10px] text-slate-300" title={row.label}>{row.label}</span>
                      <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
                        <div className="h-full rounded-full bg-[#e58a3c]" style={{ width: `${Math.round(row.value * 100)}%` }} />
                      </div>
                      <span className="font-mono-num text-right text-[10px] text-slate-200">{Math.round(row.value * 100)}%</span>
                    </div>
                  ))}
                </div>
                <p className="text-[10px] leading-relaxed text-slate-500">Recruitment is an explicit drive signal for the current target pose. It adds active muscle tension and belly bulge; joint motion is still kinematic at this stage.</p>
              </div>
            </ControlSection>

            {CONTROL_SECTIONS.map((section) => (
              <ControlSection
                key={section.id}
                title={section.label}
                open={expanded[section.id]}
                active={mode === section.id}
                onToggle={() => toggleSection(section.id)}
                onActivate={() => onChangeMode(section.id)}
              >
                {section.id === 'preview' && (
                  <div className="space-y-2.5">
                    <ControlDockSolver
                      solver={props.fatSolver}
                      status={props.nedoStatus}
                      onChange={props.onChangeFatSolver}
                      onRetry={props.onRetryNedo}
                    />
                    <ControlDockPreview {...props} />
                  </div>
                )}
                {section.id === 'swing' && <ControlDockSwing {...props} />}
                {section.id === 'poseCheck' && <ControlDockPoseCheck {...props} />}
                {section.id === 'armature' && <ControlDockArmature {...props} />}
                {section.id === 'muscle' && <ControlDockMuscle {...props} />}
                {section.id === 'skin' && <ControlDockSkin {...props} />}
                {section.id === 'paint' && <ControlDockPaint {...props} />}
                {section.id === 'inspect' && <ControlDockInspect {...props} />}
              </ControlSection>
            ))}
          </div>
        </section>
      </aside>

      <ControlBottomBar {...props} />
    </>
  );
}
