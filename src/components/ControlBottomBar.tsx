import { Pause, Play, RotateCcw } from 'lucide-react';
import { ANIMATION_PRESETS, type AnimationId, type EditMode, type LayerVisibility, type PokePreset } from '../anatomy';
import type { ControlDockProps } from './ControlDock';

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

const LAYER_ITEMS: readonly { key: keyof LayerVisibility; label: string }[] = [
  { key: 'skeleton', label: 'Armature' },
  { key: 'muscles', label: 'Muscles' },
  { key: 'fascia', label: 'Fascia' },
  { key: 'skin', label: 'Skin' },
  { key: 'fat', label: 'Fat Voxels' },
  { key: 'showAllLattices', label: 'Show all lattices' },
];

const displayChipClass = (active: boolean) =>
  `shrink-0 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-[#e58a3c] ${
    active
      ? 'border-[#e58a3c]/60 bg-[#e58a3c]/15 text-[#f5b47a]'
      : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
  }`;

export function ControlBottomBar({
  mode,
  onChangeMode,
  runSettings,
  onUpdateRunSettings,
  animPhase,
  onScrubRunPhase,
  poke,
  onUpdatePoke,
  onResetAll,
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
  layers,
  onToggleLayer,
}: Pick<ControlDockProps,
  | 'mode'
  | 'onChangeMode'
  | 'runSettings'
  | 'onUpdateRunSettings'
  | 'animPhase'
  | 'onScrubRunPhase'
  | 'poke'
  | 'onUpdatePoke'
  | 'onResetAll'
  | 'mirrorX'
  | 'onToggleMirrorX'
  | 'greySkin'
  | 'onToggleGreySkin'
  | 'skinWireframe'
  | 'onToggleSkinWireframe'
  | 'skinOpacity'
  | 'onChangeSkinOpacity'
  | 'fatOpacity'
  | 'onChangeFatOpacity'
  | 'layers'
  | 'onToggleLayer'
>) {
  const activeAnimationId = runSettings.animationId ?? 'run';
  const isStaticAnim = activeAnimationId === 'static';
  const framePct = Math.round((animPhase / (Math.PI * 2)) * 100);

  return (
    <section
      data-testid="bottom-control-bar"
      aria-label="Animation, display and workspace controls"
      className="pointer-events-auto fixed bottom-3 left-3 right-3 z-40 flex min-w-0 flex-col rounded-xl border border-white/12 bg-[#1b1f27]/[0.98] px-3 py-2.5 shadow-2xl"
    >
      <nav aria-label="Workspace mode" className="flex min-w-0 items-center gap-1 overflow-x-auto pb-1">
        <span className="mr-1 shrink-0 text-[10px] font-semibold uppercase tracking-wider text-slate-500">Workspace</span>
        {MODE_TABS.map((tab) => {
          const active = mode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onChangeMode(tab.id)}
              aria-pressed={active}
              className={`shrink-0 rounded-md px-2.5 py-1.5 text-[11px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-[#e58a3c] ${
                active
                  ? 'bg-[#e58a3c] font-semibold text-[#14171d]'
                  : 'text-slate-300 hover:bg-white/8 hover:text-white'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </nav>

      <div className="flex min-w-0 items-center gap-3 border-t border-white/8 pt-2">
        <button
          type="button"
          disabled={isStaticAnim}
          onClick={() => onUpdateRunSettings({ playing: !runSettings.playing })}
          aria-pressed={runSettings.playing && !isStaticAnim}
          className={`inline-flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
            isStaticAnim
              ? 'cursor-not-allowed bg-white/6 text-slate-500'
              : runSettings.playing
                ? 'bg-[#e58a3c] text-[#14171d]'
                : 'bg-white/10 text-slate-200 hover:bg-white/16'
          }`}
        >
          {runSettings.playing && !isStaticAnim ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          <span>{isStaticAnim ? 'Static' : runSettings.playing ? 'Pause' : 'Play'}</span>
        </button>

        <label className="flex shrink-0 items-center gap-1.5 text-xs text-slate-200">
          <span className="text-slate-400">Anim</span>
          <select
            aria-label="Animation"
            value={activeAnimationId}
            onChange={(e) => onUpdateRunSettings({ animationId: e.target.value as AnimationId, playing: false })}
            className="max-w-[150px] rounded-md border border-white/14 bg-[#13161c] px-2 py-1.5 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
          >
            {ANIMATION_PRESETS.map((anim) => (
              <option key={anim.id} value={anim.id} title={anim.description}>{anim.label}</option>
            ))}
          </select>
        </label>

        <label className="flex shrink-0 items-center gap-1.5 text-xs text-slate-200">
          <span className="text-slate-400">Speed</span>
          <input
            type="range"
            aria-label="Run Speed"
            min={0.4}
            max={2}
            step={0.05}
            value={runSettings.speed}
            onChange={(e) => onUpdateRunSettings({ speed: Number(e.target.value) })}
            className="studio-slider w-16"
          />
          <span className="w-9 text-right font-mono-num text-slate-400">{runSettings.speed.toFixed(2)}x</span>
        </label>

        <label className="hidden shrink-0 items-center gap-1.5 text-xs text-slate-200 xl:flex">
          <span className="text-slate-400">Poke</span>
          <select
            aria-label="Poke Cycle"
            value={poke.preset}
            onChange={(e) => onUpdatePoke({ preset: e.target.value as PokePreset })}
            className="rounded-md border border-white/14 bg-[#13161c] px-2 py-1.5 text-xs text-slate-100"
          >
            <option value="none">None</option>
            <option value="belly">Belly</option>
            <option value="chest">Chest</option>
            <option value="glute">Glute</option>
            <option value="thigh">Thigh</option>
          </select>
        </label>

        <label className="hidden shrink-0 items-center gap-1.5 text-xs text-slate-200 2xl:flex">
          <span className="text-slate-400">Force</span>
          <input
            type="range"
            aria-label="Poke Force"
            min={0.02}
            max={0.085}
            step={0.005}
            value={poke.force}
            onChange={(e) => onUpdatePoke({ force: Number(e.target.value) })}
            className="studio-slider w-14"
          />
          <span className="w-10 text-right font-mono-num text-slate-400">{(poke.force * 100).toFixed(1)}cm</span>
        </label>

        <label className="flex min-w-[100px] flex-1 items-center gap-2 text-xs text-slate-200">
          <span className="shrink-0 text-slate-400">Frame</span>
          <input
            type="range"
            aria-label="Animation Frame"
            min={0}
            max={Math.PI * 2}
            step={0.01}
            disabled={isStaticAnim}
            value={isStaticAnim ? 0 : animPhase}
            onChange={(e) => onScrubRunPhase(Number(e.target.value))}
            className="studio-slider min-w-0 flex-1 disabled:cursor-not-allowed disabled:opacity-40"
          />
          <span className="w-[104px] shrink-0 font-mono-num text-slate-400">
            {isStaticAnim ? 'Static Pose' : `${framePct}% · ${animPhase.toFixed(2)}`}
          </span>
        </label>

        <button
          type="button"
          onClick={onResetAll}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-white/8 px-2.5 py-1.5 text-xs text-slate-200 transition-colors hover:bg-white/14"
        >
          <RotateCcw className="h-3 w-3" />
          <span className="hidden sm:inline">Reset Body</span>
        </button>
      </div>

      <div className="mt-2 flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-white/8 pt-2 text-[11px] text-slate-300">
        <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wider text-slate-500">Display</span>
        <div className="flex shrink-0 items-center gap-1.5">
          <button type="button" onClick={onToggleMirrorX} aria-pressed={mirrorX} className={displayChipClass(mirrorX)}>
            X-Mirror
          </button>
          <button type="button" onClick={onToggleGreySkin} aria-pressed={greySkin} className={displayChipClass(greySkin)}>
            Grey Skin
          </button>
          <button type="button" onClick={onToggleSkinWireframe} aria-pressed={skinWireframe} className={displayChipClass(skinWireframe)}>
            Wireframe
          </button>
        </div>

        <label className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
          <span className="text-slate-400">Skin opacity</span>
          <input
            type="range"
            aria-label="Skin opacity"
            min={0.08}
            max={1}
            step={0.02}
            value={skinOpacity}
            onChange={(e) => onChangeSkinOpacity(Number(e.target.value))}
            className="studio-slider w-16"
          />
          <span className="w-8 text-right font-mono-num text-slate-400">{Math.round(skinOpacity * 100)}%</span>
        </label>

        <label className="flex shrink-0 items-center gap-1.5 whitespace-nowrap">
          <span className="text-slate-400">Fat opacity</span>
          <input
            type="range"
            aria-label="Fat opacity"
            min={0}
            max={1}
            step={0.01}
            value={fatOpacity}
            onChange={(e) => onChangeFatOpacity(Number(e.target.value))}
            className="studio-slider w-16"
          />
          <span className="w-8 text-right font-mono-num text-slate-400">{Math.round(fatOpacity * 100)}%</span>
        </label>

        <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
          <span className="shrink-0 text-slate-400">Layers</span>
          {LAYER_ITEMS.map((item) => (
            <label key={item.key} className="flex shrink-0 items-center gap-1 whitespace-nowrap">
              <input
                type="checkbox"
                checked={layers[item.key]}
                onChange={() => onToggleLayer(item.key)}
                className="accent-[#e58a3c]"
              />
              <span>{item.label}</span>
            </label>
          ))}
        </div>
      </div>
    </section>
  );
}
