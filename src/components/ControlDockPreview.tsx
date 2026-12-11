import { Pause, Play, RotateCcw } from 'lucide-react';
import { ANIMATION_PRESETS, type AnimationId, type PokePreset } from '../anatomy';
import type { ControlDockProps } from './ControlDock';

const BODY_PRESETS: readonly { label: string; fat: number; muscle: number }[] = [
  { label: '0% Fat / 0% Muscle', fat: 0.0, muscle: 0.0 },
  { label: '150% Fat / 180% Muscle', fat: 1.5, muscle: 1.8 },
  { label: '190% Fat / 80% Muscle', fat: 1.9, muscle: 0.8 },
];

export function ControlDockPreview({ ...props }: Pick<ControlDockProps, 'runSettings' | 'onUpdateRunSettings' | 'animPhase' | 'onScrubRunPhase' | 'bodyFat' | 'onChangeBodyFat' | 'fatRounding' | 'onChangeFatRounding' | 'muscleMass' | 'onChangeMuscleMass' | 'skeletonScale' | 'onChangeSkeletonScale' | 'bodyWeight' | 'onApplyBodyPreset' | 'poke' | 'onUpdatePoke' | 'onResetAll' | 'fatPhysics' | 'onUpdateFatPhysics' | 'fatSolver' | 'onChangeFatSolver' | 'legacyBulge' | 'onChangeLegacyBulge'>) {
  const {
    runSettings,
    onUpdateRunSettings,
    animPhase,
    onScrubRunPhase,
    bodyFat,
    onChangeBodyFat,
    fatRounding,
    onChangeFatRounding,
    muscleMass,
    onChangeMuscleMass,
    skeletonScale,
    onChangeSkeletonScale,
    bodyWeight,
    onApplyBodyPreset,
    poke,
    onUpdatePoke,
    onResetAll,
    fatPhysics,
    onUpdateFatPhysics,
    fatSolver,
    onChangeFatSolver,
    legacyBulge,
    onChangeLegacyBulge,
  } = props;
  const activeAnimationId = runSettings.animationId ?? 'run';
  const isStaticAnim = activeAnimationId === 'static';
  const framePct = Math.round(((animPhase % (Math.PI * 2)) / (Math.PI * 2)) * 100);
  return (
          <div className="space-y-2.5 text-xs text-slate-300">
            {/* Animation & Cycle Poke Row */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={isStaticAnim}
                  onClick={() => onUpdateRunSettings({ playing: !runSettings.playing })}
                  aria-pressed={runSettings.playing && !isStaticAnim}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-medium transition-colors whitespace-nowrap shrink-0 ${
                    isStaticAnim
                      ? 'bg-white/6 text-slate-500 cursor-not-allowed'
                      : runSettings.playing
                        ? 'bg-[#e58a3c] text-[#14171d] font-semibold'
                        : 'bg-white/10 text-slate-200 hover:bg-white/16'
                  }`}
                >
                  {runSettings.playing && !isStaticAnim ? (
                    <Pause className="w-3.5 h-3.5" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                  <span>
                    {isStaticAnim
                      ? 'Static'
                      : runSettings.playing
                        ? activeAnimationId === 'run'
                          ? 'Pause Run'
                          : activeAnimationId === 'walk'
                            ? 'Pause Walk'
                            : 'Pause'
                        : activeAnimationId === 'run'
                          ? 'Play Run'
                          : activeAnimationId === 'walk'
                            ? 'Play Walk'
                            : 'Play'}
                  </span>
                </button>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Anim</span>
                  <select
                    aria-label="Animation"
                    value={activeAnimationId}
                    onChange={(e) =>
                      onUpdateRunSettings({ animationId: e.target.value as AnimationId })
                    }
                    className="bg-[#13161c] border border-white/14 rounded-md px-1.5 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
                  >
                    {ANIMATION_PRESETS.map((anim) => (
                      <option key={anim.id} value={anim.id} title={anim.description}>
                        {anim.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Body Fat</span>
                  <input
                    type="range"
                    aria-label="Body Fat"
                    min={0}
                    max={2}
                    step={0.02}
                    value={bodyFat}
                    onChange={(e) => onChangeBodyFat(parseFloat(e.target.value))}
                    className="studio-slider w-12"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {Math.round(bodyFat * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Muscle</span>
                  <input
                    type="range"
                    aria-label="Muscle"
                    min={0}
                    max={2}
                    step={0.02}
                    value={muscleMass}
                    onChange={(e) => onChangeMuscleMass(parseFloat(e.target.value))}
                    className="studio-slider w-11"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {Math.round(muscleMass * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Skeleton</span>
                  <input
                    type="range"
                    aria-label="Skeleton Scale"
                    min={0.80}
                    max={1.35}
                    step={0.02}
                    value={skeletonScale}
                    onChange={(e) => onChangeSkeletonScale(parseFloat(e.target.value))}
                    className="studio-slider w-11"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {Math.round(skeletonScale * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Speed</span>
                  <input
                    type="range"
                    aria-label="Run Speed"
                    min={0.4}
                    max={2.0}
                    step={0.05}
                    value={runSettings.speed}
                    onChange={(e) =>
                      onUpdateRunSettings({ speed: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-11"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {runSettings.speed.toFixed(2)}x
                  </span>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Poke</span>
                  <select
                    aria-label="Poke Cycle"
                    value={poke.preset}
                    onChange={(e) => onUpdatePoke({ preset: e.target.value as PokePreset })}
                    className="bg-[#13161c] border border-white/14 rounded-md px-1.5 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
                  >
                    <option value="none">None</option>
                    <option value="belly">Belly Poke</option>
                    <option value="chest">Chest Poke</option>
                    <option value="glute">Glute Poke</option>
                    <option value="thigh">Thigh Poke</option>
                  </select>
                </label>

                <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                  <span>Force</span>
                  <input
                    type="range"
                    aria-label="Poke Force"
                    min={0.02}
                    max={0.085}
                    step={0.005}
                    value={poke.force}
                    onChange={(e) => onUpdatePoke({ force: parseFloat(e.target.value) })}
                    className="studio-slider w-11"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {(poke.force * 100).toFixed(1)}cm
                  </span>
                </label>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 w-full pt-0.5">
                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Frame</span>
                  <input
                    type="range"
                    aria-label="Animation Frame"
                    min={0}
                    max={Math.PI * 2}
                    step={0.01}
                    disabled={isStaticAnim}
                    value={isStaticAnim ? 0 : animPhase}
                    onChange={(e) => onScrubRunPhase(parseFloat(e.target.value))}
                    className="studio-slider w-56 disabled:opacity-40 disabled:cursor-not-allowed"
                  />
                  <span className="font-mono-num text-slate-400 w-24">
                    {isStaticAnim ? 'Static Pose' : `${framePct}% · ${animPhase.toFixed(2)}`}
                  </span>
                </label>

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

            {/* Viscoelastic Fat Tissue Physics Row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-white/8">
              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Solver</span>
                  <select
                    aria-label="Fat tissue solver"
                    value={fatSolver}
                    onChange={(e) => onChangeFatSolver(e.target.value as 'xpbd' | 'legacy')}
                    className="bg-[#13161c] border border-white/14 rounded-md px-2 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
                  >
                    <option value="xpbd">XPBD (Current)</option>
                    <option value="legacy">Legacy (71d3f72)</option>
                  </select>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Softness</span>
                  <input
                    type="range"
                    aria-label="Softness"
                    min={0}
                    max={3.0}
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
                    aria-label="Damping"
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

                {fatSolver !== 'legacy' && (
                  <>
                    <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                      <span>Tissue Coupling</span>
                      <input
                        type="range"
                        aria-label="Tissue Coupling"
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
                    <label
                      className="flex items-center gap-2 text-slate-200 whitespace-nowrap"
                      title="Fascial tract stiffness bias over IT band, linea alba, lower back, sternum & hip rim (0% = off, 28% = original, 55% = default, 120% = tight)"
                    >
                      <span>Fascia</span>
                      <input
                        type="range"
                        aria-label="Fascia Stiffness"
                        min={0}
                        max={1.2}
                        step={0.05}
                        value={fatPhysics.fasciaStiffness}
                        onChange={(e) =>
                          onUpdateFatPhysics({ fasciaStiffness: parseFloat(e.target.value) })
                        }
                        className="studio-slider w-16"
                      />
                      <span className="font-mono-num text-slate-400 w-9 text-right">
                        {Math.round(fatPhysics.fasciaStiffness * 100)}%
                      </span>
                    </label>
                  </>
                )}

                {fatSolver === 'legacy' && (
                  <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                    <span>Bulge</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={legacyBulge}
                      onChange={(e) => onChangeLegacyBulge(parseFloat(e.target.value))}
                      className="studio-slider w-16"
                    />
                    <span className="font-mono-num text-slate-400 w-9 text-right">
                      {Math.round(legacyBulge * 100)}%
                    </span>
                  </label>
                )}

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span>Fat Rounding</span>
                  <input
                    type="range"
                    aria-label="Fat Rounding"
                    min={0}
                    max={1}
                    step={0.05}
                    value={fatRounding}
                    onChange={(e) => onChangeFatRounding(parseFloat(e.target.value))}
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {Math.round(fatRounding * 100)}%
                  </span>
                </label>

              </div>

              <span className="text-slate-400 whitespace-nowrap hidden xl:inline">
                LMB Skin Poke · MMB Pan · RMB Orbit
              </span>
            </div>

            {/* Body Type Presets & Tissue Weight Breakdown Row */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-white/8">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-slate-400 whitespace-nowrap">Presets</span>
                {BODY_PRESETS.map((preset) => {
                  const active =
                    Math.abs(bodyFat - preset.fat) < 0.015 &&
                    Math.abs(muscleMass - preset.muscle) < 0.015;
                  return (
                    <button
                      key={preset.label}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onApplyBodyPreset(preset.fat, preset.muscle)}
                      className={`px-2.5 py-1 rounded-md border text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        active
                          ? 'bg-[#e58a3c]/20 border-[#e58a3c] text-[#f5b47a]'
                          : 'bg-[#13161c] border-white/12 text-slate-300 hover:text-white hover:border-white/25'
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>

              <div
                data-testid="preview-weight-breakdown"
                className="flex flex-wrap items-center gap-3 font-mono-num text-slate-300 whitespace-nowrap"
              >
                <span title="Skeleton mass at 1.85 g/cm³">
                  Bone <span className="text-slate-100">{bodyWeight.boneMassKg.toFixed(1)} kg</span>
                </span>
                <span title="Muscle mass at 1.06 g/cm³">
                  Muscle <span className="text-slate-100">{bodyWeight.muscleMassKg.toFixed(1)} kg</span>
                </span>
                <span title="Adipose fat mass at 0.916 g/cm³">
                  Fat <span className="text-slate-100">{bodyWeight.fatMassKg.toFixed(1)} kg</span>
                </span>
                <span className="text-[#f5b47a] font-semibold">
                  Total {bodyWeight.totalBodyWeightKg.toFixed(1)} kg
                </span>
              </div>
            </div>
          </div>
  );
}
