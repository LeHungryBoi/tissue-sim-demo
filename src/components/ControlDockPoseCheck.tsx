import { RotateCcw, Sparkles } from 'lucide-react';
import { ManualArmPoseControls } from './ManualArmPoseControls';
import { STATIC_POSE_PRESETS, type LayerVisibility, type StaticPoseSettings } from '../anatomy';
import type { ControlDockProps } from './ControlDock';

const BODY_PRESETS: readonly { label: string; fat: number; muscle: number }[] = [
  { label: '0% Fat / 0% Muscle', fat: 0.0, muscle: 0.0 },
  { label: '100% Fat / 100% Muscle', fat: 1.0, muscle: 1.0 },
  { label: '150% Fat / 180% Muscle', fat: 1.5, muscle: 1.8 },
  { label: '190% Fat / 80% Muscle', fat: 1.9, muscle: 0.8 },
];

const QUICK_PHASES: readonly { label: string; phase: number }[] = [
  { label: '0', phase: 0 },
  { label: 'π/2', phase: Math.PI * 0.5 },
  { label: 'π', phase: Math.PI },
  { label: '3π/2', phase: Math.PI * 1.5 },
];

const QUICK_ARM_ANGLES: readonly number[] = [0, 45, 90, 135, 180];

const LAYER_KEYS: readonly { key: keyof LayerVisibility; label: string }[] = [
  { key: 'skeleton', label: 'Armature' },
  { key: 'muscles', label: 'Muscles' },
  { key: 'fascia', label: 'Fascia' },
  { key: 'skin', label: 'Skin' },
  { key: 'fat', label: 'Fat Voxels' },
];

type PoseCheckDockProps = Pick<
  ControlDockProps,
  | 'staticPose'
  | 'onUpdateStaticPose'
  | 'onSettleStaticPose'
  | 'bodyFat'
  | 'onChangeBodyFat'
  | 'fatRounding'
  | 'onChangeFatRounding'
  | 'muscleMass'
  | 'onChangeMuscleMass'
  | 'skeletonScale'
  | 'onChangeSkeletonScale'
  | 'bodyWeight'
  | 'onApplyBodyPreset'
  | 'onResetAll'
  | 'fatPhysics'
  | 'onUpdateFatPhysics'
  | 'fatSolver'
  | 'onChangeFatSolver'
  | 'legacyBulge'
  | 'onChangeLegacyBulge'
  | 'poke'
  | 'onUpdatePoke'
  | 'layers'
  | 'onToggleLayer'
>;

export function ControlDockPoseCheck(props: PoseCheckDockProps) {
  const {
    staticPose,
    onUpdateStaticPose,
    onSettleStaticPose,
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
    onResetAll,
    fatPhysics,
    onUpdateFatPhysics,
    fatSolver,
    onChangeFatSolver,
    legacyBulge,
    onChangeLegacyBulge,
    poke,
    onUpdatePoke,
    layers,
    onToggleLayer,
  } = props;

  const setPose = (patch: Partial<StaticPoseSettings>) => onUpdateStaticPose(patch);
  const armDeg = staticPose.armDeg ?? 90;

  return (
    <div className="space-y-2.5 text-xs text-slate-300">
      {/* Row 1: Static Extreme Pose Presets, Arm Elevation Sweep & Manual Phase Scrub */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-slate-400 mr-1 whitespace-nowrap">Pose</span>
          {STATIC_POSE_PRESETS.map((preset) => {
            const active = staticPose.poseId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                title={preset.description}
                aria-pressed={active}
                onClick={() => setPose({ poseId: preset.id })}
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

        <div className={staticPose.poseId === 'manualArms' ? 'hidden' : 'flex flex-wrap items-center gap-2'}>
          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
            <span>Arm</span>
            <input
              type="range"
              aria-label="Arm Elevation Angle"
              min={0}
              max={180}
              step={1}
              value={armDeg}
              onChange={(e) =>
                setPose({ poseId: 'armSweep', armDeg: parseFloat(e.target.value) })
              }
              className="studio-slider w-16"
            />
            <span className="font-mono-num text-slate-400 w-9 text-right">
              {Math.round(armDeg)}°
            </span>
          </label>

          <div className="flex items-center gap-1">
            {QUICK_ARM_ANGLES.map((deg) => {
              const active = staticPose.poseId === 'armSweep' && Math.round(armDeg) === deg;
              return (
                <button
                  key={deg}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setPose({ poseId: 'armSweep', armDeg: deg })}
                  className={`px-1.5 py-1 rounded border font-mono-num transition-colors ${
                    active
                      ? 'bg-[#e58a3c]/20 border-[#e58a3c] text-[#f5b47a]'
                      : 'bg-[#13161c] border-white/10 text-slate-300 hover:text-white hover:border-white/25'
                  }`}
                >
                  {deg}°
                </button>
              );
            })}
          </div>

          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
            <span>Phase</span>
            <input
              type="range"
              aria-label="Static Cycle Phase"
              min={0}
              max={6.28}
              step={0.05}
              value={staticPose.phase}
              onChange={(e) =>
                setPose({ poseId: 'customPhase', phase: parseFloat(e.target.value) })
              }
              className="studio-slider w-16"
            />
            <span className="font-mono-num text-slate-400 w-9 text-right">
              {Math.round((staticPose.phase * 180) / Math.PI)}°
            </span>
          </label>

          <div className="flex items-center gap-1">
            {QUICK_PHASES.map((qp) => (
              <button
                key={qp.label}
                type="button"
                onClick={() => setPose({ poseId: 'customPhase', phase: qp.phase })}
                className="px-1.5 py-1 rounded bg-[#13161c] border border-white/10 text-slate-300 hover:text-white hover:border-white/25 font-mono-num"
              >
                {qp.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onSettleStaticPose}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-white/10 hover:bg-white/16 text-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            <Sparkles className="w-3 h-3" />
            <span>Settle Tissue</span>
          </button>
        </div>
      </div>

      {staticPose.poseId === 'manualArms' && (
        <>
          <ManualArmPoseControls staticPose={staticPose} onChange={setPose} />
          <div className="flex justify-end">
            <button
              type="button"
              onClick={onSettleStaticPose}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-white/10 hover:bg-white/16 text-slate-100 transition-colors whitespace-nowrap shrink-0"
            >
              <Sparkles className="w-3 h-3" />
              <span>Settle Tissue</span>
            </button>
          </div>
        </>
      )}

      {/* Row 2: Body Presets, Proportion Sliders & Reset */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-white/8">
        <div className="flex flex-wrap items-center gap-2.5">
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
                className={`px-2 py-1 rounded-md border text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-[#e58a3c]/20 border-[#e58a3c] text-[#f5b47a]'
                    : 'bg-[#13161c] border-white/12 text-slate-300 hover:text-white hover:border-white/25'
                }`}
              >
                {preset.label}
              </button>
            );
          })}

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
              min={0.8}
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
            <span>Fat Rounding</span>
            <input
              type="range"
              aria-label="Fat Rounding"
              min={0}
              max={1}
              step={0.05}
              value={fatRounding}
              onChange={(e) => onChangeFatRounding(parseFloat(e.target.value))}
              className="studio-slider w-12"
            />
            <span className="font-mono-num text-slate-400 w-8 text-right">
              {Math.round(fatRounding * 100)}%
            </span>
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div
            data-testid="posecheck-weight-breakdown"
            className="flex flex-wrap items-center gap-2.5 font-mono-num text-slate-300 whitespace-nowrap"
          >
            <span title="Skeleton mass at 1.85 g/cm³">
              Bone <span className="text-slate-100">{bodyWeight.boneMassKg.toFixed(1)}kg</span>
            </span>
            <span title="Muscle mass at 1.06 g/cm³">
              Muscle <span className="text-slate-100">{bodyWeight.muscleMassKg.toFixed(1)}kg</span>
            </span>
            <span title="Adipose fat mass at 0.916 g/cm³">
              Fat <span className="text-slate-100">{bodyWeight.fatMassKg.toFixed(1)}kg</span>
            </span>
            <span className="text-[#f5b47a] font-semibold">
              {bodyWeight.totalBodyWeightKg.toFixed(1)} kg
            </span>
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
      </div>

      {/* Row 3: Physics Solver, Layer Toggles & Interactive Poke Force */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-white/8">
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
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

          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
            <span>Softness</span>
            <input
              type="range"
              aria-label="Softness"
              min={0}
              max={3.0}
              step={0.05}
              value={fatPhysics.softness}
              onChange={(e) => onUpdateFatPhysics({ softness: parseFloat(e.target.value) })}
              className="studio-slider w-14"
            />
            <span className="font-mono-num text-slate-400 w-9 text-right">
              {fatPhysics.softness.toFixed(2)}x
            </span>
          </label>

          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
            <span>Damping</span>
            <input
              type="range"
              aria-label="Damping"
              min={0.05}
              max={1.5}
              step={0.05}
              value={fatPhysics.damping}
              onChange={(e) => onUpdateFatPhysics({ damping: parseFloat(e.target.value) })}
              className="studio-slider w-14"
            />
            <span className="font-mono-num text-slate-400 w-8 text-right">
              {fatPhysics.damping.toFixed(2)}
            </span>
          </label>

          {fatSolver !== 'legacy' ? (
            <>
              <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                <span>Coupling</span>
                <input
                  type="range"
                  aria-label="Tissue Coupling"
                  min={0}
                  max={1}
                  step={0.05}
                  value={fatPhysics.coupling}
                  onChange={(e) => onUpdateFatPhysics({ coupling: parseFloat(e.target.value) })}
                  className="studio-slider w-14"
                />
                <span className="font-mono-num text-slate-400 w-8 text-right">
                  {Math.round(fatPhysics.coupling * 100)}%
                </span>
              </label>
              <label
                className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap"
                title="Fascial tract stiffness bias over aponeurotic bands (0% = off, 120% = tight)"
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
                  className="studio-slider w-14"
                />
                <span className="font-mono-num text-slate-400 w-9 text-right">
                  {Math.round(fatPhysics.fasciaStiffness * 100)}%
                </span>
              </label>
            </>
          ) : (
            <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
              <span>Bulge</span>
              <input
                type="range"
                aria-label="Legacy Bulge"
                min={0}
                max={1}
                step={0.05}
                value={legacyBulge}
                onChange={(e) => onChangeLegacyBulge(parseFloat(e.target.value))}
                className="studio-slider w-14"
              />
              <span className="font-mono-num text-slate-400 w-8 text-right">
                {Math.round(legacyBulge * 100)}%
              </span>
            </label>
          )}

          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
            <span>Poke Force</span>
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

        <div className="flex flex-wrap items-center gap-1.5">
          {LAYER_KEYS.map(({ key, label }) => {
            const active = layers[key];
            return (
              <button
                key={key}
                type="button"
                aria-pressed={active}
                onClick={() => onToggleLayer(key)}
                className={`px-2 py-1 rounded border text-xs transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-white/12 border-[#e58a3c]/60 text-slate-100'
                    : 'bg-[#13161c] border-white/10 text-slate-400 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
