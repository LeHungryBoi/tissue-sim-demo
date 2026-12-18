import {
  DEFAULT_NEDO_PHYSICS,
  NEDO_PHYSICS_RANGES,
  type NedoPhysicsField,
  type NedoPhysicsSettings,
} from '../anatomy';
import type { ControlDockProps } from './ControlDock';

interface NedoSliderSpec {
  field: NedoPhysicsField;
  label: string;
  ariaLabel: string;
  title: string;
  format: (value: number) => string;
  displayWidth: string;
}

const NEDO_SLIDERS: readonly NedoSliderSpec[] = [
  {
    field: 'stiffnessKPa',
    label: 'Stiffness',
    ariaLabel: 'NeDO Tissue Stiffness',
    title:
      'Adipose tet-cage Young\'s modulus (5–30 kPa, default 20 kPa). Lower = softer with larger sag/wobble; higher = firmer.',
    format: (v) => `${v.toFixed(0)} kPa`,
    displayWidth: 'w-14',
  },
  {
    field: 'dampingRate',
    label: 'Damping',
    ariaLabel: 'NeDO Tissue Damping',
    title:
      'Velocity damping rate (0–2 1/s, default 0.45). Higher = swings settle faster with less rebound.',
    format: (v) => `${v.toFixed(2)}/s`,
    displayWidth: 'w-14',
  },
  {
    field: 'poissonRatio',
    label: 'Poisson ν',
    ariaLabel: 'NeDO Poisson Ratio',
    title:
      'Poisson\'s ratio (0.20–0.46, default 0.44). Higher = more volume-preserving / less compressible.',
    format: (v) => v.toFixed(2),
    displayWidth: 'w-9',
  },
  {
    field: 'tetherOmega',
    label: 'Tether Strength',
    ariaLabel: 'NeDO Tether Strength',
    title:
      'Base anchor spring angular frequency ω (10–90 rad/s, default 36). Higher = tighter, smaller lag; lower = looser, larger swing. Per-vertex fat depth tightens shallow limb fat and lets deep chest/glute fat swing more.',
    format: (v) => `${v.toFixed(0)} rad/s`,
    displayWidth: 'w-14',
  },
  {
    field: 'tetherZeta',
    label: 'Tether Damping',
    ariaLabel: 'NeDO Tether Damping',
    title:
      'Anchor spring damping ratio ζ (0–0.40, default 0.18). Higher = heavier viscous drag on the cage (smoother, more lag under fast motion).',
    format: (v) => v.toFixed(2),
    displayWidth: 'w-9',
  },
  {
    field: 'maxDisplacementM',
    label: 'Max Disp',
    ariaLabel: 'NeDO Max Displacement',
    title:
      'Displacement clamp for the thickest fat (20–150 mm, default 100 mm); shallow limb fat is clamped to its own smaller local cap automatically.',
    format: (v) => `${Math.round(v * 1000)} mm`,
    displayWidth: 'w-12',
  },
];

function NedoPhysicsControls({
  nedoPhysics,
  onUpdate,
  onReset,
}: {
  nedoPhysics: NedoPhysicsSettings;
  onUpdate: (patch: Partial<NedoPhysicsSettings>) => void;
  onReset: () => void;
}) {
  return (
    <div className="w-full space-y-1.5" data-testid="nedo-physics-controls">
      <div className="flex items-center justify-between gap-2">
        <span
          className="text-[10px] leading-relaxed text-slate-400"
          title="Adipose Neo-Hookean tet cage + anchor springs solved on the GPU. Changes apply live without rebuilding the body."
        >
          NeDO fat cage · live material &amp; anchor springs
        </span>
        <button
          type="button"
          onClick={onReset}
          title="Reset NeDO tissue parameters to calibrated defaults"
          data-testid="nedo-reset"
          className="shrink-0 rounded border border-white/10 bg-white/5 px-1.5 py-0.5 text-[10px] text-slate-300 hover:bg-white/10 hover:text-white"
        >
          Reset NeDO
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        {NEDO_SLIDERS.map((spec) => {
          const range = NEDO_PHYSICS_RANGES[spec.field];
          const value = nedoPhysics[spec.field];
          const modified = Math.abs(value - DEFAULT_NEDO_PHYSICS[spec.field]) > range.step * 0.25;
          return (
            <label
              key={spec.field}
              className="flex items-center gap-2 text-slate-200 whitespace-nowrap"
              title={spec.title}
            >
              <span>{spec.label}</span>
              <input
                type="range"
                aria-label={spec.ariaLabel}
                data-nedo-param={spec.field}
                min={range.min}
                max={range.max}
                step={range.step}
                value={value}
                onChange={(e) => onUpdate({ [spec.field]: parseFloat(e.target.value) })}
                onDoubleClick={() => onUpdate({ [spec.field]: DEFAULT_NEDO_PHYSICS[spec.field] })}
                className="studio-slider w-16"
              />
              <span
                className={`font-mono-num text-right ${spec.displayWidth} ${
                  modified ? 'text-[#f5b47a]' : 'text-slate-400'
                }`}
              >
                {spec.format(value)}
              </span>
            </label>
          );
        })}
      </div>
    </div>
  );
}

export function ControlDockPreview({ ...props }: Pick<ControlDockProps,
  | 'fatPhysics'
  | 'onUpdateFatPhysics'
  | 'fatSolver'
  | 'nedoPhysics'
  | 'onUpdateNedoPhysics'
  | 'onResetNedoPhysics'
  | 'legacyBulge'
  | 'onChangeLegacyBulge'
>) {
  const {
    fatPhysics,
    onUpdateFatPhysics,
    fatSolver,
    nedoPhysics,
    onUpdateNedoPhysics,
    onResetNedoPhysics,
    legacyBulge,
    onChangeLegacyBulge,
  } = props;
  return (
    <div className="space-y-2.5 text-xs text-slate-300">
            {/* Viscoelastic Fat Tissue Physics Row */}
            <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-white/8">
              <div className="flex flex-wrap items-center gap-4">
                {fatSolver === 'xpbd' && (
                  <>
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

                {fatSolver === 'nedo' && (
                  <NedoPhysicsControls
                    nedoPhysics={nedoPhysics}
                    onUpdate={onUpdateNedoPhysics}
                    onReset={onResetNedoPhysics}
                  />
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
              </div>

              <span className="text-slate-400 whitespace-nowrap hidden xl:inline">
                LMB Skin Poke · MMB Pan · RMB Orbit
              </span>
            </div>

          </div>
  );
}
