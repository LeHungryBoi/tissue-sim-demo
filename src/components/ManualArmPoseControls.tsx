import type { StaticPoseSettings } from '../anatomy';

interface ManualArmPoseControlsProps {
  staticPose: StaticPoseSettings;
  onChange: (patch: Partial<StaticPoseSettings>) => void;
}

type ArmSide = 'L' | 'R';
type ArmAngleKey = 'armRaise' | 'armForward' | 'elbowFlex';

const ARM_CONTROLS: readonly {
  key: ArmAngleKey;
  label: string;
  min: number;
  max: number;
  description: string;
}[] = [
  { key: 'armRaise', label: 'Lateral raise', min: 0, max: 180, description: '0° down · 90° horizontal · 180° overhead' },
  { key: 'armForward', label: 'Forward / back', min: -90, max: 90, description: 'Negative = back · positive = forward' },
  { key: 'elbowFlex', label: 'Elbow bend', min: 0, max: 140, description: '0° straight · positive = flexed' },
];

function getValue(pose: StaticPoseSettings, key: ArmAngleKey, side: ArmSide): number {
  if (key === 'armRaise') return side === 'L' ? pose.armRaiseLDeg ?? 0 : pose.armRaiseRDeg ?? 0;
  if (key === 'armForward') return side === 'L' ? pose.armForwardLDeg ?? 0 : pose.armForwardRDeg ?? 0;
  return side === 'L' ? pose.elbowFlexLDeg ?? 0 : pose.elbowFlexRDeg ?? 0;
}

function getPatch(key: ArmAngleKey, side: ArmSide, value: number): Partial<StaticPoseSettings> {
  if (key === 'armRaise') return side === 'L' ? { armRaiseLDeg: value } : { armRaiseRDeg: value };
  if (key === 'armForward') return side === 'L' ? { armForwardLDeg: value } : { armForwardRDeg: value };
  return side === 'L' ? { elbowFlexLDeg: value } : { elbowFlexRDeg: value };
}

const ARM_POSE_PRESETS = [
  { label: 'Straight Down', angle: 0 },
  { label: 'T-Pose', angle: 90 },
  { label: 'Overhead', angle: 180 },
] as const;

export function ManualArmPoseControls({ staticPose, onChange }: ManualArmPoseControlsProps) {
  const setSymmetricPose = (angle: number) => onChange({
    poseId: 'manualArms',
    armRaiseLDeg: angle,
    armRaiseRDeg: angle,
    armForwardLDeg: 0,
    armForwardRDeg: 0,
    elbowFlexLDeg: 0,
    elbowFlexRDeg: 0,
  });
  const resetSide = (side: ArmSide) => {
    onChange({
      poseId: 'manualArms',
      ...(side === 'L'
        ? { armRaiseLDeg: 0, armForwardLDeg: 0, elbowFlexLDeg: 0 }
        : { armRaiseRDeg: 0, armForwardRDeg: 0, elbowFlexRDeg: 0 }),
    });
  };

  return (
    <section className="rounded-lg border border-white/10 bg-[#101319] p-2.5 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold text-slate-100">Manual arm posing</h3>
          <p className="text-[10px] text-slate-500">Choose a symmetric reference pose, then fine-tune either arm.</p>
        </div>
        <button
          type="button"
          onClick={() => onChange({
            poseId: 'manualArms',
            armRaiseLDeg: 0,
            armRaiseRDeg: 0,
            armForwardLDeg: 0,
            armForwardRDeg: 0,
            elbowFlexLDeg: 0,
            elbowFlexRDeg: 0,
          })}
          className="rounded border border-white/10 px-2 py-1 text-[10px] text-slate-300 hover:border-white/25 hover:text-white"
        >
          Reset both
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-1.5" aria-label="Bilateral arm pose presets">
        {ARM_POSE_PRESETS.map(({ label, angle }) => {
          const active =
            (staticPose.armRaiseLDeg ?? 0) === angle &&
            (staticPose.armRaiseRDeg ?? 0) === angle &&
            (staticPose.armForwardLDeg ?? 0) === 0 &&
            (staticPose.armForwardRDeg ?? 0) === 0 &&
            (staticPose.elbowFlexLDeg ?? 0) === 0 &&
            (staticPose.elbowFlexRDeg ?? 0) === 0;
          return (
            <button
              key={angle}
              type="button"
              aria-pressed={active}
              onClick={() => setSymmetricPose(angle)}
              className={`rounded-md border px-2.5 py-1 text-[10px] font-medium transition-colors ${
                active
                  ? 'border-[#e58a3c] bg-[#e58a3c]/20 text-[#f5b47a]'
                  : 'border-white/10 bg-[#171b22] text-slate-300 hover:border-white/25 hover:text-white'
              }`}
            >
              {label} · {angle}°
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-2 gap-2">
        {(['L', 'R'] as const).map((side) => (
          <div key={side} className="min-w-0 rounded-md border border-white/8 bg-[#171b22] p-2 space-y-2">
            <div className="flex items-center justify-between gap-1">
              <span className="text-[11px] font-semibold text-slate-200">{side === 'L' ? 'Left arm' : 'Right arm'}</span>
              <button
                type="button"
                onClick={() => resetSide(side)}
                className="text-[10px] text-slate-500 hover:text-slate-200"
                aria-label={`Reset ${side === 'L' ? 'left' : 'right'} arm`}
              >
                Reset
              </button>
            </div>
            {ARM_CONTROLS.map((control) => {
              const value = getValue(staticPose, control.key, side);
              return (
                <label key={control.key} className="block space-y-1">
                  <span className="flex items-center justify-between gap-1 text-[10px] text-slate-300">
                    <span className="truncate">{control.label}</span>
                    <span className="shrink-0 font-mono-num text-slate-400">{Math.round(value)}°</span>
                  </span>
                  <input
                    type="range"
                    aria-label={`${side === 'L' ? 'Left' : 'Right'} arm ${control.label}`}
                    min={control.min}
                    max={control.max}
                    step={1}
                    value={value}
                    onChange={(event) => onChange({ poseId: 'manualArms', ...getPatch(control.key, side, Number(event.target.value)) })}
                    className="studio-slider w-full"
                  />
                  <span className="block text-[9px] leading-tight text-slate-600">{control.description}</span>
                </label>
              );
            })}
          </div>
        ))}
      </div>
    </section>
  );
}
