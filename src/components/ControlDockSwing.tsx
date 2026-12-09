import { useMemo, useState } from 'react';
import { Info, Pause, Play, RotateCcw } from 'lucide-react';
import {
  DEFAULT_FAT_PHYSICS,
  DEFAULT_FAT_SWING_TUNING,
  FAT_SWING_PARAM_DOCS,
  FAT_SWING_PRESETS,
  resolveFatSwingTuning,
  SWING_PARAM_GROUPS,
  type FatPhysicsSettings,
  type FatSwingPreset,
  type SwingParamDoc,
  type SwingParamKey,
} from '../anatomy';
import type { ControlDockProps } from './ControlDock';

type ControlDockSwingProps = Pick<
  ControlDockProps,
  | 'runSettings'
  | 'onUpdateRunSettings'
  | 'bodyFat'
  | 'muscleMass'
  | 'onApplyBodyPreset'
  | 'fatPhysics'
  | 'onUpdateFatPhysics'
  | 'onResetFatPhysics'
  | 'fatSolver'
  | 'onChangeFatSolver'
  | 'swingMetric'
  | 'onChangeSwingMetric'
  | 'swingScaleMaxMm'
  | 'onChangeSwingScaleMaxMm'
  | 'swingStats'
>;

function getParamValue(fp: FatPhysicsSettings, key: SwingParamKey): number {
  const tuning = resolveFatSwingTuning(fp);
  if (key === 'softness') return fp.softness;
  if (key === 'damping') return fp.damping;
  if (key === 'coupling') return fp.coupling;
  if (key === 'fasciaStiffness') return fp.fasciaStiffness;
  return tuning[key];
}

function getParamDefault(key: SwingParamKey): number {
  if (key === 'softness') return DEFAULT_FAT_PHYSICS.softness;
  if (key === 'damping') return DEFAULT_FAT_PHYSICS.damping;
  if (key === 'coupling') return DEFAULT_FAT_PHYSICS.coupling;
  if (key === 'fasciaStiffness') return DEFAULT_FAT_PHYSICS.fasciaStiffness;
  return DEFAULT_FAT_SWING_TUNING[key];
}

function isPresetActive(fp: FatPhysicsSettings, preset: FatSwingPreset): boolean {
  const tuning = resolveFatSwingTuning(fp);
  for (const [k, v] of Object.entries(preset.values)) {
    if (typeof v !== 'number') continue;
    const key = k as keyof typeof tuning;
    if (Math.abs((tuning[key] ?? 0) - v) > 1e-4) return false;
  }
  return true;
}

export function ControlDockSwing({
  runSettings,
  onUpdateRunSettings,
  bodyFat,
  muscleMass,
  onApplyBodyPreset,
  fatPhysics,
  onUpdateFatPhysics,
  onResetFatPhysics,
  fatSolver,
  onChangeFatSolver,
  swingMetric,
  onChangeSwingMetric,
  swingScaleMaxMm,
  onChangeSwingScaleMaxMm,
  swingStats,
}: ControlDockSwingProps) {
  const [activeDocKey, setActiveDocKey] = useState<SwingParamKey | null>(null);
  const [hoveredPresetId, setHoveredPresetId] = useState<FatSwingPreset['id'] | null>(null);
  const [showOverviewCard, setShowOverviewCard] = useState(false);

  const tuning = useMemo(() => resolveFatSwingTuning(fatPhysics), [fatPhysics]);
  const isHighFatPreset =
    Math.abs(bodyFat - 1.9) < 0.015 && Math.abs(muscleMass - 0.8) < 0.015;
  const isLegacy = fatSolver === 'legacy';

  const groupedDocs = useMemo(() => {
    const map = new Map<string, SwingParamDoc[]>();
    for (const g of SWING_PARAM_GROUPS) map.set(g.id, []);
    for (const doc of FAT_SWING_PARAM_DOCS) {
      map.get(doc.group)?.push(doc);
    }
    return map;
  }, []);

  const kneePct = Math.round(tuning.tetherKnee * 100);
  const kneeX = Math.max(0, Math.min(240, tuning.tetherKnee * 240));
  const halfScaleMm = Math.round(swingScaleMaxMm * 0.5);

  return (
    <div className="space-y-1.5 text-xs text-slate-300">
      {/* Row 1: Playback, Metric Toggle, Tuning Presets & Reset */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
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
            <span>{runSettings.playing ? 'Pause' : 'Play'}</span>
          </button>

          <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
            <span>Speed</span>
            <input
              type="range"
              aria-label="Run Speed"
              min={0.2}
              max={2.0}
              step={0.05}
              value={runSettings.speed}
              onChange={(e) => onUpdateRunSettings({ speed: parseFloat(e.target.value) })}
              className="studio-slider w-14"
            />
            <span className="font-mono-num text-slate-300 w-9 text-right">
              {runSettings.speed.toFixed(2)}x
            </span>
          </label>

          <button
            type="button"
            aria-pressed={isHighFatPreset}
            onClick={() => onApplyBodyPreset(1.9, 0.8)}
            className={`px-2 py-1 rounded-md border text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              isHighFatPreset
                ? 'bg-[#e58a3c]/20 border-[#e58a3c] text-[#f5b47a]'
                : 'bg-[#13161c] border-white/12 text-slate-300 hover:text-white hover:border-white/25'
            }`}
          >
            190% / 80% Body
          </button>

          <div
            role="group"
            aria-label="Heatmap color metric"
            className="flex items-center gap-0.5 p-0.5 rounded-md bg-[#13161c] border border-white/10"
          >
            <button
              type="button"
              aria-pressed={swingMetric === 'displacement'}
              onClick={() => onChangeSwingMetric('displacement')}
              className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                swingMetric === 'displacement'
                  ? 'bg-white/15 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Swing (mm)
            </button>
            <button
              type="button"
              aria-pressed={swingMetric === 'capPressure'}
              onClick={() => onChangeSwingMetric('capPressure')}
              className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                swingMetric === 'capPressure'
                  ? 'bg-white/15 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Cap Pressure (%)
            </button>
          </div>

          {swingMetric === 'displacement' && (
            <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
              <span className="text-slate-400">Range</span>
              <input
                type="range"
                aria-label="Heatmap Range Millimeters"
                min={30}
                max={160}
                step={5}
                value={swingScaleMaxMm}
                onChange={(e) => onChangeSwingScaleMaxMm(parseFloat(e.target.value))}
                className="studio-slider w-14"
              />
              <span className="font-mono-num text-slate-300 w-11 text-right">
                {Math.round(swingScaleMaxMm)} mm
              </span>
            </label>
          )}
        </div>

        {/* Swing Tuning Presets + Reset */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-slate-400 mr-0.5">Feel</span>
          <div
            role="group"
            aria-label="Fat swing tuning presets"
            className="flex items-center gap-0.5 p-0.5 rounded-md bg-[#13161c] border border-white/10"
          >
            {FAT_SWING_PRESETS.map((preset, idx) => {
              const active = !isLegacy && isPresetActive(fatPhysics, preset);
              const alignClass =
                idx === FAT_SWING_PRESETS.length - 1
                  ? 'right-0'
                  : idx === 0
                    ? 'left-0'
                    : 'left-1/2 -translate-x-1/2';
              return (
                <div
                  key={preset.id}
                  className="relative"
                  onMouseEnter={() => setHoveredPresetId(preset.id)}
                  onMouseLeave={() => setHoveredPresetId((cur) => (cur === preset.id ? null : cur))}
                  onFocus={() => setHoveredPresetId(preset.id)}
                  onBlur={() => setHoveredPresetId((cur) => (cur === preset.id ? null : cur))}
                >
                  <button
                    type="button"
                    aria-pressed={active}
                    onClick={() => onUpdateFatPhysics({ ...preset.values })}
                    className={`px-2 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-[#e58a3c] ${
                      active
                        ? 'bg-[#e58a3c] text-[#14171d] font-semibold'
                        : 'text-slate-300 hover:text-white hover:bg-white/8'
                    }`}
                  >
                    {preset.label}
                  </button>
                  {hoveredPresetId === preset.id && (
                    <div
                      role="tooltip"
                      className={`pointer-events-none absolute bottom-full mb-2 w-60 z-50 rounded-lg bg-[#0d1016] border border-white/20 shadow-[0_14px_36px_rgba(0,0,0,0.72)] p-2.5 text-left ${alignClass}`}
                    >
                      <div className="text-[11px] font-semibold text-white">{preset.label} preset</div>
                      <p className="mt-1 text-[11px] leading-snug text-slate-300">
                        {preset.summary}
                      </p>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onResetFatPhysics}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-white/8 hover:bg-white/14 text-slate-200 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Row 2: Color Legend, Live Stats & Guide Overview */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 pt-1.5 border-t border-white/8">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-52 shrink-0">
            {swingMetric === 'displacement' ? (
              <>
                <div className="h-2 w-full rounded-sm bg-[linear-gradient(90deg,#1d2436_0%,#1877f2_20%,#06c8c0_42%,#7ee028_64%,#ff9e1b_82%,#ff2455_100%)] border border-white/10" />
                <div className="mt-0.5 flex justify-between font-mono-num text-[10px] text-slate-400">
                  <span>0 mm</span>
                  <span>{halfScaleMm} mm</span>
                  <span>{Math.round(swingScaleMaxMm)}+ mm</span>
                </div>
              </>
            ) : (
              <>
                <svg
                  viewBox="0 0 240 8"
                  className="h-2 w-full rounded-sm border border-white/10 block"
                  aria-hidden="true"
                >
                  <defs>
                    <linearGradient id="swingCapGrad" x1="0" y1="0" x2="1" y2="0">
                      <stop offset="0%" stopColor="#1d2436" />
                      <stop offset="25%" stopColor="#1877f2" />
                      <stop offset="50%" stopColor="#06c8c0" />
                      <stop offset="75%" stopColor="#f7c928" />
                      <stop offset="94%" stopColor="#ff2455" />
                      <stop offset="100%" stopColor="#ffd9e2" />
                    </linearGradient>
                  </defs>
                  <rect x="0" y="0" width="240" height="8" fill="url(#swingCapGrad)" />
                  <line
                    x1={kneeX}
                    y1="0"
                    x2={kneeX}
                    y2="8"
                    stroke="#ffffff"
                    strokeWidth="2"
                  />
                </svg>
                <div className="mt-0.5 flex justify-between font-mono-num text-[10px] text-slate-400">
                  <span>0%</span>
                  <span className="text-slate-200">Knee {kneePct}%</span>
                  <span>100% cap</span>
                </div>
              </>
            )}
          </div>

          <div
            data-testid="swing-live-stats"
            className="font-mono-num text-[11px] text-slate-400 whitespace-nowrap"
          >
            Mean{' '}
            <span className="text-slate-100">
              {swingStats ? `${swingStats.meanMm.toFixed(1)}` : '0.0'} mm
            </span>
            {' · '}
            p95{' '}
            <span className="text-slate-100">
              {swingStats ? `${Math.round(swingStats.p95Mm)}` : '0'} mm
            </span>
            {' · '}
            Peak{' '}
            <span className="text-[#f5b47a] font-medium">
              {swingStats ? `${swingStats.maxMm.toFixed(1)}` : '0.0'} mm
            </span>
            {' · '}
            At Knee{' '}
            <span className="text-slate-100">
              {swingStats ? `${Math.round(swingStats.atKneePct)}` : '0'}%
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 text-[11px] text-slate-400">
          {isLegacy ? (
            <button
              type="button"
              onClick={() => onChangeFatSolver('xpbd')}
              className="text-[#f5b47a] hover:text-white underline underline-offset-2 whitespace-nowrap"
            >
              Legacy solver active — switch to XPBD for live swing params
            </button>
          ) : (
            <>
              <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#e58a3c]" />
                <span>Adjusted in fix</span>
              </span>
              <span aria-hidden="true">·</span>
              <span className="hidden md:inline whitespace-nowrap">
                Hover any slider for effects · Double-click label to reset
              </span>
              <div
                className="relative"
                onMouseEnter={() => setShowOverviewCard(true)}
                onMouseLeave={() => setShowOverviewCard(false)}
                onFocus={() => setShowOverviewCard(true)}
                onBlur={() => setShowOverviewCard(false)}
              >
                <button
                  type="button"
                  aria-label="Settings overview"
                  onClick={() => setShowOverviewCard((v) => !v)}
                  className="inline-flex items-center gap-1 text-slate-300 hover:text-white transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-[#e58a3c] rounded px-1 py-0.5"
                >
                  <Info className="w-3.5 h-3.5 text-[#e58a3c]" />
                  <span>Overview</span>
                </button>
                {showOverviewCard && (
                  <div
                    role="tooltip"
                    className="pointer-events-none absolute right-0 bottom-full mb-2 w-80 z-50 rounded-lg bg-[#0d1016] border border-white/20 shadow-[0_14px_36px_rgba(0,0,0,0.72)] p-3 text-left space-y-1.5 text-[11px] leading-snug text-slate-300"
                  >
                    <div className="text-xs font-semibold text-white">Swing Map Overview</div>
                    <p>
                      Colors paint live subcutaneous fat swing directly on the skin mesh. Use{' '}
                      <span className="text-white">Swing (mm)</span> for raw travel distance or{' '}
                      <span className="text-white">Cap Pressure (%)</span> to see where tissue hits
                      its soft-knee tether limit.
                    </p>
                    <p>
                      <span className="text-white">Quick recipe for more swing:</span> raise{' '}
                      <span className="text-[#f5b47a]">Horiz. Swing</span>,{' '}
                      <span className="text-[#f5b47a]">Vertical Bounce</span>, and{' '}
                      <span className="text-[#f5b47a]">Max Swing Cap</span>, or lower{' '}
                      <span className="text-sky-300">Run Damping</span> — or try the{' '}
                      <span className="text-white">Balanced</span> and{' '}
                      <span className="text-white">Lively</span> presets above.
                    </p>
                    <p className="text-slate-400 text-[10px]">
                      Settings with an amber dot were tuned during the tissue-coupling fix. Hover
                      any control to compare current vs. previous defaults.
                    </p>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Row 3: 4x4 Grouped Live Tuning Grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 pt-0.5">
        {SWING_PARAM_GROUPS.map((group, colIdx) => {
          const docs = groupedDocs.get(group.id) ?? [];
          const popoverAlign =
            colIdx === 0
              ? 'left-0'
              : colIdx === SWING_PARAM_GROUPS.length - 1
                ? 'right-0'
                : 'left-1/2 -translate-x-1/2';

          return (
            <div
              key={group.id}
              className="rounded-lg bg-[#13161c]/90 border border-white/8 px-2.5 py-1.5 space-y-1"
            >
              <div className="flex items-baseline justify-between gap-2 pb-0.5 border-b border-white/6">
                <h3 className="text-[11px] font-semibold tracking-wide text-slate-100 whitespace-nowrap">
                  {group.title}
                </h3>
                <span className="text-[10px] text-slate-400 truncate">{group.subtitle}</span>
              </div>

              <div className="space-y-0.5">
                {docs.map((doc) => {
                  const val = getParamValue(fatPhysics, doc.key);
                  const defVal = getParamDefault(doc.key);
                  const isModified = Math.abs(val - defVal) > doc.step * 0.25;
                  const disabled =
                    isLegacy && doc.key !== 'softness' && doc.key !== 'damping';
                  const isHovered = activeDocKey === doc.key;

                  return (
                    <div
                      key={doc.key}
                      className={`relative rounded px-1 py-0.5 transition-colors ${
                        isHovered ? 'bg-white/6' : ''
                      } ${disabled ? 'opacity-45' : ''}`}
                      onMouseEnter={() => setActiveDocKey(doc.key)}
                      onMouseLeave={() =>
                        setActiveDocKey((cur) => (cur === doc.key ? null : cur))
                      }
                      onFocus={() => setActiveDocKey(doc.key)}
                      onBlur={() =>
                        setActiveDocKey((cur) => (cur === doc.key ? null : cur))
                      }
                    >
                      <div className="flex items-center justify-between gap-1.5 text-[11px] leading-tight">
                        <label
                          htmlFor={`swing-param-${doc.key}`}
                          onDoubleClick={() => {
                            if (!disabled) onUpdateFatPhysics({ [doc.key]: defVal });
                          }}
                          className="inline-flex items-center gap-1 text-slate-200 hover:text-white cursor-pointer select-none truncate"
                        >
                          {doc.changedRecently && (
                            <span
                              aria-hidden="true"
                              className="inline-block w-1.5 h-1.5 rounded-full bg-[#e58a3c] shrink-0"
                            />
                          )}
                          <span className="truncate">{doc.label}</span>
                        </label>
                        <span
                          onDoubleClick={() => {
                            if (!disabled) onUpdateFatPhysics({ [doc.key]: defVal });
                          }}
                          className={`font-mono-num text-[11px] whitespace-nowrap cursor-pointer select-none ${
                            isModified ? 'text-[#f5b47a] font-medium' : 'text-slate-400'
                          }`}
                        >
                          {doc.format(val)}
                        </span>
                      </div>

                      <input
                        id={`swing-param-${doc.key}`}
                        type="range"
                        aria-label={doc.label}
                        min={doc.min}
                        max={doc.max}
                        step={doc.step}
                        value={val}
                        disabled={disabled}
                        onChange={(e) =>
                          onUpdateFatPhysics({ [doc.key]: parseFloat(e.target.value) })
                        }
                        className="studio-slider w-full mt-0.5"
                      />

                      {isHovered && (
                        <div
                          role="tooltip"
                          data-testid={`swing-tooltip-${doc.key}`}
                          className={`pointer-events-none absolute bottom-full mb-2 w-[312px] z-50 rounded-lg bg-[#0d1016] border border-white/22 shadow-[0_16px_40px_rgba(0,0,0,0.78)] p-3 text-left space-y-1.5 ${popoverAlign}`}
                        >
                          <div className="flex items-baseline justify-between gap-2">
                            <span className="text-xs font-semibold text-white">{doc.label}</span>
                            <span className="font-mono-num text-xs font-semibold text-[#f5b47a]">
                              {doc.format(val)}
                            </span>
                          </div>
                          <div className="text-[10px] font-mono-num text-slate-400 whitespace-nowrap">
                            Default {doc.defaultDisplay}
                            {doc.previousDisplay ? ` · Pre-fix ${doc.previousDisplay}` : ''}
                            {doc.changedRecently ? ' · Recently tuned' : ''}
                          </div>
                          <p className="text-[11px] leading-snug text-slate-200">{doc.what}</p>
                          <div className="pt-1.5 border-t border-white/10 space-y-1 text-[11px] leading-snug">
                            <div>
                              <span className="font-medium text-sky-300">← Lower: </span>
                              <span className="text-slate-300">{doc.lower}</span>
                            </div>
                            <div>
                              <span className="font-medium text-[#f5b47a]">Higher →: </span>
                              <span className="text-slate-300">{doc.higher}</span>
                            </div>
                          </div>
                          <div className="text-[10px] text-slate-400 pt-0.5">
                            Double-click label to reset to {doc.defaultDisplay}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
