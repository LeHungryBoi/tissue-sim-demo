/*
 * Purpose: Explicit tissue-solver switch (XPBD / Legacy / NeDO) with capability gating and shadow banner.
 * Inputs: current FatSolverMode plus the NeDO runtime status reported by useNedoRuntime.
 * Outputs: onChange / onRetry callbacks; the user's selection is never rewritten by the runtime.
 */
import {
  NEDO_SOLVER_ENABLED,
  NEDO_STATUS_LABEL,
  NEDO_STATUS_NOTE,
  type FatSolverMode,
  type NedoUiStatus,
} from '../anatomy';

const SOLVER_OPTIONS: readonly { id: FatSolverMode; label: string }[] = [
  { id: 'xpbd', label: 'XPBD' },
  { id: 'legacy', label: 'Legacy' },
  { id: 'nedo', label: NEDO_SOLVER_ENABLED ? 'NeDO' : NEDO_STATUS_LABEL },
];

const NEDO_REASON_TEXT: Record<string, string> = {
  'no-navigator-gpu': 'WebGPU is not available in this browser (navigator.gpu missing).',
  'no-adapter': 'No WebGPU adapter is available on this device.',
  'probe-failed': 'WebGPU capability probe failed.',
  'disabled-unstable': NEDO_STATUS_NOTE,
};

export interface ControlDockNedoProps {
  solver: FatSolverMode;
  status: NedoUiStatus;
  onChange: (solver: FatSolverMode) => void;
  onRetry: () => void;
}

export function ControlDockNedo({ solver, status, onChange, onRetry }: ControlDockNedoProps) {
  const supported = status.supported;
  const probing = !supported && !status.reason;
  const reason = status.reason ? (NEDO_REASON_TEXT[status.reason] ?? status.reason) : null;
  const markedBroken = !NEDO_SOLVER_ENABLED;
  const createFailed =
    markedBroken ? false : solver === 'nedo' && status.mode === 'off' && Boolean(status.lastError);
  const creating = solver === 'nedo' && status.mode === 'shadow' && status.createMs === undefined;
  const shadow = solver === 'nedo' && status.mode === 'shadow' && status.createMs !== undefined;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Tissue solver</span>
        <div role="group" aria-label="Tissue solver" className="flex overflow-hidden rounded-md border border-white/12">
          {SOLVER_OPTIONS.map((option) => {
            const disabled = option.id === 'nedo' && (!supported || markedBroken);
            const active = solver === option.id;
            return (
              <button
                key={option.id}
                type="button"
                aria-pressed={active}
                disabled={disabled}
                title={
                  disabled
                    ? option.id === 'nedo' && markedBroken
                      ? NEDO_STATUS_NOTE
                      : (reason ?? 'Checking WebGPU support…')
                    : undefined
                }
                onClick={() => onChange(option.id)}
                className={`px-2 py-1 text-[10px] transition-colors ${
                  active
                    ? 'bg-[#e58a3c]/20 text-[#f5b47a]'
                    : disabled
                      ? 'cursor-not-allowed bg-white/5 text-slate-600'
                      : 'bg-white/5 text-slate-300 hover:bg-white/10'
                }`}
              >
                {option.label}
              </button>
            );
          })}
        </div>
        <span className="font-mono-num text-[10px] text-slate-500">{solver}</span>
      </div>

      <p className="text-[10px] leading-relaxed text-slate-500">
        XPBD is the default. NeDO needs WebGPU and is persisted across reloads; switching solvers resets the
        soft-tissue simulation history.
      </p>

      {markedBroken && (
        <div className="space-y-1.5 rounded-md border border-amber-400/30 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-100">
          <div>{NEDO_STATUS_NOTE}</div>
          {solver === 'nedo' && (
            <button
              type="button"
              onClick={() => onChange('xpbd')}
              className="rounded border border-white/20 px-1.5 py-0.5 hover:bg-white/10"
            >
              Switch to XPBD
            </button>
          )}
        </div>
      )}

      {!markedBroken && !supported && (
        <p className="text-[10px] text-amber-300/90">
          {probing ? 'Checking WebGPU support…' : `NeDO unavailable: ${reason}`}
        </p>
      )}

      {createFailed && (
        <div className="space-y-1.5 rounded-md border border-red-400/30 bg-red-500/10 px-2 py-1.5 text-[10px] text-red-100">
          <div>NeDO world failed: {status.lastError}</div>
          <div className="flex gap-1.5">
            <button type="button" onClick={onRetry} className="rounded border border-white/20 px-1.5 py-0.5 hover:bg-white/10">
              Retry NeDO
            </button>
            <button type="button" onClick={() => onChange('xpbd')} className="rounded border border-white/20 px-1.5 py-0.5 hover:bg-white/10">
              Switch to XPBD
            </button>
          </div>
        </div>
      )}

      {creating && (
        <p className="text-[10px] text-sky-200">
          Creating NeDO world… first run compiles WebGPU pipelines (a few seconds).
        </p>
      )}

      {shadow && (
        <div className="space-y-1.5 rounded-md border border-amber-400/30 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-100">
          <div>
            NeDO safety guard fell back to XPBD shadow
            {status.lastError ? ` · ${status.lastError}` : ''} · world ready in {Math.round(status.createMs ?? 0)} ms.
            Skin is currently driven by XPBD; your solver selection is still NeDO. Rebuild NeDO or switch to XPBD.
          </div>
          <div className="flex gap-1.5">
            <button type="button" onClick={onRetry} className="rounded border border-white/20 px-1.5 py-0.5 hover:bg-white/10">
              Rebuild NeDO
            </button>
            <button type="button" onClick={() => onChange('xpbd')} className="rounded border border-white/20 px-1.5 py-0.5 hover:bg-white/10">
              Switch to XPBD
            </button>
          </div>
        </div>
      )}

      {status.mode === 'active' && (
        <p className="text-[10px] text-emerald-300/90">
          NeDO active · world ready in {Math.round(status.createMs ?? 0)} ms
          {status.avgFrameMs !== undefined ? ` · ${status.avgFrameMs.toFixed(2)} ms/frame` : ''}
        </p>
      )}
    </div>
  );
}
