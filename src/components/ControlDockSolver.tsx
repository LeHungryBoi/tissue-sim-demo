/*
 * Purpose: Tissue-solver selector (XPBD / Legacy / NeDO) with capability gating and live NeDO status.
 * Inputs: current FatSolverMode plus NedoUiStatus from useNedoRuntime.
 * Outputs: Solver selection changes, NeDO retry, and clear fallback/error messaging.
 */
import { describeNedoUnsupportedReason } from '../scene';
import type { FatSolverMode, NedoUiStatus } from '../anatomy';

const SOLVER_OPTIONS: readonly { id: FatSolverMode; label: string }[] = [
  { id: 'xpbd', label: 'XPBD' },
  { id: 'legacy', label: 'Legacy' },
  { id: 'nedo', label: 'NeDO' },
];

export interface ControlDockSolverProps {
  solver: FatSolverMode;
  status: NedoUiStatus;
  onChange: (solver: FatSolverMode) => void;
  onRetry: () => void;
}

function nedoSummary(status: NedoUiStatus): string {
  const parts: string[] = [];
  if (status.precision) parts.push(status.precision);
  if (status.adapterLabel) parts.push(status.adapterLabel);
  if (status.cageVertices && status.cageTets) {
    parts.push(`cage ${status.cageVertices}v / ${status.cageTets} tets`);
  }
  if (status.pinnedVertices !== undefined) parts.push(`${status.pinnedVertices} pins`);
  if (status.createMs !== undefined) parts.push(`world ${Math.round(status.createMs)} ms`);
  return parts.join(' · ');
}

export function ControlDockSolver({
  solver,
  status,
  onChange,
  onRetry,
}: ControlDockSolverProps) {
  const nedoSelected = solver === 'nedo';
  const nedoDisabled = !status.supported;
  const active = nedoSelected && status.mode === 'active';
  const starting = nedoSelected && status.mode === 'starting';
  const fallback = nedoSelected && status.mode === 'fallback';

  return (
    <div className="space-y-2 rounded-lg border border-white/10 bg-white/[0.03] p-2.5" data-testid="tissue-solver">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          Tissue solver
        </span>
        <div className="flex gap-1" role="group" aria-label="Tissue solver">
          {SOLVER_OPTIONS.map((option) => {
            const disabled = option.id === 'nedo' && nedoDisabled;
            const selected = solver === option.id;
            const title = disabled
              ? `NeDO unavailable: ${describeNedoUnsupportedReason(status.reason)}`
              : option.id === 'nedo'
                ? 'Neural Deformable Optimizer on WebGPU (offscreen tet cage; falls back to XPBD on failure)'
                : option.label;
            return (
              <button
                key={option.id}
                type="button"
                aria-pressed={selected}
                disabled={disabled}
                title={title}
                data-solver-option={option.id}
                onClick={() => onChange(option.id)}
                className={`rounded-md border px-2 py-1 text-[10px] font-medium transition ${
                  selected
                    ? 'border-[#e58a3c]/70 bg-[#e58a3c]/15 text-[#f5b47a]'
                    : disabled
                      ? 'cursor-not-allowed border-white/5 bg-white/[0.02] text-slate-600'
                      : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
                }`}
              >
                {option.label}
              </button>
            );
          })}
        </div>
      </div>

      {nedoSelected && active && (
        <div className="space-y-1 text-[10px] leading-relaxed text-slate-400">
          <div className="text-emerald-300">
            NeDO active · {status.readbackReady ? 'readback live' : 'waiting for first readback'}
            {status.avgFrameMs !== undefined ? ` · ${status.avgFrameMs.toFixed(2)} ms/frame CPU` : ''}
          </div>
          <div>{nedoSummary(status)}</div>
          {status.maxDispM !== undefined && (
            <div>
              max displacement {(status.maxDispM * 1000).toFixed(1)} mm
              {status.substeps !== undefined ? ` · ${status.substeps} substeps` : ''}
              {status.maxSpeed !== undefined ? ` · max ${status.maxSpeed.toFixed(1)} m/s` : ''}
              {status.invertedTetCount !== undefined ? ` · inverted tets ${status.invertedTetCount}` : ''}
            </div>
          )}
        </div>
      )}

      {starting && (
        <div className="text-[10px] leading-relaxed text-sky-300">
          Starting NeDO: loading WebGPU runtime + pretrained weights (first compile may take a moment).
          XPBD drives the skin meanwhile.
        </div>
      )}

      {fallback && (
        <div className="space-y-1.5 rounded-md border border-amber-400/30 bg-amber-400/10 p-2 text-[10px] leading-relaxed text-amber-200">
          <div className="font-medium">XPBD is driving the skin (NeDO fallback)</div>
          <div className="text-amber-100/85">{status.lastError ?? 'NeDO is unavailable'}</div>
          <div className="flex gap-1.5">
            {status.supported && (
              <button
                type="button"
                onClick={onRetry}
                className="rounded border border-amber-300/40 bg-amber-300/10 px-2 py-1 text-amber-100 hover:bg-amber-300/20"
              >
                Retry NeDO
              </button>
            )}
            <button
              type="button"
              onClick={() => onChange('xpbd')}
              className="rounded border border-white/15 bg-white/5 px-2 py-1 text-slate-200 hover:bg-white/10"
            >
              Switch to XPBD
            </button>
          </div>
        </div>
      )}

      {!nedoSelected && !status.supported && (
        <div className="text-[10px] leading-relaxed text-slate-500">
          NeDO unavailable: {describeNedoUnsupportedReason(status.reason)}
        </div>
      )}
      {!nedoSelected && status.supported && status.adapterLabel && (
        <div className="text-[10px] leading-relaxed text-slate-500">
          NeDO ready on {status.adapterLabel}
          {status.precision ? ` (${status.precision})` : ''}
        </div>
      )}
    </div>
  );
}
