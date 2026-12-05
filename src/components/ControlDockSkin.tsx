
import type { ControlDockProps } from './ControlDock';

export function ControlDockSkin({ ...props }: Pick<ControlDockProps, 'skinBranches' | 'selectedSkinBranchId' | 'selectedSkinRingIdx' | 'onSelectSkinRing' | 'onUpdateSkinRadius' | 'onResetAll' | 'bodyFat' | 'onChangeBodyFat'>) {
  const {
skinBranches,
    selectedSkinBranchId,
    selectedSkinRingIdx,
    onSelectSkinRing,
    onUpdateSkinRadius,
    onResetAll,
    bodyFat,
    onChangeBodyFat,
  } = props;
  const selectedBranch =
    skinBranches.find((b) => b.id === selectedSkinBranchId) ?? skinBranches[0];
  const activeRing =
    selectedBranch?.rings[selectedSkinRingIdx] ?? selectedBranch?.rings[0];
  if (!selectedBranch || !activeRing) return null;
  return (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-2 text-xs text-slate-200 whitespace-nowrap">
                <span>Body Fat</span>
                <input
                  type="range"
                  aria-label="Body Fat"
                  min={0}
                  max={2}
                  step={0.02}
                  value={bodyFat}
                  onChange={(e) => onChangeBodyFat(parseFloat(e.target.value))}
                  className="studio-slider w-16"
                />
                <span className="font-mono-num text-slate-400 w-10 text-right">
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
                    max={0.42}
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
              {activeRing.diagRadii &&
                (['Front-L', 'Front-R', 'Back-L', 'Back-R'] as const).map((diagLabel, dIdx) => (
                  <label key={diagLabel} className="flex items-center gap-1.5 text-sky-300/90">
                    <span>{diagLabel}</span>
                    <input
                      type="range"
                      min={0.025}
                      max={0.42}
                      step={0.002}
                      value={activeRing.diagRadii![dIdx]}
                      onChange={(e) =>
                        onUpdateSkinRadius(
                          selectedBranch.id,
                          selectedSkinRingIdx,
                          4 + dIdx,
                          parseFloat(e.target.value),
                        )
                      }
                      className="studio-slider w-14"
                    />
                    <span className="font-mono-num text-slate-400 w-9 text-right">
                      {(activeRing.diagRadii![dIdx] * 100).toFixed(1)}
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
  );
}
