import type { ControlDockProps } from './ControlDock';

export function ControlDockPreview({ ...props }: Pick<ControlDockProps,
  | 'fatPhysics'
  | 'onUpdateFatPhysics'
  | 'fatSolver'
  | 'onChangeFatSolver'
  | 'legacyBulge'
  | 'onChangeLegacyBulge'
>) {
  const { fatPhysics, onUpdateFatPhysics, fatSolver, onChangeFatSolver, legacyBulge, onChangeLegacyBulge } = props;
  return (
    <div className="space-y-2.5 text-xs text-slate-300">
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



              </div>

              <span className="text-slate-400 whitespace-nowrap hidden xl:inline">
                LMB Skin Poke · MMB Pan · RMB Orbit
              </span>
            </div>

          </div>
  );
}
