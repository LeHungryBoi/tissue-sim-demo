import type { BrushPolarity, WheelTarget } from '../anatomy';
const WHEEL_TARGETS: { id: WheelTarget; label: string; hotkey: string; modHint: string }[] = [
  { id: 'depth', label: 'Depth', hotkey: 'D', modHint: 'Wheel' },
  { id: 'radius', label: 'Radius', hotkey: 'R', modHint: 'Shift+Wheel' },
  { id: 'falloff', label: 'Falloff', hotkey: 'F', modHint: 'Alt+Wheel' },
  { id: 'stiffness', label: 'Stiffness', hotkey: 'S', modHint: 'Ctrl+Wheel' },
  { id: 'strength', label: 'Strength', hotkey: 'I', modHint: 'Hotkey I' },
];

import type { ControlDockProps } from './ControlDock';

export function ControlDockPaint({ ...props }: Pick<ControlDockProps, 'wheelTarget' | 'onChangeWheelTarget' | 'brush' | 'onUpdateBrush' | 'voxelPitch' | 'onChangeVoxelPitch' | 'voxelStats'>) {
  const {
wheelTarget,
    onChangeWheelTarget,
    brush,
    onUpdateBrush,
    voxelPitch,
    onChangeVoxelPitch,
    voxelStats,
  } = props;
  return (
          <div className="space-y-2.5">
            {/* Scroll-Wheel Mode Switch (with hotkeys + modifier hints) */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs text-slate-400 mr-1 whitespace-nowrap">
                  Scroll Wheel Target:
                </span>
                {WHEEL_TARGETS.map((wt) => {
                  const active = wheelTarget === wt.id;
                  return (
                    <button
                      key={wt.id}
                      type="button"
                      onClick={() => onChangeWheelTarget(wt.id)}
                      aria-pressed={active}
                      title={`${wt.label} (${wt.modHint} or hotkey ${wt.hotkey})`}
                      className={`px-2.5 py-1 text-xs rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                        active
                          ? 'bg-[#e58a3c]/20 border-[#e58a3c] text-[#fbbf24] font-medium'
                          : 'bg-[#13161c] border-white/10 text-slate-300 hover:text-white'
                      }`}
                    >
                      {wt.label} ({wt.hotkey})
                    </button>
                  );
                })}
              </div>

              {/* Brush Polarity & Voxel Pitch */}
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#13161c] border border-white/8">
                  {(['paint', 'smooth', 'reset'] as BrushPolarity[]).map((pol) => (
                    <button
                      key={pol}
                      type="button"
                      onClick={() => onUpdateBrush({ polarity: pol })}
                      aria-pressed={brush.polarity === pol}
                      className={`px-2 py-0.5 text-xs rounded transition-colors capitalize whitespace-nowrap ${
                        brush.polarity === pol
                          ? 'bg-white/16 text-white font-medium'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {pol}
                    </button>
                  ))}
                </div>

                <label className="flex items-center gap-1.5 text-xs text-slate-400 whitespace-nowrap">
                  <span>Pitch</span>
                  <select
                    aria-label="Voxel pitch"
                    value={voxelPitch}
                    onChange={(e) => onChangeVoxelPitch(parseFloat(e.target.value))}
                    className="bg-[#13161c] border border-white/12 rounded px-2 py-0.5 text-xs text-slate-200 font-mono-num"
                  >
                    <option value={0.026}>2.6 cm</option>
                    <option value={0.02}>2.0 cm</option>
                    <option value={0.016}>1.6 cm</option>
                  </select>
                </label>
              </div>
            </div>

            {/* Precision Parameter Sliders & Stiffness Ramp */}
            <div className="flex flex-wrap items-center justify-between gap-4 text-xs">
              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'depth' ? 'text-[#fbbf24] font-medium' : ''}>
                    Depth
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={0.12}
                    step={0.002}
                    value={brush.depthMeters}
                    onChange={(e) =>
                      onUpdateBrush({ depthMeters: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-20"
                  />
                  <span className="font-mono-num text-slate-300 w-12 text-right">
                    {(brush.depthMeters * 100).toFixed(1)} cm
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'radius' ? 'text-[#fbbf24] font-medium' : ''}>
                    Radius
                  </span>
                  <input
                    type="range"
                    min={0.015}
                    max={0.14}
                    step={0.002}
                    value={brush.radiusMeters}
                    onChange={(e) =>
                      onUpdateBrush({ radiusMeters: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-20"
                  />
                  <span className="font-mono-num text-slate-300 w-12 text-right">
                    {(brush.radiusMeters * 100).toFixed(1)} cm
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'falloff' ? 'text-[#fbbf24] font-medium' : ''}>
                    Falloff
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={brush.falloff}
                    onChange={(e) =>
                      onUpdateBrush({ falloff: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-300 w-9 text-right">
                    {Math.round(brush.falloff * 100)}%
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'stiffness' ? 'text-[#fbbf24] font-medium' : ''}>
                    Stiffness
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={brush.targetStiffness}
                    onChange={(e) =>
                      onUpdateBrush({ targetStiffness: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-300 w-8 text-right">
                    {brush.targetStiffness.toFixed(2)}
                  </span>
                </label>

                <label className="flex items-center gap-2 text-slate-200 whitespace-nowrap">
                  <span className={wheelTarget === 'strength' ? 'text-[#fbbf24] font-medium' : ''}>
                    Strength
                  </span>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={brush.strength}
                    onChange={(e) =>
                      onUpdateBrush({ strength: parseFloat(e.target.value) })
                    }
                    className="studio-slider w-14"
                  />
                  <span className="font-mono-num text-slate-300 w-8 text-right">
                    {Math.round(brush.strength * 100)}%
                  </span>
                </label>
              </div>

              {/* Stiffness Color Legend & Avg */}
              <div className="flex items-center gap-2 text-slate-400 whitespace-nowrap">
                <span>Soft 0.0</span>
                <div
                  className="w-20 h-2.5 rounded-sm border border-white/15"
                  style={{
                    background:
                      'linear-gradient(90deg, #eab655 0%, #e2814b 35%, #b2324b 70%, #5b2358 100%)',
                  }}
                />
                <span>Stiff 1.0</span>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span className="font-mono-num text-slate-300">
                  Avg {voxelStats.avgStiffness.toFixed(2)}
                </span>
              </div>
            </div>
          </div>
  );
}
