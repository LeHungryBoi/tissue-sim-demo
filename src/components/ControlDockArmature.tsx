import { Pause, Play, RotateCcw } from 'lucide-react';

import type { ControlDockProps } from './ControlDock';

export function ControlDockArmature({ ...props }: Pick<ControlDockProps, 'runSettings' | 'onUpdateRunSettings' | 'skeletonScale' | 'onChangeSkeletonScale' | 'onResetAll'>) {
  const {
    runSettings,
    onUpdateRunSettings,
    skeletonScale,
    onChangeSkeletonScale,
    onResetAll,
  } = props;
  return (
          <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-slate-300">
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onUpdateRunSettings({ playing: !runSettings.playing })}
                aria-pressed={runSettings.playing}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/10 hover:bg-white/16 text-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                {runSettings.playing ? (
                  <Pause className="w-3 h-3" />
                ) : (
                  <Play className="w-3 h-3" />
                )}
                <span>{runSettings.playing ? 'Pause Run' : 'Play Run'}</span>
              </button>
              <label className="flex items-center gap-1.5 text-slate-200 whitespace-nowrap">
                <span>Skeleton Scale</span>
                <input
                  type="range"
                  aria-label="Skeleton Scale"
                  min={0.80}
                  max={1.35}
                  step={0.02}
                  value={skeletonScale}
                  onChange={(e) => onChangeSkeletonScale(parseFloat(e.target.value))}
                  className="studio-slider w-20"
                />
                <span className="font-mono-num text-slate-400 w-10 text-right">
                  {Math.round(skeletonScale * 100)}%
                </span>
              </label>
              <span className="text-slate-400 hidden lg:inline">
                Terminates at neck base, wrists, and ankles
              </span>
            </div>
            <div className="flex items-center gap-3">
              <span className="text-slate-400 whitespace-nowrap hidden md:inline">
                MMB Pan · RMB / Shift+MMB Orbit · Ctrl+MMB Zoom · Space+Drag Trackpad
              </span>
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
  );
}
