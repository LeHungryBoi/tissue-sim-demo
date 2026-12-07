import type { BodyWeightBreakdown, LayerVisibility } from '../anatomy';
import type { FatComputeBackend } from './viewportTypes';

interface TopBarProps {
  layers: LayerVisibility;
  onToggleLayer: (key: keyof LayerVisibility) => void;
  onRebuildVoxels: () => void;
  voxelCount: number;
  bodyWeight: BodyWeightBreakdown;
  fps: number | null;
  computeBackend: FatComputeBackend;
}

export function TopBar({
  layers,
  onToggleLayer,
  onRebuildVoxels,
  voxelCount,
  bodyWeight,
  fps,
  computeBackend,
}: TopBarProps) {
  const navItems: { key: keyof LayerVisibility; label: string }[] = [
    { key: 'skeleton', label: 'Armature' },
    { key: 'muscles', label: 'Muscles' },
    { key: 'fascia', label: 'Fascia' },
    { key: 'skin', label: 'Skin' },
    { key: 'fat', label: 'Fat Voxels' },
  ];

  const weightTitle = `Bone ${bodyWeight.boneMassKg.toFixed(1)} kg (1.85 g/cm³) · Muscle ${bodyWeight.muscleMassKg.toFixed(1)} kg (1.06 g/cm³) · Fat ${bodyWeight.fatMassKg.toFixed(1)} kg (0.916 g/cm³)`;
  const isGpu = computeBackend === 'webgpu';
  const backendLabel = isGpu ? 'WebGPU' : computeBackend === 'checking' ? 'GPU…' : 'CPU';
  const backendTitle = isGpu
    ? 'Fat voxel solver is running on WebGPU compute shaders (skin/fascia/muscle stay on CPU)'
    : computeBackend === 'checking'
      ? 'Checking WebGPU compute support…'
      : 'WebGPU unavailable or failed — fat voxel solver is running on CPU fallback';

  return (
    <header className="pointer-events-auto absolute top-0 left-0 right-0 z-20 flex items-center justify-between gap-4 px-5 h-12 bg-[#181c24]/92 border-b border-white/10">
      {/* Zone 1: Brand Wordmark + compact FPS / WebGPU readout */}
      <div className="flex items-center gap-3 shrink-0 min-w-0">
        <span className="font-display text-base font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0">
          SomaForge 3D
        </span>
        <div className="flex items-center gap-2 pl-3 border-l border-white/10 text-[11px] font-mono-num whitespace-nowrap shrink-0">
          <span
            data-testid="topbar-fps"
            title="Live viewport frames per second"
            className={`tabular-nums ${
              fps === null || fps === 0
                ? 'text-slate-400'
                : fps >= 45
                  ? 'text-emerald-300'
                  : fps >= 24
                    ? 'text-amber-300'
                    : 'text-rose-300'
            }`}
          >
            {fps === null ? '--' : fps} FPS
          </span>
          <span className="text-white/20" aria-hidden="true">
            ·
          </span>
          <span
            data-testid="topbar-backend"
            title={backendTitle}
            className={`inline-flex items-center gap-1.5 ${
              isGpu ? 'text-emerald-300' : 'text-slate-400'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                isGpu
                  ? 'bg-emerald-400'
                  : computeBackend === 'checking'
                    ? 'bg-amber-400'
                    : 'bg-slate-500'
              }`}
              aria-hidden="true"
            />
            {backendLabel}
          </span>
        </div>
      </div>

      {/* Zone 2: Clean single-line layer visibility links */}
      <nav aria-label="Anatomy layers" className="hidden lg:flex items-center gap-5">
        {navItems.map((item) => {
          const active = layers[item.key];
          return (
            <button
              key={item.key}
              type="button"
              onClick={() => onToggleLayer(item.key)}
              aria-pressed={active}
              className={`relative py-1 text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#e58a3c] ${
                active
                  ? 'text-slate-100 border-b-2 border-[#e58a3c]'
                  : 'text-slate-400 hover:text-slate-200 border-b-2 border-transparent'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Zone 3: Readout & Primary Action */}
      <div className="flex items-center gap-3 shrink-0">
        <span
          title={weightTitle}
          data-testid="topbar-weight"
          className="hidden sm:inline text-xs text-slate-200 font-mono-num whitespace-nowrap"
        >
          {bodyWeight.totalBodyWeightKg.toFixed(1)} kg
        </span>
        <span className="hidden xl:inline text-xs text-slate-400 font-mono-num whitespace-nowrap">
          {voxelCount.toLocaleString()} voxels
        </span>
        <button
          type="button"
          onClick={onRebuildVoxels}
          className="px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-[#e58a3c] text-[#14171d] hover:bg-[#ee9c54] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#e58a3c]"
        >
          Rebuild Fat Voxels
        </button>
      </div>
    </header>
  );
}
