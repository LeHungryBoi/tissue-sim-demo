import type { BodyWeightBreakdown, LayerVisibility } from '../anatomy';

interface TopBarProps {
  layers: LayerVisibility;
  onToggleLayer: (key: keyof LayerVisibility) => void;
  onRebuildVoxels: () => void;
  voxelCount: number;
  bodyWeight: BodyWeightBreakdown;
}

export function TopBar({
  layers,
  onToggleLayer,
  onRebuildVoxels,
  voxelCount,
  bodyWeight,
}: TopBarProps) {
  const navItems: { key: keyof LayerVisibility; label: string }[] = [
    { key: 'skeleton', label: 'Armature' },
    { key: 'muscles', label: 'Muscles' },
    { key: 'fascia', label: 'Fascia' },
    { key: 'skin', label: 'Skin' },
    { key: 'fat', label: 'Fat Voxels' },
  ];

  const weightTitle = `Bone ${bodyWeight.boneMassKg.toFixed(1)} kg (1.85 g/cm³) · Muscle ${bodyWeight.muscleMassKg.toFixed(1)} kg (1.06 g/cm³) · Fat ${bodyWeight.fatMassKg.toFixed(1)} kg (0.916 g/cm³)`;

  return (
    <header className="pointer-events-auto absolute top-0 left-0 right-0 z-20 flex items-center justify-between gap-8 px-6 h-12 bg-[#181c24]/92 border-b border-white/10">
      {/* Zone 1: Single-element Brand Wordmark */}
      <span className="font-display text-base font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0">
        SomaForge 3D
      </span>

      {/* Zone 2: Clean single-line layer visibility links */}
      <nav aria-label="Anatomy layers" className="hidden md:flex items-center gap-6">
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
      <div className="flex items-center gap-4 shrink-0">
        <span
          title={weightTitle}
          data-testid="topbar-weight"
          className="hidden sm:inline text-xs text-slate-200 font-mono-num whitespace-nowrap"
        >
          {bodyWeight.totalBodyWeightKg.toFixed(1)} kg
        </span>
        <span className="hidden sm:inline text-xs text-slate-400 font-mono-num whitespace-nowrap">
          {voxelCount.toLocaleString()} voxels
        </span>
        <button
          type="button"
          onClick={onRebuildVoxels}
          className="px-4 py-1.5 text-xs font-semibold rounded-lg bg-[#e58a3c] text-[#14171d] hover:bg-[#ee9c54] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#e58a3c]"
        >
          Rebuild Fat Voxels
        </button>
      </div>
    </header>
  );
}
