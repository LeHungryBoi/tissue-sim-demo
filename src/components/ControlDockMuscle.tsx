
import type { MuscleDef, MuscleRegion } from '../anatomy';
import type { ControlDockProps } from './ControlDock';

const MUSCLE_REGION_LABELS: ReadonlyArray<[MuscleRegion, string]> = [
  ['neck', 'Neck'],
  ['thorax', 'Thorax'],
  ['back', 'Back'],
  ['shoulder', 'Shoulder & Axilla'],
  ['arm', 'Upper Arm'],
  ['forearm', 'Forearm'],
  ['abdomen', 'Abdomen'],
  ['pelvis', 'Pelvis & Hip'],
  ['thigh', 'Thigh'],
  ['calf', 'Lower Leg / Calf'],
];

function groupMusclesByRegion(muscles: MuscleDef[]): Array<{ label: string; items: MuscleDef[] }> {
  const buckets = new Map<string, MuscleDef[]>();
  for (const m of muscles) {
    const key = m.region ?? 'other';
    const list = buckets.get(key) ?? [];
    list.push(m);
    buckets.set(key, list);
  }
  const grouped: Array<{ label: string; items: MuscleDef[] }> = [];
  for (const [key, label] of MUSCLE_REGION_LABELS) {
    const items = buckets.get(key);
    if (items && items.length > 0) grouped.push({ label, items });
  }
  const other = buckets.get('other');
  if (other && other.length > 0) grouped.push({ label: 'Other', items: other });
  return grouped;
}

export function ControlDockMuscle({ ...props }: Pick<ControlDockProps, 'muscles' | 'selectedMuscleId' | 'onSelectMuscle' | 'selection' | 'onUpdateMuscleRadius' | 'onResetMuscle' | 'muscleMass' | 'onChangeMuscleMass' | 'layers' | 'onToggleLayer'>) {
  const {
    muscles,
    selectedMuscleId,
    onSelectMuscle,
    selection,
    onUpdateMuscleRadius,
    onResetMuscle,
    muscleMass,
    onChangeMuscleMass,
    layers,
    onToggleLayer,
  } = props;
  const selectedMuscle = muscles.find((m) => m.id === selectedMuscleId) ?? muscles[0];
  const activeStationIdx =
    selection?.kind === 'muscle' && selection.ownerId === selectedMuscle?.id
      ? selection.stationIndex
      : Math.min(1, (selectedMuscle?.stations.length ?? 1) - 1);
  const activeStation = selectedMuscle?.stations[activeStationIdx];
  if (!selectedMuscle || !activeStation) return null;
  const groupedMuscles = groupMusclesByRegion(muscles);
  return (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2.5">
              <label className="flex items-center gap-2 text-xs text-slate-200 whitespace-nowrap">
                <span>Muscle Mass</span>
                <input
                  type="range"
                  aria-label="Muscle Mass"
                  min={0}
                  max={2}
                  step={0.02}
                  value={muscleMass}
                  onChange={(e) => onChangeMuscleMass(parseFloat(e.target.value))}
                  className="studio-slider w-16"
                />
                <span className="font-mono-num text-slate-400 w-10 text-right">
                  {Math.round(muscleMass * 100)}%
                </span>
              </label>

              <label htmlFor="muscle-select" className="text-xs text-slate-400 whitespace-nowrap">
                Muscle
              </label>
              <select
                id="muscle-select"
                value={selectedMuscle.id}
                onChange={(e) => onSelectMuscle(e.target.value)}
                className="bg-[#13161c] border border-white/12 rounded-md px-2.5 py-1 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-[#e58a3c]"
              >
                {groupedMuscles.map((group) => (
                  <optgroup key={group.label} label={`${group.label} (${group.items.length})`}>
                    {group.items.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} ({m.stations.length})
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>

              <button
                type="button"
                onClick={() => onToggleLayer('showAllLattices')}
                aria-pressed={layers.showAllLattices}
                className={`px-2.5 py-1 text-xs rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                  layers.showAllLattices
                    ? 'bg-white/12 border-[#e58a3c]/60 text-slate-100'
                    : 'border-white/10 text-slate-400 hover:text-slate-200'
                }`}
              >
                All Lattices
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="text-slate-400 font-mono-num whitespace-nowrap">
                Station {activeStationIdx + 1}/{selectedMuscle.stations.length}
              </span>
              {(['Front', 'Back', 'Outer', 'Inner'] as const).map((axisLabel, nIdx) => (
                <label key={axisLabel} className="flex items-center gap-1.5 text-slate-300">
                  <span>{axisLabel}</span>
                  <input
                    type="range"
                    min={0.01}
                    max={0.22}
                    step={0.002}
                    value={activeStation.radii[nIdx]}
                    onChange={(e) =>
                      onUpdateMuscleRadius(
                        selectedMuscle.id,
                        activeStationIdx,
                        nIdx,
                        parseFloat(e.target.value),
                      )
                    }
                    className="studio-slider w-16"
                  />
                  <span className="font-mono-num text-slate-400 w-9 text-right">
                    {(activeStation.radii[nIdx] * 100).toFixed(1)}
                  </span>
                </label>
              ))}
              <button
                type="button"
                onClick={() => onResetMuscle(selectedMuscle.id)}
                className="px-2.5 py-1 rounded-md bg-white/8 hover:bg-white/14 text-slate-200 transition-colors whitespace-nowrap shrink-0"
              >
                Reset Muscle
              </button>
            </div>
          </div>
  );
}
