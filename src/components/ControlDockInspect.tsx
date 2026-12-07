import { Pause, Play } from 'lucide-react';
import {
  FASCIA_TRACT_LEGEND,
  formatBoneLabel,
  type SkeletonBone,
  type SkinInspectMode,
  type VertexInspectInfo,
} from '../anatomy';
import type { ControlDockProps } from './ControlDock';

const INSPECT_MODES: { id: SkinInspectMode; label: string }[] = [
  { id: 'heatmap', label: 'Bone Weight' },
  { id: 'zones', label: 'Skin Zones' },
  { id: 'dominant', label: 'Dominant Bone' },
  { id: 'fascia', label: 'Fascia Tracts' },
];

export interface ControlDockInspectProps extends ControlDockProps {
  bones: SkeletonBone[];
  inspectMode: SkinInspectMode;
  onChangeInspectMode: (mode: SkinInspectMode) => void;
  inspectBoneId: string;
  onChangeInspectBoneId: (boneId: string) => void;
  inspectWireframe: boolean;
  onToggleInspectWireframe: () => void;
  inspectedVertexInfo: VertexInspectInfo | null;
}

export function ControlDockInspect({
  bones,
  inspectMode,
  onChangeInspectMode,
  inspectBoneId,
  onChangeInspectBoneId,
  inspectWireframe,
  onToggleInspectWireframe,
  inspectedVertexInfo,
  runSettings,
  onUpdateRunSettings,
  fatPhysics,
  onUpdateFatPhysics,
}: ControlDockInspectProps) {
  return (
    <div className="space-y-2.5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          {/* Inspect Visualization Mode */}
          <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#13161c] border border-white/8">
            {INSPECT_MODES.map((m) => {
              const active = inspectMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onChangeInspectMode(m.id)}
                  aria-pressed={active}
                  className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'bg-[#e58a3c] text-[#14171d] font-semibold'
                      : 'text-slate-300 hover:text-white hover:bg-white/5'
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>

          {/* Target Bone Selector */}
          <label className="flex items-center gap-2 text-slate-300 whitespace-nowrap">
            <span>Inspect Bone</span>
            <select
              value={inspectBoneId}
              onChange={(e) => onChangeInspectBoneId(e.target.value)}
              disabled={inspectMode !== 'heatmap'}
              aria-label="Inspect bone selector"
              className="bg-[#13161c] border border-white/12 rounded-md px-2.5 py-1 text-xs text-slate-100 disabled:opacity-45"
            >
              {bones.map((b) => (
                <option key={b.id} value={b.id}>
                  {formatBoneLabel(b.id)} ({b.id})
                </option>
              ))}
            </select>
          </label>

          {/* Wireframe & Pose Playback */}
          <button
            type="button"
            onClick={onToggleInspectWireframe}
            aria-pressed={inspectWireframe}
            className={`px-2.5 py-1 rounded-md border text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              inspectWireframe
                ? 'bg-sky-500/20 border-sky-400/60 text-sky-200'
                : 'bg-[#13161c] border-white/10 text-slate-300 hover:text-white'
            }`}
          >
            Wireframe: {inspectWireframe ? 'On' : 'Off'}
          </button>

          <button
            type="button"
            onClick={() => onUpdateRunSettings({ playing: !runSettings.playing })}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#13161c] border border-white/10 text-slate-200 hover:bg-white/8 transition-colors whitespace-nowrap shrink-0"
          >
            {runSettings.playing ? (
              <>
                <Pause className="w-3.5 h-3.5 text-[#e58a3c]" />
                <span>Pause Pose</span>
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 text-[#e58a3c]" />
                <span>Play Run</span>
              </>
            )}
          </button>
        </div>

        {/* Heatmap Legend */}
        {inspectMode === 'heatmap' && (
          <div className="flex items-center gap-2 text-[11px] text-slate-400 whitespace-nowrap">
            <span>0.0 (Isolated)</span>
            <div
              className="w-28 h-2.5 rounded-sm border border-white/15"
              style={{
                background:
                  'linear-gradient(90deg, #212633 0%, #212633 8%, #0fb8f5 20%, #2eeb70 40%, #fac21a 68%, #f22624 100%)',
              }}
            />
            <span>1.0</span>
          </div>
        )}
      </div>

      {/* Fascia Tracts Legend + Live Stiffness Bias Control */}
      {inspectMode === 'fascia' && (
        <div
          data-testid="fascia-tract-legend"
          className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 px-3 py-1.5 rounded-md bg-[#13161c]/80 border border-white/8 text-[11px] text-slate-300"
        >
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            {FASCIA_TRACT_LEGEND.map((item) => (
              <span key={item.id} className="inline-flex items-center gap-1.5 whitespace-nowrap">
                <span
                  className="w-2.5 h-2.5 rounded-xs shrink-0 border border-white/20"
                  style={{ backgroundColor: item.hex }}
                />
                {item.label}
              </span>
            ))}
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-slate-400">
              <span className="w-2.5 h-2.5 rounded-xs shrink-0 border border-white/15 bg-[#242936]" />
              Base Fascia
            </span>
          </div>
          <label
            className="flex items-center gap-2 text-slate-200 whitespace-nowrap border-l border-white/10 pl-3"
            title="Fascial tract stiffness bias multiplier (0% = off, 28% = original, 55% = default, 120% = tight)"
          >
            <span>Fascia Stiffness</span>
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
              className="studio-slider w-20"
            />
            <span className="font-mono-num text-cyan-300 w-9 text-right">
              {Math.round(fatPhysics.fasciaStiffness * 100)}%
            </span>
          </label>
        </div>
      )}

      {/* Selected Vertex Zone & Bone Weight Readout */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-3 py-2 rounded-lg bg-[#13161c]/90 border border-white/8">
        {inspectedVertexInfo ? (
          <>
            <div className="flex flex-wrap items-center gap-4">
              <span className="font-mono-num text-slate-300">
                Vertex #{inspectedVertexInfo.vertexIndex}
              </span>
              <span className="text-slate-300">
                Zone:{' '}
                <strong className="text-amber-300 font-semibold">
                  {inspectedVertexInfo.zoneName}
                </strong>
              </span>
              <span className="font-mono-num text-slate-400">
                pos ({inspectedVertexInfo.restPos[0].toFixed(2)},{' '}
                {inspectedVertexInfo.restPos[1].toFixed(2)},{' '}
                {inspectedVertexInfo.restPos[2].toFixed(2)})m
              </span>
              {inspectMode === 'fascia' ? (
                <span className="font-mono-num text-slate-200">
                  Tract:{' '}
                  <strong className="text-cyan-300 font-semibold">
                    {inspectedVertexInfo.fasciaTractLabel}
                  </strong>{' '}
                  <span className="text-slate-400">
                    ({Math.round(inspectedVertexInfo.fasciaStrength * 100)}% · stiff{' '}
                    {inspectedVertexInfo.fasciaStiffness.toFixed(2)} · boost +
                    {(
                      Math.max(0, inspectedVertexInfo.fasciaStiffness - 0.3) *
                      fatPhysics.fasciaStiffness
                    ).toFixed(2)}
                    )
                  </span>
                </span>
              ) : (
                <span className="font-mono-num text-slate-200">
                  {inspectedVertexInfo.selectedBoneId}:{' '}
                  <strong
                    className={
                      inspectedVertexInfo.selectedBoneWeight > 0.001
                        ? 'text-sky-300'
                        : 'text-emerald-400'
                    }
                  >
                    {(inspectedVertexInfo.selectedBoneWeight * 100).toFixed(1)}%
                  </strong>
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3">
              {inspectedVertexInfo.weights.map((entry) => (
                <div
                  key={entry.boneId}
                  className="flex items-center gap-1.5 text-[11px] text-slate-300"
                >
                  <span className="font-mono-num text-slate-200">{entry.boneId}</span>
                  <div className="w-12 h-1.5 rounded-full bg-white/10 overflow-hidden">
                    <div
                      className="h-full bg-[#e58a3c]"
                      style={{ width: `${Math.round(entry.weight * 100)}%` }}
                    />
                  </div>
                  <span className="font-mono-num text-slate-400">
                    {(entry.weight * 100).toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p className="text-slate-400">
            {inspectMode === 'fascia'
              ? 'Click or tap any point on the 3D skin mesh to see its fascia tract, strength, and current XPBD stiffness boost. Brighter = stronger tract.'
              : 'Click or tap any point on the 3D skin mesh to inspect its isolated skinning zone and top bone weights.'}
          </p>
        )}
      </div>
    </div>
  );
}
