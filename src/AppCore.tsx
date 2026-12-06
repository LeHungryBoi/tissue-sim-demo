import { useAnatomyEditorState } from './hooks/useAnatomyEditorState';
import { useEditorTestBridge } from './hooks/useEditorTestBridge';
import { useGlobalEditorHotkeys } from './hooks/useGlobalEditorHotkeys';
import { DEFAULT_ADHESION_LINES, DEFAULT_FAT_PADS, FAT_PAD_LEGEND_ITEMS } from './anatomy';
import { ControlDock } from './components/ControlDock';
import { TopBar } from './components/TopBar';
import type { ViewportComponent } from './components/viewportTypes';

export default function AppCore({ Viewport }: { Viewport: ViewportComponent }) {
  const s = useAnatomyEditorState();

  useGlobalEditorHotkeys({
    mode: s.mode,
    handleChangeMode: s.handleChangeMode,
    handleWheelAdjust: s.handleWheelAdjust,
    setRunSettings: s.setRunSettings,
    setDockCollapsed: s.setDockCollapsed,
    setMirrorX: s.setMirrorX,
    setWheelTarget: s.setWheelTarget,
    viewportRef: s.viewportRef,
  });

  useEditorTestBridge({
    initialCamera: s.urlDefaults.camera,
    viewportRef: s.viewportRef,
    state: {
      mode: s.mode,
      bodyFat: s.bodyFat,
      muscleMass: s.muscleMass,
      skeletonScale: s.skeletonScale,
      fatOpacity: s.fatOpacity,
      skinOpacity: s.skinOpacity,
      voxelCount: s.voxelStats.count,
      vertexCount: s.unifiedSkin.restPositions.length / 3,
      skinBranches: s.skinBranches,
    },
    handlers: {
      onChangeBodyFat: s.handleChangeBodyFat,
      onChangeMuscleMass: s.handleChangeMuscleMass,
      onChangeSkeletonScale: s.handleChangeSkeletonScale,
      onChangeFatOpacity: s.handleChangeFatOpacity,
      onChangeMode: s.handleChangeMode,
      onSetRunning: (playing) => s.setRunSettings((r) => ({ ...r, playing })),
      onSetGreySkin: s.setGreySkin,
      onSetSkinWireframe: s.setSkinWireframe,
      onSetSkinOpacity: s.setSkinOpacity,
      onSetInspectBoneId: s.setInspectBoneId,
      onSelectSkinRing: (bId, rIdx) => {
        s.setSelectedSkinBranchId(bId);
        s.setSelectedSkinRingIdx(rIdx);
      },
      onUpdateSkinRadius: s.handleUpdateSkinRadius,
      onRebuild: () => s.rebuildVoxels(),
    },
  });

  return (
    <main
      data-mode={s.mode}
      data-running={s.runSettings.playing ? 'true' : 'false'}
      data-body-fat={s.bodyFat.toFixed(2)}
      data-muscle-mass={s.muscleMass.toFixed(2)}
      data-skeleton-scale={s.skeletonScale.toFixed(2)}
      data-fat-opacity={s.fatOpacity.toFixed(2)}
      data-grey-skin={s.greySkin ? 'true' : 'false'}
      data-wireframe={s.skinWireframe ? 'true' : 'false'}
      data-poke-preset={s.poke.preset}
      data-voxel-count={s.voxelStats.count}
      className="relative w-screen h-screen overflow-hidden bg-[#14171d]"
    >
      <TopBar
        layers={s.layers}
        onToggleLayer={s.handleToggleLayer}
        onRebuildVoxels={() => s.rebuildVoxels()}
        voxelCount={s.voxelStats.count}
      />

      <Viewport
        ref={s.viewportRef}
        mode={s.mode}
        joints={s.joints}
        bones={s.bones}
        muscles={s.muscles}
        skinBranches={s.skinBranches}
        unifiedSkin={s.unifiedSkin}
        unifiedFascia={s.unifiedFascia}
        voxels={s.voxels}
        voxelPitch={s.activeVoxelPitch}
        bodyFat={s.bodyFat}
        muscleMass={s.muscleMass}
        layers={s.layers}
        skinOpacity={s.skinOpacity}
        fatOpacity={s.fatOpacity}
        greySkin={s.greySkin}
        skinWireframe={s.skinWireframe}
        inspectMode={s.inspectMode}
        inspectBoneId={s.inspectBoneId}
        inspectWireframe={s.skinWireframe}
        inspectedVertexIdx={s.inspectedVertexIdx}
        onInspectVertex={s.setInspectedVertexIdx}
        runSettings={s.runSettings}
        fatPhysics={s.fatPhysics}
        fatSolver={s.fatSolver}
        legacyBulge={s.legacyBulge}
        poke={s.poke}
        selectedMuscleId={s.selectedMuscleId}
        selection={s.selection}
        mirrorX={s.mirrorX}
        brush={s.brush}
        wheelTarget={s.wheelTarget}
        stiffnessMemoryRef={s.stiffnessMemoryRef}
        onSelectMuscle={s.setSelectedMuscleId}
        onSelectNode={s.setSelection}
        onMuscleNodeDrag={s.handleMuscleNodeDrag}
        onSkinNodeDrag={s.handleSkinNodeDrag}
        onDragEnd={() => s.rebuildVoxels()}
        onBrushPainted={s.handleBrushPainted}
        onWheelAdjust={s.handleWheelAdjust}
      />

      {s.layers.fatPads && (
        <aside
          aria-label="Anatomical fat pad legend"
          className="pointer-events-auto absolute top-16 right-4 z-10 w-64 max-h-[calc(100vh-14rem)] overflow-y-auto rounded-lg bg-[#181c24]/90 border border-white/12 p-3 text-[11px] text-slate-200 backdrop-blur-sm"
        >
          <div className="flex items-center justify-between mb-2 pb-1.5 border-b border-white/10">
            <span className="font-semibold text-xs text-slate-100">Subcutaneous Fat Pads</span>
            <span className="font-mono-num text-[10px] text-slate-400">
              {DEFAULT_FAT_PADS.length} pads ({FAT_PAD_LEGEND_ITEMS.length} types)
            </span>
          </div>
          <ul className="space-y-1">
            {FAT_PAD_LEGEND_ITEMS.map((item) => (
              <li key={item.baseId} className="flex items-center gap-2 leading-tight">
                <span
                  className="inline-block w-2.5 h-2.5 rounded-sm shrink-0 border border-white/25"
                  style={{ backgroundColor: item.colorHex }}
                />
                <span className="truncate flex-1" title={item.label}>
                  {item.label}
                </span>
                {item.bilateral && (
                  <span className="text-[9px] text-slate-400 font-mono-num shrink-0">L/R</span>
                )}
              </li>
            ))}
          </ul>
          <div className="mt-2 pt-1.5 border-t border-white/10 flex items-center gap-2 text-slate-300">
            <span className="inline-block w-3 h-0.5 bg-[#22d3ee] shrink-0" />
            <span>Fascial Adhesion Creases ({DEFAULT_ADHESION_LINES.length})</span>
          </div>
        </aside>
      )}

      <ControlDock
        collapsed={s.dockCollapsed}
        onToggleCollapsed={() => s.setDockCollapsed((c) => !c)}
        mode={s.mode}
        onChangeMode={s.handleChangeMode}
        runSettings={s.runSettings}
        onUpdateRunSettings={(patch) => s.setRunSettings((r) => ({ ...r, ...patch }))}
        fatPhysics={s.fatPhysics}
        onUpdateFatPhysics={(patch) => s.setFatPhysics((fp) => ({ ...fp, ...patch }))}
        fatSolver={s.fatSolver}
        onChangeFatSolver={s.setFatSolver}
        legacyBulge={s.legacyBulge}
        onChangeLegacyBulge={s.setLegacyBulge}
        poke={s.poke}
        onUpdatePoke={(patch) => s.setPoke((pk) => ({ ...pk, ...patch }))}
        mirrorX={s.mirrorX}
        onToggleMirrorX={() => s.setMirrorX((m) => !m)}
        greySkin={s.greySkin}
        onToggleGreySkin={() => s.setGreySkin((g) => !g)}
        skinWireframe={s.skinWireframe}
        onToggleSkinWireframe={() => s.setSkinWireframe((w) => !w)}
        skinOpacity={s.skinOpacity}
        onChangeSkinOpacity={s.setSkinOpacity}
        fatOpacity={s.fatOpacity}
        onChangeFatOpacity={s.handleChangeFatOpacity}
        bodyFat={s.bodyFat}
        onChangeBodyFat={s.handleChangeBodyFat}
        muscleMass={s.muscleMass}
        onChangeMuscleMass={s.handleChangeMuscleMass}
        skeletonScale={s.skeletonScale}
        onChangeSkeletonScale={s.handleChangeSkeletonScale}
        layers={s.layers}
        onToggleLayer={s.handleToggleLayer}
        onCameraPreset={s.handleCameraPreset}
        onStepZoom={s.handleStepZoom}
        muscles={s.muscles}
        selectedMuscleId={s.selectedMuscleId}
        onSelectMuscle={s.setSelectedMuscleId}
        selection={s.selection}
        onUpdateMuscleRadius={s.handleUpdateMuscleRadius}
        onResetMuscle={s.handleResetMuscle}
        skinBranches={s.skinBranches}
        selectedSkinBranchId={s.selectedSkinBranchId}
        selectedSkinRingIdx={s.selectedSkinRingIdx}
        onSelectSkinRing={(bId, rIdx) => {
          s.setSelectedSkinBranchId(bId);
          s.setSelectedSkinRingIdx(rIdx);
        }}
        onUpdateSkinRadius={s.handleUpdateSkinRadius}
        onResetAll={s.handleResetAll}
        brush={s.brush}
        wheelTarget={s.wheelTarget}
        onChangeWheelTarget={s.setWheelTarget}
        onUpdateBrush={(patch) => s.setBrush((prev) => ({ ...prev, ...patch }))}
        voxelPitch={s.voxelPitch}
        onChangeVoxelPitch={s.handleChangeVoxelPitch}
        voxelStats={s.voxelStats}
        bones={s.bones}
        inspectMode={s.inspectMode}
        onChangeInspectMode={s.setInspectMode}
        inspectBoneId={s.inspectBoneId}
        onChangeInspectBoneId={s.setInspectBoneId}
        inspectWireframe={s.skinWireframe}
        onToggleInspectWireframe={() => s.setSkinWireframe((w) => !w)}
        inspectedVertexInfo={s.inspectedVertexInfo}
      />
    </main>
  );
}
