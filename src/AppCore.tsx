import { useState } from 'react';
import { useAnatomyEditorState } from './hooks/useAnatomyEditorState';
import { useEditorTestBridge } from './hooks/useEditorTestBridge';
import { useGlobalEditorHotkeys } from './hooks/useGlobalEditorHotkeys';
import { useNedoRuntime } from './hooks/useNedoRuntime';
import { ControlDock } from './components/ControlDock';
import { TopBar } from './components/TopBar';
import type { ViewportComponent } from './components/viewportTypes';

export default function AppCore({ Viewport }: { Viewport: ViewportComponent }) {
  const s = useAnatomyEditorState();
  const nedo = useNedoRuntime(s.fatSolver);
  const [fps, setFps] = useState<number | null>(null);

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
    initialView: s.urlDefaults,
    viewportRef: s.viewportRef,
    state: {
      mode: s.mode,
      staticPose: s.staticPose,
      runSettings: s.runSettings,
      bodyFat: s.bodyFat,
      fatRounding: s.fatRounding,
      muscleMass: s.muscleMass,
      skeletonScale: s.skeletonScale,
      fatOpacity: s.fatOpacity,
      skinOpacity: s.skinOpacity,
      layers: s.layers,
      voxelCount: s.voxelStats.count,
      vertexCount: s.unifiedSkin.restPositions.length / 3,
      bodyWeight: s.bodyWeight,
      skinBranches: s.skinBranches,
      solver: s.fatSolver,
      nedo: nedo.status,
      nedoPhysics: s.nedoPhysics,
    },
    handlers: {
      onSetSolver: s.setFatSolver,
      onUpdateNedoPhysics: s.handleUpdateNedoPhysics,
      onChangeBodyFat: s.handleChangeBodyFat,
      onChangeFatRounding: s.handleChangeFatRounding,
      onChangeMuscleMass: s.handleChangeMuscleMass,
      onChangeSkeletonScale: s.handleChangeSkeletonScale,
      onChangeFatOpacity: s.handleChangeFatOpacity,
      onChangeMode: s.handleChangeMode,
      onUpdateStaticPose: s.handleUpdateStaticPose,
      onUpdateRunSettings: s.handleUpdateRunSettings,
      onSyncAnimPhase: s.setAnimPhase,
      onSetRunning: (playing) => s.handleUpdateRunSettings({ playing }),
      onSetGreySkin: s.setGreySkin,
      onSetSkinWireframe: s.setSkinWireframe,
      onSetSkinOpacity: s.setSkinOpacity,
      onSetLayers: s.handleSetLayers,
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
      data-fat-rounding={s.fatRounding.toFixed(2)}
      data-muscle-mass={s.muscleMass.toFixed(2)}
      data-skeleton-scale={s.skeletonScale.toFixed(2)}
      data-fat-opacity={s.fatOpacity.toFixed(2)}
      data-grey-skin={s.greySkin ? 'true' : 'false'}
      data-wireframe={s.skinWireframe ? 'true' : 'false'}
      data-poke-preset={s.poke.preset}
      data-voxel-count={s.voxelStats.count}
      data-weight-kg={s.bodyWeight.totalBodyWeightKg.toFixed(1)}
      className="relative w-screen h-screen overflow-hidden bg-[#14171d]"
    >
      <TopBar
        layers={s.layers}
        onToggleLayer={s.handleToggleLayer}
        onRebuildVoxels={() => s.rebuildVoxels()}
        voxelCount={s.voxelStats.count}
        bodyWeight={s.bodyWeight}
        fps={fps}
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
        swingMetric={s.swingMetric}
        swingScaleMaxMm={s.swingScaleMaxMm}
        onSwingStatsChange={s.setSwingStats}
        runSettings={s.runSettings}
        staticPose={s.staticPose}
        fatPhysics={s.fatPhysics}
        fatSolver={s.fatSolver}
        nedoStatus={nedo.status}
        nedoBackend={nedo.backend}
        nedoPhysics={s.nedoPhysics}
        onNedoFrame={nedo.reportFrame}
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
        onFpsChange={setFps}
        onRunPhaseChange={s.setAnimPhase}
      />

      <ControlDock
        collapsed={s.dockCollapsed}
        onToggleCollapsed={() => s.setDockCollapsed((c) => !c)}
        mode={s.mode}
        onChangeMode={s.handleChangeMode}
        runSettings={s.runSettings}
        onUpdateRunSettings={s.handleUpdateRunSettings}
        animPhase={s.animPhase}
        onScrubRunPhase={s.handleScrubRunPhase}
        staticPose={s.staticPose}
        onUpdateStaticPose={s.handleUpdateStaticPose}
        onSettleStaticPose={s.handleSettleStaticPose}
        fatPhysics={s.fatPhysics}
        onUpdateFatPhysics={(patch) => s.setFatPhysics((fp) => ({ ...fp, ...patch }))}
        onResetFatPhysics={s.handleResetFatPhysics}
        fatSolver={s.fatSolver}
        onChangeFatSolver={s.setFatSolver}
        nedoStatus={nedo.status}
        onRetryNedo={nedo.retry}
        nedoPhysics={s.nedoPhysics}
        onUpdateNedoPhysics={s.handleUpdateNedoPhysics}
        onResetNedoPhysics={s.handleResetNedoPhysics}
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
        fatRounding={s.fatRounding}
        onChangeFatRounding={s.handleChangeFatRounding}
        muscleMass={s.muscleMass}
        onChangeMuscleMass={s.handleChangeMuscleMass}
        onApplyBodyPreset={s.handleApplyBodyPreset}
        skeletonScale={s.skeletonScale}
        onChangeSkeletonScale={s.handleChangeSkeletonScale}
        bodyWeight={s.bodyWeight}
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
        swingMetric={s.swingMetric}
        onChangeSwingMetric={s.setSwingMetric}
        swingScaleMaxMm={s.swingScaleMaxMm}
        onChangeSwingScaleMaxMm={s.setSwingScaleMaxMm}
        swingStats={s.swingStats}
      />
    </main>
  );
}
