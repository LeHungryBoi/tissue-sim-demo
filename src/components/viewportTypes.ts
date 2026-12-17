import type {
  ForwardRefExoticComponent,
  MutableRefObject,
  PropsWithoutRef,
  RefAttributes,
} from 'react';
import type { NedoBudgetGuard, NedoViewportBridge } from '../scene';
import type {
  ActiveSelection,
  BrushSettings,
  CameraPreset,
  EditMode,
  FasciaMeshData,
  FatPhysicsSettings,
  FatSolverMode,
  FatVoxel,
  LayerVisibility,
  MuscleDef,
  NedoUiStatus,
  PokeSettings,
  RunSettings,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  SkinInspectMode,
  StaticPoseSettings,
  SwingHeatmapMetric,
  SwingLiveStats,
  UnifiedSkinMeshData,
  Vec3,
  WheelTarget,
} from '../anatomy';

export interface ViewportHandle {
  setCameraPreset: (preset: CameraPreset) => void;
  setCameraAzimuth?: (degrees: number) => void;
  setCameraView?: (opts: {
    target?: Vec3;
    radius?: number;
    polarDeg?: number;
    azimuthDeg?: number;
  }) => void;
  stepZoom: (dir: -1 | 1) => void;
  setRunPhase?: (phase: number) => void;
  settleStaticPose?: () => void;
  captureScreenshot?: () => string | null;
}

export interface Viewport3DProps {
  mode: EditMode;
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  muscles: MuscleDef[];
  skinBranches: SkinBranch[];
  unifiedSkin: UnifiedSkinMeshData;
  unifiedFascia?: FasciaMeshData;
  voxels: FatVoxel[];
  voxelPitch: number;
  bodyFat: number;
  muscleMass?: number;
  layers: LayerVisibility;
  skinOpacity: number;
  fatOpacity?: number;
  /** Optional diagnostic & display overrides; omitted values preserve production defaults. */
  greySkin?: boolean;
  skinBumpScale?: number;
  skinWireframe?: boolean;
  captureEnabled?: boolean;
  /** Optional Weight Inspect mode props */
  inspectMode?: SkinInspectMode;
  inspectBoneId?: string;
  inspectWireframe?: boolean;
  inspectedVertexIdx?: number | null;
  onInspectVertex?: (vertexIdx: number | null) => void;
  /** Optional Swing Map heatmap mode props */
  swingMetric?: SwingHeatmapMetric;
  swingScaleMaxMm?: number;
  onSwingStatsChange?: (stats: SwingLiveStats) => void;
  runSettings: RunSettings;
  staticPose?: StaticPoseSettings;
  fatPhysics: FatPhysicsSettings;
  fatSolver: FatSolverMode;
  /** NeDO runtime status; P1 only reports it, the XPBD path still drives the skin. */
  nedoStatus?: NedoUiStatus;
  /** Ready NeDO bridge for the P1-5 frame step (null while off/creating/failed). */
  nedoBackend?: NedoViewportBridge | null;
  /** Budget guard for the P1-5 step (snapshot for diagnostics). */
  nedoGuard?: NedoBudgetGuard | null;
  /** Report the measured NeDO step cost (ms) and any fresh diagnostics. */
  onNedoFrame?: (
    frameMs: number,
    diagnostics?: {
      nanDetected?: boolean;
      maxSpeed?: number;
      invertedTetCount?: number;
      readbackReady?: boolean;
      maxDispM?: number;
    },
  ) => void;
  legacyBulge: number;
  poke: PokeSettings;
  selectedMuscleId: string;
  selection: ActiveSelection | null;
  mirrorX: boolean;
  brush: BrushSettings;
  wheelTarget: WheelTarget;
  stiffnessMemoryRef: MutableRefObject<Map<string, number>>;
  onSelectMuscle: (muscleId: string) => void;
  onSelectNode: (sel: ActiveSelection | null) => void;
  onMuscleNodeDrag: (
    muscleId: string,
    stationIdx: number,
    nodeIdx: number,
    worldPos: Vec3,
  ) => void;
  onSkinNodeDrag: (
    branchId: string,
    ringIdx: number,
    nodeIdx: number,
    worldPos: Vec3,
  ) => void;
  onDragEnd: () => void;
  onBrushPainted: () => void;
  onWheelAdjust: (target: WheelTarget, deltaSign: number) => void;
  onFpsChange?: (fps: number | null) => void;
  onRunPhaseChange?: (phase: number) => void;
}

export type ViewportComponent = ForwardRefExoticComponent<
  PropsWithoutRef<Viewport3DProps> & RefAttributes<ViewportHandle>
>;
