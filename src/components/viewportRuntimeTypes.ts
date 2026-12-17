import type * as THREE from 'three';
import type {
  FatSimBuffers,
  FatSolverMode,
  LegacyFatSimBuffers,
  MuscleMeshData,
  MuscleSimBuffers,
  OsteologyProxy,
  RunRigCache,
  SelfCollisionContext,
  SkeletonBone,
  Vec3,
} from '../anatomy';
import type { BlenderViewportControls, NedoViewportLayer, RunnerViewportControls } from '../scene';

export type ViewportVariant = 'editor' | 'runner';

export type ViewportControlsAdapter = (BlenderViewportControls | RunnerViewportControls) & {
  update: (dt: number) => boolean;
  hasActiveTransition: () => boolean;
  isNavigating: () => boolean;
  wheelZoomEnabled: boolean;
  target: THREE.Vector3;
  orbitPivotResolver:
    | ((clientX: number, clientY: number) => { point: THREE.Vector3 } | null)
    | null;
  onOrbitPivotSet?: (point: THREE.Vector3) => void;
  shiftTargetGoal: (deltaX: number, deltaZ: number) => void;
  onTouchTap?: (clientX: number, clientY: number) => void;
  setAzimuth?: (radians: number) => void;
  setView?: (target: Vec3, radius: number, phi: number, theta: number) => void;
  dispose: () => void;
};

export interface MuscleMeshRuntimeEntry {
  mesh: THREE.Mesh;
  restData: MuscleMeshData;
  posBuffer: Float32Array;
  normBuffer: Float32Array;
  muscleIndex: number;
  boneIndex: number;
}

export interface OsteoMeshRuntimeEntry {
  mesh: THREE.Mesh;
  boneIndex: number;
}

export interface AnatomyViewportSceneRuntime {
  variant: ViewportVariant;
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: ViewportControlsAdapter;
  requestRender: () => void;
  characterRoot?: THREE.Group;
  armatureGroup: THREE.Group;
  muscleGroup: THREE.Group;
  muscleLatticeGroup: THREE.Group;
  fasciaGroup: THREE.Group;
  skinGroup: THREE.Group;
  skinCageGroup: THREE.Group;
  handleGroup: THREE.Group;
  voxelGroup: THREE.Group;
  brushGroup: THREE.Group;
  pokeProbeGroup: THREE.Group;
  jointMeshes: Map<string, { sphere: THREE.Mesh; cuff?: THREE.Mesh }>;
  boneMeshes: { bone: SkeletonBone; cyl: THREE.Mesh }[];
  osteoMeshes: OsteoMeshRuntimeEntry[];
  osteoProxies: OsteologyProxy[];
  boneIndexById: Map<string, number>;
  muscleMeshes: Map<string, MuscleMeshRuntimeEntry>;
  muscleSimBuffers: MuscleSimBuffers;
  fasciaMesh: THREE.Mesh | null;
  fasciaPosBuffer: Float32Array | null;
  fasciaNormBuffer: Float32Array | null;
  fasciaMat: THREE.MeshPhysicalMaterial;
  skinMesh: THREE.Mesh | null;
  skinWireMesh: THREE.Mesh | null;
  skinPosBuffer: Float32Array | null;
  skinNormBuffer: Float32Array | null;
  skinColorAttr: THREE.BufferAttribute | null;
  skinMat: THREE.MeshPhysicalMaterial;
  skinWireMat: THREE.MeshBasicMaterial;
  inspectMarker: THREE.Mesh;
  pivotIndicator: THREE.Mesh;
  pivotIndicatorMaterial: THREE.MeshStandardMaterial;
  pivotIndicatorActive: boolean;
  pivotIndicatorStartMs: number;
  boneMatBase: THREE.MeshStandardMaterial;
  boneMatSelected: THREE.MeshStandardMaterial;
  cartilageMat: THREE.MeshStandardMaterial;
  voxelInstanced: THREE.InstancedMesh | null;
  handleMeshes: THREE.Mesh[];
  rigCache: RunRigCache;
  selfCollisionContext: SelfCollisionContext;
  simBuffers: FatSimBuffers;
  legacySimBuffers: LegacyFatSimBuffers | null;
  /** Live NeDO fat-cage layer for the current voxel domain/backend (null when NeDO is inactive). */
  nedoLayer: NedoViewportLayer | null;
  voxelStiffnessDirty: boolean;
  activeFatSolver: FatSolverMode;
  simGeneration: number;
  runPhase: number;
  /** Last phase requested by manual frame scrubbing; null after playback resumes. */
  lastManualScrubPhase: number | null;
  /** Accumulated forward phase interval waiting to be replayed at the physics step rate. */
  manualScrubPhaseDelta: number;
  /** True while one or more manual seek steps still need simulation/rendering. */
  manualScrubStepPending: boolean;
  travelPhase: number;
  pokePhase: number;
  wasSimActive: boolean;
  tissueSettling: boolean;
  lastPoseCheckKey: string;
  poseCheckSettleFrames: number;
  brushOuterSphere: THREE.Mesh;
  brushWireSphere: THREE.Mesh;
  brushInnerSphere: THREE.Mesh;
  brushMirrorSphere: THREE.Mesh;
  brushSurfaceRing: THREE.Mesh;
  brushDepthLine: THREE.Line;
}

export type EditorViewportSceneRuntime = AnatomyViewportSceneRuntime;
export type RunnerViewportSceneRuntime = AnatomyViewportSceneRuntime;

export interface HandleMeta {
  kind: 'muscle' | 'skin';
  ownerId: string;
  stationIndex: number;
  nodeIndex: number;
}
