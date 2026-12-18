/*
 * Purpose: Shared domain types for skeleton, muscles, skin, fat, and UI settings.
 * Inputs: None; type declarations only.
 * Outputs: Vec3, SkeletonBone/Joint, MuscleDef, SkinBranch, FatVoxel, settings types.
 * To change runtime behavior, edit anatomyBuilder.ts; this file stays types-only.
 */
import type { AnimationId } from './animations/types';

export type Vec3 = [number, number, number];

export type EditMode =
  | 'preview'
  | 'swing'
  | 'armature'
  | 'muscle'
  | 'skin'
  | 'paint'
  | 'inspect'
  | 'poseCheck';

export type SwingHeatmapMetric = 'displacement' | 'capPressure';

export interface SwingLiveStats {
  meanMm: number;
  p95Mm: number;
  maxMm: number;
  atKneePct: number;
}

export type StaticPoseId =
  | 'armUpBack'
  | 'legsDown'
  | 'armSweep'
  | 'manualArms'
  | 'strideLeft'
  | 'strideRight'
  | 'armReachBack'
  | 'legLiftAbduct'
  | 'customPhase';

export interface StaticPoseSettings {
  poseId: StaticPoseId;
  phase: number;
  /** Arm elevation angle in degrees (0 = straight down .. 180 = straight up overhead) for armSweep */
  armDeg?: number;
  /** Manual lateral arm elevation (0 = down, 90 = horizontal, 180 = overhead). */
  armRaiseLDeg?: number;
  armRaiseRDeg?: number;
  /** Manual sagittal shoulder angle (positive = forward, negative = backward). */
  armForwardLDeg?: number;
  armForwardRDeg?: number;
  /** Manual elbow flexion (0 = straight, positive = bent). */
  elbowFlexLDeg?: number;
  elbowFlexRDeg?: number;
}

export type WheelTarget = 'depth' | 'radius' | 'falloff' | 'stiffness' | 'strength';

export type BrushPolarity = 'paint' | 'reset' | 'smooth';

export type CameraPreset = 'threeQuarter' | 'front' | 'right' | 'top';

export type SkinInspectMode = 'heatmap' | 'zones' | 'dominant' | 'fascia';

export interface SkeletonJoint {
  id: string;
  label: string;
  position: Vec3;
  radius: number;
  isCutoff?: boolean;
}

export interface SkeletonBone {
  id: string;
  from: string;
  to: string;
  radius: number;
}

export type OsteologyProxyKind = 'ribcage' | 'sternum' | 'pelvisWing' | 'sacrum' | 'scapula' | 'patella';

export interface OsteologyProxy {
  id: string;
  kind: OsteologyProxyKind;
  boneId: string;
  side: 'L' | 'R' | 'C';
  center: Vec3;
  /** Half-extents [x, y, z] in rest frame (or radius/taper for ribcage) */
  radii: Vec3;
  /** Optional anterior/inferior tilt in radians around X or Z */
  tilt?: Vec3;
}

export type MuscleRegion =
  | 'neck'
  | 'thorax'
  | 'abdomen'
  | 'back'
  | 'shoulder'
  | 'arm'
  | 'forearm'
  | 'pelvis'
  | 'thigh'
  | 'calf';

export interface MuscleStation {
  /** World-space centerline position of this station */
  center: Vec3;
  /** Outward/anterior reference vector to orient the 4-way lattice */
  frontRef: Vec3;
  /** Asymmetric 3D lattice radii in meters: [front, back, outer, inner] */
  radii: [number, number, number, number];
}

export interface MuscleDef {
  id: string;
  name: string;
  side: 'L' | 'R' | 'C';
  mirrorId?: string;
  group: 'torso' | 'arm' | 'leg';
  region?: MuscleRegion;
  /** Bone id this muscle primarily rides with during animation */
  boneId: string;
  /** Optional distal/insertion bone id for joint-span contraction & stretch */
  distalBoneId?: string;
  stations: MuscleStation[];
}

export interface SkinRing {
  id: string;
  label: string;
  center: Vec3;
  axis: Vec3;
  frontRef: Vec3;
  radii: [number, number, number, number];
  /** Optional diagonal radii at ±45° / ±135°: [frontSide+, frontSide-, backSide+, backSide-] */
  diagRadii?: [number, number, number, number];
  isCutoff?: boolean;
}

export interface SkinBranch {
  id: string;
  label: string;
  side: 'L' | 'R' | 'C';
  mirrorId?: string;
  capStart: boolean;
  capEnd: boolean;
  rings: SkinRing[];
}

export interface FatVoxel {
  id: number;
  ix: number;
  iy: number;
  iz: number;
  x: number;
  y: number;
  z: number;
  /** Exact perpendicular distance (m) inward from the nearest outer skin surface */
  surfaceDepth: number;
  /** Distance (m) outward from the nearest muscle/bone surface */
  muscleDist: number;
  /** Outward unit normal from the nearest muscle/bone surface into the fat layer */
  muscleNormal: Vec3;
  /** Tissue stiffness 0.0 (soft adipose) .. 1.0 (dense fibrous) */
  stiffness: number;
  /** Driving bone index of the nearest attached muscle (primary muscle->fat link) */
  boneIndex: number;
  /** Secondary adjacent bone index for smooth cross-joint blending */
  secondaryBoneIndex: number;
  /** Blend weight [0..1] for primary boneIndex vs secondaryBoneIndex */
  primaryBoneWeight: number;
  /** Local position relative to bound bone's rest frame */
  localPos: Vec3;
  /** Outward distance (m) from the deep investing fascia sheet */
  fasciaDist?: number;
  /** Fascia structural stiffness [0..1] (high along aponeurotic tracts like IT band & linea alba) */
  fasciaStiffness?: number;
  /** Distance (m) from nearest osteology bone/ribcage proxy */
  boneDist?: number;
  /** Index of nearest muscle in MuscleDef[] (-1 if primarily bone/fascia-bound) */
  nearestMuscleIndex?: number;
  /** Coupling influence weight [0..1] from nearest live contracting muscle belly */
  muscleInfluence?: number;
  /** Axial parameter [0..1] along the nearest muscle centerline (matches muscle mesh belly envelope) */
  muscleAxialT?: number;
  /** Fascial compartment ID preventing cross-septal false welding */
  compartmentId?: number;
}

export interface UnifiedSkinMeshData {
  /** Rest-pose vertex positions (3 * vertexCount) */
  restPositions: Float32Array;
  /** Rest-pose vertex normals (3 * vertexCount) */
  restNormals: Float32Array;
  /** Triangle indices */
  indices: Uint32Array;
  /** Top 4 skeleton bone indices per vertex (4 * vertexCount) */
  boneIndices: Uint16Array;
  /** Top 4 smoothed skeleton bone weights per vertex (4 * vertexCount) */
  boneWeights: Float32Array;
  /** Top 6 driving fat voxel indices per vertex (6 * vertexCount), -1 if none */
  voxelIndices: Int32Array;
  /** Top 6 driving fat voxel weights per vertex (6 * vertexCount) */
  voxelWeights: Float32Array;
  /** Smoothed soft-tissue mobility scalar per vertex (0 = bony/tight, 1 = thick adipose) */
  fatMobility: Float32Array;
  /** Anatomical skinning zone ID per vertex (vertexCount) */
  skinZones: Uint8Array;
}

export interface FasciaMeshData {
  /** Rest-pose vertex positions (3 * vertexCount) */
  restPositions: Float32Array;
  /** Rest-pose vertex normals (3 * vertexCount) */
  restNormals: Float32Array;
  /** Triangle indices */
  indices: Uint32Array;
  /** Top 4 skeleton bone indices per vertex (4 * vertexCount) */
  boneIndices: Uint16Array;
  /** Top 4 smoothed skeleton bone weights per vertex (4 * vertexCount) */
  boneWeights: Float32Array;
  /** Nearest underlying muscle index per vertex (-1 if osteological anchorage) */
  muscleIndices: Int16Array;
  /** Underlying muscle radial coupling weight [0..1] (lower on taut bony ridges) */
  muscleWeights: Float32Array;
  /** Top 4 superficial fat voxel indices for slight two-way compression feedback */
  voxelIndices: Int32Array;
  /** Top 4 fat voxel weights */
  voxelWeights: Float32Array;
  /** Per-vertex structural aponeurotic intensity [0..1] (linea alba, IT tract, thoracolumbar) */
  tractStrength: Float32Array;
  /** Vertex RGB color encoding pearlescent deep sheath vs bright aponeurotic tendon tracts */
  colors: Float32Array;
  /** Optional anatomical skinning zone ID per vertex matching outer skin topology */
  skinZones?: Uint8Array;
  /** Optional smoothed soft-tissue mobility scalar per vertex matching outer skin topology */
  fatMobility?: Float32Array;
}

export interface BrushSettings {
  depthMeters: number;
  radiusMeters: number;
  falloff: number;
  targetStiffness: number;
  strength: number;
  polarity: BrushPolarity;
  mirrorX: boolean;
}

export interface LayerVisibility {
  skeleton: boolean;
  muscles: boolean;
  fascia: boolean;
  skin: boolean;
  fat: boolean;
  showAllLattices: boolean;
}

export interface VoxelStats {
  count: number;
  avgStiffness: number;
  softCount: number;
  stiffCount: number;
  buildMs: number;
}

export interface ActiveSelection {
  kind: 'muscle' | 'skin';
  ownerId: string;
  stationIndex: number;
  nodeIndex: number;
}

export interface RunSettings {
  playing: boolean;
  speed: number;
  jiggleScale: number;
  animationId?: AnimationId;
}

export type PokePreset = 'none' | 'belly' | 'chest' | 'glute' | 'thigh';

export type FatSolverMode = 'xpbd' | 'legacy' | 'nedo';

/**
 * Runtime status of the optional NeDO WebGPU fat-cage solver.
 * `mode` describes the live solve path; the user's persisted selection lives in FatSolverMode.
 */
export interface NedoUiStatus {
  /** off = not selected; starting = loading WebGPU runtime/weights; active = NeDO drives the fat cage; fallback = XPBD drives the skin after a failure. */
  mode: 'off' | 'starting' | 'active' | 'fallback';
  /** WebGPU hardware capability of the current runtime (false disables the NeDO option). */
  supported: boolean;
  /** Machine-readable gating reason when unsupported: no-navigator-gpu | no-adapter | software-adapter | probe-failed. */
  reason?: string;
  /** Human-readable adapter identity (vendor / architecture) used for WebGPU. */
  adapterLabel?: string;
  /** Effective GNN precision chosen by the solver. */
  precision?: 'fp32' | 'f16';
  /** Last runtime failure or fallback reason (never rewrites the user's selection). */
  lastError?: string;
  /** Cold-start cost of the WebGPU world + fat cage body in ms. */
  createMs?: number;
  /** Rolling per-frame NeDO stage CPU cost in ms while active. */
  avgFrameMs?: number;
  /** Last NeDO stage CPU cost in ms. */
  lastStepMs?: number;
  /** Substeps executed in the last rendered frame. */
  substeps?: number;
  /** True once at least one GPU position readback snapshot has been applied. */
  readbackReady?: boolean;
  /** Max |voxel displacement| written to the CPU skin/fat buffers last frame (meters). */
  maxDispM?: number;
  /** Latest diagnostics (throttled). */
  nanDetected?: boolean;
  invertedTetCount?: number;
  maxSpeed?: number;
  /** Static cage topology summary for diagnostics. */
  cageVertices?: number;
  cageTets?: number;
  pinnedVertices?: number;
}

export interface FatPhysicsSettings {
  /** Softness / compliance scale (0.2 .. 2.2) */
  softness: number;
  /** Viscoelastic damping ratio (0.05 .. 1.6; lower values allow more rebound) */
  damping: number;
  /** XPBD tissue connectivity strength for stretch, shear and volume constraints (0.0 .. 1.0) */
  coupling: number;
  /** Fascial tract stiffness bias multiplier applied over aponeurotic bands (0.0 .. 1.2) */
  fasciaStiffness: number;
  /** Horizontal (X/Z) inertial drive multiplier (default 1.25; previous 1.65) */
  inertiaXZ?: number;
  /** Vertical (Y) inertial bounce multiplier (default 1.65; previous 2.15) */
  inertiaY?: number;
  /** Soft hyperbolic cap on horizontal anchor acceleration in m/s² (default 20; previous 24) */
  accelLimitXZ?: number;
  /** Soft hyperbolic cap on vertical anchor acceleration in m/s² (default 30; previous 36) */
  accelLimitY?: number;
  /** Damping multiplier applied while running (default 0.72; previous 0.62) */
  runDamping?: number;
  /** How coupling shifts anchor spring frequency: omega *= 1 + k * coupling (default +0.14; previous -0.22) */
  couplingStiff?: number;
  /** Scale applied to dermal skin-to-fat pull force (default 1.0; previous ~2.1) */
  skinPullScale?: number;
  /** Extra inertial gain in thick outer adipose layers (default 1.25; previous 1.45) */
  depthSwing?: number;
  /** Anchor spring drop-off in thick outer adipose layers (default 0.34; previous 0.42) */
  depthAnchorDrop?: number;
  /** Hard outer swing displacement cap in meters (default 0.088; previous 0.150) */
  maxSwingCap?: number;
  /** Soft-knee tether onset fraction of local cap (default 0.75; 1.0 = hard clamp only) */
  tetherKnee?: number;
  /** Fraction by which Tissue Coupling trims the outer swing cap (default 0.24; previous 0.0) */
  couplingCapDrop?: number;
}

/**
 * User-tunable NeDO fat-cage solver parameters. These map 1:1 onto live-updatable
 * NeDO fields (SoftBody material and anchor spring handles) and are applied without
 * rebuilding the WebGPU World or the tet body.
 */
export interface NedoPhysicsSettings {
  /** Adipose tet-cage Young's modulus in kPa (5 .. 30; default 20 kPa). */
  stiffnessKPa: number;
  /** Velocity damping rate in 1/s (0 .. 2; default 0.45). */
  dampingRate: number;
  /** Poisson's ratio (0.20 .. 0.46; default 0.44; higher = less compressible). */
  poissonRatio: number;
  /**
   * Base anchor-spring angular frequency in rad/s (10 .. 90; default 36) at tNorm 0.2; shallow
   * fat is tightened and deep outer fat loosened automatically per cage vertex.
   */
  tetherOmega: number;
  /** Anchor spring damping ratio ζ (0 .. 0.4; default 0.18). */
  tetherZeta: number;
  /** Readback displacement clamp in meters for the thickest fat (0.02 .. 0.15; default 0.10); thin fat is clamped to a smaller fraction. */
  maxDisplacementM: number;
}

export interface PokeSettings {
  preset: PokePreset;
  /** Indentation depth/force in meters (0.02 .. 0.085) */
  force: number;
}

export interface BodyWeightBreakdown {
  bodyFat: number;
  muscleMass: number;
  muscleVolumeM3: number;
  fatVolumeM3: number;
  boneVolumeM3: number;
  muscleMassKg: number;
  fatMassKg: number;
  boneMassKg: number;
  totalBodyWeightKg: number;
}

