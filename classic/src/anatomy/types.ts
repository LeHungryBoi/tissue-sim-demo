export type Vec3 = [number, number, number];

export type EditMode = 'preview' | 'armature' | 'muscle' | 'skin' | 'paint';

export type WheelTarget = 'depth' | 'radius' | 'falloff' | 'stiffness' | 'strength';

export type BrushPolarity = 'paint' | 'reset' | 'smooth';

export type CameraPreset = 'threeQuarter' | 'front' | 'right' | 'top';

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
  /** Bone id this muscle primarily rides with during animation */
  boneId: string;
  stations: MuscleStation[];
}

export interface SkinRing {
  id: string;
  label: string;
  center: Vec3;
  axis: Vec3;
  frontRef: Vec3;
  radii: [number, number, number, number];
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
}

export type PokePreset = 'none' | 'belly' | 'chest' | 'glute' | 'thigh';

export interface FatPhysicsSettings {
  /** Softness / compliance scale (0.2 .. 2.0) */
  softness: number;
  /** Viscoelastic damping ratio (0.05 .. 1.6; lower values allow more rebound) */
  damping: number;
  /** Neighbor voxel push/pull coupling (0.0 .. 1.0) */
  coupling: number;
  /** Incompressible lateral bulge against muscle wall (0.0 .. 1.0) */
  bulge: number;
}

export interface PokeSettings {
  preset: PokePreset;
  /** Indentation depth/force in meters (0.02 .. 0.085) */
  force: number;
}

