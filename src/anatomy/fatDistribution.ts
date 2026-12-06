/*
 * Purpose: Declarative anatomical subcutaneous fat pad depots, fascial adhesion creases,
 *          and fast compiled SDF evaluators used by generative skin surface extraction.
 * Inputs: SkeletonJoint[], bodyFat (0..2), optional FatPadDef[] / AdhesionLineDef[] overrides.
 * Outputs: CompiledFatField, DEFAULT_FAT_PADS, DEFAULT_ADHESION_LINES, and preview wireframe lines.
 * To tune body fat shape, edit DEFAULT_FAT_PADS / DEFAULT_ADHESION_LINES in this file.
 */
import { inferLimbPoseRotationsZ } from './bindPose';
import { clamp, smoothMin } from './math';
import { getJointMap, inferSkeletonFrameFromJoints, mapBodyFatToFactor } from './skeleton';
import type { SkeletonJoint, Vec3 } from './types';

export type BodyCompartment = 'torso' | 'armL' | 'armR' | 'legL' | 'legR';
export type ScaleMode = 'torso' | 'pelvis' | 'limb' | 'none';

export interface FatPadDef {
  id: string;
  label: string;
  compartment: BodyCompartment;
  /** Primary anatomical anchor joint id in SkeletonJoint[] */
  anchorJoint: string;
  /** Optional second joint id to interpolate along a bone axis */
  anchorJointB?: string;
  /** Interpolation factor [0..1] from anchorJoint toward anchorJointB */
  anchorT?: number;
  /** Local world-oriented offset (m) from the resolved anchor at baseline skeleton scale */
  offset: Vec3;
  /** How the offset and horizontal radii scale with live skeleton ribcage/pelvis proportions */
  scaleMode: ScaleMode;
  /** Half-extents [rx, ry, rz] (m) at default baseline bodyFat = 0.10 */
  radii: Vec3;
  /** Additional half-extents [rx, ry, rz] (m) added per unit of fatExtra (bodyFat > 0.10) */
  growthRadii: Vec3;
  /** Multiplier on baseline radii when bodyFat = 0.0 (Z-Anatomy ultra-lean) */
  leanScale?: number;
  /** Superellipsoid exponent (2.0 = ellipsoid, >2 = fuller/rounder cushion, <2 = softer peak) */
  roundness?: number;
  /** Positive = narrower on top & fuller at bottom (e.g., round belly, teardrop glute) */
  taperY?: number;
  /** Downward gravity sag (m) per unit of fatExtra */
  droopY?: number;
  /** Forward/outward shift (m) per unit of fatExtra (e.g., belly protruding forward) */
  growthOffset?: Vec3;
  /** Euler tilt in radians [rx, ry, rz] */
  tilt?: Vec3;
  /** Base smoothMin blend radius (m) merging this pad into its compartment */
  blendK: number;
  /** Extra blendK (m) added per unit of fatExtra */
  growthBlendK?: number;
}

export interface AdhesionAnchorPoint {
  joint: string;
  jointB?: string;
  t?: number;
  offset: Vec3;
  scaleMode: ScaleMode;
}

export interface AdhesionLineDef {
  id: string;
  label: string;
  compartment: BodyCompartment | 'all';
  points: AdhesionAnchorPoint[];
  /** Influence radius (m) around the polyline */
  radius: number;
  /** Baseline inward groove depth (m) at bodyFat = 0.10 */
  depth: number;
  /** Additional groove depth (m) per unit of fatExtra */
  growthDepth?: number;
  /** Optional outward reference direction; crease only applies on facing side */
  normalBias?: Vec3;
}

function mirrorCompartment(c: BodyCompartment): BodyCompartment {
  if (c === 'armL') return 'armR';
  if (c === 'armR') return 'armL';
  if (c === 'legL') return 'legR';
  if (c === 'legR') return 'legL';
  return 'torso';
}

function mirrorJointId(id: string): string {
  if (id.endsWith('L')) return `${id.slice(0, -1)}R`;
  if (id.endsWith('R')) return `${id.slice(0, -1)}L`;
  return id;
}

function bilateralPad(leftPad: FatPadDef): [FatPadDef, FatPadDef] {
  const rightId = leftPad.id.endsWith('_L') ? `${leftPad.id.slice(0, -2)}_R` : `${leftPad.id}_R`;
  const rightPad: FatPadDef = {
    ...leftPad,
    id: rightId,
    label: leftPad.label.replace(/^Left /, 'Right '),
    compartment: mirrorCompartment(leftPad.compartment),
    anchorJoint: mirrorJointId(leftPad.anchorJoint),
    ...(leftPad.anchorJointB ? { anchorJointB: mirrorJointId(leftPad.anchorJointB) } : {}),
    offset: [-leftPad.offset[0], leftPad.offset[1], leftPad.offset[2]],
    ...(leftPad.growthOffset
      ? { growthOffset: [-leftPad.growthOffset[0], leftPad.growthOffset[1], leftPad.growthOffset[2]] }
      : {}),
    ...(leftPad.tilt ? { tilt: [leftPad.tilt[0], -leftPad.tilt[1], -leftPad.tilt[2]] } : {}),
  };
  return [leftPad, rightPad];
}

function bilateralAdhesion(leftLine: AdhesionLineDef): [AdhesionLineDef, AdhesionLineDef] {
  const rightId = leftLine.id.endsWith('_L') ? `${leftLine.id.slice(0, -2)}_R` : `${leftLine.id}_R`;
  const rightLine: AdhesionLineDef = {
    ...leftLine,
    id: rightId,
    label: leftLine.label.replace(/^Left /, 'Right '),
    compartment: leftLine.compartment === 'all' ? 'all' : mirrorCompartment(leftLine.compartment),
    points: leftLine.points.map((pt) => ({
      ...pt,
      joint: mirrorJointId(pt.joint),
      ...(pt.jointB ? { jointB: mirrorJointId(pt.jointB) } : {}),
      offset: [-pt.offset[0], pt.offset[1], pt.offset[2]],
    })),
    ...(leftLine.normalBias
      ? { normalBias: [-leftLine.normalBias[0], leftLine.normalBias[1], leftLine.normalBias[2]] }
      : {}),
  };
  return [leftLine, rightLine];
}

/**
 * Canonical anatomical subcutaneous adipose depots.
 * Adjust body fat silhouette exclusively by tuning entries in this table.
 */
export const DEFAULT_FAT_PADS: readonly FatPadDef[] = [
  // --- Anterior Abdomen & Pelvis (Central) ---
  {
    id: 'fat_abdomen_infraumbilical',
    label: 'Lower Abdomen (Infra-umbilical Pad)',
    compartment: 'torso',
    anchorJoint: 'pelvis',
    anchorJointB: 'lumbar',
    anchorT: 0.45,
    offset: [0, -0.004, 0.082],
    growthOffset: [0, -0.004, 0.054],
    scaleMode: 'pelvis',
    radii: [0.104, 0.082, 0.036],
    growthRadii: [0.056, 0.048, 0.072],
    leanScale: 0.50,
    roundness: 2.25,
    taperY: 0.22,
    droopY: 0.028,
    blendK: 0.052,
    growthBlendK: 0.026,
  },
  {
    id: 'fat_abdomen_supraumbilical',
    label: 'Upper Abdomen (Supra-umbilical Pad)',
    compartment: 'torso',
    anchorJoint: 'lumbar',
    offset: [0, 0.058, 0.078],
    growthOffset: [0, 0, 0.048],
    scaleMode: 'torso',
    radii: [0.104, 0.078, 0.034],
    growthRadii: [0.052, 0.044, 0.062],
    leanScale: 0.48,
    roundness: 2.15,
    taperY: 0.16,
    droopY: 0.014,
    blendK: 0.056,
    growthBlendK: 0.024,
  },
  {
    id: 'fat_mons_pubis',
    label: 'Mons Pubis & Pelvic Floor Fill',
    compartment: 'torso',
    anchorJoint: 'pelvis',
    offset: [0, -0.068, 0.064],
    growthOffset: [0, -0.008, 0.018],
    scaleMode: 'pelvis',
    radii: [0.058, 0.046, 0.052],
    growthRadii: [0.018, 0.012, 0.024],
    leanScale: 0.84,
    roundness: 2.1,
    blendK: 0.032,
    growthBlendK: 0.010,
  },
  {
    id: 'fat_perineum_saddle',
    label: 'Perineal Soft-Tissue Bridge',
    compartment: 'torso',
    anchorJoint: 'pelvis',
    offset: [0, -0.088, 0.028],
    scaleMode: 'pelvis',
    radii: [0.046, 0.032, 0.052],
    growthRadii: [0.008, 0.006, 0.010],
    leanScale: 0.92,
    blendK: 0.028,
  },

  // --- Lateral Waist / Flanks (Supra-iliac / Love Handles) ---
  ...bilateralPad({
    id: 'fat_flank_L',
    label: 'Left Flank (Supra-iliac Pad)',
    compartment: 'torso',
    anchorJoint: 'pelvis',
    anchorJointB: 'lumbar',
    anchorT: 0.65,
    offset: [0.118, -0.006, 0.020],
    growthOffset: [0.028, -0.004, 0.004],
    scaleMode: 'pelvis',
    radii: [0.040, 0.068, 0.068],
    growthRadii: [0.046, 0.034, 0.040],
    leanScale: 0.48,
    roundness: 2.15,
    taperY: 0.18,
    droopY: 0.020,
    tilt: [0, 0.15, -0.10],
    blendK: 0.048,
    growthBlendK: 0.022,
  }),

  // --- Anterior Thorax / Pectoral ---
  ...bilateralPad({
    id: 'fat_pectoral_L',
    label: 'Left Pectoral Fat Pad',
    compartment: 'torso',
    anchorJoint: 'thorax',
    offset: [0.074, -0.024, 0.128],
    growthOffset: [0.012, -0.008, 0.024],
    scaleMode: 'torso',
    radii: [0.066, 0.056, 0.032],
    growthRadii: [0.024, 0.022, 0.034],
    leanScale: 0.45,
    roundness: 2.2,
    taperY: 0.25,
    droopY: 0.024,
    tilt: [0.10, 0.24, 0],
    blendK: 0.038,
    growthBlendK: 0.018,
  }),

  // --- Posterior Torso (Lumbar & Scapular) ---
  ...bilateralPad({
    id: 'fat_lumbar_L',
    label: 'Left Lumbar Back Pad',
    compartment: 'torso',
    anchorJoint: 'lumbar',
    offset: [0.066, -0.020, -0.032],
    growthOffset: [0.016, 0, -0.016],
    scaleMode: 'torso',
    radii: [0.064, 0.074, 0.036],
    growthRadii: [0.026, 0.022, 0.026],
    leanScale: 0.56,
    roundness: 2.05,
    blendK: 0.044,
    growthBlendK: 0.016,
  }),
  ...bilateralPad({
    id: 'fat_scapular_L',
    label: 'Left Upper Back (Scapular Pad)',
    compartment: 'torso',
    anchorJoint: 'thorax',
    offset: [0.084, 0.018, -0.036],
    growthOffset: [0.016, 0, -0.016],
    scaleMode: 'torso',
    radii: [0.074, 0.072, 0.032],
    growthRadii: [0.024, 0.022, 0.024],
    leanScale: 0.55,
    blendK: 0.044,
    growthBlendK: 0.016,
  }),

  // --- Gluteal & Lateral Hip ---
  ...bilateralPad({
    id: 'fat_gluteal_L',
    label: 'Left Gluteal Fat Pad',
    compartment: 'torso',
    anchorJoint: 'pelvis',
    offset: [0.072, -0.048, -0.022],
    growthOffset: [0.014, -0.008, -0.016],
    scaleMode: 'pelvis',
    radii: [0.076, 0.092, 0.046],
    growthRadii: [0.028, 0.028, 0.030],
    leanScale: 0.68,
    roundness: 2.15,
    taperY: 0.24,
    droopY: 0.018,
    tilt: [-0.10, -0.18, 0.06],
    blendK: 0.056,
    growthBlendK: 0.024,
  }),
  ...bilateralPad({
    id: 'fat_trochanteric_L',
    label: 'Left Trochanteric (Outer Hip) Pad',
    compartment: 'legL',
    anchorJoint: 'hipL',
    offset: [0.030, -0.014, -0.012],
    growthOffset: [0.020, -0.006, -0.004],
    scaleMode: 'limb',
    radii: [0.034, 0.092, 0.058],
    growthRadii: [0.028, 0.026, 0.026],
    leanScale: 0.50,
    roundness: 2.05,
    taperY: 0.14,
    droopY: 0.012,
    blendK: 0.052,
    growthBlendK: 0.018,
  }),

  // --- Thighs & Calves ---
  ...bilateralPad({
    id: 'fat_thigh_anterior_L',
    label: 'Left Anterior Thigh Pad',
    compartment: 'legL',
    anchorJoint: 'hipL',
    anchorJointB: 'kneeL',
    anchorT: 0.36,
    offset: [0.006, 0, 0.038],
    growthOffset: [0.002, 0, 0.016],
    scaleMode: 'limb',
    radii: [0.064, 0.145, 0.046],
    growthRadii: [0.024, 0.018, 0.028],
    leanScale: 0.58,
    taperY: -0.22,
    blendK: 0.038,
    growthBlendK: 0.014,
  }),
  ...bilateralPad({
    id: 'fat_thigh_posterior_L',
    label: 'Left Posterior Thigh Pad',
    compartment: 'legL',
    anchorJoint: 'hipL',
    anchorJointB: 'kneeL',
    anchorT: 0.34,
    offset: [0.002, 0, -0.038],
    growthOffset: [0.002, 0, -0.018],
    scaleMode: 'limb',
    radii: [0.064, 0.142, 0.046],
    growthRadii: [0.024, 0.018, 0.028],
    leanScale: 0.58,
    taperY: -0.22,
    blendK: 0.036,
    growthBlendK: 0.014,
  }),
  ...bilateralPad({
    id: 'fat_thigh_medial_L',
    label: 'Left Medial Thigh Pad',
    compartment: 'legL',
    anchorJoint: 'hipL',
    anchorJointB: 'kneeL',
    anchorT: 0.24,
    offset: [-0.034, 0.012, -0.002],
    growthOffset: [-0.008, -0.006, 0],
    scaleMode: 'limb',
    radii: [0.036, 0.095, 0.056],
    growthRadii: [0.020, 0.024, 0.022],
    leanScale: 0.56,
    taperY: -0.26,
    blendK: 0.034,
    growthBlendK: 0.012,
  }),
  ...bilateralPad({
    id: 'fat_calf_posterior_L',
    label: 'Left Posterior Calf Pad',
    compartment: 'legL',
    anchorJoint: 'kneeL',
    anchorJointB: 'ankleCutL',
    anchorT: 0.34,
    offset: [0, 0, -0.024],
    growthOffset: [0, 0, -0.008],
    scaleMode: 'limb',
    radii: [0.044, 0.105, 0.038],
    growthRadii: [0.016, 0.016, 0.018],
    leanScale: 0.58,
    taperY: -0.24,
    blendK: 0.030,
    growthBlendK: 0.010,
  }),

  // --- Shoulder & Upper Arms ---
  ...bilateralPad({
    id: 'fat_deltoid_L',
    label: 'Left Lateral Deltoid Cap',
    compartment: 'armL',
    anchorJoint: 'shoulderL',
    offset: [0.016, -0.018, -0.002],
    growthOffset: [0.010, -0.004, 0],
    scaleMode: 'limb',
    radii: [0.033, 0.056, 0.041],
    growthRadii: [0.016, 0.014, 0.018],
    leanScale: 0.56,
    blendK: 0.036,
    growthBlendK: 0.014,
  }),
  ...bilateralPad({
    id: 'fat_triceps_L',
    label: 'Left Posterior Upper Arm (Triceps Pad)',
    compartment: 'armL',
    anchorJoint: 'shoulderL',
    anchorJointB: 'elbowL',
    anchorT: 0.45,
    offset: [0.006, 0, -0.020],
    growthOffset: [0.006, -0.006, -0.012],
    scaleMode: 'limb',
    radii: [0.038, 0.095, 0.036],
    growthRadii: [0.020, 0.016, 0.024],
    leanScale: 0.56,
    droopY: 0.008,
    blendK: 0.030,
    growthBlendK: 0.012,
  }),
];

/**
 * Fascial zones of adherence where superficial fascia pins skin closer to deep fascia,
 * creating natural anatomical creases (clamped against muscle clearance at evaluation time).
 */
export const DEFAULT_ADHESION_LINES: readonly AdhesionLineDef[] = [
  {
    id: 'adhesion_linea_alba',
    label: 'Linea Alba (Anterior Midline)',
    compartment: 'torso',
    points: [
      { joint: 'thorax', offset: [0, -0.04, 0.165], scaleMode: 'torso' },
      { joint: 'lumbar', offset: [0, 0.02, 0.125], scaleMode: 'torso' },
      { joint: 'pelvis', offset: [0, 0.01, 0.145], scaleMode: 'pelvis' },
    ],
    radius: 0.036,
    depth: 0.0045,
    growthDepth: 0.003,
    normalBias: [0, 0, 1],
  },
  {
    id: 'adhesion_spinal_furrow',
    label: 'Midline Spinal & Intergluteal Furrow',
    compartment: 'torso',
    points: [
      { joint: 'neckBase', offset: [0, -0.04, -0.052], scaleMode: 'torso' },
      { joint: 'thorax', offset: [0, -0.02, -0.048], scaleMode: 'torso' },
      { joint: 'lumbar', offset: [0, 0.0, -0.056], scaleMode: 'torso' },
      { joint: 'pelvis', offset: [0, -0.01, -0.058], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0, -0.095, -0.068], scaleMode: 'pelvis' },
    ],
    radius: 0.038,
    depth: 0.010,
    growthDepth: 0.010,
    normalBias: [0, 0, -1],
  },
  ...bilateralAdhesion({
    id: 'adhesion_inguinal_L',
    label: 'Left Inguinal (Groin) Crease',
    compartment: 'all',
    points: [
      { joint: 'pelvis', offset: [0.118, 0.026, 0.115], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0.068, -0.030, 0.122], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0.024, -0.078, 0.115], scaleMode: 'pelvis' },
    ],
    radius: 0.028,
    depth: 0.0055,
    growthDepth: 0.005,
    normalBias: [0, -0.25, 1],
  }),
  ...bilateralAdhesion({
    id: 'adhesion_infragluteal_L',
    label: 'Left Infragluteal Fold',
    compartment: 'all',
    points: [
      { joint: 'pelvis', offset: [0.020, -0.124, -0.038], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0.084, -0.132, -0.048], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0.126, -0.114, -0.020], scaleMode: 'pelvis' },
    ],
    radius: 0.028,
    depth: 0.0042,
    growthDepth: 0.0048,
    normalBias: [0, -0.35, -1],
  }),
  ...bilateralAdhesion({
    id: 'adhesion_infrapectoral_L',
    label: 'Left Infrapectoral Crease',
    compartment: 'torso',
    points: [
      { joint: 'thorax', offset: [0.030, -0.072, 0.165], scaleMode: 'torso' },
      { joint: 'thorax', offset: [0.102, -0.078, 0.155], scaleMode: 'torso' },
      { joint: 'thorax', offset: [0.148, -0.048, 0.115], scaleMode: 'torso' },
    ],
    radius: 0.026,
    depth: 0.004,
    growthDepth: 0.0055,
    normalBias: [0, -0.3, 1],
  }),
];

export interface CompiledFatPad {
  id: string;
  compartment: BodyCompartment;
  center: Vec3;
  radii: Vec3;
  roundness: number;
  taperY: number;
  hasTilt: boolean;
  /** Inverse Euler rotation matrix rows (world -> pad local) */
  r00: number; r01: number; r02: number;
  r10: number; r11: number; r12: number;
  r20: number; r21: number; r22: number;
  blendK: number;
  min: Vec3;
  max: Vec3;
}

export interface CompiledAdhesionSegment {
  ax: number; ay: number; az: number;
  bx: number; by: number; bz: number;
  abx: number; aby: number; abz: number;
  invLenSq: number;
}

export interface CompiledAdhesionLine {
  id: string;
  compartment: BodyCompartment | 'all';
  segments: CompiledAdhesionSegment[];
  radius: number;
  depth: number;
  hasBias: boolean;
  biasX: number; biasY: number; biasZ: number;
  min: Vec3;
  max: Vec3;
}

export interface CompiledFatField {
  bodyFat: number;
  fatFactor: number;
  fatExtra: number;
  padsByCompartment: Record<BodyCompartment, CompiledFatPad[]>;
  allPads: CompiledFatPad[];
  adhesions: CompiledAdhesionLine[];
  min: Vec3;
  max: Vec3;
}

function resolveAnchor(
  jMap: Map<string, SkeletonJoint>,
  jointA: string,
  jointB?: string,
  t = 0,
): Vec3 {
  const a = jMap.get(jointA)?.position;
  if (!a) return [0, 1.0, 0];
  if (!jointB || t <= 0) return [a[0], a[1], a[2]];
  const b = jMap.get(jointB)?.position;
  if (!b) return [a[0], a[1], a[2]];
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function buildInvEulerMatrix(tilt?: Vec3) {
  if (!tilt || (tilt[0] === 0 && tilt[1] === 0 && tilt[2] === 0)) {
    return {
      hasTilt: false,
      r00: 1, r01: 0, r02: 0,
      r10: 0, r11: 1, r12: 0,
      r20: 0, r21: 0, r22: 1,
    };
  }
  const cx = Math.cos(-tilt[0]), sx = Math.sin(-tilt[0]);
  const cy = Math.cos(-tilt[1]), sy = Math.sin(-tilt[1]);
  const cz = Math.cos(-tilt[2]), sz = Math.sin(-tilt[2]);
  // Apply -Z, then -Y, then -X (matching osteologySdf.ts convention)
  return {
    hasTilt: true,
    r00: cy * cz,
    r01: -cy * sz,
    r02: sy,
    r10: cx * sz + sx * sy * cz,
    r11: cx * cz - sx * sy * sz,
    r12: -sx * cy,
    r20: sx * sz - cx * sy * cz,
    r21: sx * cz + cx * sy * sz,
    r22: cx * cy,
  };
}

export function compileFatField(
  joints: SkeletonJoint[],
  bodyFat: number,
  padDefs: readonly FatPadDef[] = DEFAULT_FAT_PADS,
  adhesionDefs: readonly AdhesionLineDef[] = DEFAULT_ADHESION_LINES,
): CompiledFatField {
  const bf = clamp(bodyFat, 0, 2.0);
  const fatFactor = mapBodyFatToFactor(bf);
  const fatExtra = Math.max(0, fatFactor - 1.0);
  const leanT = bf < 0.10 ? bf / 0.10 : 1.0;

  const jMap = getJointMap(joints);
  const sf = inferSkeletonFrameFromJoints(joints);
  const limbRot = inferLimbPoseRotationsZ(joints);

  const scaleXZ = (mode: ScaleMode): [number, number] => {
    if (mode === 'torso') return [sf.ribScaleX, sf.ribScaleZ];
    if (mode === 'pelvis') return [sf.pelvisScaleX, sf.pelvisScaleZ];
    if (mode === 'limb') {
      const s = 0.5 + 0.5 * sf.boneRadiusScale;
      return [s, s];
    }
    return [1, 1];
  };

  const padsByCompartment: Record<BodyCompartment, CompiledFatPad[]> = {
    torso: [],
    armL: [],
    armR: [],
    legL: [],
    legR: [],
  };
  const allPads: CompiledFatPad[] = [];
  const fMin: Vec3 = [Infinity, Infinity, Infinity];
  const fMax: Vec3 = [-Infinity, -Infinity, -Infinity];

  for (let i = 0; i < padDefs.length; i++) {
    const def = padDefs[i];
    const anchor = resolveAnchor(jMap, def.anchorJoint, def.anchorJointB, def.anchorT ?? 0);
    const [sx, sz] = scaleXZ(def.scaleMode);
    const leanMult = def.leanScale !== undefined
      ? def.leanScale + (1.0 - def.leanScale) * leanT
      : 0.55 + 0.45 * leanT;

    const gx = def.growthOffset ? def.growthOffset[0] * fatExtra : 0;
    const gy = (def.growthOffset ? def.growthOffset[1] * fatExtra : 0) - (def.droopY ?? 0) * fatExtra;
    const gz = def.growthOffset ? def.growthOffset[2] * fatExtra : 0;

    let ox = def.offset[0] * sx + gx;
    let oy = def.offset[1] + gy;
    const oz = def.offset[2] * sz + gz;

    const rotZ = def.compartment === 'torso' ? 0 : limbRot[def.compartment];
    if (Math.abs(rotZ) > 1e-6) {
      const cz = Math.cos(rotZ);
      const szRot = Math.sin(rotZ);
      const rxOff = ox * cz - oy * szRot;
      const ryOff = ox * szRot + oy * cz;
      ox = rxOff;
      oy = ryOff;
    }

    const center: Vec3 = [
      anchor[0] + ox,
      anchor[1] + oy,
      anchor[2] + oz,
    ];
    const rx = Math.max(0.008, def.radii[0] * leanMult * sx + def.growthRadii[0] * fatExtra);
    const ry = Math.max(0.008, def.radii[1] * leanMult + def.growthRadii[1] * fatExtra);
    const rz = Math.max(0.008, def.radii[2] * leanMult * sz + def.growthRadii[2] * fatExtra);
    const blendK = def.blendK + (def.growthBlendK ?? 0) * fatExtra;
    const taperY = def.taperY ?? 0;
    const boundR = Math.max(rx, ry, rz) * (1 + Math.abs(taperY) * 0.35) + blendK + 0.08;

    const min: Vec3 = [center[0] - boundR, center[1] - boundR, center[2] - boundR];
    const max: Vec3 = [center[0] + boundR, center[1] + boundR, center[2] + boundR];
    for (let k = 0; k < 3; k++) {
      if (min[k] < fMin[k]) fMin[k] = min[k];
      if (max[k] > fMax[k]) fMax[k] = max[k];
    }

    const effectiveTilt: Vec3 | undefined = Math.abs(rotZ) > 1e-6
      ? [def.tilt?.[0] ?? 0, def.tilt?.[1] ?? 0, (def.tilt?.[2] ?? 0) + rotZ]
      : def.tilt;
    const rot = buildInvEulerMatrix(effectiveTilt);
    const compiled: CompiledFatPad = {
      id: def.id,
      compartment: def.compartment,
      center,
      radii: [rx, ry, rz],
      roundness: def.roundness ?? 2.0,
      taperY,
      ...rot,
      blendK,
      min,
      max,
    };
    padsByCompartment[def.compartment].push(compiled);
    allPads.push(compiled);
  }

  const adhesions: CompiledAdhesionLine[] = [];
  for (let i = 0; i < adhesionDefs.length; i++) {
    const def = adhesionDefs[i];
    if (def.points.length < 2) continue;
    const worldPts: Vec3[] = def.points.map((pt) => {
      const a = resolveAnchor(jMap, pt.joint, pt.jointB, pt.t ?? 0);
      const [sx, sz] = scaleXZ(pt.scaleMode);
      return [a[0] + pt.offset[0] * sx, a[1] + pt.offset[1], a[2] + pt.offset[2] * sz];
    });
    const segments: CompiledAdhesionSegment[] = [];
    const lMin: Vec3 = [Infinity, Infinity, Infinity];
    const lMax: Vec3 = [-Infinity, -Infinity, -Infinity];
    const padR = def.radius + 0.04;
    for (let j = 0; j < worldPts.length; j++) {
      const wp = worldPts[j];
      for (let k = 0; k < 3; k++) {
        if (wp[k] - padR < lMin[k]) lMin[k] = wp[k] - padR;
        if (wp[k] + padR > lMax[k]) lMax[k] = wp[k] + padR;
      }
      if (j < worldPts.length - 1) {
        const na = worldPts[j];
        const nb = worldPts[j + 1];
        const abx = nb[0] - na[0];
        const aby = nb[1] - na[1];
        const abz = nb[2] - na[2];
        const lenSq = abx * abx + aby * aby + abz * abz;
        segments.push({
          ax: na[0], ay: na[1], az: na[2],
          bx: nb[0], by: nb[1], bz: nb[2],
          abx, aby, abz,
          invLenSq: lenSq > 1e-10 ? 1 / lenSq : 0,
        });
      }
    }
    const bias = def.normalBias;
    const bLen = bias ? Math.hypot(bias[0], bias[1], bias[2]) || 1 : 1;
    const depth = (def.depth * (0.45 + 0.55 * leanT)) + (def.growthDepth ?? 0) * Math.min(fatExtra, 1.8);
    adhesions.push({
      id: def.id,
      compartment: def.compartment,
      segments,
      radius: def.radius + Math.min(fatExtra, 1.5) * 0.008,
      depth,
      hasBias: Boolean(bias),
      biasX: bias ? bias[0] / bLen : 0,
      biasY: bias ? bias[1] / bLen : 0,
      biasZ: bias ? bias[2] / bLen : 0,
      min: lMin,
      max: lMax,
    });
  }

  return {
    bodyFat: bf,
    fatFactor,
    fatExtra,
    padsByCompartment,
    allPads,
    adhesions,
    min: fMin,
    max: fMax,
  };
}

/** Evaluates signed distance to a single tapered superellipsoid fat pad. */
export function evalCompiledFatPadSDF(px: number, py: number, pz: number, pad: CompiledFatPad): number {
  const ox = px - pad.center[0];
  const oy = py - pad.center[1];
  const oz = pz - pad.center[2];

  let dx = ox, dy = oy, dz = oz;
  if (pad.hasTilt) {
    dx = pad.r00 * ox + pad.r01 * oy + pad.r02 * oz;
    dy = pad.r10 * ox + pad.r11 * oy + pad.r12 * oz;
    dz = pad.r20 * ox + pad.r21 * oy + pad.r22 * oz;
  }

  const ry = pad.radii[1];
  let scaleXZ = 1.0;
  if (pad.taperY !== 0) {
    const yn = clamp(dy / ry, -1, 1);
    scaleXZ = Math.max(0.45, 1.0 - pad.taperY * yn * 0.5);
  }
  const rx = pad.radii[0] * scaleXZ;
  const rz = pad.radii[2] * scaleXZ;

  const qx = dx / rx;
  const qy = dy / ry;
  const qz = dz / rz;

  if (Math.abs(pad.roundness - 2.0) < 0.02) {
    const k0 = Math.hypot(qx, qy, qz);
    if (k0 < 1e-6) return -Math.min(rx, ry, rz);
    const k1 = Math.hypot(qx / rx, qy / ry, qz / rz);
    return (k0 * (k0 - 1.0)) / Math.max(1e-6, k1);
  }

  const exp = pad.roundness;
  const ax = Math.abs(qx);
  const ay = Math.abs(qy);
  const az = Math.abs(qz);
  const sum = Math.pow(ax, exp) + Math.pow(ay, exp) + Math.pow(az, exp);
  if (sum < 1e-10) return -Math.min(rx, ry, rz);
  const k0 = Math.pow(sum, 1 / exp);
  const em1 = exp - 1;
  const gx = Math.pow(ax, em1) / rx;
  const gy = Math.pow(ay, em1) / ry;
  const gz = Math.pow(az, em1) / rz;
  const k1 = Math.hypot(gx, gy, gz);
  return ((k0 - 1.0) * Math.pow(k0, em1)) / Math.max(1e-6, k1);
}

/** Merges all fat pads for a single body compartment into its core SDF using smoothMin. */
export function applyCompartmentFatPads(
  px: number,
  py: number,
  pz: number,
  dBase: number,
  pads: readonly CompiledFatPad[],
): number {
  let d = dBase;
  for (let i = 0; i < pads.length; i++) {
    const pad = pads[i];
    if (
      px < pad.min[0] || px > pad.max[0] ||
      py < pad.min[1] || py > pad.max[1] ||
      pz < pad.min[2] || pz > pad.max[2]
    ) {
      continue;
    }
    const dp = evalCompiledFatPadSDF(px, py, pz, pad);
    d = smoothMin(d, dp, pad.blendK);
  }
  return d;
}

/** Evaluates combined positive SDF groove depth from fascial adhesion lines at point `p`. */
export function evalAdhesionCreaseDepth(
  px: number,
  py: number,
  pz: number,
  adhesions: readonly CompiledAdhesionLine[],
  compartment?: BodyCompartment,
): number {
  let maxGroove = 0;
  for (let i = 0; i < adhesions.length; i++) {
    const line = adhesions[i];
    if (compartment && line.compartment !== 'all' && line.compartment !== compartment) continue;
    if (
      px < line.min[0] || px > line.max[0] ||
      py < line.min[1] || py > line.max[1] ||
      pz < line.min[2] || pz > line.max[2]
    ) {
      continue;
    }
    let bestDistSq = Infinity;
    const segs = line.segments;
    for (let s = 0; s < segs.length; s++) {
      const seg = segs[s];
      let t = 0;
      if (seg.invLenSq > 0) {
        t = clamp(
          ((px - seg.ax) * seg.abx + (py - seg.ay) * seg.aby + (pz - seg.az) * seg.abz) * seg.invLenSq,
          0,
          1,
        );
      }
      const cx = seg.ax + seg.abx * t;
      const cy = seg.ay + seg.aby * t;
      const cz = seg.az + seg.abz * t;
      const dSq = (px - cx) * (px - cx) + (py - cy) * (py - cy) + (pz - cz) * (pz - cz);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
      }
    }
    const r = line.radius;
    if (bestDistSq >= r * r) continue;

    // Gate anterior/posterior sign cleanly so back creases never indent the front
    if (line.hasBias) {
      if (line.biasZ > 0.4 && pz < -0.02) continue;
      if (line.biasZ < -0.4 && pz > 0.02) continue;
    }

    const u = 1 - Math.sqrt(bestDistSq) / r;
    const w = u * u * (3 - 2 * u);
    const groove = line.depth * w;
    if (groove > maxGroove) maxGroove = groove;
  }
  return maxGroove;
}

/**
 * Generates clean 3D wireframe contour rings for each parametric fat pad and adhesion polyline
 * (used in Skin edit mode instead of the removed hand-coded quad cage wireframe).
 */
export function buildFatPadPreviewLines(
  joints: SkeletonJoint[],
  bodyFat = 0.10,
  padDefs: readonly FatPadDef[] = DEFAULT_FAT_PADS,
  adhesionDefs: readonly AdhesionLineDef[] = DEFAULT_ADHESION_LINES,
): Float32Array {
  const field = compileFatField(joints, bodyFat, padDefs, adhesionDefs);
  const segs: number[] = [];
  const RING_STEPS = 20;

  const toWorld = (pad: CompiledFatPad, lx: number, ly: number, lz: number): Vec3 => {
    if (!pad.hasTilt) {
      return [pad.center[0] + lx, pad.center[1] + ly, pad.center[2] + lz];
    }
    // Transpose of orthogonal inverse rotation matrix = forward rotation
    return [
      pad.center[0] + pad.r00 * lx + pad.r10 * ly + pad.r20 * lz,
      pad.center[1] + pad.r01 * lx + pad.r11 * ly + pad.r21 * lz,
      pad.center[2] + pad.r02 * lx + pad.r12 * ly + pad.r22 * lz,
    ];
  };

  for (const pad of field.allPads) {
    const [rx, ry, rz] = pad.radii;
    // Emit 3 orthogonal anatomical contour loops (equatorial XZ, sagittal YZ, coronal XY)
    for (let plane = 0; plane < 3; plane++) {
      for (let i = 0; i < RING_STEPS; i++) {
        const a0 = (i / RING_STEPS) * Math.PI * 2;
        const a1 = ((i + 1) / RING_STEPS) * Math.PI * 2;
        const sample = (ang: number): Vec3 => {
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          if (plane === 0) return toWorld(pad, c * rx, 0, s * rz);
          if (plane === 1) return toWorld(pad, 0, c * ry, s * rz);
          return toWorld(pad, c * rx, s * ry, 0);
        };
        const p0 = sample(a0);
        const p1 = sample(a1);
        segs.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
      }
    }
  }

  for (const line of field.adhesions) {
    for (const seg of line.segments) {
      segs.push(seg.ax, seg.ay, seg.az, seg.bx, seg.by, seg.bz);
    }
  }

  return new Float32Array(segs);
}
