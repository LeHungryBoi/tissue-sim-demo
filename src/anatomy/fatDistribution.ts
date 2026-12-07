/*
 * Purpose: Declarative anatomical fascial adhesion creases and fast compiled evaluators
 *          used by generative skin surface extraction and Skin mode guide rendering.
 * Inputs: SkeletonJoint[], bodyFat (0..2), optional AdhesionLineDef[] overrides.
 * Outputs: CompiledFatField, DEFAULT_ADHESION_LINES, evalAdhesionCreaseDepth, buildAdhesionPreviewLines.
 */
import { clamp } from './math';
import { getJointMap, inferSkeletonFrameFromJoints, mapBodyFatToFactor } from './skeleton';
import type { SkeletonJoint, Vec3 } from './types';

export type BodyCompartment = 'torso' | 'armL' | 'armR' | 'legL' | 'legR';
export type ScaleMode = 'torso' | 'pelvis' | 'limb' | 'none';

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
 * Fascial zones of adherence where superficial fascia pins skin closer to deep fascia,
 * creating natural anatomical creases (clamped against muscle clearance at evaluation time).
 */
export const DEFAULT_ADHESION_LINES: readonly AdhesionLineDef[] = [
  {
    id: 'adhesion_linea_alba',
    label: 'Linea Alba (Anterior Midline)',
    compartment: 'torso',
    points: [
      { joint: 'thorax', offset: [0, -0.118, 0.148], scaleMode: 'torso' },
      { joint: 'lumbar', offset: [0, 0.02, 0.125], scaleMode: 'torso' },
      { joint: 'pelvis', offset: [0, 0.01, 0.145], scaleMode: 'pelvis' },
    ],
    radius: 0.040,
    depth: 0.0040,
    growthDepth: 0.0025,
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
      { joint: 'pelvis', offset: [0.118, 0.026, 0.092], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0.068, -0.030, 0.098], scaleMode: 'pelvis' },
      { joint: 'pelvis', offset: [0.024, -0.078, 0.092], scaleMode: 'pelvis' },
    ],
    radius: 0.028,
    depth: 0.0034,
    growthDepth: 0.0042,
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
      { joint: 'thorax', offset: [0.032, -0.070, 0.168], scaleMode: 'torso' },
      { joint: 'thorax', offset: [0.104, -0.084, 0.162], scaleMode: 'torso' },
      { joint: 'thorax', offset: [0.154, -0.058, 0.120], scaleMode: 'torso' },
    ],
    radius: 0.036,
    depth: 0.0032,
    growthDepth: 0.0032,
    normalBias: [0, -0.35, 1],
  }),
];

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

export function compileFatField(
  joints: SkeletonJoint[],
  bodyFat: number,
  adhesionDefs: readonly AdhesionLineDef[] = DEFAULT_ADHESION_LINES,
): CompiledFatField {
  const bf = clamp(bodyFat, 0, 2.0);
  const fatFactor = mapBodyFatToFactor(bf);
  const fatExtra = Math.max(0, fatFactor - 1.0);
  const leanT = bf < 0.10 ? bf / 0.10 : 1.0;

  const jMap = getJointMap(joints);
  const sf = inferSkeletonFrameFromJoints(joints);

  const scaleXZ = (mode: ScaleMode): [number, number] => {
    if (mode === 'torso') return [sf.ribScaleX, sf.ribScaleZ];
    if (mode === 'pelvis') return [sf.pelvisScaleX, sf.pelvisScaleZ];
    if (mode === 'limb') {
      const s = 0.5 + 0.5 * sf.boneRadiusScale;
      return [s, s];
    }
    return [1, 1];
  };

  const fMin: Vec3 = [Infinity, Infinity, Infinity];
  const fMax: Vec3 = [-Infinity, -Infinity, -Infinity];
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
    for (let k = 0; k < 3; k++) {
      if (lMin[k] < fMin[k]) fMin[k] = lMin[k];
      if (lMax[k] > fMax[k]) fMax[k] = lMax[k];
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
    adhesions,
    min: fMin,
    max: fMax,
  };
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

/** Generates 3D polyline segments for fascial adhesion creases (used as Skin mode guides). */
export function buildAdhesionPreviewLines(
  joints: SkeletonJoint[],
  bodyFat = 0.10,
  adhesionDefs: readonly AdhesionLineDef[] = DEFAULT_ADHESION_LINES,
): Float32Array {
  const field = compileFatField(joints, bodyFat, adhesionDefs);
  const segs: number[] = [];
  for (const line of field.adhesions) {
    for (const seg of line.segments) {
      segs.push(seg.ax, seg.ay, seg.az, seg.bx, seg.by, seg.bz);
    }
  }
  return new Float32Array(segs);
}
