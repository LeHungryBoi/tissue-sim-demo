/*
 * Purpose: Visual inspection helpers for parametric subcutaneous fat pad depots and fascial
 *          adhesion creases (color palette, medical legend metadata, bone-anchor resolution,
 *          and exact superellipsoid+taperY solid/contour geometry builders).
 * Inputs: SkeletonJoint[], bodyFat, optional FatPadDef[] / AdhesionLineDef[].
 * Outputs: FatPadDisplayMeshData[], adhesion crease segment buffers, and FAT_PAD_LEGEND_ITEMS.
 */
import {
  compileFatField,
  DEFAULT_ADHESION_LINES,
  DEFAULT_FAT_PADS,
  type AdhesionLineDef,
  type BodyCompartment,
  type CompiledFatPad,
  type FatPadDef,
} from './fatDistribution';
import { clamp } from './math';
import type { SkeletonJoint, Vec3 } from './types';

export interface FatPadLegendItem {
  baseId: string;
  label: string;
  region: 'Torso' | 'Pelvis / Hip' | 'Leg' | 'Arm';
  bilateral: boolean;
  color: number;
  colorHex: string;
}

export interface FatPadDisplayMeshData {
  id: string;
  baseId: string;
  label: string;
  compartment: BodyCompartment;
  boneId: string;
  color: number;
  positions: Float32Array;
  indices: Uint16Array;
}

const PAD_COLOR_MAP: Record<string, number> = {
  fat_abdomen_infraumbilical: 0xf59e0b, // amber
  fat_abdomen_supraumbilical: 0xfacc15, // yellow-gold
  fat_mons_pubis: 0xf472b6,             // pink
  fat_perineum_saddle: 0x94a3b8,        // slate
  fat_flank: 0xfb7185,                  // coral-rose
  fat_pectoral: 0xf87171,               // soft red
  fat_lumbar: 0x38bdf8,                 // sky blue
  fat_scapular: 0x818cf8,               // indigo
  fat_gluteal: 0xe879f9,                // fuchsia
  fat_trochanteric: 0xfb923c,           // orange
  fat_thigh_anterior: 0xa3e635,         // lime
  fat_thigh_posterior: 0x2dd4bf,        // teal
  fat_thigh_medial: 0x22d3ee,           // cyan
  fat_calf_posterior: 0x34d399,         // emerald
  fat_deltoid: 0xa78bfa,                // violet
  fat_triceps: 0xc084fc,                // purple
};

export function getFatPadBaseId(id: string): string {
  return id.endsWith('_L') || id.endsWith('_R') ? id.slice(0, -2) : id;
}

export function getFatPadDisplayColor(id: string): number {
  const baseId = getFatPadBaseId(id);
  return PAD_COLOR_MAP[baseId] ?? 0xfbbf24;
}

function toHexString(color: number): string {
  return `#${color.toString(16).padStart(6, '0')}`;
}

function inferLegendRegion(def: FatPadDef): FatPadLegendItem['region'] {
  if (def.compartment === 'armL' || def.compartment === 'armR') return 'Arm';
  if (def.compartment === 'legL' || def.compartment === 'legR') return 'Leg';
  const base = getFatPadBaseId(def.id);
  if (
    base === 'fat_gluteal' ||
    base === 'fat_trochanteric' ||
    base === 'fat_mons_pubis' ||
    base === 'fat_perineum_saddle'
  ) {
    return 'Pelvis / Hip';
  }
  return 'Torso';
}

/** Deduplicated anatomical legend (bilateral L/R depots merged into one entry). */
export const FAT_PAD_LEGEND_ITEMS: readonly FatPadLegendItem[] = (() => {
  const seen = new Map<string, FatPadLegendItem>();
  for (const def of DEFAULT_FAT_PADS) {
    const baseId = getFatPadBaseId(def.id);
    const bilateral = def.id.endsWith('_L') || def.id.endsWith('_R');
    if (seen.has(baseId)) continue;
    const color = getFatPadDisplayColor(def.id);
    seen.set(baseId, {
      baseId,
      label: def.label.replace(/^(Left|Right) /, ''),
      region: inferLegendRegion(def),
      bilateral,
      color,
      colorHex: toHexString(color),
    });
  }
  return Array.from(seen.values());
})();

/** Resolves the primary SkeletonBone id that drives a fat pad during run-pose animation. */
export function resolveFatPadBoneId(def: FatPadDef): string {
  if (def.compartment === 'armL') {
    return def.anchorJoint === 'elbowL' && def.anchorJointB === 'wristCutL'
      ? 'b_forearmL'
      : 'b_upperArmL';
  }
  if (def.compartment === 'armR') {
    return def.anchorJoint === 'elbowR' && def.anchorJointB === 'wristCutR'
      ? 'b_forearmR'
      : 'b_upperArmR';
  }
  if (def.compartment === 'legL') {
    return def.anchorJoint === 'kneeL' ? 'b_shinL' : 'b_thighL';
  }
  if (def.compartment === 'legR') {
    return def.anchorJoint === 'kneeR' ? 'b_shinR' : 'b_thighR';
  }
  if (def.anchorJoint === 'thorax' || def.anchorJoint === 'neckBase') return 'b_thorax';
  if (def.anchorJoint === 'lumbar') return 'b_lumbar';
  if (def.anchorJoint === 'hipR') return 'b_pelvisR';
  return 'b_pelvisL';
}

function padLocalToWorld(pad: CompiledFatPad, lx: number, ly: number, lz: number): Vec3 {
  if (!pad.hasTilt) {
    return [pad.center[0] + lx, pad.center[1] + ly, pad.center[2] + lz];
  }
  return [
    pad.center[0] + pad.r00 * lx + pad.r10 * ly + pad.r20 * lz,
    pad.center[1] + pad.r01 * lx + pad.r11 * ly + pad.r21 * lz,
    pad.center[2] + pad.r02 * lx + pad.r12 * ly + pad.r22 * lz,
  ];
}

function buildSuperellipsoidSurface(
  pad: CompiledFatPad,
  uSegs = 20,
  vSegs = 12,
): { positions: Float32Array; indices: Uint16Array } {
  const [rx0, ry0, rz0] = pad.radii;
  const exp = Math.max(1.1, pad.roundness);
  const invExp = 1 / exp;
  const cols = uSegs + 1;
  const rows = vSegs + 1;
  const positions = new Float32Array(rows * cols * 3);

  let ptr = 0;
  for (let iv = 0; iv < rows; iv++) {
    const phi = (iv / vSegs) * Math.PI;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    for (let iu = 0; iu < cols; iu++) {
      const theta = (iu / uSegs) * Math.PI * 2;
      const ux = sinP * Math.cos(theta);
      const uy = cosP;
      const uz = sinP * Math.sin(theta);

      const norm = Math.pow(
        Math.pow(Math.abs(ux), exp) +
          Math.pow(Math.abs(uy), exp) +
          Math.pow(Math.abs(uz), exp),
        invExp,
      );
      const invNorm = norm > 1e-8 ? 1 / norm : 1;
      const qx = ux * invNorm;
      const qy = uy * invNorm;
      const qz = uz * invNorm;

      const scaleXZ =
        pad.taperY !== 0
          ? Math.max(0.45, 1.0 - pad.taperY * clamp(qy, -1, 1) * 0.5)
          : 1.0;

      const wp = padLocalToWorld(
        pad,
        qx * rx0 * scaleXZ,
        qy * ry0,
        qz * rz0 * scaleXZ,
      );
      positions[ptr++] = wp[0];
      positions[ptr++] = wp[1];
      positions[ptr++] = wp[2];
    }
  }

  const indices = new Uint16Array(vSegs * uSegs * 6);
  let iPtr = 0;
  for (let iv = 0; iv < vSegs; iv++) {
    for (let iu = 0; iu < uSegs; iu++) {
      const a = iv * cols + iu;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices[iPtr++] = a;
      indices[iPtr++] = c;
      indices[iPtr++] = b;
      indices[iPtr++] = b;
      indices[iPtr++] = c;
      indices[iPtr++] = d;
    }
  }

  return { positions, indices };
}

/**
 * Compiles exact superellipsoid+taperY solid meshes for all declared fat pads, plus a flat
 * Float32Array of fascial adhesion crease line segments for 3D visualization.
 */
export function buildFatPadDisplayData(
  joints: SkeletonJoint[],
  bodyFat = 0.10,
  padDefs: readonly FatPadDef[] = DEFAULT_FAT_PADS,
  adhesionDefs: readonly AdhesionLineDef[] = DEFAULT_ADHESION_LINES,
): { pads: FatPadDisplayMeshData[]; adhesionLines: Float32Array } {
  const field = compileFatField(joints, bodyFat, padDefs, adhesionDefs);
  const defById = new Map<string, FatPadDef>();
  for (const def of padDefs) defById.set(def.id, def);

  const pads: FatPadDisplayMeshData[] = field.allPads.map((pad) => {
    const def = defById.get(pad.id);
    const { positions, indices } = buildSuperellipsoidSurface(pad);
    return {
      id: pad.id,
      baseId: getFatPadBaseId(pad.id),
      label: def?.label ?? pad.id,
      compartment: pad.compartment,
      boneId: def ? resolveFatPadBoneId(def) : 'b_pelvisL',
      color: getFatPadDisplayColor(pad.id),
      positions,
      indices,
    };
  });

  const segs: number[] = [];
  for (const line of field.adhesions) {
    for (const seg of line.segments) {
      segs.push(seg.ax, seg.ay, seg.az, seg.bx, seg.by, seg.bz);
    }
  }
  return { pads, adhesionLines: new Float32Array(segs) };
}
