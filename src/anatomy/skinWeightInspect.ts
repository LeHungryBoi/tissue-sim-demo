/*
 * Purpose: Inspect-mode helpers: weight heatmaps, zone colors, and vertex pick info.
 * Inputs: UnifiedSkinMeshData, SkinInspectMode, bone ids, clicked triangle position.
 * Outputs: Per-vertex colors, VertexInspectInfo, and formatted bone labels.
 * To change the bone/zone bindings being inspected, edit skinMeshVertexBindings.ts.
 */
import { SKIN_ZONE_NAMES } from './skinMeshVertexBindings';
import type { SkeletonBone, SkinInspectMode, UnifiedSkinMeshData, Vec3 } from './types';

export interface VertexInspectWeightEntry {
  boneIndex: number;
  boneId: string;
  boneLabel: string;
  weight: number;
}

export interface VertexInspectInfo {
  vertexIndex: number;
  zoneId: number;
  zoneName: string;
  restPos: Vec3;
  selectedBoneId: string;
  selectedBoneLabel: string;
  selectedBoneWeight: number;
  weights: VertexInspectWeightEntry[];
}

export const SKIN_ZONE_COLORS: readonly [number, number, number][] = [
  [0.95, 0.45, 0.2],   // 0: Pelvis & Lower Abdomen (warm orange)
  [0.92, 0.78, 0.18],  // 1: Waist & Mid-Torso (gold)
  [0.24, 0.74, 0.92],  // 2: Chest & Thorax (sky cyan)
  [0.62, 0.46, 0.94],  // 3: Traps & Neck (violet)
  [0.94, 0.28, 0.56],  // 4: Left Shoulder / Axilla (magenta)
  [0.22, 0.86, 0.56],  // 5: Left Upper Arm (mint)
  [0.14, 0.58, 0.96],  // 6: Left Forearm (cobalt)
  [0.96, 0.38, 0.72],  // 7: Right Shoulder / Axilla (pink)
  [0.48, 0.88, 0.24],  // 8: Right Upper Arm (lime)
  [0.18, 0.44, 0.84],  // 9: Right Forearm (royal blue)
  [0.98, 0.24, 0.28],  // 10: Left Hip Crease (coral red)
  [0.16, 0.84, 0.82],  // 11: Left Thigh (teal)
  [0.36, 0.62, 0.98],  // 12: Left Shin (azure)
  [0.88, 0.2, 0.42],   // 13: Right Hip Crease (crimson)
  [0.28, 0.82, 0.64],  // 14: Right Thigh (emerald)
  [0.54, 0.54, 0.96],  // 15: Right Shin (periwinkle)
];

const BONE_PALETTE: readonly [number, number, number][] = [
  [0.94, 0.58, 0.18],
  [0.28, 0.78, 0.94],
  [0.64, 0.48, 0.94],
  [0.88, 0.36, 0.64],
  [0.32, 0.88, 0.56],
  [0.96, 0.82, 0.22],
  [0.2, 0.62, 0.96],
  [0.94, 0.32, 0.34],
  [0.42, 0.9, 0.3],
  [0.78, 0.4, 0.92],
  [0.18, 0.84, 0.76],
  [0.96, 0.44, 0.24],
  [0.38, 0.56, 0.98],
  [0.9, 0.26, 0.48],
  [0.24, 0.82, 0.44],
  [0.92, 0.68, 0.28],
  [0.5, 0.64, 0.98],
];

export function getBoneColorRgb(boneIndex: number): [number, number, number] {
  return BONE_PALETTE[((boneIndex % BONE_PALETTE.length) + BONE_PALETTE.length) % BONE_PALETTE.length];
}

export function weightToHeatmapRgb(weight: number): [number, number, number] {
  if (weight <= 0.0005) {
    // Unmistakable dark cool slate so exact-zero isolated zones stand out from even tiny stray weights
    return [0.13, 0.15, 0.2];
  }
  const w = Math.max(0, Math.min(1, weight));
  if (w < 0.2) {
    const t = w / 0.2;
    return [0.06 + (0.16 - 0.06) * t, 0.72 + (0.9 - 0.72) * t, 0.96 + (0.46 - 0.96) * t];
  }
  if (w < 0.55) {
    const t = (w - 0.2) / 0.35;
    return [0.16 + (0.98 - 0.16) * t, 0.9 + (0.76 - 0.9) * t, 0.46 + (0.1 - 0.46) * t];
  }
  const t = (w - 0.55) / 0.45;
  return [0.98 + (0.95 - 0.98) * t, 0.76 + (0.15 - 0.76) * t, 0.1 + (0.14 - 0.1) * t];
}

/** Fill per-vertex RGB buffer according to the active inspection mode and selected bone. */
export function computeInspectVertexColors(
  skinData: UnifiedSkinMeshData,
  inspectMode: SkinInspectMode,
  selectedBoneIndex: number,
  outColors?: Float32Array,
): Float32Array {
  const vCount = skinData.restPositions.length / 3;
  const colors = outColors && outColors.length === vCount * 3 ? outColors : new Float32Array(vCount * 3);
  const bIdx = skinData.boneIndices;
  const bW = skinData.boneWeights;
  const zones = skinData.skinZones;

  if (inspectMode === 'zones') {
    for (let v = 0; v < vCount; v++) {
      const z = zones[v] ?? 0;
      const rgb = SKIN_ZONE_COLORS[z % SKIN_ZONE_COLORS.length];
      colors[v * 3] = rgb[0];
      colors[v * 3 + 1] = rgb[1];
      colors[v * 3 + 2] = rgb[2];
    }
    return colors;
  }

  if (inspectMode === 'dominant') {
    for (let v = 0; v < vCount; v++) {
      const domBone = bIdx[v * 4];
      const rgb = getBoneColorRgb(domBone);
      colors[v * 3] = rgb[0];
      colors[v * 3 + 1] = rgb[1];
      colors[v * 3 + 2] = rgb[2];
    }
    return colors;
  }

  // 'heatmap' for selectedBoneIndex
  for (let v = 0; v < vCount; v++) {
    let w = 0;
    const o = v * 4;
    for (let k = 0; k < 4; k++) {
      if (bIdx[o + k] === selectedBoneIndex) {
        w += bW[o + k];
      }
    }
    const rgb = weightToHeatmapRgb(w);
    colors[v * 3] = rgb[0];
    colors[v * 3 + 1] = rgb[1];
    colors[v * 3 + 2] = rgb[2];
  }
  return colors;
}

/** Pick whichever vertex of the hit triangle is closest to `hitPoint`. */
export function findClosestVertexInTriangle(
  hitPoint: Vec3,
  positions: Float32Array,
  triVertices: [number, number, number],
): number {
  let bestV = triVertices[0];
  let bestDistSq = Infinity;
  for (let i = 0; i < 3; i++) {
    const v = triVertices[i];
    const dx = hitPoint[0] - positions[v * 3];
    const dy = hitPoint[1] - positions[v * 3 + 1];
    const dz = hitPoint[2] - positions[v * 3 + 2];
    const dSq = dx * dx + dy * dy + dz * dz;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestV = v;
    }
  }
  return bestV;
}

const BONE_DISPLAY_NAMES: Record<string, string> = {
  b_lumbar: 'Lumbar Spine',
  b_thorax: 'Thoracic Spine',
  b_neckBase: 'Neck Lower',
  b_neckCut: 'Neck Upper',
  b_sternum: 'Sternum / Manubrium',
  b_clavL: 'Left Clavicle',
  b_scapL: 'Left Acromion / Scapula',
  b_clavR: 'Right Clavicle',
  b_scapR: 'Right Acromion / Scapula',
  b_upperArmL: 'Left Upper Arm',
  b_forearmL: 'Left Forearm',
  b_upperArmR: 'Right Upper Arm',
  b_forearmR: 'Right Forearm',
  b_pelvisL: 'Left Pelvis',
  b_pelvisR: 'Right Pelvis',
  b_thighL: 'Left Thigh',
  b_shinL: 'Left Shin',
  b_thighR: 'Right Thigh',
  b_shinR: 'Right Shin',
};

export function formatBoneLabel(boneId: string): string {
  return BONE_DISPLAY_NAMES[boneId] ?? boneId;
}

/** Build detailed per-vertex weight & zone readout for the Inspect panel. */
export function getVertexInspectInfo(
  skinData: UnifiedSkinMeshData,
  vertexIndex: number,
  bones: SkeletonBone[],
  selectedBoneIndex: number,
): VertexInspectInfo | null {
  const vCount = skinData.restPositions.length / 3;
  if (vertexIndex < 0 || vertexIndex >= vCount) return null;

  const zoneId = skinData.skinZones[vertexIndex] ?? 0;
  const zoneName = SKIN_ZONE_NAMES[zoneId] ?? `Zone ${zoneId}`;
  const o = vertexIndex * 4;
  const weights: VertexInspectWeightEntry[] = [];
  let selectedBoneWeight = 0;

  for (let k = 0; k < 4; k++) {
    const bi = skinData.boneIndices[o + k];
    const w = skinData.boneWeights[o + k];
    if (bi === selectedBoneIndex) selectedBoneWeight += w;
    if (w > 0.0005) {
      const b = bones[bi];
      weights.push({
        boneIndex: bi,
        boneId: b ? b.id : `bone_${bi}`,
        boneLabel: b ? formatBoneLabel(b.id) : `Bone ${bi}`,
        weight: w,
      });
    }
  }

  const selBone = bones[selectedBoneIndex];
  return {
    vertexIndex,
    zoneId,
    zoneName,
    restPos: [
      skinData.restPositions[vertexIndex * 3],
      skinData.restPositions[vertexIndex * 3 + 1],
      skinData.restPositions[vertexIndex * 3 + 2],
    ],
    selectedBoneId: selBone ? selBone.id : `bone_${selectedBoneIndex}`,
    selectedBoneLabel: selBone ? formatBoneLabel(selBone.id) : `Bone ${selectedBoneIndex}`,
    selectedBoneWeight,
    weights,
  };
}
