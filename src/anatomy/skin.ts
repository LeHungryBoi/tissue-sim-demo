/*
 * Purpose: Infers (bodyFat, muscleMass) from live geometry and exposes skin frames.
 * Inputs: SkinBranch[], MuscleDef[], SkeletonJoint[] control geometry.
 * Outputs: inferAnatomyParams, SkinRingFrame[], skin node edits; re-exports SDF helpers.
 * To change skin cage topology, edit skinCage.ts; not this inference module.
 */
import {
  add3,
  buildOrthonormalFrame,
  clamp,
  dot3,
  normalize3,
  scale3,
  sub3,
} from './math';
import {
  mapBodyFatToFactor,
  mapMuscleMassToDelta,
} from './skeleton';
import type {
  MuscleDef,
  SkinBranch,
  Vec3,
} from './types';

export { mapBodyFatToFactor, mapMuscleMassToDelta };
export { createDefaultSkinBranches } from './skinPresets';
export {
  buildSkinSDFProxies,
  evalSingleBranchSDF,
  evaluateSkinProxiesSDF,
  type SkinBranchSDFProxy,
} from './skinSdf';

/**
 * Single source of truth inferring `(bodyFat, muscleMass)` from live muscle/skin control geometry
 * so skin mesh generation and subcutaneous fat voxelization always share identical parameters.
 */
export function inferAnatomyParams(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
): { bodyFat: number; muscleMass: number } {
  let muscleMass = 0.10;
  const bicep = muscles.find((m) => m.id === 'bicep_L') ?? muscles[0];
  if (bicep && bicep.stations && bicep.stations.length >= 2) {
    const r0 = bicep.stations[1].radii[0];
    const scale = clamp(r0 / 0.021, 0.60, 2.92);
    const delta = scale <= 1.0 ? 1.0 + (scale - 1.0) / 0.46 : 1.0 + (scale - 1.0) / 0.88;
    muscleMass =
      delta <= 1.0
        ? clamp(((delta - 0.18) / 0.82) * 0.10, 0, 0.10)
        : clamp(0.10 + (delta - 1.0) / 1.15, 0.10, 2.0);
  }

  let bodyFat = 0.10;
  const torso = skinBranches.find((b) => b.id === 'skin_torso') ?? skinBranches[0];
  const waist = torso?.rings.find((r) => r.id === 'waist');
  if (waist) {
    const mDelta = mapMuscleMassToDelta(muscleMass);
    const mBase = Math.min(1.0, mDelta);
    const musShift = Math.max(0, mDelta - 1.0);
    const rem = waist.radii[0] - 0.058 - 0.011 * mBase - 0.024 * musShift;
    const f =
      rem <= 0.044
        ? clamp(rem / 0.044, 0.62, 1.0)
        : clamp(1.0 + (rem - 0.044) / (0.044 + 0.062), 1.0, 3.3);
    bodyFat =
      f <= 1.0
        ? clamp(((f - 0.62) / 0.38) * 0.10, 0, 0.10)
        : clamp(0.10 + (f - 1.0) / 1.18, 0.10, 2.0);
  }

  return { bodyFat, muscleMass };
}

export interface SkinRingFrame {
  center: Vec3;
  front: Vec3;
  side: Vec3;
  nodePositions: Vec3[];
  nodeDirs: Vec3[];
}

export function getSkinBranchFrames(branch: SkinBranch): SkinRingFrame[] {
  const centers = branch.rings.map((r) => r.center);
  const n = centers.length;
  return branch.rings.map((ring, idx) => {
    let tangent: Vec3;
    if (n === 1) {
      tangent = ring.axis;
    } else if (idx === 0) {
      tangent = sub3(centers[1], centers[0]);
    } else if (idx === n - 1) {
      tangent = sub3(centers[n - 1], centers[n - 2]);
    } else {
      tangent = sub3(centers[idx + 1], centers[idx - 1]);
    }
    const { front, side } = buildOrthonormalFrame(tangent, ring.frontRef);
    const dirs: Vec3[] = [
      front,
      scale3(front, -1),
      side,
      scale3(side, -1),
    ];
    const nodePositions: Vec3[] = [
      add3(ring.center, scale3(dirs[0], ring.radii[0])),
      add3(ring.center, scale3(dirs[1], ring.radii[1])),
      add3(ring.center, scale3(dirs[2], ring.radii[2])),
      add3(ring.center, scale3(dirs[3], ring.radii[3])),
    ];
    if (ring.diagRadii) {
      const diagDirs: [Vec3, Vec3, Vec3, Vec3] = [
        normalize3(add3(front, side)),
        normalize3(sub3(front, side)),
        normalize3(sub3(side, front)),
        normalize3(scale3(add3(front, side), -1)),
      ];
      for (let d = 0; d < 4; d++) {
        dirs.push(diagDirs[d]);
        nodePositions.push(add3(ring.center, scale3(diagDirs[d], ring.diagRadii[d])));
      }
    }
    return { center: ring.center, front, side, nodePositions, nodeDirs: dirs };
  });
}

export function applySkinNodeEdit(
  branches: SkinBranch[],
  branchId: string,
  ringIndex: number,
  nodeIndex: number,
  worldPoint: Vec3,
  mirrorX: boolean,
): SkinBranch[] {
  const target = branches.find((b) => b.id === branchId);
  if (!target) return branches;
  const frames = getSkinBranchFrames(target);
  const frame = frames[ringIndex];
  const ring = target.rings[ringIndex];
  if (!frame || !ring) return branches;

  const updated = branches.map((b) => ({
    ...b,
    rings: b.rings.map((r) => ({
      ...r,
      center: [...r.center] as Vec3,
      axis: [...r.axis] as Vec3,
      frontRef: [...r.frontRef] as Vec3,
      radii: [...r.radii] as [number, number, number, number],
      ...(r.diagRadii
        ? { diagRadii: [...r.diagRadii] as [number, number, number, number] }
        : {}),
    })),
  }));

  const bEdit = updated.find((b) => b.id === branchId)!;
  const bMirror =
    mirrorX && target.mirrorId ? updated.find((b) => b.id === target.mirrorId) : undefined;

  if (nodeIndex === -1) {
    bEdit.rings[ringIndex].center = [...worldPoint];
    if (bMirror) {
      bMirror.rings[ringIndex].center = [-worldPoint[0], worldPoint[1], worldPoint[2]];
    }
  } else if (nodeIndex >= 0 && nodeIndex < 4) {
    const dir = frame.nodeDirs[nodeIndex];
    const proj = dot3(sub3(worldPoint, frame.center), dir);
    const clampedR = Math.max(0.022, Math.min(0.32, proj));
    bEdit.rings[ringIndex].radii[nodeIndex] = clampedR;

    if (bMirror) {
      const mirrorNodeIdx = nodeIndex === 2 ? 3 : nodeIndex === 3 ? 2 : nodeIndex;
      bMirror.rings[ringIndex].radii[mirrorNodeIdx] = clampedR;
    } else if (mirrorX && target.side === 'C' && (nodeIndex === 2 || nodeIndex === 3)) {
      bEdit.rings[ringIndex].radii[nodeIndex === 2 ? 3 : 2] = clampedR;
    }
  } else if (nodeIndex >= 4 && nodeIndex < 8 && bEdit.rings[ringIndex].diagRadii) {
    const dir = frame.nodeDirs[nodeIndex];
    if (!dir) return updated;
    const dIdx = nodeIndex - 4;
    const proj = dot3(sub3(worldPoint, frame.center), dir);
    const clampedR = Math.max(0.022, Math.min(0.38, proj));
    bEdit.rings[ringIndex].diagRadii![dIdx] = clampedR;

    const mirrorDiagIdx = dIdx === 0 ? 1 : dIdx === 1 ? 0 : dIdx === 2 ? 3 : 2;
    if (bMirror && bMirror.rings[ringIndex].diagRadii) {
      bMirror.rings[ringIndex].diagRadii![mirrorDiagIdx] = clampedR;
    } else if (mirrorX && target.side === 'C') {
      bEdit.rings[ringIndex].diagRadii![mirrorDiagIdx] = clampedR;
    }
  }

  return updated;
}
