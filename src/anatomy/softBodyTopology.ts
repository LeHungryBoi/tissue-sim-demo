/*
 * Purpose: Fat voxel neighbor topology (connectivity masks and constraint lists).
 * Inputs: FatVoxel[] plus optional SkeletonBone[] for bone-blocked connections.
 * Outputs: NEIGHBOR_OFFSETS, canConnectFatVoxels, and FatConstraintTopology.
 * To change the solve over this topology, edit xpbdFatSolver.ts; not this file.
 */
import type { FatVoxel, SkeletonBone } from './types';

export const NEIGHBOR_OFFSETS: readonly [number, number, number][] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];


export interface FatConstraintTopology {
  constraintEdges: Int32Array;
  edgeRestLengths: Float32Array;
  edgeAdjOffsets: Uint32Array;
  edgeAdjIndices: Uint32Array;
  tetrahedra: Int32Array;
  tetraRestVolumes: Float32Array;
  tetraAdjOffsets: Uint32Array;
  tetraAdjIndices: Uint32Array;
}

function signedTetraVolume(voxels: FatVoxel[], a: number, b: number, c: number, d: number): number {
  const ax = voxels[b].x - voxels[a].x;
  const ay = voxels[b].y - voxels[a].y;
  const az = voxels[b].z - voxels[a].z;
  const bx = voxels[c].x - voxels[a].x;
  const by = voxels[c].y - voxels[a].y;
  const bz = voxels[c].z - voxels[a].z;
  const cx = voxels[d].x - voxels[a].x;
  const cy = voxels[d].y - voxels[a].y;
  const cz = voxels[d].z - voxels[a].z;
  return (
    ax * (by * cz - bz * cy) +
    ay * (bz * cx - bx * cz) +
    az * (bx * cy - by * cx)
  ) / 6;
}

/** True when two bone influences belong to the same segment or meet at a joint. */
function bonesShareJoint(bones: SkeletonBone[], a: number, b: number): boolean {
  if (a === b) return true;
  const boneA = bones[a];
  const boneB = bones[b];
  if (!boneA || !boneB) return false;
  return boneA.from === boneB.from || boneA.from === boneB.to ||
    boneA.to === boneB.from || boneA.to === boneB.to;
}

/**
 * Only connect adjacent tissue samples whose driving skeleton influences are
 * anatomically contiguous. This prevents lattice adjacency from welding the
 * left and right limbs across a narrow gap while retaining joints such as hip,
 * knee, shoulder and elbow.
 */
export function canConnectFatVoxels(a: FatVoxel, b: FatVoxel, bones: SkeletonBone[] | null): boolean {
  const ca = a.compartmentId ?? 0;
  const cb = b.compartmentId ?? 0;
  if (ca > 0 && cb > 0 && ca !== cb) {
    // Isolate L vs R limb compartments (odd = Left, even = Right) and upper vs lower limbs
    if ((ca & 1) !== (cb & 1)) return false;
    if ((ca <= 4 && cb >= 5) || (cb <= 4 && ca >= 5)) return false;
  }
  if (!bones || bones.length === 0) return true;
  const aInfluences = [a.boneIndex];
  const bInfluences = [b.boneIndex];
  if (a.secondaryBoneIndex !== a.boneIndex && a.primaryBoneWeight < 0.999) {
    aInfluences.push(a.secondaryBoneIndex);
  }
  if (b.secondaryBoneIndex !== b.boneIndex && b.primaryBoneWeight < 0.999) {
    bInfluences.push(b.secondaryBoneIndex);
  }
  for (const boneA of aInfluences) {
    for (const boneB of bInfluences) {
      if (bonesShareJoint(bones, boneA, boneB)) return true;
    }
  }
  return false;
}

const GRID_BIAS = 2048;
const GRID_STRIDE_Y = 4096;
const GRID_STRIDE_Z = 4096 * 4096;

export function encodeVoxelGridKey(ix: number, iy: number, iz: number): number {
  return (ix + GRID_BIAS) + (iy + GRID_BIAS) * GRID_STRIDE_Y + (iz + GRID_BIAS) * GRID_STRIDE_Z;
}

/**
 * Builds a compact constraint topology over occupied fat voxel cells:
 * - Axial lattice edges across all connected neighbor pairs plus Freudenthal face/space
 *   diagonals inside complete connected cube cells (matching the baseline 62,600-edge graph
 *   without introducing spurious diagonals on thin boundary limbs).
 * - 2 symmetric central regular tetrahedra per fully occupied cube cell
 *   (stella octangula decomposition: 3x fewer tets, zero directional bias, full 8-corner
 *   volume preservation; paired with calibrated volume compliance/scale in xpbdFatSolver.ts).
 */
export function buildFatConstraintTopology(voxels: FatVoxel[], bones: SkeletonBone[] | null = null): FatConstraintTopology {
  const count = voxels.length;
  const indexByGrid = new Map<number, number>();
  for (let i = 0; i < count; i++) {
    const v = voxels[i];
    indexByGrid.set(encodeVoxelGridKey(v.ix, v.iy, v.iz), i);
  }

  const edgePairs: number[] = [];
  const edgeSeen = new Set<number>();
  const addUniqueEdge = (a: number, b: number) => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = lo * 1048576 + hi;
    if (edgeSeen.has(key)) return;
    edgeSeen.add(key);
    edgePairs.push(lo, hi);
  };

  const axialOffsets: readonly [number, number, number][] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let i = 0; i < count; i++) {
    const v = voxels[i];
    for (let k = 0; k < 3; k++) {
      const off = axialOffsets[k];
      const ni = indexByGrid.get(encodeVoxelGridKey(v.ix + off[0], v.iy + off[1], v.iz + off[2]));
      if (ni === undefined || ni === i) continue;
      if (!canConnectFatVoxels(v, voxels[ni], bones)) continue;
      addUniqueEdge(i, ni);
    }
  }

  // Two interlocking symmetric central tetrahedra spanning all 8 cube corners:
  // A = (000, 110, 011, 101) and B = (111, 001, 010, 100), each volume h^3 / 3.
  const tetIndices: number[] = [];
  const restVolumes: number[] = [];
  const cellTets: readonly (readonly [number, number, number, number])[] = [
    [0, 3, 6, 5],
    [7, 4, 2, 1],
  ];
  // Baseline Freudenthal cube-interior diagonal pairs (face diagonals meeting 0 or 7 + body diagonal 0-7)
  const freudenthalTets: readonly (readonly [number, number, number, number])[] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
  ];
  const cornerOffsets: readonly [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const corners = new Int32Array(8);
  const ids = new Int32Array(4);

  for (let i = 0; i < count; i++) {
    const v = voxels[i];
    const baseIx = v.ix;
    const baseIy = v.iy;
    const baseIz = v.iz;
    corners[0] = i;
    let complete = true;
    for (let c = 1; c < 8; c++) {
      const off = cornerOffsets[c];
      const idx = indexByGrid.get(encodeVoxelGridKey(baseIx + off[0], baseIy + off[1], baseIz + off[2]));
      if (idx === undefined) {
        complete = false;
        break;
      }
      corners[c] = idx;
    }
    if (!complete) continue;

    // Emit baseline cube-interior Freudenthal diagonal edges for connected sub-tets
    for (let ft = 0; ft < 6; ft++) {
      const lt = freudenthalTets[ft];
      ids[0] = corners[lt[0]];
      ids[1] = corners[lt[1]];
      ids[2] = corners[lt[2]];
      ids[3] = corners[lt[3]];
      let connected = true;
      for (let a = 0; a < 4 && connected; a++) {
        const va = voxels[ids[a]];
        for (let b = a + 1; b < 4; b++) {
          if (!canConnectFatVoxels(va, voxels[ids[b]], bones)) {
            connected = false;
            break;
          }
        }
      }
      if (!connected) continue;
      for (let a = 0; a < 4; a++) {
        for (let b = a + 1; b < 4; b++) {
          addUniqueEdge(ids[a], ids[b]);
        }
      }
    }

    // Emit 2 symmetric central tetrahedra for 3x faster volume preservation
    for (let lt = 0; lt < 2; lt++) {
      const localTet = cellTets[lt];
      ids[0] = corners[localTet[0]];
      ids[1] = corners[localTet[1]];
      ids[2] = corners[localTet[2]];
      ids[3] = corners[localTet[3]];

      let connected = true;
      for (let a = 0; a < 4 && connected; a++) {
        const va = voxels[ids[a]];
        for (let b = a + 1; b < 4; b++) {
          if (!canConnectFatVoxels(va, voxels[ids[b]], bones)) {
            connected = false;
            break;
          }
        }
      }
      if (!connected) continue;

      let volume = signedTetraVolume(voxels, ids[0], ids[1], ids[2], ids[3]);
      if (volume < 0) {
        const swap = ids[2];
        ids[2] = ids[3];
        ids[3] = swap;
        volume = -volume;
      }
      if (!Number.isFinite(volume) || volume < 1e-10) continue;

      tetIndices.push(ids[0], ids[1], ids[2], ids[3]);
      restVolumes.push(volume);
    }
  }

  const edgeCount = edgePairs.length / 2;
  const edgeRestLengths = new Float32Array(edgeCount);
  const edgeDeg = new Uint32Array(count);
  for (let e = 0; e < edgeCount; e++) {
    const a = edgePairs[e * 2];
    const b = edgePairs[e * 2 + 1];
    const dx = voxels[b].x - voxels[a].x;
    const dy = voxels[b].y - voxels[a].y;
    const dz = voxels[b].z - voxels[a].z;
    edgeRestLengths[e] = Math.sqrt(dx * dx + dy * dy + dz * dz);
    edgeDeg[a]++;
    edgeDeg[b]++;
  }

  const tetraCount = restVolumes.length;
  const tetraDeg = new Uint32Array(count);
  for (let t = 0; t < tetraCount; t++) {
    const t4 = t * 4;
    tetraDeg[tetIndices[t4]]++;
    tetraDeg[tetIndices[t4 + 1]]++;
    tetraDeg[tetIndices[t4 + 2]]++;
    tetraDeg[tetIndices[t4 + 3]]++;
  }

  const edgeAdjOffsets = new Uint32Array(count + 1);
  const tetraAdjOffsets = new Uint32Array(count + 1);
  let edgeAdjCount = 0;
  let tetraAdjCount = 0;
  for (let i = 0; i < count; i++) {
    edgeAdjOffsets[i] = edgeAdjCount;
    tetraAdjOffsets[i] = tetraAdjCount;
    edgeAdjCount += edgeDeg[i];
    tetraAdjCount += tetraDeg[i];
  }
  edgeAdjOffsets[count] = edgeAdjCount;
  tetraAdjOffsets[count] = tetraAdjCount;

  const edgeAdjIndices = new Uint32Array(edgeAdjCount);
  const tetraAdjIndices = new Uint32Array(tetraAdjCount);
  const edgeCursor = new Uint32Array(edgeAdjOffsets.subarray(0, count));
  for (let e = 0; e < edgeCount; e++) {
    const e2 = e * 2;
    const a = edgePairs[e2];
    const b = edgePairs[e2 + 1];
    edgeAdjIndices[edgeCursor[a]++] = e2;
    edgeAdjIndices[edgeCursor[b]++] = e2 + 1;
  }
  const tetraCursor = new Uint32Array(tetraAdjOffsets.subarray(0, count));
  for (let t = 0; t < tetraCount; t++) {
    const t4 = t * 4;
    tetraAdjIndices[tetraCursor[tetIndices[t4]]++] = t4;
    tetraAdjIndices[tetraCursor[tetIndices[t4 + 1]]++] = t4 + 1;
    tetraAdjIndices[tetraCursor[tetIndices[t4 + 2]]++] = t4 + 2;
    tetraAdjIndices[tetraCursor[tetIndices[t4 + 3]]++] = t4 + 3;
  }

  return {
    constraintEdges: new Int32Array(edgePairs),
    edgeRestLengths,
    edgeAdjOffsets,
    edgeAdjIndices,
    tetrahedra: new Int32Array(tetIndices),
    tetraRestVolumes: new Float32Array(restVolumes),
    tetraAdjOffsets,
    tetraAdjIndices,
  };
}
