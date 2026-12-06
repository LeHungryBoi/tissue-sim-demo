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

/**
 * Builds a conforming Freudenthal tetrahedralization of every fully occupied
 * voxel cell. Six-neighbor edges remain as boundary links where a full cell is
 * unavailable, while tetrahedron diagonals add shear resistance in the bulk.
 */
export function buildFatConstraintTopology(voxels: FatVoxel[], bones: SkeletonBone[] | null = null): FatConstraintTopology {
  const count = voxels.length;
  const indexByGrid = new Map<string, number>();
  for (let i = 0; i < count; i++) {
    const v = voxels[i];
    indexByGrid.set(v.ix + "," + v.iy + "," + v.iz, i);
  }

  const edgePairs: number[] = [];
  const edgeKeys = new Set<string>();
  const addEdge = (a: number, b: number) => {
    if (a === b || a < 0 || b < 0) return;
    if (!canConnectFatVoxels(voxels[a], voxels[b], bones)) return;
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const key = lo + ":" + hi;
    if (edgeKeys.has(key)) return;
    edgeKeys.add(key);
    edgePairs.push(lo, hi);
  };

  // Preserve the original 6-connected graph, including irregular tissue boundaries.
  const positiveOffsets: readonly [number, number, number][] = [
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
  ];
  for (let i = 0; i < count; i++) {
    const v = voxels[i];
    for (const [ox, oy, oz] of positiveOffsets) {
      const ni = indexByGrid.get((v.ix + ox) + "," + (v.iy + oy) + "," + (v.iz + oz));
      if (ni !== undefined) addEdge(i, ni);
    }
  }

  const tetIndices: number[] = [];
  const restVolumes: number[] = [];
  const cellTets: readonly (readonly [number, number, number, number])[] = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
    [0, 2, 6, 7],
    [0, 2, 3, 7],
  ];
  const cornerOffsets: readonly [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];

  for (let i = 0; i < count; i++) {
    const v = voxels[i];
    const corners: number[] = [];
    let complete = true;
    for (const [ox, oy, oz] of cornerOffsets) {
      const idx = indexByGrid.get((v.ix + ox) + "," + (v.iy + oy) + "," + (v.iz + oz));
      if (idx === undefined) {
        complete = false;
        break;
      }
      corners.push(idx);
    }
    if (!complete) continue;

    for (const localTet of cellTets) {
      const ids = [
        corners[localTet[0]], corners[localTet[1]],
        corners[localTet[2]], corners[localTet[3]],
      ];
      // A volume element is valid only when all of its edges remain inside one
      // anatomically connected tissue component.
      let connected = true;
      for (let a = 0; a < 4 && connected; a++) {
        for (let b = a + 1; b < 4; b++) {
          if (!canConnectFatVoxels(voxels[ids[a]], voxels[ids[b]], bones)) {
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

      const tetIndex = tetIndices.length / 4;
      tetIndices.push(ids[0], ids[1], ids[2], ids[3]);
      restVolumes.push(volume);
      addEdge(ids[0], ids[1]);
      addEdge(ids[0], ids[2]);
      addEdge(ids[0], ids[3]);
      addEdge(ids[1], ids[2]);
      addEdge(ids[1], ids[3]);
      addEdge(ids[2], ids[3]);
      void tetIndex;
    }
  }

  const edgeCount = edgePairs.length / 2;
  const edgeRestLengths = new Float32Array(edgeCount);
  const edgeLists: number[][] = Array.from({ length: count }, () => []);
  for (let e = 0; e < edgeCount; e++) {
    const a = edgePairs[e * 2];
    const b = edgePairs[e * 2 + 1];
    const dx = voxels[b].x - voxels[a].x;
    const dy = voxels[b].y - voxels[a].y;
    const dz = voxels[b].z - voxels[a].z;
    edgeRestLengths[e] = Math.hypot(dx, dy, dz);
    edgeLists[a].push(e * 2);
    edgeLists[b].push(e * 2 + 1);
  }

  const tetraCount = restVolumes.length;
  const tetraLists: number[][] = Array.from({ length: count }, () => []);
  for (let t = 0; t < tetraCount; t++) {
    for (let local = 0; local < 4; local++) {
      const particle = tetIndices[t * 4 + local];
      tetraLists[particle].push(t * 4 + local);
    }
  }

  const edgeAdjOffsets = new Uint32Array(count + 1);
  const tetraAdjOffsets = new Uint32Array(count + 1);
  let edgeAdjCount = 0;
  let tetraAdjCount = 0;
  for (let i = 0; i < count; i++) {
    edgeAdjOffsets[i] = edgeAdjCount;
    tetraAdjOffsets[i] = tetraAdjCount;
    edgeAdjCount += edgeLists[i].length;
    tetraAdjCount += tetraLists[i].length;
  }
  edgeAdjOffsets[count] = edgeAdjCount;
  tetraAdjOffsets[count] = tetraAdjCount;

  const edgeAdjIndices = new Uint32Array(edgeAdjCount);
  const tetraAdjIndices = new Uint32Array(tetraAdjCount);
  let edgeCursor = 0;
  let tetraCursor = 0;
  for (let i = 0; i < count; i++) {
    for (const entry of edgeLists[i]) edgeAdjIndices[edgeCursor++] = entry;
    for (const entry of tetraLists[i]) tetraAdjIndices[tetraCursor++] = entry;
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
