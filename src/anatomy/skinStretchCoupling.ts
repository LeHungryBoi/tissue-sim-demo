/*
 * Purpose: Bidirectional skin-membrane <-> subcutaneous-fat stretch coupling.
 * Inputs: UnifiedSkinMeshData, posed bone matrices, FatSimBuffers, and live deformed skin positions.
 * Outputs: Skin-to-fat strain forces in sim.skinPullForce and tangential membrane strain relaxation.
 * To change DQS base skinning or voxel weights, edit skinDeformation.ts; not this module.
 */
import { clamp, getSharedBoneDualQuats } from './math';
import { SimWasmArena } from './simWasmKernels';
import {
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_PELVIS_ABDOMEN,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
} from './skinZoneRules';
import type { FatSimBuffers } from './softBody';
import type { UnifiedSkinMeshData } from './types';

const MAX_WASM_BONES = 32;
const DEFAULT_MUS_CAPACITY = 256;

function isCreaseZone(z: number): boolean {
  return (
    z === SKIN_ZONE_SHOULDER_L ||
    z === SKIN_ZONE_SHOULDER_R ||
    z === SKIN_ZONE_HIP_CREASE_L ||
    z === SKIN_ZONE_HIP_CREASE_R
  );
}

function isFoldZone(z: number): boolean {
  return (
    isCreaseZone(z) ||
    z === SKIN_ZONE_TRAPS_NECK ||
    z === SKIN_ZONE_UPPER_ARM_L ||
    z === SKIN_ZONE_UPPER_ARM_R
  );
}

export interface SkinWasmCache {
  arena: SimWasmArena;
  posPtr: number;
  normPtr: number;
  edgeScreenPtr: number;
  edgePayloadPtr: number;
  denseEdgesPtr: number;
  colorEndsPtr: number;
  colorCount: number;
  overflowStartPtr: number;
  dummyVertByteOff: number;
  lastDenseBytes: number;
  triByteIdxPtr: number;
  accumPtr: number;
  partFlagsPtr: number;
  surfBucketMetaPtr: number;
  surfBucketVertsPtr: number;
  infDummyVertByteOff: number;
  capPtr: number;
  partOffPtr: number;
  partListPtr: number;
  creaseOffPtr: number;
  creaseListPtr: number;
  jointsPtr: number;
  // Optional DQS + fascia muscle blend buffers
  hasDqs: boolean;
  dqsVertsPtr: number;
  dqsPosPtr: number;
  dqsPos: Float32Array;
  dqPtr: number;
  dq: Float32Array;
  hasMuscle: boolean;
  musVertsPtr: number;
  musStatePtr: number;
  musState: Float32Array;
  musCapacity: number;
  // Optional K-voxel fat displacement & skin-to-fat pull scatter buffers
  kVox: number;
  voxBindPtr: number;
  voxDispPtr: number;
  voxDisp: Float32Array;
  voxDispCount: number;
  pullReady: boolean;
  pullSlotsPtr: number;
  skinPullPtr: number;
  skinPull: Float32Array;
  // Optional fold-subgraph crease-relaxation & glute/inner-thigh contact buffers
  creaseReady: boolean;
  foldVertsPtr: number;
  foldFlagsPtr: number;
  fvLen: number;
  foldEdgesPtr: number;
  feLen: number;
  foldTrisPtr: number;
  ftLen: number;
  foldActiveVertsPtr: number;
  creaseAuxPtr: number;
  activeTrisPtr: number;
  creaseParamsPtr: number;
  creaseParams: Float32Array;
  cleftReady: boolean;
  cleftVertsPtr: number;
  cleftLen: number;
  cleftParamsPtr: number;
  cleftParams: Float32Array;
  pos: Float32Array;
  norm: Float32Array;
  accum: Float32Array;
  partFlags: Uint8Array;
  surfBucketMeta: Int32Array;
  surfBucketVerts: Int32Array;
  partFlagsReady: boolean;
  capData: Float32Array;
  partOff: Uint8Array;
  partList: Uint8Array;
  creaseOff: Uint8Array;
  creaseList: Uint8Array;
  joints: Float32Array;
  triCount: number;
  canPackU16: boolean;
}

export interface SkinEdgeCache {
  vertexCount: number;
  edgeCount: number;
  paddedEdgeCount: number;
  edgeA: Int32Array;
  edgeB: Int32Array;
  edgeA3: Int32Array;
  edgeB3: Int32Array;
  restLen: Float32Array;
  restLenSq: Float32Array;
  invRestLen: Float32Array;
  edgeFa: Float32Array;
  edgeFb: Float32Array;
  posedPos: Float32Array;
  posedBoneSnap: Float32Array;
  posedBoneCount: number;
  accum: Float32Array;
  weightSum: Float32Array;
  seedVert: Uint8Array;
  seedVertList: Int32Array;
  smoothEdges: Int32Array;
  wasm: SkinWasmCache | null;
}

export interface StretchCouplableMesh {
  restPositions: Float32Array;
  restNormals?: Float32Array;
  indices: Uint32Array;
  fatMobility?: Float32Array;
  boneIndices?: Uint16Array;
  boneWeights?: Float32Array;
  voxelIndices?: Int32Array;
  voxelWeights?: Float32Array;
  skinZones?: Uint8Array;
  muscleIndices?: Int16Array;
  muscleWeights?: Float32Array;
  tractStrength?: Float32Array;
}

const _skinEdgeCache = new WeakMap<StretchCouplableMesh, SkinEdgeCache>();
let _voxelWeightAccum = new Float32Array(0);

/** Returns or builds the pre-packed unique edge and scratch cache for a skin or fascia mesh. */
export function getSkinEdgeCache(skinData: StretchCouplableMesh): SkinEdgeCache {
  const existing = _skinEdgeCache.get(skinData);
  const vCount = skinData.restPositions.length / 3;
  if (existing && existing.vertexCount === vCount) return existing;

  const { restPositions, indices, fatMobility } = skinData;
  const seen = new Set<number>();
  const edgesA: number[] = [];
  const edgesB: number[] = [];
  const restLens: number[] = [];

  const addEdge = (u: number, v: number) => {
    const lo = u < v ? u : v;
    const hi = u < v ? v : u;
    const key = lo * 1048576 + hi;
    if (seen.has(key)) return;
    seen.add(key);
    const l3 = lo * 3;
    const h3 = hi * 3;
    const dx = restPositions[h3] - restPositions[l3];
    const dy = restPositions[h3 + 1] - restPositions[l3 + 1];
    const dz = restPositions[h3 + 2] - restPositions[l3 + 2];
    const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    edgesA.push(lo);
    edgesB.push(hi);
    restLens.push(len > 1e-4 ? len : 1e-4);
  };

  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    addEdge(a, b);
    addEdge(b, c);
    addEdge(c, a);
  }

  const rawEdgeCount = edgesA.length;
  // Greedy graph coloring so every 4-edge AoSoA block contains 4 vertex-disjoint edges
  // (up to 31 colors in bitmask, plus overflow bucket), sorted by min vertex index within each color.
  const vertMask = new Uint32Array(vCount);
  const rawColor = new Uint8Array(rawEdgeCount);
  const colorCounts = new Int32Array(32);
  let maxColor = 0;
  for (let i = 0; i < rawEdgeCount; i++) {
    const a = edgesA[i];
    const b = edgesB[i];
    const used = vertMask[a] | vertMask[b];
    const avail = (~used) & 0x7fffffff;
    let c = 31;
    if (avail !== 0) {
      const lowBit = avail & -avail;
      c = 31 - Math.clz32(lowBit);
      const bit = 1 << c;
      vertMask[a] |= bit;
      vertMask[b] |= bit;
    }
    rawColor[i] = c;
    colorCounts[c]++;
    if (c > maxColor) maxColor = c;
  }

  const colorOrder: number[] = [];
  for (let c = 0; c <= maxColor; c++) {
    if (colorCounts[c] > 0) colorOrder.push(c);
  }
  const colorStart = new Int32Array(32);
  let totalBlocks = 0;
  for (let ci = 0; ci < colorOrder.length; ci++) {
    const c = colorOrder[ci];
    colorStart[c] = totalBlocks * 4;
    if (c < 31) {
      totalBlocks += (colorCounts[c] + 3) >> 2;
    } else {
      totalBlocks += colorCounts[c]; // overflow color uses 1 real edge per block to guarantee disjointness
    }
  }
  const paddedEdgeCount = Math.max(4, totalBlocks * 4);

  // Bucket raw edges by color and sort by (a, b) for L1 vertex cache locality
  const bucketedIdx = new Int32Array(rawEdgeCount);
  const colorOffsets = new Int32Array(32);
  let curOff = 0;
  for (let ci = 0; ci < colorOrder.length; ci++) {
    const c = colorOrder[ci];
    colorOffsets[c] = curOff;
    curOff += colorCounts[c];
  }
  const colorWrite = new Int32Array(colorOffsets);
  for (let i = 0; i < rawEdgeCount; i++) {
    const c = rawColor[i];
    bucketedIdx[colorWrite[c]++] = i;
  }
  for (let ci = 0; ci < colorOrder.length; ci++) {
    const c = colorOrder[ci];
    const start = colorOffsets[c];
    const end = start + colorCounts[c];
    const sub = bucketedIdx.subarray(start, end);
    sub.sort((ia, ib) => edgesA[ia] - edgesA[ib] || edgesB[ia] - edgesB[ib]);
  }

  const edgeCount = rawEdgeCount;
  const edgeA = new Int32Array(edgeCount);
  const edgeB = new Int32Array(edgeCount);
  const edgeA3 = new Int32Array(edgeCount);
  const edgeB3 = new Int32Array(edgeCount);
  const restLen = new Float32Array(edgeCount);
  const restLenSq = new Float32Array(edgeCount);
  const invRestLen = new Float32Array(edgeCount);
  const edgeFa = new Float32Array(edgeCount);
  const edgeFb = new Float32Array(edgeCount);
  let writeIdx = 0;
  for (let ci = 0; ci < colorOrder.length; ci++) {
    const c = colorOrder[ci];
    const start = colorOffsets[c];
    const end = start + colorCounts[c];
    for (let k = start; k < end; k++) {
      const src = bucketedIdx[k];
      const a = edgesA[src];
      const b = edgesB[src];
      const r = restLens[src];
      edgeA[writeIdx] = a;
      edgeB[writeIdx] = b;
      edgeA3[writeIdx] = a * 3;
      edgeB3[writeIdx] = b * 3;
      restLen[writeIdx] = r;
      restLenSq[writeIdx] = r * r;
      invRestLen[writeIdx] = 1 / r;
      const mobA = fatMobility ? fatMobility[a] : 1.0;
      const mobB = fatMobility ? fatMobility[b] : 1.0;
      const wa = 0.12 + 0.88 * mobA;
      const wb = 0.12 + 0.88 * mobB;
      const invSum = 1 / (wa + wb || 1);
      edgeFa[writeIdx] = wa * invSum;
      edgeFb[writeIdx] = wb * invSum;
      writeIdx++;
    }
  }

  const triCount = (indices.length / 3) | 0;

  // Detect optional DQS, muscle, K-voxel fat, and fold-crease data for WASM packing
  const {
    boneIndices,
    boneWeights,
    restNormals,
    muscleIndices,
    muscleWeights,
    voxelIndices,
    voxelWeights,
    tractStrength,
    skinZones,
  } = skinData;

  let canPackDqs = Boolean(
    boneIndices && boneWeights && boneIndices.length >= vCount * 4 && boneWeights.length >= vCount * 4,
  );
  if (canPackDqs && boneIndices) {
    for (let i = 0; i < vCount * 4; i++) {
      if (boneIndices[i] >= MAX_WASM_BONES) {
        canPackDqs = false;
        break;
      }
    }
  }

  const canPackMuscle = Boolean(
    canPackDqs &&
      muscleIndices &&
      muscleWeights &&
      restNormals &&
      muscleIndices.length >= vCount &&
      muscleWeights.length >= vCount &&
      restNormals.length >= vCount * 3,
  );
  let musCapacity = 0;
  if (canPackMuscle && muscleIndices) {
    let maxM = -1;
    for (let v = 0; v < vCount; v++) {
      if (muscleIndices[v] > maxM) maxM = muscleIndices[v];
    }
    musCapacity = Math.max(DEFAULT_MUS_CAPACITY, maxM + 1);
  }

  let kVox = 0;
  let voxDispCount = 0;
  if (voxelIndices && voxelWeights && vCount > 0 && voxelIndices.length === voxelWeights.length) {
    const k = voxelIndices.length / vCount;
    if (k === 6 || k === 4) {
      let maxV = -1;
      for (let i = 0; i < voxelIndices.length; i++) {
        const vi = voxelIndices[i];
        if (vi > maxV) maxV = vi;
      }
      if (maxV >= 0) {
        kVox = k;
        voxDispCount = maxV + 1;
      }
    }
  }

  // Optional fold subgraph for WASM creaseRelax (same rules as selfCollision.ts)
  const canPackCrease = Boolean(skinZones && skinZones.length === vCount);
  let fVerts: number[] = [];
  let fEdgeA: number[] = [];
  let fEdgeB: number[] = [];
  let fEdgeInvSq: number[] = [];
  let fTriA: number[] = [];
  let fTriB: number[] = [];
  let fTriC: number[] = [];
  if (canPackCrease && skinZones) {
    const fSeen = new Set<number>();
    const fMask = new Uint8Array(vCount);
    const addFEdge = (u: number, w: number) => {
      const lo = u < w ? u : w;
      const hi = u < w ? w : u;
      const key = lo * 1048576 + hi;
      if (fSeen.has(key)) return;
      fSeen.add(key);
      const l3 = lo * 3;
      const h3 = hi * 3;
      const dx = restPositions[h3] - restPositions[l3];
      const dy = restPositions[h3 + 1] - restPositions[l3 + 1];
      const dz = restPositions[h3 + 2] - restPositions[l3 + 2];
      const rSq = dx * dx + dy * dy + dz * dz;
      if (rSq <= 1e-10) return;
      fEdgeA.push(lo);
      fEdgeB.push(hi);
      fEdgeInvSq.push(1 / rSq);
      fMask[lo] = 1;
      fMask[hi] = 1;
    };
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      if (!isFoldZone(skinZones[a]) && !isFoldZone(skinZones[b]) && !isFoldZone(skinZones[c])) {
        continue;
      }
      fTriA.push(a);
      fTriB.push(b);
      fTriC.push(c);
      fMask[a] = 1;
      fMask[b] = 1;
      fMask[c] = 1;
      addFEdge(a, b);
      addFEdge(b, c);
      addFEdge(c, a);
    }
    for (let v = 0; v < vCount; v++) {
      if (fMask[v] || isFoldZone(skinZones[v])) {
        fVerts.push(v);
      }
    }
  }
  const fvLen = fVerts.length;
  const feLen = fEdgeA.length;
  const ftLen = fTriA.length;
  const creaseReady = canPackCrease && fvLen > 0 && fvLen <= 65535;
  let cleftVerts: number[] = [];
  if (canPackCrease) {
    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const rx = restPositions[v3];
      const ry = restPositions[v3 + 1];
      if ((rx < 0 ? -rx : rx) < 0.14 && ry > 0.44 && ry < 1.02) {
        cleftVerts.push(v);
      }
    }
  }
  const cleftLen = cleftVerts.length;
  const cleftReady = canPackCrease && cleftLen > 0;
  const pullSlotFloats = 1 + kVox * 2;
  const pullReady = kVox > 0 && voxDispCount > 0 && Boolean(voxelIndices && voxelWeights);

  let wasm: SkinWasmCache | null = null;
  // Reserve 4 trailing slots so dummyVertIdx = paddedVertCount - 1 and infDummy = paddedVertCount - 2
  const dqsPaddedVertCount = (vCount + 3) & ~3;
  const paddedVertCount = dqsPaddedVertCount + 4;
  const infDummyVertByteOff = (paddedVertCount - 2) * 16;
  const dummyVertByteOff = (paddedVertCount - 1) * 16;
  const edgeBlockCount = Math.max(1, paddedEdgeCount >> 2);
  const vertBlockCount = Math.max(1, dqsPaddedVertCount >> 2);
  const surfBucketMaxVerts = vCount + 18 * 4;
  const feBlockCount = Math.max(1, (feLen + 3) >> 2);
  const fvPadded = (fvLen + 3) & ~3;
  const totalBytes =
    paddedVertCount * 16 + // pos (16B aligned)
    paddedVertCount * 16 + // norm (16B aligned)
    edgeBlockCount * 48 + // edgeScreenPtr (AoSoA-4 48B screening: aOff, bOff, rSq)
    edgeBlockCount * 64 + // edgePayloadPtr (AoSoA-4 64B payload: rest, invRest, fa, fb)
    edgeBlockCount * 128 + // denseEdgesPtr (contiguous color-grouped active 128B blocks)
    32 * 4 + // colorEndsPtr
    triCount * 12 + // triByteIdx
    paddedVertCount * 16 + // accum (16B aligned)
    vCount + // partFlags
    18 * 16 + // surfBucketMeta
    surfBucketMaxVerts * 4 + // surfBucketVerts
    12 * 16 * 4 + // capData
    16 + 112 + 16 + 112 + // part/crease lists
    80 + // joints
    (canPackDqs ? vertBlockCount * 176 + paddedVertCount * 16 + MAX_WASM_BONES * 32 : 0) +
    (canPackMuscle ? vertBlockCount * 80 + musCapacity * 16 : 0) +
    (kVox > 0 ? vCount * kVox * 8 + (voxDispCount + 1) * 12 + 4 : 0) +
    (pullReady ? vCount * pullSlotFloats * 4 + (voxDispCount + 1) * 16 : 0) +
    (creaseReady
      ? fvLen * 4 + fvLen + feBlockCount * 64 + ftLen * 12 + fvLen * 8 + fvPadded * 12 + ftLen * 4 + 64
      : 0) +
    (cleftReady ? cleftLen * 16 + 80 : 0) +
    2048;

  const arena = SimWasmArena.create(totalBytes);
  if (arena) {
    const posPtr = arena.allocBytes(paddedVertCount * 16);
    const normPtr = arena.allocBytes(paddedVertCount * 16);
    const edgeScreenPtr = arena.allocBytes(edgeBlockCount * 48);
    const edgePayloadPtr = arena.allocBytes(edgeBlockCount * 64);
    const denseEdgesPtr = arena.allocBytes(edgeBlockCount * 128);
    const colorEndsPtr = arena.allocBytes(32 * 4);
    const triByteIdxPtr = arena.allocBytes(triCount * 12);
    const accumPtr = arena.allocBytes(paddedVertCount * 16);
    const partFlagsPtr = arena.allocBytes(vCount);
    const surfBucketMetaPtr = arena.allocBytes(18 * 16);
    const surfBucketVertsPtr = arena.allocBytes(surfBucketMaxVerts * 4);
    const capPtr = arena.allocBytes(12 * 16 * 4);
    const partOffPtr = arena.allocBytes(16);
    const partListPtr = arena.allocBytes(112);
    const creaseOffPtr = arena.allocBytes(16);
    const creaseListPtr = arena.allocBytes(112);
    const jointsPtr = arena.allocBytes(80);
    const infDummyF32 = arena.f32(posPtr + infDummyVertByteOff, 4);
    infDummyF32[0] = 1e9;
    infDummyF32[1] = 1e9;
    infDummyF32[2] = 1e9;
    infDummyF32[3] = 0;

    const esI32 = arena.i32(edgeScreenPtr, edgeBlockCount * 12);
    const esF32 = arena.f32(edgeScreenPtr, edgeBlockCount * 12);
    const epF32 = arena.f32(edgePayloadPtr, edgeBlockCount * 16);
    const cEndsI32 = arena.i32(colorEndsPtr, 32);
    const canPackU16 = vCount <= 65535;
    let b = 0;
    let eCursor = 0;
    let overflowStartPtr = edgeScreenPtr + edgeBlockCount * 48;
    for (let ci = 0; ci < colorOrder.length; ci++) {
      const c = colorOrder[ci];
      if (c === 31) {
        overflowStartPtr = edgeScreenPtr + b * 48;
      }
      const cnt = colorCounts[c];
      const endCursor = eCursor + cnt;
      const step = c < 31 ? 4 : 1;
      while (eCursor < endCursor) {
        const s12 = b * 12;
        const p16 = b * 16;
        for (let lane = 0; lane < 4; lane++) {
          if (lane < step && eCursor < endCursor) {
            const idx = eCursor++;
            esI32[s12 + lane] = edgeA[idx] * 16;
            esI32[s12 + 4 + lane] = edgeB[idx] * 16;
            esF32[s12 + 8 + lane] = restLenSq[idx];
            epF32[p16 + lane] = restLen[idx];
            epF32[p16 + 4 + lane] = invRestLen[idx];
            epF32[p16 + 8 + lane] = edgeFa[idx];
            epF32[p16 + 12 + lane] = edgeFb[idx];
          } else {
            esI32[s12 + lane] = dummyVertByteOff;
            esI32[s12 + 4 + lane] = dummyVertByteOff;
            esF32[s12 + 8 + lane] = 1;
            epF32[p16 + lane] = 1;
            epF32[p16 + 4 + lane] = 1;
            epF32[p16 + 8 + lane] = 0;
            epF32[p16 + 12 + lane] = 0;
          }
        }
        b++;
      }
      cEndsI32[ci] = edgeScreenPtr + b * 48;
    }
    const tI32 = arena.i32(triByteIdxPtr, triCount * 3);
    for (let i = 0; i < triCount * 3; i++) {
      tI32[i] = indices[i] * 16;
    }

    let dqsVertsPtr = 0;
    let dqsPosPtr = 0;
    let dqsPos: Float32Array = new Float32Array(0);
    let dqPtr = 0;
    let dq: Float32Array = new Float32Array(0);
    if (canPackDqs && boneIndices && boneWeights) {
      dqsVertsPtr = arena.allocBytes(vertBlockCount * 176);
      dqsPosPtr = arena.allocBytes(paddedVertCount * 16);
      dqsPos = arena.f32(dqsPosPtr, vCount * 3);
      dqPtr = arena.allocBytes(MAX_WASM_BONES * 32);
      dq = arena.f32(dqPtr, MAX_WASM_BONES * 8);
      const dvF32 = arena.f32(dqsVertsPtr, vertBlockCount * 44);
      const dvI32 = arena.i32(dqsVertsPtr, vertBlockCount * 44);
      for (let b = 0; b < vertBlockCount; b++) {
        const o44 = b * 44;
        for (let lane = 0; lane < 4; lane++) {
          const v = b * 4 + lane;
          if (v < vCount) {
            const v3 = v * 3;
            const v4 = v * 4;
            dvF32[o44 + lane] = restPositions[v3];
            dvF32[o44 + 4 + lane] = restPositions[v3 + 1];
            dvF32[o44 + 8 + lane] = restPositions[v3 + 2];
            dvI32[o44 + 12 + lane] = boneIndices[v4] * 32;
            dvI32[o44 + 16 + lane] = boneIndices[v4 + 1] * 32;
            dvI32[o44 + 20 + lane] = boneIndices[v4 + 2] * 32;
            dvI32[o44 + 24 + lane] = boneIndices[v4 + 3] * 32;
            dvF32[o44 + 28 + lane] = boneWeights[v4];
            dvF32[o44 + 32 + lane] = boneWeights[v4 + 1];
            dvF32[o44 + 36 + lane] = boneWeights[v4 + 2];
            dvF32[o44 + 40 + lane] = boneWeights[v4 + 3];
          } else {
            dvF32[o44 + lane] = 0;
            dvF32[o44 + 4 + lane] = 0;
            dvF32[o44 + 8 + lane] = 0;
            dvI32[o44 + 12 + lane] = 0;
            dvI32[o44 + 16 + lane] = 0;
            dvI32[o44 + 20 + lane] = 0;
            dvI32[o44 + 24 + lane] = 0;
            dvF32[o44 + 28 + lane] = 1;
            dvF32[o44 + 32 + lane] = 0;
            dvF32[o44 + 36 + lane] = 0;
            dvF32[o44 + 40 + lane] = 0;
          }
        }
      }
    }

    let musVertsPtr = 0;
    let musStatePtr = 0;
    let musState: Float32Array = new Float32Array(0);
    if (canPackMuscle && muscleIndices && muscleWeights && restNormals) {
      musVertsPtr = arena.allocBytes(vertBlockCount * 80);
      musStatePtr = arena.allocBytes(musCapacity * 16);
      musState = arena.f32(musStatePtr, musCapacity * 4);
      const mvF32 = arena.f32(musVertsPtr, vertBlockCount * 20);
      const mvI32 = arena.i32(musVertsPtr, vertBlockCount * 20);
      for (let b = 0; b < vertBlockCount; b++) {
        const o20 = b * 20;
        for (let lane = 0; lane < 4; lane++) {
          const v = b * 4 + lane;
          if (v < vCount) {
            const v3 = v * 3;
            const mw = muscleWeights[v];
            const mi = mw > 1e-4 ? muscleIndices[v] : -1;
            mvF32[o20 + lane] = restNormals[v3];
            mvF32[o20 + 4 + lane] = restNormals[v3 + 1];
            mvF32[o20 + 8 + lane] = restNormals[v3 + 2];
            mvI32[o20 + 12 + lane] = mi >= 0 ? mi * 16 : -1;
            mvF32[o20 + 16 + lane] = mw;
          } else {
            mvF32[o20 + lane] = 0;
            mvF32[o20 + 4 + lane] = 0;
            mvF32[o20 + 8 + lane] = 0;
            mvI32[o20 + 12 + lane] = -1;
            mvF32[o20 + 16 + lane] = 0;
          }
        }
      }
    }

    let voxBindPtr = 0;
    let voxDispPtr = 0;
    let voxDisp: Float32Array = new Float32Array(0);
    let pullSlotsPtr = 0;
    let skinPullPtr = 0;
    let skinPull: Float32Array = new Float32Array(0);
    if (kVox > 0 && voxelIndices && voxelWeights) {
      voxBindPtr = arena.allocBytes(vCount * kVox * 8);
      voxDispPtr = arena.allocBytes((voxDispCount + 1) * 12 + 4);
      voxDisp = arena.f32(voxDispPtr, voxDispCount * 3);
      const dummyVoxOff = voxDispCount * 12;
      const vbI32 = arena.i32(voxBindPtr, vCount * kVox * 2);
      const vbF32 = arena.f32(voxBindPtr, vCount * kVox * 2);
      const isFasciaMesh = kVox === 4 && Boolean(tractStrength);
      for (let v = 0; v < vCount; v++) {
        const mob = fatMobility ? fatMobility[v] : 1.0;
        const scale = isFasciaMesh
          ? 0.94 * mob * (1.0 - tractStrength![v] * 0.06)
          : mob;
        const baseSlot = v * kVox;
        const baseOut = baseSlot * 2;
        if (!isFasciaMesh && mob <= 0.005) {
          vbI32[baseOut] = -1;
          vbF32[baseOut + 1] = 0;
          continue;
        }
        let ended = false;
        for (let k = 0; k < kVox; k++) {
          const vi = ended ? -1 : voxelIndices[baseSlot + k];
          const out = baseOut + k * 2;
          if (vi < 0) {
            ended = true;
            if (k === 0) {
              vbI32[out] = -1;
              vbF32[out + 1] = 0;
              break;
            }
            vbI32[out] = dummyVoxOff;
            vbF32[out + 1] = 0;
          } else {
            vbI32[out] = vi * 12;
            vbF32[out + 1] = voxelWeights[baseSlot + k] * scale;
          }
        }
      }

      if (pullReady) {
        pullSlotsPtr = arena.allocBytes(vCount * pullSlotFloats * 4);
        skinPullPtr = arena.allocBytes((voxDispCount + 1) * 16);
        skinPull = arena.f32(skinPullPtr, voxDispCount * 3);
        const psI32 = arena.i32(pullSlotsPtr, vCount * pullSlotFloats);
        const psF32 = arena.f32(pullSlotsPtr, vCount * pullSlotFloats);
        for (let v = 0; v < vCount; v++) {
          const mob = fatMobility ? fatMobility[v] : 1.0;
          const base = v * pullSlotFloats;
          if (mob <= 0.01) {
            psF32[base] = 0;
            psI32[base + 1] = -1;
            continue;
          }
          psF32[base] = mob;
          const vBase = v * kVox;
          for (let k = 0; k < kVox; k++) {
            const vi = voxelIndices[vBase + k];
            const out = base + 1 + k * 2;
            if (vi < 0) {
              psI32[out] = -1;
              psF32[out + 1] = 0;
              break;
            }
            psI32[out] = vi * 16;
            psF32[out + 1] = voxelWeights[vBase + k];
          }
        }
      }
    }

    let foldVertsPtr = 0;
    let foldFlagsPtr = 0;
    let foldEdgesPtr = 0;
    let foldTrisPtr = 0;
    let foldActiveVertsPtr = 0;
    let creaseAuxPtr = 0;
    let activeTrisPtr = 0;
    let creaseParamsPtr = 0;
    let creaseParams: Float32Array = new Float32Array(0);
    if (creaseReady && skinZones) {
      foldVertsPtr = arena.allocBytes(fvLen * 4);
      foldFlagsPtr = arena.allocBytes(fvLen);
      foldEdgesPtr = arena.allocBytes(feBlockCount * 64);
      foldTrisPtr = arena.allocBytes(Math.max(1, ftLen) * 12);
      foldActiveVertsPtr = arena.allocBytes(fvLen * 8);
      creaseAuxPtr = arena.allocBytes(fvPadded * 12);
      activeTrisPtr = arena.allocBytes(Math.max(1, ftLen) * 4);
      creaseParamsPtr = arena.allocBytes(40);
      creaseParams = arena.f32(creaseParamsPtr, 10);

      const fvI32 = arena.i32(foldVertsPtr, fvLen);
      const ffU8 = arena.u8(foldFlagsPtr, fvLen);
      const foldLocalIdx = new Int32Array(vCount);
      for (let i = 0; i < fvLen; i++) {
        const v = fVerts[i];
        const z = skinZones[v];
        foldLocalIdx[v] = i;
        fvI32[i] = v * 16;
        ffU8[i] = (isCreaseZone(z) ? 1 : 0) | (isFoldZone(z) ? 2 : 0);
      }
      if (feLen > 0) {
        const feI32 = arena.i32(foldEdgesPtr, feBlockCount * 16);
        const feF32 = arena.f32(foldEdgesPtr, feBlockCount * 16);
        for (let b = 0; b < feBlockCount; b++) {
          const o16 = b * 16;
          for (let lane = 0; lane < 4; lane++) {
            const idx = b * 4 + lane;
            if (idx < feLen) {
              const va = fEdgeA[idx];
              const vb = fEdgeB[idx];
              feI32[o16 + lane] = va * 16;
              feI32[o16 + 4 + lane] = vb * 16;
              feF32[o16 + 8 + lane] = fEdgeInvSq[idx];
              feI32[o16 + 12 + lane] = foldLocalIdx[va] | (foldLocalIdx[vb] << 16);
            } else {
              feI32[o16 + lane] = 0;
              feI32[o16 + 4 + lane] = 0;
              feF32[o16 + 8 + lane] = -1;
              feI32[o16 + 12 + lane] = 0;
            }
          }
        }
      }
      if (ftLen > 0) {
        const ftI32 = arena.i32(foldTrisPtr, ftLen * 3);
        for (let i = 0; i < ftLen; i++) {
          const o = i * 3;
          ftI32[o] = foldLocalIdx[fTriA[i]] * 4;
          ftI32[o + 1] = foldLocalIdx[fTriB[i]] * 4;
          ftI32[o + 2] = foldLocalIdx[fTriC[i]] * 4;
        }
      }
    }

    let cleftVertsPtr = 0;
    let cleftParamsPtr = 0;
    let cleftParams: Float32Array = new Float32Array(0);
    if (cleftReady && skinZones) {
      cleftVertsPtr = arena.allocBytes(cleftLen * 16);
      cleftParamsPtr = arena.allocBytes(72);
      cleftParams = arena.f32(cleftParamsPtr, 18);
      const cvI32 = arena.i32(cleftVertsPtr, cleftLen * 4);
      const cvF32 = arena.f32(cleftVertsPtr, cleftLen * 4);
      for (let i = 0; i < cleftLen; i++) {
        const v = cleftVerts[i];
        const zId = skinZones[v];
        const legFlag =
          zId === SKIN_ZONE_THIGH_L ||
          zId === SKIN_ZONE_THIGH_R ||
          zId === SKIN_ZONE_HIP_CREASE_L ||
          zId === SKIN_ZONE_HIP_CREASE_R
            ? 1
            : zId === SKIN_ZONE_PELVIS_ABDOMEN
              ? 2
              : 0;
        const o4 = i * 4;
        cvI32[o4] = v * 16;
        cvF32[o4 + 1] = restPositions[v * 3];
        cvI32[o4 + 2] = legFlag;
        cvI32[o4 + 3] = 0;
      }
    }

    wasm = {
      arena,
      posPtr,
      normPtr,
      edgeScreenPtr,
      edgePayloadPtr,
      denseEdgesPtr,
      colorEndsPtr,
      colorCount: colorOrder.length,
      overflowStartPtr,
      dummyVertByteOff,
      lastDenseBytes: -1,
      triByteIdxPtr,
      accumPtr,
      partFlagsPtr,
      surfBucketMetaPtr,
      surfBucketVertsPtr,
      infDummyVertByteOff,
      capPtr,
      partOffPtr,
      partListPtr,
      creaseOffPtr,
      creaseListPtr,
      jointsPtr,
      hasDqs: canPackDqs,
      dqsVertsPtr,
      dqsPosPtr,
      dqsPos,
      dqPtr,
      dq,
      hasMuscle: canPackMuscle,
      musVertsPtr,
      musStatePtr,
      musState,
      musCapacity,
      kVox,
      voxBindPtr,
      voxDispPtr,
      voxDisp,
      voxDispCount,
      pullReady,
      pullSlotsPtr,
      skinPullPtr,
      skinPull,
      creaseReady,
      foldVertsPtr,
      foldFlagsPtr,
      fvLen,
      foldEdgesPtr,
      feLen,
      foldTrisPtr,
      ftLen,
      foldActiveVertsPtr,
      creaseAuxPtr,
      activeTrisPtr,
      creaseParamsPtr,
      creaseParams,
      cleftReady,
      cleftVertsPtr,
      cleftLen,
      cleftParamsPtr,
      cleftParams,
      pos: arena.f32(posPtr, vCount * 3),
      norm: arena.f32(normPtr, vCount * 3),
      accum: arena.f32(accumPtr, paddedVertCount * 4),
      partFlags: arena.u8(partFlagsPtr, vCount),
      surfBucketMeta: arena.i32(surfBucketMetaPtr, 18 * 4),
      surfBucketVerts: arena.i32(surfBucketVertsPtr, surfBucketMaxVerts),
      partFlagsReady: false,
      capData: arena.f32(capPtr, 12 * 16),
      partOff: arena.u8(partOffPtr, 16),
      partList: arena.u8(partListPtr, 112),
      creaseOff: arena.u8(creaseOffPtr, 16),
      creaseList: arena.u8(creaseListPtr, 112),
      joints: arena.f32(jointsPtr, 20),
      triCount,
      canPackU16,
    };
  }
  fVerts = [];
  fEdgeA = [];
  fEdgeB = [];
  fEdgeInvSq = [];
  fTriA = [];
  fTriB = [];
  fTriC = [];
  cleftVerts = [];

  const cache: SkinEdgeCache = {
    vertexCount: vCount,
    edgeCount,
    paddedEdgeCount,
    edgeA,
    edgeB,
    edgeA3,
    edgeB3,
    restLen,
    restLenSq,
    invRestLen,
    edgeFa,
    edgeFb,
    posedPos: new Float32Array(vCount * 3),
    posedBoneSnap: new Float32Array(32 * 16),
    posedBoneCount: -1,
    accum: new Float32Array(vCount * 3),
    weightSum: new Float32Array(vCount),
    seedVert: new Uint8Array(vCount),
    seedVertList: new Int32Array(vCount),
    smoothEdges: new Int32Array(edgeCount),
    wasm,
  };
  _skinEdgeCache.set(skinData, cache);
  return cache;
}

function isSamePoseSnap(cache: SkinEdgeCache, boneSkinMatrices: Float32Array, boneCount: number): boolean {
  if (cache.posedBoneCount !== boneCount) return false;
  const snap = cache.posedBoneSnap;
  const floatCount = boneCount * 16;
  for (let i = 0; i < floatCount; i++) {
    if (snap[i] !== boneSkinMatrices[i]) return false;
  }
  return true;
}

function recordPoseSnap(cache: SkinEdgeCache, boneSkinMatrices: Float32Array, boneCount: number): void {
  const snap = cache.posedBoneSnap;
  const floatCount = boneCount * 16;
  for (let i = 0; i < floatCount; i++) {
    snap[i] = boneSkinMatrices[i];
  }
  cache.posedBoneCount = boneCount;
}

/**
 * Evaluates DQS posed positions for `skinData` into `outPos` (unrolled 4-bone blend).
 */
export function evalSkinDqsPositionsInto(
  skinData: UnifiedSkinMeshData,
  boneSkinMatrices: Float32Array,
  outPos: Float32Array,
): void {
  const { dq, boneCount } = getSharedBoneDualQuats(boneSkinMatrices);
  const { restPositions, boneIndices, boneWeights } = skinData;
  const vCount = restPositions.length / 3;
  const w = getSkinEdgeCache(skinData).wasm;
  if (w && w.hasDqs && boneCount <= MAX_WASM_BONES) {
    w.dq.set(dq.subarray(0, boneCount * 8));
    if (outPos === w.dqsPos) {
      w.arena.exports.evalDqsBlend(w.dqsVertsPtr, w.dqPtr, w.dqsPosPtr, vCount, 0, 0, 0, 0);
    } else {
      w.arena.exports.evalDqsBlend(w.dqsVertsPtr, w.dqPtr, w.posPtr, vCount, 0, 0, 0, 0);
      if (outPos !== w.pos) {
        w.arena.exports.pack16To12(w.posPtr, vCount);
        outPos.set(w.pos);
      }
    }
    return;
  }

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const rx = restPositions[v3];
    const ry = restPositions[v3 + 1];
    const rz = restPositions[v3 + 2];

    const v4 = v * 4;
    const bw0 = boneWeights[v4];
    const d0 = boneIndices[v4] * 8;
    const r0x = dq[d0];
    const r0y = dq[d0 + 1];
    const r0z = dq[d0 + 2];
    const r0w = dq[d0 + 3];

    let brx = r0x * bw0;
    let bry = r0y * bw0;
    let brz = r0z * bw0;
    let brw = r0w * bw0;
    let bdx = dq[d0 + 4] * bw0;
    let bdy = dq[d0 + 5] * bw0;
    let bdz = dq[d0 + 6] * bw0;
    let bdw = dq[d0 + 7] * bw0;

    const bw1 = boneWeights[v4 + 1];
    if (bw1 > 0.0001) {
      const d1 = boneIndices[v4 + 1] * 8;
      const qx = dq[d1], qy = dq[d1 + 1], qz = dq[d1 + 2], qw = dq[d1 + 3];
      const s1 = r0x * qx + r0y * qy + r0z * qz + r0w * qw < 0 ? -bw1 : bw1;
      brx += qx * s1; bry += qy * s1; brz += qz * s1; brw += qw * s1;
      bdx += dq[d1 + 4] * s1; bdy += dq[d1 + 5] * s1; bdz += dq[d1 + 6] * s1; bdw += dq[d1 + 7] * s1;

      const bw2 = boneWeights[v4 + 2];
      if (bw2 > 0.0001) {
        const d2 = boneIndices[v4 + 2] * 8;
        const q2x = dq[d2], q2y = dq[d2 + 1], q2z = dq[d2 + 2], q2w = dq[d2 + 3];
        const s2 = r0x * q2x + r0y * q2y + r0z * q2z + r0w * q2w < 0 ? -bw2 : bw2;
        brx += q2x * s2; bry += q2y * s2; brz += q2z * s2; brw += q2w * s2;
        bdx += dq[d2 + 4] * s2; bdy += dq[d2 + 5] * s2; bdz += dq[d2 + 6] * s2; bdw += dq[d2 + 7] * s2;

        const bw3 = boneWeights[v4 + 3];
        if (bw3 > 0.0001) {
          const d3 = boneIndices[v4 + 3] * 8;
          const q3x = dq[d3], q3y = dq[d3 + 1], q3z = dq[d3 + 2], q3w = dq[d3 + 3];
          const s3 = r0x * q3x + r0y * q3y + r0z * q3z + r0w * q3w < 0 ? -bw3 : bw3;
          brx += q3x * s3; bry += q3y * s3; brz += q3z * s3; brw += q3w * s3;
          bdx += dq[d3 + 4] * s3; bdy += dq[d3 + 5] * s3; bdz += dq[d3 + 6] * s3; bdw += dq[d3 + 7] * s3;
        }
      }
      const rLen = Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw);
      const normR = rLen > 0 ? 1.0 / rLen : 1.0;
      brx *= normR; bry *= normR; brz *= normR; brw *= normR;
      bdx *= normR; bdy *= normR; bdz *= normR; bdw *= normR;
    }

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    outPos[v3] = rx + 2.0 * (bry * uz - brz * uy) + tx;
    outPos[v3 + 1] = ry + 2.0 * (brz * ux - brx * uz) + ty;
    outPos[v3 + 2] = rz + 2.0 * (brx * uy - bry * ux) + tz;
  }
}

/**
 * Returns cached DQS posed positions if `computeSkinToFatCoupling` already evaluated
 * them for the exact same `boneSkinMatrices`, otherwise returns `null`.
 */
export function getCachedSkinDqsPositions(
  skinData: UnifiedSkinMeshData,
  boneSkinMatrices: Float32Array,
): Float32Array | null {
  const cache = _skinEdgeCache.get(skinData);
  if (!cache) return null;
  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  if (!isSamePoseSnap(cache, boneSkinMatrices, boneCount)) return null;
  return cache.wasm && cache.wasm.hasDqs ? cache.wasm.dqsPos : cache.posedPos;
}

const SKIN_TO_FAT_STRIDE = 2;

/**
 * Skin -> Fat coupling: measures DQS surface edge strain across bending joints
 * and scatters elastic membrane tension vectors into underlying fat voxels (`sim.skinPullForce`).
 * Recomputes every 2nd step (caching `posedPos` for `deformSkinMesh` to reuse) so membrane
 * strain stays closely in phase even at high run speeds.
 */
export function computeSkinToFatCoupling(
  skinData: UnifiedSkinMeshData | null | undefined,
  boneSkinMatrices: Float32Array,
  sim: FatSimBuffers,
  active: boolean,
): void {
  const nVox = sim.voxelCount;
  if (!active || !skinData || nVox === 0 || sim.skinPullForce.length < nVox * 3) {
    sim.skinPullForce.fill(0);
    return;
  }

  if (sim.hasPrevFrame && (sim.stepCounter % SKIN_TO_FAT_STRIDE) !== 0) {
    return;
  }

  const cache = getSkinEdgeCache(skinData);
  const { edgeCount, edgeA, edgeB, edgeA3, edgeB3, restLen, restLenSq, posedPos, accum, weightSum } =
    cache;
  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  const samePose = isSamePoseSnap(cache, boneSkinMatrices, boneCount);
  const w = cache.wasm;
  const useWasmDqs = Boolean(w && w.hasDqs && w.canPackU16);
  if (!samePose) {
    if (useWasmDqs && w) {
      evalSkinDqsPositionsInto(skinData, boneSkinMatrices, w.dqsPos);
    } else {
      evalSkinDqsPositionsInto(skinData, boneSkinMatrices, posedPos);
    }
    recordPoseSnap(cache, boneSkinMatrices, boneCount);
  }

  let strainAccum = accum;
  let strainWeight = weightSum;
  if (w) {
    const strainPosPtr = useWasmDqs ? w.dqsPosPtr : w.posPtr;
    if (!useWasmDqs) {
      w.pos.set(posedPos);
      w.arena.exports.unpack12To16(w.posPtr, cache.vertexCount);
    }
    w.arena.exports.skinEdgeStrain(
      strainPosPtr,
      w.edgeScreenPtr,
      w.edgePayloadPtr,
      w.accumPtr,
      cache.paddedEdgeCount,
      cache.vertexCount,
    );
    if (w.pullReady && nVox <= w.voxDispCount) {
      w.arena.exports.skinScatterPull(
        w.accumPtr,
        w.pullSlotsPtr,
        w.skinPullPtr,
        cache.vertexCount,
        nVox,
        w.kVox,
      );
      if (nVox === w.voxDispCount) {
        sim.skinPullForce.set(w.skinPull);
      } else {
        sim.skinPullForce.set(w.skinPull.subarray(0, nVox * 3));
      }
      return;
    }
    const wAcc = w.accum;
    for (let v = 0; v < cache.vertexCount; v++) {
      const a4 = v * 4;
      const a3 = v * 3;
      strainAccum[a3] = wAcc[a4];
      strainAccum[a3 + 1] = wAcc[a4 + 1];
      strainAccum[a3 + 2] = wAcc[a4 + 2];
      strainWeight[v] = wAcc[a4 + 3];
    }
  } else {
    accum.fill(0);
    weightSum.fill(0);
    for (let e = 0; e < edgeCount; e++) {
      const a3 = edgeA3[e];
      const b3 = edgeB3[e];
      const dx = posedPos[b3] - posedPos[a3];
      const dy = posedPos[b3 + 1] - posedPos[a3 + 1];
      const dz = posedPos[b3 + 2] - posedPos[a3 + 2];
      const dSq = dx * dx + dy * dy + dz * dz;
      const rSq = restLenSq[e];
      if (dSq < 1e-12 || (dSq > 0.964324 * rSq && dSq < 1.036324 * rSq)) continue;
      const curLen = Math.sqrt(dSq);
      const rest = restLen[e];
      const strain = (curLen - rest) / rest;
      if (strain > -0.018 && strain < 0.018) continue;

      const pullScale = (clamp(strain, -0.55, 1.35) * 0.082) / curLen;
      const fx = dx * pullScale;
      const fy = dy * pullScale;
      const fz = dz * pullScale;
      const a = edgeA[e];
      const b = edgeB[e];
      accum[a3] += fx;
      accum[a3 + 1] += fy;
      accum[a3 + 2] += fz;
      weightSum[a] += 1;
      accum[b3] -= fx;
      accum[b3 + 1] -= fy;
      accum[b3 + 2] -= fz;
      weightSum[b] += 1;
    }
  }

  if (_voxelWeightAccum.length < nVox) {
    _voxelWeightAccum = new Float32Array(nVox);
  }
  _voxelWeightAccum.fill(0, 0, nVox);
  const skinPullForce = sim.skinPullForce;
  skinPullForce.fill(0);

  const { voxelIndices, voxelWeights, fatMobility } = skinData;
  const vCount = cache.vertexCount;
  for (let v = 0; v < vCount; v++) {
    const cnt = strainWeight[v];
    if (cnt === 0) continue;
    const mob = fatMobility[v];
    if (mob <= 0.01) continue;
    const v3 = v * 3;
    const scale = mob / cnt;
    const px = strainAccum[v3] * scale;
    const py = strainAccum[v3 + 1] * scale;
    const pz = strainAccum[v3 + 2] * scale;
    const v6 = v * 6;
    for (let k = 0; k < 6; k++) {
      const vi = voxelIndices[v6 + k];
      if (vi < 0 || vi >= nVox) break;
      const vw = voxelWeights[v6 + k];
      if (vw <= 1e-5) continue;
      const vi3 = vi * 3;
      skinPullForce[vi3] += px * vw;
      skinPullForce[vi3 + 1] += py * vw;
      skinPullForce[vi3 + 2] += pz * vw;
      _voxelWeightAccum[vi] += vw;
    }
  }

  const maxPull = 0.105;
  const maxPullSq = maxPull * maxPull;
  for (let i = 0; i < nVox; i++) {
    const w = _voxelWeightAccum[i];
    if (w <= 1e-5) continue;
    const i3 = i * 3;
    const inv = w > 1 ? 1 / w : 1;
    let px = skinPullForce[i3] * inv;
    let py = skinPullForce[i3 + 1] * inv;
    let pz = skinPullForce[i3 + 2] * inv;
    const lenSq = px * px + py * py + pz * pz;
    if (lenSq > maxPullSq) {
      const s = maxPull / Math.sqrt(lenSq);
      px *= s;
      py *= s;
      pz *= s;
    }
    skinPullForce[i3] = px;
    skinPullForce[i3 + 1] = py;
    skinPullForce[i3 + 2] = pz;
  }
}

/**
 * Fat <-> Skin tangential membrane strain relaxation: redistributes localized over-stretch
 * or over-compression across neighboring triangles using direct alternating Gauss-Seidel PBD
 * passes over pre-packed unique edges (no per-call halo copy overhead).
 */
export function applySkinMembraneStretchCoupling(
  skinData: StretchCouplableMesh,
  outPositions: Float32Array,
  iterations = 4,
  stiffBoost = 1.0,
  smoothPasses = 1,
  skipLowBand = false,
  reuseActiveEdges = false,
): void {
  if (iterations <= 0) return;
  const cache = getSkinEdgeCache(skinData);
  const {
    edgeCount,
    edgeA,
    edgeB,
    edgeA3,
    edgeB3,
    restLen,
    restLenSq,
    invRestLen,
    edgeFa,
    edgeFb,
    seedVert,
    seedVertList,
    smoothEdges,
    accum,
    weightSum,
  } = cache;

  const sHigh = Math.min(0.98, 0.90 * stiffBoost);
  const sMid = Math.min(0.92, 0.58 * stiffBoost);
  const sLow = Math.min(0.45, 0.16 * stiffBoost);
  const sComp = Math.min(0.65, 0.24 * stiffBoost);

  const trackSeeds = smoothPasses > 0;
  if (!trackSeeds && cache.wasm) {
    const w = cache.wasm;
    const inPlace = outPositions === w.pos;
    if (!inPlace) {
      w.pos.set(outPositions);
      w.arena.exports.unpack12To16(w.posPtr, cache.vertexCount);
    }
    // Compacted multi-pass stretch: apply mid/high-band relaxation across active edges only
    // after pass 0 (eliminates ~68% of sqrt/div work while keeping vertex deviation <0.25mm).
    const compactLow = iterations >= 2 || skipLowBand ? 0.0 : sLow;
    const collectHiSq = iterations >= 2 ? 1.525 : 0.0;
    const reuseDenseBytes = reuseActiveEdges && w.lastDenseBytes >= 0 ? w.lastDenseBytes : -1;
    const ret = w.arena.exports.skinStretchGs(
      w.posPtr,
      w.edgeScreenPtr,
      w.edgePayloadPtr,
      w.denseEdgesPtr,
      w.colorEndsPtr,
      w.colorCount,
      w.overflowStartPtr,
      w.dummyVertByteOff,
      sHigh,
      sMid,
      compactLow,
      sComp,
      iterations,
      collectHiSq,
      reuseDenseBytes,
    );
    if (collectHiSq > 0 && reuseDenseBytes < 0) {
      w.lastDenseBytes = ret;
    }
    if (!inPlace) {
      w.arena.exports.pack16To12(w.posPtr, cache.vertexCount);
      outPositions.set(w.pos);
    }
    return;
  }
  let seedVertCount = 0;
  let smoothEdgeCount = 0;
  if (trackSeeds) {
    seedVert.fill(0);
  }

  for (let iter = 0; iter < iterations; iter++) {
    let movedCount = 0;
    const recordSeedThisIter = trackSeeds && iter === 0;
    if ((iter & 1) === 0) {
      for (let e = 0; e < edgeCount; e++) {
        const a3 = edgeA3[e];
        const b3 = edgeB3[e];
        const dx = outPositions[b3] - outPositions[a3];
        const dy = outPositions[b3 + 1] - outPositions[a3 + 1];
        const dz = outPositions[b3 + 2] - outPositions[a3 + 2];
        const dSq = dx * dx + dy * dy + dz * dz;
        const rSq = restLenSq[e];
        if (dSq < 1e-12) continue;

        if (recordSeedThisIter && (dSq > 1.44 * rSq || dSq < 0.52 * rSq)) {
          const a = edgeA[e];
          const b = edgeB[e];
          if (seedVert[a] === 0) {
            seedVert[a] = 1;
            seedVertList[seedVertCount++] = a;
          }
          if (seedVert[b] === 0) {
            seedVert[b] = 1;
            seedVertList[seedVertCount++] = b;
          }
          smoothEdges[smoothEdgeCount++] = e;
        }

        if (dSq <= 1.08 * rSq && dSq >= 0.25 * rSq) continue;

        const curLen = Math.sqrt(dSq);
        const rest = restLen[e];
        const ratio = curLen * invRestLen[e];
        let targetLen: number;
        let stiff: number;
        if (ratio > 1.48) {
          const extra = (ratio - 1.40) * 0.04;
          targetLen = rest * (1.40 + (extra < 0.16 ? extra : 0.16));
          stiff = sHigh;
        } else if (ratio > 1.24) {
          targetLen = rest * (1.20 + (ratio - 1.20) * 0.25);
          stiff = sMid;
        } else if (ratio > 1.03) {
          targetLen = rest * (1.0 + (ratio - 1.0) * 0.45);
          stiff = sLow;
        } else if (ratio < 0.48) {
          targetLen = rest * 0.50;
          stiff = sComp;
        } else {
          continue;
        }

        const corr = ((curLen - targetLen) / curLen) * stiff;
        const ca = corr * edgeFa[e];
        const cb = corr * edgeFb[e];
        outPositions[a3] += dx * ca;
        outPositions[a3 + 1] += dy * ca;
        outPositions[a3 + 2] += dz * ca;
        outPositions[b3] -= dx * cb;
        outPositions[b3 + 1] -= dy * cb;
        outPositions[b3 + 2] -= dz * cb;
        movedCount++;
      }
    } else {
      for (let e = edgeCount - 1; e >= 0; e--) {
        const a3 = edgeA3[e];
        const b3 = edgeB3[e];
        const dx = outPositions[b3] - outPositions[a3];
        const dy = outPositions[b3 + 1] - outPositions[a3 + 1];
        const dz = outPositions[b3 + 2] - outPositions[a3 + 2];
        const dSq = dx * dx + dy * dy + dz * dz;
        const rSq = restLenSq[e];
        if (dSq < 1e-12 || (dSq <= 1.08 * rSq && dSq >= 0.25 * rSq)) continue;

        const curLen = Math.sqrt(dSq);
        const rest = restLen[e];
        const ratio = curLen * invRestLen[e];
        let targetLen: number;
        let stiff: number;
        if (ratio > 1.48) {
          const extra = (ratio - 1.40) * 0.04;
          targetLen = rest * (1.40 + (extra < 0.16 ? extra : 0.16));
          stiff = sHigh;
        } else if (ratio > 1.24) {
          targetLen = rest * (1.20 + (ratio - 1.20) * 0.25);
          stiff = sMid;
        } else if (ratio > 1.03) {
          targetLen = rest * (1.0 + (ratio - 1.0) * 0.45);
          stiff = sLow;
        } else if (ratio < 0.48) {
          targetLen = rest * 0.50;
          stiff = sComp;
        } else {
          continue;
        }

        const corr = ((curLen - targetLen) / curLen) * stiff;
        const ca = corr * edgeFa[e];
        const cb = corr * edgeFb[e];
        outPositions[a3] += dx * ca;
        outPositions[a3 + 1] += dy * ca;
        outPositions[a3 + 2] += dz * ca;
        outPositions[b3] -= dx * cb;
        outPositions[b3 + 1] -= dy * cb;
        outPositions[b3 + 2] -= dz * cb;
        movedCount++;
      }
    }
    if (movedCount === 0) break;
  }

  if (!trackSeeds || seedVertCount === 0 || smoothEdgeCount === 0) return;

  const { fatMobility } = skinData;
  const totalPasses = smoothPasses >= 2 ? 2 : 1;
  for (let pass = 0; pass < totalPasses; pass++) {
    for (let i = 0; i < seedVertCount; i++) {
      const v = seedVertList[i];
      const v3 = v * 3;
      accum[v3] = 0;
      accum[v3 + 1] = 0;
      accum[v3 + 2] = 0;
      weightSum[v] = 0;
    }
    for (let s = 0; s < smoothEdgeCount; s++) {
      const e = smoothEdges[s];
      const a = edgeA[e];
      const b = edgeB[e];
      const a3 = edgeA3[e];
      const b3 = edgeB3[e];
      accum[a3] += outPositions[b3];
      accum[a3 + 1] += outPositions[b3 + 1];
      accum[a3 + 2] += outPositions[b3 + 2];
      weightSum[a] += 1;
      accum[b3] += outPositions[a3];
      accum[b3 + 1] += outPositions[a3 + 1];
      accum[b3 + 2] += outPositions[a3 + 2];
      weightSum[b] += 1;
    }
    const gain = pass === 0 ? (totalPasses === 1 ? 0.22 : 0.30) : -0.18;
    for (let i = 0; i < seedVertCount; i++) {
      const v = seedVertList[i];
      const cnt = weightSum[v];
      if (cnt === 0) continue;
      const mob = fatMobility ? fatMobility[v] : 1.0;
      if (mob < 0.05) continue;
      const v3 = v * 3;
      const inv = 1 / cnt;
      const k = gain * (0.4 + 0.6 * mob);
      outPositions[v3] += (accum[v3] * inv - outPositions[v3]) * k;
      outPositions[v3 + 1] += (accum[v3 + 1] * inv - outPositions[v3 + 1]) * k;
      outPositions[v3 + 2] += (accum[v3 + 2] * inv - outPositions[v3 + 2]) * k;
    }
  }
}
