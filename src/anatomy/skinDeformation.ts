/*
 * Purpose: Deforms the skin mesh with DQS plus viscoelastic fat displacement.
 * Inputs: UnifiedSkinMeshData, bone skin matrices, voxel displacements, SelfCollisionContext.
 * Outputs: Updated skin vertex positions and recomputed smooth normals.
 * To change fat voxel physics, edit softBody.ts; not this skin-deform module.
 */
import {
  applySurfaceCreaseAndSelfCollision,
  type SelfCollisionContext,
} from './selfCollision';
import {
  applySkinMembraneStretchCoupling,
  evalSkinDqsPositionsInto,
  getCachedSkinDqsPositions,
  getSkinEdgeCache,
} from './skinStretchCoupling';
import { computeVertexNormalsFast } from './surfaceNets';
import type { UnifiedSkinMeshData } from './types';

/**
 * Deforms the unified outer human skin mesh using Dual-Quaternion Skinning (DQS)
 * plus real-time 6-voxel weighted viscoelastic fat displacements (Bone -> Muscle -> Fat -> Skin).
 * Evaluates directly inside the mesh's WebAssembly linear-memory buffer when available so
 * pre-stretch, capsule self-collision pushout, post-stretch, and normal recomputation run
 * zero-copy in single-precision WASM.
 */
export function deformSkinMesh(
  skinData: UnifiedSkinMeshData,
  boneSkinMatrices: Float32Array,
  voxelDisp: Float32Array,
  outPositions: Float32Array,
  outNormals: Float32Array,
  active: boolean,
  selfCollision: SelfCollisionContext | null = null,
): void {
  if (!active) {
    outPositions.set(skinData.restPositions);
    outNormals.set(skinData.restNormals);
    return;
  }

  const { restPositions, indices, voxelIndices, voxelWeights, fatMobility } = skinData;
  const vCount = restPositions.length / 3;
  const edgeCache = getSkinEdgeCache(skinData);
  const wasm = edgeCache.wasm;
  const workPos = wasm ? wasm.pos : outPositions;

  const cachedDqs = getCachedSkinDqsPositions(skinData, boneSkinMatrices);
  if (cachedDqs) {
    if (wasm && cachedDqs === wasm.dqsPos) {
      wasm.arena.exports.copyBytesV128(wasm.posPtr, wasm.dqsPosPtr, vCount * 16);
    } else {
      workPos.set(cachedDqs);
      if (wasm) wasm.arena.exports.unpack12To16(wasm.posPtr, vCount);
    }
  } else {
    evalSkinDqsPositionsInto(skinData, boneSkinMatrices, workPos);
  }

  if (wasm && wasm.kVox === 6 && voxelDisp.length >= wasm.voxDispCount * 3) {
    wasm.voxDisp.set(voxelDisp.subarray(0, wasm.voxDispCount * 3));
    wasm.arena.exports.addFatDisp(wasm.posPtr, wasm.voxBindPtr, wasm.voxDispPtr, vCount, 6);
  } else {
    if (wasm) wasm.arena.exports.pack16To12(wasm.posPtr, vCount);
    for (let v = 0; v < vCount; v++) {
      const mob = fatMobility[v];
      if (mob <= 0.005) continue;
      const v6 = v * 6;
      const vi0 = voxelIndices[v6];
      if (vi0 < 0) continue;
      let jx = voxelDisp[vi0 * 3] * voxelWeights[v6];
      let jy = voxelDisp[vi0 * 3 + 1] * voxelWeights[v6];
      let jz = voxelDisp[vi0 * 3 + 2] * voxelWeights[v6];
      for (let k = 1; k < 6; k++) {
        const vi = voxelIndices[v6 + k];
        if (vi < 0) break;
        const vw = voxelWeights[v6 + k];
        const vi3 = vi * 3;
        jx += voxelDisp[vi3] * vw;
        jy += voxelDisp[vi3 + 1] * vw;
        jz += voxelDisp[vi3 + 2] * vw;
      }
      const v3 = v * 3;
      workPos[v3] += jx * mob;
      workPos[v3 + 1] += jy * mob;
      workPos[v3 + 2] += jz * mob;
    }
    if (wasm) wasm.arena.exports.unpack12To16(wasm.posPtr, vCount);
  }

  applySkinMembraneStretchCoupling(skinData, workPos, 6, 1.15, 0);

  applySurfaceCreaseAndSelfCollision(
    selfCollision,
    skinData.skinZones,
    workPos,
    indices,
    false,
    restPositions,
    wasm,
  );

  applySkinMembraneStretchCoupling(skinData, workPos, 6, 1.15, 0);

  if (wasm) {
    wasm.arena.exports.computeNormals(
      wasm.posPtr,
      wasm.triByteIdxPtr,
      wasm.normPtr,
      vCount,
      wasm.triCount,
    );
    outPositions.set(wasm.pos);
    outNormals.set(wasm.norm);
  } else {
    computeVertexNormalsFast(outPositions, indices, outNormals);
  }
}
