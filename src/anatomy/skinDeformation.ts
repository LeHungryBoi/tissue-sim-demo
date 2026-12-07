/*
 * Purpose: Deforms the skin mesh with DQS plus viscoelastic fat displacement.
 * Inputs: UnifiedSkinMeshData, bone skin matrices, FatSimBuffers, fat voxels, poke input.
 * Outputs: Updated skin vertex positions and recomputed normals.
 * To change fat voxel physics, edit softBody.ts; not this skin-deform module.
 */
import {
  applySurfaceCreaseAndSelfCollision,
  type SelfCollisionContext,
} from './selfCollision';
import { applySkinMembraneStretchCoupling } from './skinStretchCoupling';
import { computeVertexNormalsFast } from './surfaceNets';
import type { UnifiedSkinMeshData } from './types';

const _dqBones = new Float32Array(32 * 8);
let _fatDispBufA = new Float32Array(0);
let _fatDispBufB = new Float32Array(0);
let _fatNeighborCount = new Uint16Array(0);

/**
 * Deforms the unified outer human skin mesh using Dual-Quaternion Skinning (DQS)
 * plus real-time 6-voxel weighted viscoelastic fat displacements (Bone -> Muscle -> Fat -> Skin).
 * DQS preserves joint volume cleanly at elbows, shoulders, hips, and knees without LBS candy-wrapper collapse.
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

  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  for (let b = 0; b < boneCount; b++) {
    const mOff = b * 16;
    const dOff = b * 8;
    const m0 = boneSkinMatrices[mOff + 0],
      m1 = boneSkinMatrices[mOff + 1],
      m2 = boneSkinMatrices[mOff + 2];
    const m4 = boneSkinMatrices[mOff + 4],
      m5 = boneSkinMatrices[mOff + 5],
      m6 = boneSkinMatrices[mOff + 6];
    const m8 = boneSkinMatrices[mOff + 8],
      m9 = boneSkinMatrices[mOff + 9],
      m10 = boneSkinMatrices[mOff + 10];
    const tx = boneSkinMatrices[mOff + 12],
      ty = boneSkinMatrices[mOff + 13],
      tz = boneSkinMatrices[mOff + 14];

    const trace = m0 + m5 + m10;
    let qx = 0,
      qy = 0,
      qz = 0,
      qw = 1;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0);
      qw = 0.25 / s;
      qx = (m6 - m9) * s;
      qy = (m8 - m2) * s;
      qz = (m1 - m4) * s;
    } else if (m0 > m5 && m0 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m0 - m5 - m10));
      qw = (m6 - m9) / s;
      qx = 0.25 * s;
      qy = (m4 + m1) / s;
      qz = (m8 + m2) / s;
    } else if (m5 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m5 - m0 - m10));
      qw = (m8 - m2) / s;
      qx = (m4 + m1) / s;
      qy = 0.25 * s;
      qz = (m9 + m6) / s;
    } else {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m10 - m0 - m5));
      qw = (m1 - m4) / s;
      qx = (m8 + m2) / s;
      qy = (m9 + m6) / s;
      qz = 0.25 * s;
    }

    const qInvLen = 1.0 / (Math.hypot(qx, qy, qz, qw) || 1);
    qx *= qInvLen;
    qy *= qInvLen;
    qz *= qInvLen;
    qw *= qInvLen;

    _dqBones[dOff + 0] = qx;
    _dqBones[dOff + 1] = qy;
    _dqBones[dOff + 2] = qz;
    _dqBones[dOff + 3] = qw;
    _dqBones[dOff + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    _dqBones[dOff + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    _dqBones[dOff + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    _dqBones[dOff + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }

  const {
    restPositions,
    indices,
    boneIndices,
    boneWeights,
    voxelIndices,
    voxelWeights,
    fatMobility,
  } = skinData;
  const vCount = restPositions.length / 3;

  if (_fatDispBufA.length < vCount * 3) {
    _fatDispBufA = new Float32Array(vCount * 3);
    _fatDispBufB = new Float32Array(vCount * 3);
    _fatNeighborCount = new Uint16Array(vCount);
  }

  let hasFatDisp = false;

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const rx = restPositions[v3];
    const ry = restPositions[v3 + 1];
    const rz = restPositions[v3 + 2];

    const v4 = v * 4;
    const b0Off = boneIndices[v4] * 8;
    const r0x = _dqBones[b0Off + 0],
      r0y = _dqBones[b0Off + 1],
      r0z = _dqBones[b0Off + 2],
      r0w = _dqBones[b0Off + 3];

    let brx = 0,
      bry = 0,
      brz = 0,
      brw = 0;
    let bdx = 0,
      bdy = 0,
      bdz = 0,
      bdw = 0;

    for (let k = 0; k < 4; k++) {
      const bw = boneWeights[v4 + k];
      if (bw <= 0.0001) continue;
      const dOff = boneIndices[v4 + k] * 8;
      const qrx = _dqBones[dOff + 0],
        qry = _dqBones[dOff + 1],
        qrz = _dqBones[dOff + 2],
        qrw = _dqBones[dOff + 3];
      const sign = r0x * qrx + r0y * qry + r0z * qrz + r0w * qrw < 0 ? -bw : bw;
      brx += qrx * sign;
      bry += qry * sign;
      brz += qrz * sign;
      brw += qrw * sign;
      bdx += _dqBones[dOff + 4] * sign;
      bdy += _dqBones[dOff + 5] * sign;
      bdz += _dqBones[dOff + 6] * sign;
      bdw += _dqBones[dOff + 7] * sign;
    }

    const normR = 1.0 / (Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw) || 1);
    brx *= normR;
    bry *= normR;
    brz *= normR;
    brw *= normR;
    bdx *= normR;
    bdy *= normR;
    bdz *= normR;
    bdw *= normR;

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    outPositions[v3] = rx + 2.0 * (bry * uz - brz * uy) + tx;
    outPositions[v3 + 1] = ry + 2.0 * (brz * ux - brx * uz) + ty;
    outPositions[v3 + 2] = rz + 2.0 * (brx * uy - bry * ux) + tz;

    // 6-voxel subcutaneous fat displacement
    let jx = 0,
      jy = 0,
      jz = 0;
    const mob = fatMobility[v];
    if (mob > 0.005) {
      const v6 = v * 6;
      for (let k = 0; k < 6; k++) {
        const vi = voxelIndices[v6 + k];
        if (vi < 0) break;
        const vw = voxelWeights[v6 + k];
        const vi3 = vi * 3;
        jx += voxelDisp[vi3] * vw;
        jy += voxelDisp[vi3 + 1] * vw;
        jz += voxelDisp[vi3 + 2] * vw;
      }
      jx *= mob;
      jy *= mob;
      jz *= mob;
      if (Math.abs(jx) + Math.abs(jy) + Math.abs(jz) > 1e-6) {
        hasFatDisp = true;
      }
    }
    _fatDispBufA[v3] = jx;
    _fatDispBufA[v3 + 1] = jy;
    _fatDispBufA[v3 + 2] = jz;
  }

  if (hasFatDisp) {
    // Single topological 1-ring Laplacian pass smooths 2cm voxel faceting without muting peak jiggle
    const triCount = indices.length;
    const nCount = _fatNeighborCount;
    _fatDispBufB.fill(0, 0, vCount * 3);
    nCount.fill(0, 0, vCount);
    for (let t = 0; t < triCount; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const a3 = a * 3, b3 = b * 3, c3 = c * 3;
      _fatDispBufB[a3] += _fatDispBufA[b3] + _fatDispBufA[c3];
      _fatDispBufB[a3 + 1] += _fatDispBufA[b3 + 1] + _fatDispBufA[c3 + 1];
      _fatDispBufB[a3 + 2] += _fatDispBufA[b3 + 2] + _fatDispBufA[c3 + 2];
      nCount[a] += 2;

      _fatDispBufB[b3] += _fatDispBufA[a3] + _fatDispBufA[c3];
      _fatDispBufB[b3 + 1] += _fatDispBufA[a3 + 1] + _fatDispBufA[c3 + 1];
      _fatDispBufB[b3 + 2] += _fatDispBufA[a3 + 2] + _fatDispBufA[c3 + 2];
      nCount[b] += 2;

      _fatDispBufB[c3] += _fatDispBufA[a3] + _fatDispBufA[b3];
      _fatDispBufB[c3 + 1] += _fatDispBufA[a3 + 1] + _fatDispBufA[b3 + 1];
      _fatDispBufB[c3 + 2] += _fatDispBufA[a3 + 2] + _fatDispBufA[b3 + 2];
      nCount[c] += 2;
    }
    for (let v = 0; v < vCount; v++) {
      const cnt = nCount[v];
      if (cnt === 0) continue;
      const v3 = v * 3;
      const inv = 1 / cnt;
      _fatDispBufA[v3] = _fatDispBufA[v3] * 0.68 + _fatDispBufB[v3] * inv * 0.32;
      _fatDispBufA[v3 + 1] = _fatDispBufA[v3 + 1] * 0.68 + _fatDispBufB[v3 + 1] * inv * 0.32;
      _fatDispBufA[v3 + 2] = _fatDispBufA[v3 + 2] * 0.68 + _fatDispBufB[v3 + 2] * inv * 0.32;
    }

    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      outPositions[v3] += _fatDispBufA[v3];
      outPositions[v3 + 1] += _fatDispBufA[v3 + 1];
      outPositions[v3 + 2] += _fatDispBufA[v3 + 2];
    }
  }

  applySkinMembraneStretchCoupling(skinData, outPositions, 24);

  applySurfaceCreaseAndSelfCollision(
    selfCollision,
    skinData.skinZones,
    outPositions,
    indices,
    false,
    skinData.restPositions,
  );

  applySkinMembraneStretchCoupling(skinData, outPositions, 16);

  computeVertexNormalsFast(outPositions, indices, outNormals);
}
