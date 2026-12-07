/*
 * Purpose: Bidirectional skin-membrane <-> subcutaneous-fat stretch coupling.
 * Inputs: UnifiedSkinMeshData, posed bone matrices, FatSimBuffers, and live deformed skin positions.
 * Outputs: Skin-to-fat strain forces in sim.skinPullForce and tangential membrane strain relaxation.
 * To change DQS base skinning or voxel weights, edit skinDeformation.ts; not this module.
 */
import { clamp } from './math';
import type { FatSimBuffers } from './softBody';
import type { UnifiedSkinMeshData } from './types';

interface SkinEdgeCache {
  vertexCount: number;
  edgeCount: number;
  edgeA: Uint32Array;
  edgeB: Uint32Array;
  restLen: Float32Array;
  restLenSq: Float32Array;
  invRestLen: Float32Array;
  edgeFa: Float32Array;
  edgeFb: Float32Array;
  posedPos: Float32Array;
  accum: Float32Array;
  weightSum: Float32Array;
  activeVertA: Uint8Array;
  activeVertB: Uint8Array;
  activeVertList: Uint32Array;
  activeEdges: Uint32Array;
  actA3: Uint32Array;
  actB3: Uint32Array;
  actRest: Float32Array;
  actRestSq: Float32Array;
  actInvRest: Float32Array;
  actFa: Float32Array;
  actFb: Float32Array;
}

export interface StretchCouplableMesh {
  restPositions: Float32Array;
  indices: Uint32Array;
  fatMobility?: Float32Array;
}

const _skinEdgeCache = new WeakMap<StretchCouplableMesh, SkinEdgeCache>();
const _dqBones = new Float32Array(32 * 8);
let _voxelWeightAccum = new Float32Array(0);

function getSkinEdgeCache(skinData: StretchCouplableMesh): SkinEdgeCache {
  const existing = _skinEdgeCache.get(skinData);
  const vCount = skinData.restPositions.length / 3;
  if (existing && existing.vertexCount === vCount) return existing;

  const { restPositions, indices, fatMobility } = skinData;
  const seen = new Map<number, number>();
  const edgesA: number[] = [];
  const edgesB: number[] = [];
  const restLens: number[] = [];

  const addEdge = (u: number, v: number) => {
    const lo = u < v ? u : v;
    const hi = u < v ? v : u;
    const key = lo * 1048576 + hi;
    if (seen.has(key)) return;
    seen.set(key, edgesA.length);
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

  const edgeCount = edgesA.length;
  const edgeA = new Uint32Array(edgesA);
  const edgeB = new Uint32Array(edgesB);
  const restLen = new Float32Array(restLens);
  const restLenSq = new Float32Array(edgeCount);
  const invRestLen = new Float32Array(edgeCount);
  const edgeFa = new Float32Array(edgeCount);
  const edgeFb = new Float32Array(edgeCount);
  for (let i = 0; i < edgeCount; i++) {
    const r = restLen[i];
    restLenSq[i] = r * r;
    invRestLen[i] = 1 / r;
    const mobA = fatMobility ? fatMobility[edgeA[i]] : 1.0;
    const mobB = fatMobility ? fatMobility[edgeB[i]] : 1.0;
    const wa = 0.12 + 0.88 * mobA;
    const wb = 0.12 + 0.88 * mobB;
    const invSum = 1 / (wa + wb || 1);
    edgeFa[i] = wa * invSum;
    edgeFb[i] = wb * invSum;
  }

  const cache: SkinEdgeCache = {
    vertexCount: vCount,
    edgeCount,
    edgeA,
    edgeB,
    restLen,
    restLenSq,
    invRestLen,
    edgeFa,
    edgeFb,
    posedPos: new Float32Array(vCount * 3),
    accum: new Float32Array(vCount * 3),
    weightSum: new Float32Array(vCount),
    activeVertA: new Uint8Array(vCount),
    activeVertB: new Uint8Array(vCount),
    activeVertList: new Uint32Array(vCount),
    activeEdges: new Uint32Array(edgeCount),
    actA3: new Uint32Array(edgeCount),
    actB3: new Uint32Array(edgeCount),
    actRest: new Float32Array(edgeCount),
    actRestSq: new Float32Array(edgeCount),
    actInvRest: new Float32Array(edgeCount),
    actFa: new Float32Array(edgeCount),
    actFb: new Float32Array(edgeCount),
  };
  _skinEdgeCache.set(skinData, cache);
  return cache;
}

function evalDqsPositionsInto(
  skinData: UnifiedSkinMeshData,
  boneSkinMatrices: Float32Array,
  outPos: Float32Array,
): void {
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

  const { restPositions, boneIndices, boneWeights } = skinData;
  const vCount = restPositions.length / 3;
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

    outPos[v3] = rx + 2.0 * (bry * uz - brz * uy) + tx;
    outPos[v3 + 1] = ry + 2.0 * (brz * ux - brx * uz) + ty;
    outPos[v3 + 2] = rz + 2.0 * (brx * uy - bry * ux) + tz;
  }
}

/**
 * Skin -> Fat coupling: measures DQS surface edge strain across bending joints
 * and scatters elastic membrane tension vectors into underlying fat voxels (`sim.skinPullForce`).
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

  const cache = getSkinEdgeCache(skinData);
  const { edgeCount, edgeA, edgeB, restLen, posedPos, accum, weightSum } = cache;
  evalDqsPositionsInto(skinData, boneSkinMatrices, posedPos);

  accum.fill(0);
  weightSum.fill(0);

  const { restLenSq } = cache;
  for (let e = 0; e < edgeCount; e++) {
    const a = edgeA[e];
    const b = edgeB[e];
    const a3 = a * 3;
    const b3 = b * 3;
    const dx = posedPos[b3] - posedPos[a3];
    const dy = posedPos[b3 + 1] - posedPos[a3 + 1];
    const dz = posedPos[b3 + 2] - posedPos[a3 + 2];
    const dSq = dx * dx + dy * dy + dz * dz;
    const rSq = restLenSq[e];
    // (1 - 0.018)^2 = 0.964324, (1 + 0.018)^2 = 1.036324
    if (dSq < 1e-12 || (dSq > 0.964324 * rSq && dSq < 1.036324 * rSq)) continue;
    const curLen = Math.sqrt(dSq);
    const rest = restLen[e];
    const strain = (curLen - rest) / rest;
    if (strain > -0.018 && strain < 0.018) continue;

    const pullScale = (clamp(strain, -0.55, 1.35) * 0.082) / curLen;
    const fx = dx * pullScale;
    const fy = dy * pullScale;
    const fz = dz * pullScale;
    accum[a3] += fx;
    accum[a3 + 1] += fy;
    accum[a3 + 2] += fz;
    weightSum[a] += 1;
    accum[b3] -= fx;
    accum[b3 + 1] -= fy;
    accum[b3 + 2] -= fz;
    weightSum[b] += 1;
  }

  if (_voxelWeightAccum.length < nVox) {
    _voxelWeightAccum = new Float32Array(nVox);
  }
  _voxelWeightAccum.fill(0, 0, nVox);
  sim.skinPullForce.fill(0);

  const { voxelIndices, voxelWeights, fatMobility } = skinData;
  const vCount = cache.vertexCount;
  for (let v = 0; v < vCount; v++) {
    const cnt = weightSum[v];
    if (cnt === 0) continue;
    const mob = fatMobility[v];
    if (mob <= 0.01) continue;
    const v3 = v * 3;
    const scale = mob / cnt;
    const px = accum[v3] * scale;
    const py = accum[v3 + 1] * scale;
    const pz = accum[v3 + 2] * scale;
    const v6 = v * 6;
    for (let k = 0; k < 6; k++) {
      const vi = voxelIndices[v6 + k];
      if (vi < 0 || vi >= nVox) break;
      const vw = voxelWeights[v6 + k];
      if (vw <= 1e-5) continue;
      const vi3 = vi * 3;
      sim.skinPullForce[vi3] += px * vw;
      sim.skinPullForce[vi3 + 1] += py * vw;
      sim.skinPullForce[vi3 + 2] += pz * vw;
      _voxelWeightAccum[vi] += vw;
    }
  }

  const maxPull = 0.105;
  for (let i = 0; i < nVox; i++) {
    const w = _voxelWeightAccum[i];
    if (w <= 1e-5) continue;
    const i3 = i * 3;
    const inv = 1 / Math.max(1, w);
    let px = sim.skinPullForce[i3] * inv;
    let py = sim.skinPullForce[i3 + 1] * inv;
    let pz = sim.skinPullForce[i3 + 2] * inv;
    const lenSq = px * px + py * py + pz * pz;
    if (lenSq > maxPull * maxPull) {
      const s = maxPull / Math.sqrt(lenSq);
      px *= s;
      py *= s;
      pz *= s;
    }
    sim.skinPullForce[i3] = px;
    sim.skinPullForce[i3 + 1] = py;
    sim.skinPullForce[i3 + 2] = pz;
  }
}

/**
 * Fat <-> Skin tangential membrane strain relaxation: redistributes localized over-stretch
 * or over-compression across neighboring triangles using alternating Gauss-Seidel PBD constraints
 * weighted by subcutaneous fat mobility so bony anchors hold while soft adipose skin slides naturally.
 */
export function applySkinMembraneStretchCoupling(
  skinData: StretchCouplableMesh,
  outPositions: Float32Array,
  iterations = 20,
): void {
  const cache = getSkinEdgeCache(skinData);
  const {
    vertexCount,
    edgeCount,
    edgeA,
    edgeB,
    restLen,
    restLenSq,
    invRestLen,
    edgeFa,
    edgeFb,
    activeVertA,
    activeVertB,
    activeVertList,
    activeEdges,
    actA3,
    actB3,
    actRest,
    actRestSq,
    actInvRest,
    actFa,
    actFb,
  } = cache;
  const { fatMobility } = skinData;

  activeVertA.fill(0);
  let anySeed = false;
  for (let e = 0; e < edgeCount; e++) {
    const a = edgeA[e];
    const b = edgeB[e];
    const a3 = a * 3;
    const b3 = b * 3;
    const dx = outPositions[b3] - outPositions[a3];
    const dy = outPositions[b3 + 1] - outPositions[a3 + 1];
    const dz = outPositions[b3 + 2] - outPositions[a3 + 2];
    const dSq = dx * dx + dy * dy + dz * dz;
    const rSq = restLenSq[e];
    if (dSq > 1.44 * rSq || dSq < 0.52 * rSq) {
      activeVertA[a] = 1;
      activeVertA[b] = 1;
      anySeed = true;
    }
  }

  // Expand 2 rings around high-strain folds so mobile adjacent skin can feed slack smoothly
  if (anySeed) {
    activeVertB.set(activeVertA);
    for (let e = 0; e < edgeCount; e++) {
      const a = edgeA[e];
      const b = edgeB[e];
      if (activeVertA[a] | activeVertA[b]) {
        activeVertB[a] = 1;
        activeVertB[b] = 1;
      }
    }
    activeVertA.set(activeVertB);
    for (let e = 0; e < edgeCount; e++) {
      const a = edgeA[e];
      const b = edgeB[e];
      if (activeVertB[a] | activeVertB[b]) {
        activeVertA[a] = 1;
        activeVertA[b] = 1;
      }
    }
  }

  let activeCount = 0;
  let smoothEdgeCount = 0;
  for (let e = 0; e < edgeCount; e++) {
    const a = edgeA[e];
    const b = edgeB[e];
    const inHalo = (activeVertA[a] | activeVertA[b]) !== 0;
    const a3 = a * 3;
    const b3 = b * 3;
    if (!inHalo) {
      const dx = outPositions[b3] - outPositions[a3];
      const dy = outPositions[b3 + 1] - outPositions[a3 + 1];
      const dz = outPositions[b3 + 2] - outPositions[a3 + 2];
      if (dx * dx + dy * dy + dz * dz <= 1.12 * restLenSq[e]) continue;
    } else {
      activeEdges[smoothEdgeCount++] = e;
    }
    actA3[activeCount] = a3;
    actB3[activeCount] = b3;
    actRest[activeCount] = restLen[e];
    actRestSq[activeCount] = restLenSq[e];
    actInvRest[activeCount] = invRestLen[e];
    actFa[activeCount] = edgeFa[e];
    actFb[activeCount] = edgeFb[e];
    activeCount++;
  }
  if (activeCount === 0) return;

  for (let iter = 0; iter < iterations; iter++) {
    const forward = (iter & 1) === 0;
    const start = forward ? 0 : activeCount - 1;
    const end = forward ? activeCount : -1;
    const delta = forward ? 1 : -1;
    let movedCount = 0;

    for (let idx = start; idx !== end; idx += delta) {
      const a3 = actA3[idx];
      const b3 = actB3[idx];
      const dx = outPositions[b3] - outPositions[a3];
      const dy = outPositions[b3 + 1] - outPositions[a3 + 1];
      const dz = outPositions[b3 + 2] - outPositions[a3 + 2];
      const dSq = dx * dx + dy * dy + dz * dz;
      const rSq = actRestSq[idx];
      if (dSq < 1e-12 || (dSq <= 1.08 * rSq && dSq >= 0.25 * rSq)) continue;

      const curLen = Math.sqrt(dSq);
      const rest = actRest[idx];
      const ratio = curLen * actInvRest[idx];
      let targetLen: number;
      let stiff: number;
      if (ratio > 1.48) {
        const extra = (ratio - 1.40) * 0.04;
        targetLen = rest * (1.40 + (extra < 0.16 ? extra : 0.16));
        stiff = 0.90;
      } else if (ratio > 1.24) {
        targetLen = rest * (1.20 + (ratio - 1.20) * 0.25);
        stiff = 0.58;
      } else if (ratio > 1.03) {
        targetLen = rest * (1.0 + (ratio - 1.0) * 0.45);
        stiff = 0.16;
      } else if (ratio < 0.48) {
        targetLen = rest * 0.50;
        stiff = 0.24;
      } else {
        continue;
      }

      const corr = ((curLen - targetLen) / curLen) * stiff;
      const ca = corr * actFa[idx];
      const cb = corr * actFb[idx];
      outPositions[a3] += dx * ca;
      outPositions[a3 + 1] += dy * ca;
      outPositions[a3 + 2] += dz * ca;
      outPositions[b3] -= dx * cb;
      outPositions[b3 + 1] -= dy * cb;
      outPositions[b3 + 2] -= dz * cb;
      movedCount++;
    }
    if (movedCount === 0) break;
  }

  if (!anySeed || smoothEdgeCount === 0) return;

  // Collect active halo vertices once so smoothing avoids scanning/clearing the whole mesh
  let activeVertCount = 0;
  for (let v = 0; v < vertexCount; v++) {
    if (activeVertA[v]) {
      activeVertList[activeVertCount++] = v;
    }
  }
  if (activeVertCount === 0) return;

  // Smooth jagged high-frequency washboard crinkles strictly inside active strained/compressed crease halos
  const { accum, weightSum } = cache;
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < activeVertCount; i++) {
      const v = activeVertList[i];
      const v3 = v * 3;
      accum[v3] = 0;
      accum[v3 + 1] = 0;
      accum[v3 + 2] = 0;
      weightSum[v] = 0;
    }
    for (let step = 0; step < smoothEdgeCount; step++) {
      const e = activeEdges[step];
      const a = edgeA[e];
      const b = edgeB[e];
      const a3 = a * 3;
      const b3 = b * 3;
      if (activeVertA[a]) {
        accum[a3] += outPositions[b3];
        accum[a3 + 1] += outPositions[b3 + 1];
        accum[a3 + 2] += outPositions[b3 + 2];
        weightSum[a] += 1;
      }
      if (activeVertA[b]) {
        accum[b3] += outPositions[a3];
        accum[b3 + 1] += outPositions[a3 + 1];
        accum[b3 + 2] += outPositions[a3 + 2];
        weightSum[b] += 1;
      }
    }
    const gain = pass === 0 ? 0.30 : -0.18;
    for (let i = 0; i < activeVertCount; i++) {
      const v = activeVertList[i];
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
