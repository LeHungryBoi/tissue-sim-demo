/*
 * Purpose: Dual-quaternion skinning of muscle meshes with joint-zone weighting.
 * Inputs: MuscleDef, MuscleMeshData, MuscleSimBuffers, and bone skin matrices.
 * Outputs: Displaced muscle vertex positions/normals plus prepared dual-quat table.
 * To change muscle simulation stepping, edit musclePhysics.ts; not this file.
 */
import { clamp } from './math';
import { computeSmoothNormals, type MuscleMeshData } from './muscleGeometry';
import type { MuscleSimBuffers } from './musclePhysics';
import type { MuscleDef } from './types';

const _dqScratch = new Float32Array(32 * 8);

const SHORT_CROSS_JOINT_LIMB_KEYS = new Set([
  'coracobrachialis',
  'anconeus',
  'popliteus',
  'pronatorTeres',
  'adductor',
  'adductorLong',
  'adductorBrev',
  'pectineus',
]);

/**
 * Long limb muscles (`arm`, `forearm`, `thigh`, `calf`) run parallel to their primary shaft bone
 * (`boneId`) and only cross a hinge joint near their distal tendon (`axialT > 0.72`). Concentrating
 * DQS blending into that terminal joint zone prevents mid-belly bowing during deep elbow/knee bends.
 */
export function isShaftHuggingLimbMuscle(mus: MuscleDef): boolean {
  const reg = mus.region;
  if (reg !== 'arm' && reg !== 'forearm' && reg !== 'thigh' && reg !== 'calf') return false;
  const baseKey = mus.id.replace(/_[LRC]$/, '');
  return !SHORT_CROSS_JOINT_LIMB_KEYS.has(baseKey);
}

/**
 * Precomputes unit dual quaternions from `boneSkinMatrices` once per frame so
 * `deformMuscleMeshData(..., skipDqBuild = true)` avoids rebuilding them 56 times.
 */
export function prepareMuscleBoneDualQuats(boneSkinMatrices: Float32Array): number {
  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  for (let b = 0; b < boneCount; b++) {
    const mOff = b * 16;
    const dOff = b * 8;
    const m0 = boneSkinMatrices[mOff + 0], m1 = boneSkinMatrices[mOff + 1], m2 = boneSkinMatrices[mOff + 2];
    const m4 = boneSkinMatrices[mOff + 4], m5 = boneSkinMatrices[mOff + 5], m6 = boneSkinMatrices[mOff + 6];
    const m8 = boneSkinMatrices[mOff + 8], m9 = boneSkinMatrices[mOff + 9], m10 = boneSkinMatrices[mOff + 10];
    const tx = boneSkinMatrices[mOff + 12], ty = boneSkinMatrices[mOff + 13], tz = boneSkinMatrices[mOff + 14];

    const trace = m0 + m5 + m10;
    let qx = 0, qy = 0, qz = 0, qw = 1;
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

    _dqScratch[dOff + 0] = qx;
    _dqScratch[dOff + 1] = qy;
    _dqScratch[dOff + 2] = qz;
    _dqScratch[dOff + 3] = qw;
    _dqScratch[dOff + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    _dqScratch[dOff + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    _dqScratch[dOff + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    _dqScratch[dOff + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }
  return boneCount;
}

/**
 * Deforms a single procedural muscle mesh in real time:
 * - Dual-quaternion blends proximal & distal bone matrices across multi-joint muscles
 * - Applies mid-belly Poisson radial bulge, inertial lag wobble, bone-wrap clearance & deep poke indent.
 */
export function deformMuscleMeshData(
  restMesh: MuscleMeshData,
  muscleIndex: number,
  muscle: MuscleDef,
  boneIdxById: Map<string, number>,
  boneSkinMatrices: Float32Array,
  sim: MuscleSimBuffers | null,
  outPositions: Float32Array,
  outNormals: Float32Array,
  active: boolean,
  skipDqBuild = false,
): void {
  if (!active || !sim) {
    outPositions.set(restMesh.positions);
    outNormals.set(restMesh.normals);
    return;
  }

  if (!skipDqBuild) {
    prepareMuscleBoneDualQuats(boneSkinMatrices);
  }

  const pIdx = boneIdxById.get(muscle.boneId) ?? 0;
  const dIdx = boneIdxById.get(muscle.distalBoneId ?? muscle.boneId) ?? pIdx;
  const crossJoint = dIdx !== pIdx;

  const bulge = sim.contractionBulges[muscleIndex] ?? 0;
  const pokeIn = sim.pokeIndent[muscleIndex] ?? 0;
  const m3 = muscleIndex * 3;
  const lagX = sim.bellyLag[m3] ?? 0;
  const lagY = sim.bellyLag[m3 + 1] ?? 0;
  const lagZ = sim.bellyLag[m3 + 2] ?? 0;
  const wrapX = sim.boneWrapPush[m3] ?? 0;
  const wrapY = sim.boneWrapPush[m3 + 1] ?? 0;
  const wrapZ = sim.boneWrapPush[m3 + 2] ?? 0;

  const restPos = restMesh.positions;
  const restNorm = restMesh.normals;
  const uvs = restMesh.uvs;
  const vCount = restPos.length / 3;

  const pOffDQ = pIdx * 8;
  const dOffDQ = dIdx * 8;

  const r0x = _dqScratch[pOffDQ + 0];
  const r0y = _dqScratch[pOffDQ + 1];
  const r0z = _dqScratch[pOffDQ + 2];
  const r0w = _dqScratch[pOffDQ + 3];

  const qrxD = _dqScratch[dOffDQ + 0];
  const qryD = _dqScratch[dOffDQ + 1];
  const qrzD = _dqScratch[dOffDQ + 2];
  const qrwD = _dqScratch[dOffDQ + 3];
  const dqSign = r0x * qrxD + r0y * qryD + r0z * qrzD + r0w * qrwD < 0 ? -1 : 1;

  const shaftHugging = crossJoint && isShaftHuggingLimbMuscle(muscle);
  const distalIsUpperArm =
    muscle.distalBoneId === 'b_upperArmL' || muscle.distalBoneId === 'b_upperArmR';
  const proximalIsUpperArm =
    muscle.boneId === 'b_upperArmL' || muscle.boneId === 'b_upperArmR';
  // Match applyStarBindPose's exact per-station arm rotation profiles so lowering arms from
  // 45° A-pose bind pose into gait round-trips cleanly while keeping pec/lat/rotator cuff attached.
  const isProximalShoulderBridge =
    crossJoint &&
    distalIsUpperArm &&
    !proximalIsUpperArm &&
    muscle.region !== 'arm' &&
    muscle.region !== 'forearm';
  const isScapularCuffBridge = isProximalShoulderBridge && muscle.region === 'shoulder';
  const isMidShaftShoulderBridge =
    crossJoint && distalIsUpperArm && !proximalIsUpperArm && muscle.region === 'arm';
  const isShoulderCap = crossJoint && proximalIsUpperArm && muscle.region === 'shoulder';

  const blendStart = isScapularCuffBridge
    ? 0.45
    : isProximalShoulderBridge
      ? 0.52
      : isMidShaftShoulderBridge
        ? 0.35
        : isShoulderCap
          ? 0.22
          : shaftHugging
            ? 0.72
            : 0.20;
  const blendSpan = isScapularCuffBridge
    ? 0.55
    : isProximalShoulderBridge
      ? 0.48
      : isMidShaftShoulderBridge
        ? 0.65
        : isShoulderCap
          ? 0.60
          : shaftHugging
            ? 0.26
            : 0.68;
  const maxDistalWeight = isScapularCuffBridge
    ? 0.94
    : isProximalShoulderBridge
      ? 0.85
      : isMidShaftShoulderBridge
        ? 0.92
        : 1.0;

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const rx = restPos[v3];
    const ry = restPos[v3 + 1];
    const rz = restPos[v3 + 2];
    const axialT = clamp((uvs[v * 2 + 1] ?? 0) / 3.0, 0, 1);

    let brx = r0x, bry = r0y, brz = r0z, brw = r0w;
    let bdx = _dqScratch[pOffDQ + 4];
    let bdy = _dqScratch[pOffDQ + 5];
    let bdz = _dqScratch[pOffDQ + 6];
    let bdw = _dqScratch[pOffDQ + 7];

    if (crossJoint) {
      const st = clamp((axialT - blendStart) / blendSpan, 0, 1);
      const wD = st * st * (3 - 2 * st) * maxDistalWeight;
      const wP = 1 - wD;
      const wDs = wD * dqSign;
      brx = r0x * wP + qrxD * wDs;
      bry = r0y * wP + qryD * wDs;
      brz = r0z * wP + qrzD * wDs;
      brw = r0w * wP + qrwD * wDs;
      bdx = bdx * wP + _dqScratch[dOffDQ + 4] * wDs;
      bdy = bdy * wP + _dqScratch[dOffDQ + 5] * wDs;
      bdz = bdz * wP + _dqScratch[dOffDQ + 6] * wDs;
      bdw = bdw * wP + _dqScratch[dOffDQ + 7] * wDs;
      const invLen = 1.0 / (Math.sqrt(brx * brx + bry * bry + brz * brz + brw * brw) || 1);
      brx *= invLen;
      bry *= invLen;
      brz *= invLen;
      brw *= invLen;
      bdx *= invLen;
      bdy *= invLen;
      bdz *= invLen;
      bdw *= invLen;
    }

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    let wx = rx + 2.0 * (bry * uz - brz * uy) + tx;
    let wy = ry + 2.0 * (brz * ux - brx * uz) + ty;
    let wz = rz + 2.0 * (brx * uy - bry * ux) + tz;

    const flexBias = Math.max(0, bulge);
    const tShaped = clamp(axialT - flexBias * 0.14 * Math.sin(Math.PI * axialT), 0, 1);
    const bellyEnvelope = Math.sin(Math.PI * tShaped);
    const radialOffset = bellyEnvelope * (bulge * 0.024 - pokeIn);
    if (Math.abs(radialOffset) > 1e-6) {
      const nx = restNorm[v3];
      const ny = restNorm[v3 + 1];
      const nz = restNorm[v3 + 2];
      const nux = bry * nz - brz * ny + brw * nx;
      const nuy = brz * nx - brx * nz + brw * ny;
      const nuz = brx * ny - bry * nx + brw * nz;
      const wnx = nx + 2.0 * (bry * nuz - brz * nuy);
      const wny = ny + 2.0 * (brz * nux - brx * nuz);
      const wnz = nz + 2.0 * (brx * nuy - bry * nux);
      wx += wnx * radialOffset;
      wy += wny * radialOffset;
      wz += wnz * radialOffset;
    }

    wx += (lagX + wrapX) * bellyEnvelope;
    wy += (lagY + wrapY) * bellyEnvelope;
    wz += (lagZ + wrapZ) * bellyEnvelope;

    outPositions[v3] = wx;
    outPositions[v3 + 1] = wy;
    outPositions[v3 + 2] = wz;
  }

  const computedNormals = computeSmoothNormals(outPositions, restMesh.indices);
  outNormals.set(computedNormals);
}
