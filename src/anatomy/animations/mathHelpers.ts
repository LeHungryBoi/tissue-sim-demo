/*
 * Purpose: Shared rigid matrix transforms, rig cache initialization, and articulated limb helpers for animations.
 * Inputs: SkeletonJoint[], SkeletonBone[], RunRigCache, joint angles.
 * Outputs: Orthonormal basis builders, rest/final pose assemblers, spine/limb evaluators.
 * To add an animation, create a sibling file in src/anatomy/animations/ using these helpers.
 */
import { add3, clamp, cross3, dist3, normalize3, scale3, sub3 } from '../math';
import { getJointMap } from '../skeleton';
import type { SkeletonBone, SkeletonJoint, Vec3 } from '../types';
import type { RigPoseResult, RunRigCache } from './types';

export function smoothstep01(t: number): number {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function wrap01(x: number): number {
  const m = x % 1;
  return m < 0 ? m + 1 : m;
}

/** Smooth C1 bell pulse: 0 outside [start, end], 1 at peak. */
export function bellPulse(u: number, start: number, peak: number, end: number): number {
  if (u <= start || u >= end) return 0;
  if (u <= peak) return smoothstep01((u - start) / Math.max(1e-5, peak - start));
  return smoothstep01((end - u) / Math.max(1e-5, end - peak));
}

/** Smooth C1 trapezoidal plateau: ramps 0->1 over [a, b], holds 1 over [b, c], ramps 1->0 over [c, d]. */
export function plateauPulse(u: number, a: number, b: number, c: number, d: number): number {
  if (u <= a || u >= d) return 0;
  if (u < b) return smoothstep01((u - a) / Math.max(1e-5, b - a));
  if (u <= c) return 1;
  return smoothstep01((d - u) / Math.max(1e-5, d - c));
}

/**
 * Zero-allocation C1 periodic non-uniform Catmull-Rom spline over normalized phase `u` in [0, 1).
 * `keys` must have strictly increasing phase timestamps in [0, 1).
 */
export function evalPeriodicCatmull(
  keys: readonly (readonly [number, number])[],
  u: number,
): number {
  const n = keys.length;
  const x = wrap01(u);
  let i = 0;
  for (let k = 0; k < n; k++) {
    const u0 = keys[k][0];
    const u1 = k === n - 1 ? keys[0][0] + 1 : keys[k + 1][0];
    if (x >= u0 && x <= u1) {
      i = k;
      break;
    }
  }
  const idx0 = (((i - 1) % n) + n) % n;
  const idx1 = i;
  const idx2 = (i + 1) % n;
  const idx3 = (i + 2) % n;
  const w0 = Math.floor((i - 1 - idx0) / n);
  const w2 = Math.floor((i + 1 - idx2) / n);
  const w3 = Math.floor((i + 2 - idx3) / n);

  const p0x = keys[idx0][0] + w0;
  const p0y = keys[idx0][1];
  const p1x = keys[idx1][0];
  const p1y = keys[idx1][1];
  const p2x = keys[idx2][0] + w2;
  const p2y = keys[idx2][1];
  const p3x = keys[idx3][0] + w3;
  const p3y = keys[idx3][1];

  const dt = p2x - p1x;
  const t = (x - p1x) / dt;
  const m1 =
    (((p2y - p1y) / dt) * (p1x - p0x) + ((p1y - p0y) / (p1x - p0x)) * dt) / (p2x - p0x) * dt;
  const m2 =
    (((p3y - p2y) / (p3x - p2x)) * dt + ((p2y - p1y) / dt) * (p3x - p2x)) / (p3x - p1x) * dt;
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    (2 * t3 - 3 * t2 + 1) * p1y +
    (t3 - 2 * t2 + t) * m1 +
    (-2 * t3 + 3 * t2) * p2y +
    (t3 - t2) * m2
  );
}

export function makeBasisMatrix4(
  origin: Vec3,
  dirY: Vec3,
  frontHint: Vec3,
  out: Float32Array,
  offset: number,
): void {
  const y = normalize3(dirY);
  const dotFY = frontHint[0] * y[0] + frontHint[1] * y[1] + frontHint[2] * y[2];
  let f: Vec3 = [
    frontHint[0] - y[0] * dotFY,
    frontHint[1] - y[1] * dotFY,
    frontHint[2] - y[2] * dotFY,
  ];
  if (f[0] * f[0] + f[1] * f[1] + f[2] * f[2] < 1e-6) {
    // Choose a guaranteed non-collinear fallback axis if frontHint aligns with dirY
    const fallback: Vec3 = Math.abs(y[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const dAlt = fallback[0] * y[0] + fallback[1] * y[1] + fallback[2] * y[2];
    f = [
      fallback[0] - y[0] * dAlt,
      fallback[1] - y[1] * dAlt,
      fallback[2] - y[2] * dAlt,
    ];
  }
  const z = normalize3(f);
  const x = normalize3(cross3(y, z));
  const zOrtho = normalize3(cross3(x, y));

  out[offset + 0] = x[0];
  out[offset + 1] = x[1];
  out[offset + 2] = x[2];
  out[offset + 3] = 0;

  out[offset + 4] = y[0];
  out[offset + 5] = y[1];
  out[offset + 6] = y[2];
  out[offset + 7] = 0;

  out[offset + 8] = zOrtho[0];
  out[offset + 9] = zOrtho[1];
  out[offset + 10] = zOrtho[2];
  out[offset + 11] = 0;

  out[offset + 12] = origin[0];
  out[offset + 13] = origin[1];
  out[offset + 14] = origin[2];
  out[offset + 15] = 1;
}

export function invertRigidMatrix4(
  m: Float32Array,
  mOff: number,
  out: Float32Array,
  oOff: number,
): void {
  out[oOff + 0] = m[mOff + 0];
  out[oOff + 1] = m[mOff + 4];
  out[oOff + 2] = m[mOff + 8];
  out[oOff + 3] = 0;

  out[oOff + 4] = m[mOff + 1];
  out[oOff + 5] = m[mOff + 5];
  out[oOff + 6] = m[mOff + 9];
  out[oOff + 7] = 0;

  out[oOff + 8] = m[mOff + 2];
  out[oOff + 9] = m[mOff + 6];
  out[oOff + 10] = m[mOff + 10];
  out[oOff + 11] = 0;

  const tx = m[mOff + 12];
  const ty = m[mOff + 13];
  const tz = m[mOff + 14];

  out[oOff + 12] = -(out[oOff + 0] * tx + out[oOff + 4] * ty + out[oOff + 8] * tz);
  out[oOff + 13] = -(out[oOff + 1] * tx + out[oOff + 5] * ty + out[oOff + 9] * tz);
  out[oOff + 14] = -(out[oOff + 2] * tx + out[oOff + 6] * ty + out[oOff + 10] * tz);
  out[oOff + 15] = 1;
}

export function mulMat4(
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
  out: Float32Array,
  oOff: number,
): void {
  for (let col = 0; col < 4; col++) {
    const cOff = bOff + col * 4;
    const b0 = b[cOff];
    const b1 = b[cOff + 1];
    const b2 = b[cOff + 2];
    const b3 = b[cOff + 3];
    for (let row = 0; row < 4; row++) {
      out[oOff + col * 4 + row] =
        a[aOff + row] * b0 +
        a[aOff + 4 + row] * b1 +
        a[aOff + 8 + row] * b2 +
        a[aOff + 12 + row] * b3;
    }
  }
}

export function rotateX(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c];
}

export function rotateY(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
}

export function rotateZ(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
}

export function createRunRigCache(
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
): RunRigCache {
  const jointMap = getJointMap(joints);
  const restJointMap = new Map<string, Vec3>();
  for (const j of joints) restJointMap.set(j.id, [...j.position]);

  const restMat = new Float32Array(16);
  const restInvMatrices = new Float32Array(bones.length * 16);

  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    const a = restJointMap.get(b.from)!;
    const c = restJointMap.get(b.to)!;
    makeBasisMatrix4(a, sub3(c, a), [0, 0, 1], restMat, 0);
    invertRigidMatrix4(restMat, 0, restInvMatrices, i * 16);
  }

  const getP = (id: string) => jointMap.get(id)!.position;
  return {
    joints,
    bones,
    restJointMap,
    restInvMatrices,
    thighLen: dist3(getP('hipL'), getP('kneeL')),
    shinLen: dist3(getP('kneeL'), getP('ankleCutL')),
    upperArmLen: dist3(getP('shoulderL'), getP('elbowL')),
    forearmLen: dist3(getP('elbowL'), getP('wristCutL')),
    clavicleLen: dist3(getP('sternumTop'), getP('clavicleL')),
    scapulaLen: dist3(getP('clavicleL'), getP('shoulderL')),
  };
}

export function evaluateRestPose(cache: RunRigCache): RigPoseResult {
  const { joints, bones } = cache;
  const outJoints = new Map<string, Vec3>();
  for (const j of joints) {
    outJoints.set(j.id, [...j.position]);
  }
  const boneSkinMatrices = new Float32Array(bones.length * 16);
  const boneCenters = new Float32Array(bones.length * 3);
  const boneUpDirs = new Float32Array(bones.length * 3);

  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    const a = outJoints.get(b.from)!;
    const c = outJoints.get(b.to)!;
    const dir = sub3(c, a);
    const off = i * 16;
    boneSkinMatrices[off + 0] = 1;
    boneSkinMatrices[off + 5] = 1;
    boneSkinMatrices[off + 10] = 1;
    boneSkinMatrices[off + 15] = 1;

    boneCenters[i * 3] = (a[0] + c[0]) * 0.5;
    boneCenters[i * 3 + 1] = (a[1] + c[1]) * 0.5;
    boneCenters[i * 3 + 2] = (a[2] + c[2]) * 0.5;

    const u = normalize3(dir);
    boneUpDirs[i * 3] = u[0];
    boneUpDirs[i * 3 + 1] = u[1];
    boneUpDirs[i * 3 + 2] = u[2];
  }

  return { jointPositions: outJoints, boneSkinMatrices, boneCenters, boneUpDirs };
}

export function finalizeBoneMatrices(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  armFrontHints: Map<string, Vec3>,
  legFrontHints: Map<string, Vec3>,
  thoraxYaw: number,
  pelvisYaw: number,
): RigPoseResult {
  const { bones, restInvMatrices } = cache;
  const boneSkinMatrices = new Float32Array(bones.length * 16);
  const boneCenters = new Float32Array(bones.length * 3);
  const boneUpDirs = new Float32Array(bones.length * 3);
  const animMat = new Float32Array(16);

  const thoraxHint: Vec3 = [Math.sin(thoraxYaw), 0, Math.cos(thoraxYaw)];
  const pelvisHint: Vec3 = [Math.sin(pelvisYaw), 0, Math.cos(pelvisYaw)];

  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    const a = outJoints.get(b.from)!;
    const c = outJoints.get(b.to)!;
    const dir = sub3(c, a);
    const frontHint: Vec3 =
      armFrontHints.get(b.id) ??
      legFrontHints.get(b.id) ??
      (b.id === 'b_thorax' ||
      b.id === 'b_sternum' ||
      b.id === 'b_clavL' ||
      b.id === 'b_clavR' ||
      b.id === 'b_scapL' ||
      b.id === 'b_scapR'
        ? thoraxHint
        : b.id === 'b_lumbar' || b.id === 'b_pelvisL' || b.id === 'b_pelvisR'
          ? pelvisHint
          : [0, 0, 1]);

    makeBasisMatrix4(a, dir, frontHint, animMat, 0);
    mulMat4(animMat, 0, restInvMatrices, i * 16, boneSkinMatrices, i * 16);

    boneCenters[i * 3] = (a[0] + c[0]) * 0.5;
    boneCenters[i * 3 + 1] = (a[1] + c[1]) * 0.5;
    boneCenters[i * 3 + 2] = (a[2] + c[2]) * 0.5;

    const u = normalize3(dir);
    boneUpDirs[i * 3] = u[0];
    boneUpDirs[i * 3 + 1] = u[1];
    boneUpDirs[i * 3 + 2] = u[2];
  }

  return { jointPositions: outJoints, boneSkinMatrices, boneCenters, boneUpDirs };
}

export interface TorsoRigFrame {
  transformTorso: (id: string, extraScale: number) => Vec3;
  pelvisPos: Vec3;
  sternumTop: Vec3;
  pelvisYaw: number;
  thoraxYaw: number;
}

/**
 * Sets pelvis, lumbar, thorax, sternumTop, neck, hips, and shoulder girdles for an
 * arbitrary global heading `rootYaw` plus local torso pitch/roll/twist and arm elevations.
 */
export function buildArticulatedTorsoAndShoulders(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  opts: {
    pelvisPos: Vec3;
    rootYaw: number;
    pelvisPitch?: number;
    pelvisRoll?: number;
    pelvisTwist?: number;
    thoraxPitch?: number;
    thoraxRoll?: number;
    thoraxTwist?: number;
    armElevL?: number;
    armElevR?: number;
    /** Per-animation scapuloclavicular upward-rotation gain; defaults to the shared baseline. */
    shoulderGirdleGain?: number;
    armFwdL?: number;
    armFwdR?: number;
  },
): TorsoRigFrame {
  const { restJointMap } = cache;
  const pPelvis = restJointMap.get('pelvis')!;
  const pelvisYaw = opts.rootYaw + (opts.pelvisTwist ?? 0);
  const thoraxYaw = opts.rootYaw + (opts.thoraxTwist ?? 0);
  const pPitch = opts.pelvisPitch ?? 0;
  const pRoll = opts.pelvisRoll ?? 0;
  const tPitch = opts.thoraxPitch ?? 0;
  const tRoll = opts.thoraxRoll ?? 0;
  const shoulderGirdleGain = clamp(opts.shoulderGirdleGain ?? 1, 0.75, 1.8);

  outJoints.set('pelvis', opts.pelvisPos);

  const transformTorso = (id: string, extraScale: number): Vec3 => {
    const rel = sub3(restJointMap.get(id)!, pPelvis);
    const pitch = lerp(pPitch, tPitch, extraScale);
    const roll = lerp(pRoll, tRoll, extraScale);
    const yaw = lerp(pelvisYaw, thoraxYaw, extraScale);
    let v = rotateX(rel, pitch);
    v = rotateZ(v, roll);
    v = rotateY(v, yaw);
    return add3(opts.pelvisPos, v);
  };

  outJoints.set('lumbar', transformTorso('lumbar', 0.38));
  outJoints.set('thorax', transformTorso('thorax', 0.85));
  const sternumTop = transformTorso('sternumTop', 0.96);
  outJoints.set('sternumTop', sternumTop);
  outJoints.set('neckBase', transformTorso('neckBase', 0.90));
  outJoints.set('neckCut', transformTorso('neckCut', 0.78));

  for (const side of ['L', 'R'] as const) {
    const sign = side === 'L' ? 1 : -1;
    const elevRad = clamp(side === 'L' ? (opts.armElevL ?? 0) : (opts.armElevR ?? 0), 0, 3.0);
    const fwdAmt = clamp(side === 'L' ? (opts.armFwdL ?? 0) : (opts.armFwdR ?? 0), -1.2, 1.5);

    const clavBase = transformTorso(`clavicle${side}`, 1.0);
    const clavSpanRef = Math.max(
      0.185,
      Math.abs(restJointMap.get(`shoulder${side}`)![0] - restJointMap.get('sternumTop')![0]),
    );
    const clavWidthNorm = clamp(0.185 / clavSpanRef, 0.76, 1.0);
    const scapElevT = smoothstep01((elevRad - 0.28) / 2.35);
    const clavLift = 0.010 * shoulderGirdleGain * scapElevT * clavWidthNorm;
    const clavRotZ = sign * 0.44 * shoulderGirdleGain * clavWidthNorm * scapElevT;

    // Apply local Z elevation around sternumTop in thorax yaw frame without shoving medial clavicle into neck
    const relClavWorld = sub3(clavBase, sternumTop);
    const relClavLocal = rotateY(relClavWorld, -thoraxYaw);
    const relClavSteered = rotateZ(relClavLocal, clavRotZ);
    const clavOffsetLocal: Vec3 = [
      -sign * 0.003 * scapElevT,
      clavLift,
      0.012 * fwdAmt,
    ];
    const clavPos = add3(sternumTop, rotateY(add3(relClavSteered, clavOffsetLocal), thoraxYaw));
    outJoints.set(`clavicle${side}`, clavPos);

    const shRest = transformTorso(`shoulder${side}`, 1.0);
    const relScapLocal = rotateZ(rotateY(sub3(shRest, clavBase), -thoraxYaw), clavRotZ * 1.12);
    const shOffsetLocal: Vec3 = [-sign * 0.010 * scapElevT, 0.010 * clavWidthNorm * scapElevT, 0.010 * fwdAmt];
    const shoulderPos = add3(clavPos, rotateY(add3(relScapLocal, shOffsetLocal), thoraxYaw));
    outJoints.set(`shoulder${side}`, shoulderPos);

    const hipRel = sub3(restJointMap.get(`hip${side}`)!, pPelvis);
    let h = rotateX(hipRel, pPitch);
    h = rotateZ(h, pRoll);
    h = rotateY(h, pelvisYaw);
    outJoints.set(`hip${side}`, add3(opts.pelvisPos, h));
  }

  return { transformTorso, pelvisPos: opts.pelvisPos, sternumTop, pelvisYaw, thoraxYaw };
}

/**
 * Solves one articulated leg using intuitive anatomical angles in the character's heading frame:
 * - `flexFwdRad`: 0 = straight down, +PI/2 = horizontal forward kick, +2.1 = high forward/head kick
 * - `abductOutRad`: 0 = straight down, +PI/2 = horizontal lateral split (90° side = 180° bilateral split)
 * - `kneeBendRad`: 0 = straight knee, >0 = anatomical posterior knee flexion
 * - `turnoutRad`: external rotation around the leg axis (naturally opens pelvis/femur during high splits & side kicks)
 */
export function solveArticulatedLeg(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  legFrontHints: Map<string, Vec3>,
  side: 'L' | 'R',
  cfg: {
    flexFwdRad: number;
    abductOutRad: number;
    kneeBendRad: number;
    rootYaw: number;
    turnoutRad?: number;
  },
): void {
  const sign = side === 'L' ? 1 : -1;
  const hip = outJoints.get(`hip${side}`)!;
  const turnout = cfg.turnoutRad ?? 0;

  // Apply knee-joint turnout (external rotation around Y), abduction (Z), forward flexion (X), then heading yaw (Y)
  const rotLeg = (v: Vec3, extraFlexFwd: number): Vec3 => {
    let out = rotateY(v, sign * -turnout);
    out = rotateZ(out, sign * cfg.abductOutRad);
    out = rotateX(out, -(cfg.flexFwdRad + extraFlexFwd));
    out = rotateY(out, cfg.rootYaw);
    return normalize3(out);
  };

  // Slight natural Q-angle when leg hangs near neutral (fades to 0 during splits/kicks)
  const neutralFrac = clamp(1 - (Math.abs(cfg.abductOutRad) + Math.abs(cfg.flexFwdRad)) * 1.4, 0, 1);
  const adductX = -sign * neutralFrac * clamp((Math.abs(hip[0]) - 0.072) * 0.34, 0.010, 0.036);
  const baseThighVec = normalize3([adductX, -1, 0]);

  const thighDir = rotLeg(baseThighVec, 0);
  const knee = add3(hip, scale3(thighDir, cache.thighLen));

  const shinDir = rotLeg([0, -1, 0], -cfg.kneeBendRad);
  const ankle = add3(knee, scale3(shinDir, cache.shinLen));

  legFrontHints.set(`b_thigh${side}`, rotLeg([0, 0, 1], 0));
  legFrontHints.set(`b_shin${side}`, rotLeg([0, 0, 1], -cfg.kneeBendRad));
  outJoints.set(`knee${side}`, knee);
  outJoints.set(`ankleCut${side}`, ankle);
}

/**
 * Solves one articulated arm in the character's heading frame:
 * - `flexFwdRad`: >0 raises arm forward (+Z -> +Y)
 * - `abductOutRad`: >0 raises arm laterally outward (+X for L, -X for R)
 * - `elbowFlexRad`: >0 bends forearm forward/upward at the elbow
 */
export function solveArticulatedArm(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  armFrontHints: Map<string, Vec3>,
  side: 'L' | 'R',
  cfg: {
    flexFwdRad: number;
    abductOutRad: number;
    elbowFlexRad: number;
    yaw: number;
  },
): void {
  const sign = side === 'L' ? 1 : -1;
  const shoulder = outJoints.get(`shoulder${side}`)!;
  const neutralSplay = clamp(1 - Math.abs(cfg.abductOutRad) * 0.8, 0.15, 1.0);

  const rotArm = (v: Vec3, extraFlexFwd: number): Vec3 => {
    let out = rotateZ(v, sign * cfg.abductOutRad);
    out = rotateX(out, -(cfg.flexFwdRad + extraFlexFwd));
    out = rotateY(out, cfg.yaw);
    return normalize3(out);
  };

  const upperDir = rotArm(normalize3([sign * 0.20 * neutralSplay, -0.98, 0]), 0);
  const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

  const foreDir = rotArm(normalize3([sign * 0.10 * neutralSplay, -0.995, 0]), cfg.elbowFlexRad);
  const wrist = add3(elbow, scale3(foreDir, cache.forearmLen));

  armFrontHints.set(`b_upperArm${side}`, rotArm([0, 0, 1], 0));
  armFrontHints.set(`b_forearm${side}`, rotArm([0, 0, 1], cfg.elbowFlexRad));
  outJoints.set(`elbow${side}`, elbow);
  outJoints.set(`wristCut${side}`, wrist);
}
