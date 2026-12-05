import { add3, cross3, dist3, normalize3, scale3, sub3 } from './math';
import { getJointMap } from './skeleton';
import type { SkeletonBone, SkeletonJoint, Vec3 } from './types';

export interface RigPoseResult {
  jointPositions: Map<string, Vec3>;
  /** 4x4 column-major skinning matrix (anim * restInv) per bone index */
  boneSkinMatrices: Float32Array;
  /** World center position per bone index */
  boneCenters: Float32Array;
  /** Per-bone world orientation basis (3x3) for limb acceleration */
  boneUpDirs: Float32Array;
}

function makeBasisMatrix4(
  origin: Vec3,
  dirY: Vec3,
  frontHint: Vec3,
  out: Float32Array,
  offset: number,
): void {
  const y = normalize3(dirY);
  // Orthogonalize frontHint against y
  const dotFY = frontHint[0] * y[0] + frontHint[1] * y[1] + frontHint[2] * y[2];
  let f: Vec3 = [
    frontHint[0] - y[0] * dotFY,
    frontHint[1] - y[1] * dotFY,
    frontHint[2] - y[2] * dotFY,
  ];
  if (f[0] * f[0] + f[1] * f[1] + f[2] * f[2] < 1e-6) {
    f = [0, 0, 1];
  }
  const z = normalize3(f);
  const x = normalize3(cross3(y, z));
  const zOrtho = normalize3(cross3(x, y));

  // Column-major 4x4 matrix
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

function invertRigidMatrix4(m: Float32Array, mOff: number, out: Float32Array, oOff: number): void {
  // Transpose 3x3 rotation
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

function mulMat4(
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
  out: Float32Array,
  oOff: number,
): void {
  for (let col = 0; col < 4; col++) {
    const cOff = bOff + col * 4;
    const b0 = b[cOff],
      b1 = b[cOff + 1],
      b2 = b[cOff + 2],
      b3 = b[cOff + 3];
    for (let row = 0; row < 4; row++) {
      out[oOff + col * 4 + row] =
        a[aOff + row] * b0 +
        a[aOff + 4 + row] * b1 +
        a[aOff + 8 + row] * b2 +
        a[aOff + 12 + row] * b3;
    }
  }
}

function rotateX(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c];
}

function rotateY(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
}

function rotateZ(v: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
}

export interface RunRigCache {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  restJointMap: Map<string, Vec3>;
  restInvMatrices: Float32Array;
  thighLen: number;
  shinLen: number;
  upperArmLen: number;
  forearmLen: number;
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
  };
}

/**
 * Evaluates a biomechanical human run-cycle pose at stride phase `phase` (radians).
 * Produces crisp double-frequency vertical bounce + foot-strike impact impulse
 * to drive subcutaneous fat voxel inertia, while maintaining exact bone lengths.
 */
export function evaluateRunPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  const { joints, bones, restJointMap, restInvMatrices } = cache;
  const outJoints = new Map<string, Vec3>();

  if (!active) {
    for (const j of joints) {
      outJoints.set(j.id, [...j.position]);
    }
  } else {
    const pPelvis = restJointMap.get('pelvis')!;

    // Double-frequency vertical bounce with sharp foot-strike rebound
    const halfPhase = phase % Math.PI;
    const strike1 = Math.exp(-Math.pow((halfPhase - 0.35) / 0.28, 2));
    const bounceY = -0.02 + 0.052 * Math.abs(Math.sin(phase)) - 0.024 * strike1;
    const swayX = 0.014 * Math.sin(phase);
    const pelvisYaw = 0.14 * Math.sin(phase);
    const pelvisRoll = 0.06 * Math.cos(phase);
    const torsoForwardPitch = 0.16; // athletic running lean forward (+Z)
    const thoraxYaw = -0.18 * Math.sin(phase); // counter-rotation

    const pelvisPos: Vec3 = [pPelvis[0] + swayX, pPelvis[1] + bounceY, pPelvis[2]];
    outJoints.set('pelvis', pelvisPos);

    // Transform spine & torso joints relative to pelvis
    const transformTorso = (id: string, extraYawScale: number): Vec3 => {
      const rel = sub3(restJointMap.get(id)!, pPelvis);
      let v = rotateX(rel, torsoForwardPitch);
      v = rotateY(v, pelvisYaw + (thoraxYaw - pelvisYaw) * extraYawScale);
      v = rotateZ(v, pelvisRoll * (1 - extraYawScale));
      return add3(pelvisPos, v);
    };

    outJoints.set('lumbar', transformTorso('lumbar', 0.35));
    outJoints.set('thorax', transformTorso('thorax', 0.85));
    outJoints.set('sternumTop', transformTorso('sternumTop', 0.95));
    outJoints.set('neckBase', transformTorso('neckBase', 0.9));
    outJoints.set('neckCut', transformTorso('neckCut', 0.7));

    for (const side of ['L', 'R'] as const) {
      outJoints.set(`clavicle${side}`, transformTorso(`clavicle${side}`, 1.0));
      outJoints.set(`shoulder${side}`, transformTorso(`shoulder${side}`, 1.0));
      // Hips ride with pelvis
      const hipRel = sub3(restJointMap.get(`hip${side}`)!, pPelvis);
      let h = rotateY(hipRel, pelvisYaw);
      h = rotateZ(h, pelvisRoll);
      outJoints.set(`hip${side}`, add3(pelvisPos, h));
    }

    // Legs (L at phase, R at phase + PI)
    const legFrontHints = new Map<string, Vec3>();
    const solveLeg = (side: 'L' | 'R', pLeg: number) => {
      const hip = outJoints.get(`hip${side}`)!;
      // Hip flexion: natural weighty running stride without driving thick thigh into lower belly
      const hipPitch = -(0.14 + 0.56 * Math.sin(pLeg));
      // Knee flexion: positive X-rotation bends shin backward (-Z)
      const swingTuck = Math.max(0, -Math.cos(pLeg));
      const stanceBend = Math.max(0, Math.sin(pLeg)) * 0.25;
      const kneeBend = 0.2 + 1.15 * swingTuck + stanceBend;

      const thighDir = normalize3(
        rotateY(rotateX([0, -1, 0], hipPitch), pelvisYaw * 0.5),
      );
      const knee = add3(hip, scale3(thighDir, cache.thighLen));

      const shinDir = normalize3(
        rotateY(rotateX([0, -1, 0], hipPitch + kneeBend), pelvisYaw * 0.5),
      );
      const ankle = add3(knee, scale3(shinDir, cache.shinLen));

      legFrontHints.set(
        `b_thigh${side}`,
        normalize3(rotateY(rotateX([0, 0, 1], hipPitch), pelvisYaw * 0.5)),
      );
      legFrontHints.set(
        `b_shin${side}`,
        normalize3(rotateY(rotateX([0, 0, 1], hipPitch + kneeBend), pelvisYaw * 0.5)),
      );

      outJoints.set(`knee${side}`, knee);
      outJoints.set(`ankleCut${side}`, ankle);
    };

    solveLeg('L', phase);
    solveLeg('R', phase + Math.PI);

    // Arms (opposite leg phase, clear of heavy torso & hips, true anatomical hinge frontHints)
    const armFrontHints = new Map<string, Vec3>();
    const solveArm = (side: 'L' | 'R', pArm: number) => {
      const shoulder = outJoints.get(`shoulder${side}`)!;
      const sign = side === 'L' ? 1 : -1;

      const shoulderPitch = -(0.08 + 0.48 * Math.sin(pArm));
      const elbowFlex = -(1.14 + 0.20 * Math.sin(pArm));

      let upperDir: Vec3 = [sign * 0.36, -0.933, 0];
      upperDir = normalize3(rotateY(rotateX(upperDir, shoulderPitch), thoraxYaw));
      const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

      let foreDir: Vec3 = [sign * 0.16, -0.987, 0];
      foreDir = normalize3(
        rotateY(rotateX(foreDir, shoulderPitch + elbowFlex), thoraxYaw),
      );
      const wrist = add3(elbow, scale3(foreDir, cache.forearmLen));

      armFrontHints.set(
        `b_upperArm${side}`,
        normalize3(rotateY(rotateX([0, 0, 1], shoulderPitch), thoraxYaw)),
      );
      armFrontHints.set(
        `b_forearm${side}`,
        normalize3(rotateY(rotateX([0, 0, 1], shoulderPitch + elbowFlex), thoraxYaw)),
      );

      outJoints.set(`elbow${side}`, elbow);
      outJoints.set(`wristCut${side}`, wrist);
    };

    solveArm('L', phase + Math.PI);
    solveArm('R', phase);

    // Compute bone skinning matrices
    const boneSkinMatrices = new Float32Array(bones.length * 16);
    const boneCenters = new Float32Array(bones.length * 3);
    const boneUpDirs = new Float32Array(bones.length * 3);
    const animMat = new Float32Array(16);

    const yawTwist = 0.15 * Math.sin(phase);
    const pelvisYawHint = 0.14 * Math.sin(phase);

    for (let i = 0; i < bones.length; i++) {
      const b = bones[i];
      const a = outJoints.get(b.from)!;
      const c = outJoints.get(b.to)!;
      const dir = sub3(c, a);
      const frontHint: Vec3 =
        armFrontHints.get(b.id) ??
        legFrontHints.get(b.id) ??
        (b.id === 'b_thorax' || b.id === 'b_sternum' || b.id === 'b_clavL' || b.id === 'b_clavR'
          ? [Math.sin(-yawTwist), 0, Math.cos(-yawTwist)]
          : b.id === 'b_lumbar' || b.id === 'b_pelvisL' || b.id === 'b_pelvisR'
            ? [Math.sin(pelvisYawHint), 0, Math.cos(pelvisYawHint)]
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

  // Exact identity when paused at rest pose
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
