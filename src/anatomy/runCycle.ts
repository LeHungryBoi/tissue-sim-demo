/*
 * Purpose: Kinematic run-cycle pose evaluation over the skeleton joints.
 * Inputs: SkeletonJoint[]/SkeletonBone[], run phase and speed settings, RunRigCache.
 * Outputs: RigPoseResult joint positions plus cached rig data.
 * To change the rest-pose skeleton, edit skeleton.ts; not this animation file.
 */
import { add3, clamp, cross3, dist3, normalize3, scale3, sub3 } from './math';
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
    f = [0, 0, 1];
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

function invertRigidMatrix4(m: Float32Array, mOff: number, out: Float32Array, oOff: number): void {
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

export interface RunRigCache {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
  restJointMap: Map<string, Vec3>;
  restInvMatrices: Float32Array;
  thighLen: number;
  shinLen: number;
  upperArmLen: number;
  forearmLen: number;
  clavicleLen: number;
  scapulaLen: number;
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

/**
 * Evaluates an anatomically faithful forward-running biomechanical pose as `phase` increases:
 * - At leg phase pLeg = 0: front heel strike (+Z), knee nearly straight
 * - During pLeg in [0, PI]: stance foot sweeps BACKWARD (-Z) propelling runner FORWARD (+Z)
 * - At pLeg = 3PI/2: active swing-leg recovery with deep knee tuck clearing the ground
 * - Counter-rotating ribcage, active 2-segment clavicle/shoulder girdle rhythm, and elbow pumping.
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

    // Double-frequency vertical CG bounce: drops softly into mid-stance (~0.35 rad) and peaks at flight (~2.0 rad)
    const halfPhase = ((phase % Math.PI) + Math.PI) % Math.PI;
    const strikeImpulse = Math.exp(-Math.pow((halfPhase - 0.35) / 0.28, 2));
    const bounceY = -0.022 + 0.052 * Math.abs(Math.sin(phase)) - 0.024 * strikeImpulse;
    const swayX = 0.013 * Math.cos(phase);
    // Pelvic yaw: when Left leg drives forward (cos(phase) > 0), Left hip rotates forward (-Y rotation)
    const pelvisYaw = -0.13 * Math.cos(phase);
    const pelvisRoll = 0.055 * Math.sin(phase);
    const torsoForwardPitch = 0.15; // athletic forward lean (+Z)
    // Counter-rotating thorax yaw: when Right arm drives forward (cos(phase) > 0), Right shoulder rotates forward (+Y rotation)
    const thoraxYaw = 0.16 * Math.cos(phase);

    const pelvisPos: Vec3 = [pPelvis[0] + swayX, pPelvis[1] + bounceY, pPelvis[2]];
    outJoints.set('pelvis', pelvisPos);

    const transformTorso = (id: string, extraYawScale: number): Vec3 => {
      const rel = sub3(restJointMap.get(id)!, pPelvis);
      let v = rotateX(rel, torsoForwardPitch * (0.4 + 0.6 * extraYawScale));
      v = rotateY(v, pelvisYaw + (thoraxYaw - pelvisYaw) * extraYawScale);
      v = rotateZ(v, pelvisRoll * (1 - extraYawScale));
      return add3(pelvisPos, v);
    };

    outJoints.set('lumbar', transformTorso('lumbar', 0.38));
    outJoints.set('thorax', transformTorso('thorax', 0.85));
    const sternumTop = transformTorso('sternumTop', 0.96);
    outJoints.set('sternumTop', sternumTop);
    outJoints.set('neckBase', transformTorso('neckBase', 0.90));
    outJoints.set('neckCut', transformTorso('neckCut', 0.70));

    // Shoulder girdle kinematics (scapulohumeral rhythm: clavicle & scapula elevate, protract, and upward-rotate with arm swing)
    for (const side of ['L', 'R'] as const) {
      const sign = side === 'L' ? 1 : -1;
      const pArm = side === 'L' ? phase + Math.PI : phase;
      const armForward = Math.cos(pArm); // +1 when this arm drives forward

      const clavBase = transformTorso(`clavicle${side}`, 1.0);
      const clavLift =
        0.015 * Math.max(0, armForward) - 0.004 * Math.max(0, -armForward) + 0.005 * bounceY;
      const clavProtract = 0.020 * armForward;
      const clavRotZ = sign * (0.14 * Math.max(0, armForward) - 0.06 * Math.max(0, -armForward));
      const relClav = sub3(clavBase, sternumTop);
      const clavSteered = add3(sternumTop, rotateZ(relClav, clavRotZ));
      const claviclePos: Vec3 = [
        clavSteered[0],
        clavSteered[1] + clavLift,
        clavSteered[2] + clavProtract,
      ];
      outJoints.set(`clavicle${side}`, claviclePos);

      const shRestTransformed = transformTorso(`shoulder${side}`, 1.0);
      const relScap = rotateZ(sub3(shRestTransformed, clavBase), clavRotZ * 0.55);
      const shoulderPos: Vec3 = [
        claviclePos[0] + relScap[0],
        claviclePos[1] + relScap[1] + 0.009 * Math.max(0, armForward),
        claviclePos[2] + relScap[2] + 0.015 * armForward,
      ];
      outJoints.set(`shoulder${side}`, shoulderPos);

      // Hip acetabula ride directly with pelvic basin
      const hipRel = sub3(restJointMap.get(`hip${side}`)!, pPelvis);
      let h = rotateY(hipRel, pelvisYaw);
      h = rotateZ(h, pelvisRoll);
      outJoints.set(`hip${side}`, add3(pelvisPos, h));
    }

    // Legs: Left at `phase`, Right at `phase + PI`. Forward strike at cos(pLeg) = +1, stance pushback over [0, PI], tucked recovery over [PI, 2PI].
    const legFrontHints = new Map<string, Vec3>();
    const solveLeg = (side: 'L' | 'R', pLeg: number) => {
      const hip = outJoints.get(`hip${side}`)!;
      const cLeg = Math.cos(pLeg);
      const sLeg = Math.sin(pLeg);

      // Hip pitch: negative bends thigh forward (+Z), positive extends thigh backward (-Z)
      const hipPitch = -(0.12 + 0.56 * cLeg);
      // Swing knee tuck peaks at pLeg = 3PI/2 (where -sLeg = +1); stance cushion peaks at mid-stance pLeg = PI/2
      const swingTuck = Math.max(0, -sLeg);
      const stanceCushion = Math.max(0, sLeg) * 0.28;
      const kneeBend = 0.20 + 1.15 * swingTuck + stanceCushion;
      const legYaw = pelvisYaw * 0.45;

      const sign = side === 'L' ? 1 : -1;
      const adductX = -sign * clamp((Math.abs(hip[0]) - 0.072) * 0.34, 0.010, 0.038);
      const thighDir = normalize3(rotateY(rotateX(normalize3([adductX, -1, 0]), hipPitch), legYaw));
      const knee = add3(hip, scale3(thighDir, cache.thighLen));

      const shinDir = normalize3(rotateY(rotateX([0, -1, 0], hipPitch + kneeBend), legYaw));
      const ankle = add3(knee, scale3(shinDir, cache.shinLen));

      legFrontHints.set(
        `b_thigh${side}`,
        normalize3(rotateY(rotateX([0, 0, 1], hipPitch), legYaw)),
      );
      legFrontHints.set(
        `b_shin${side}`,
        normalize3(rotateY(rotateX([0, 0, 1], hipPitch + kneeBend), legYaw)),
      );

      outJoints.set(`knee${side}`, knee);
      outJoints.set(`ankleCut${side}`, ankle);
    };

    solveLeg('L', phase);
    solveLeg('R', phase + Math.PI);

    // Arms: opposite leg phase (L arm at phase + PI, R arm at phase)
    const armFrontHints = new Map<string, Vec3>();
    const solveArm = (side: 'L' | 'R', pArm: number) => {
      const shoulder = outJoints.get(`shoulder${side}`)!;
      const sign = side === 'L' ? 1 : -1;
      const cArm = Math.cos(pArm);

      const shoulderPitch = -(0.06 + 0.56 * cArm);
      // Dynamic elbow pump: bends deeper (~102 deg flexion) during forward arm drive, opens (~44 deg) on backswing
      const elbowFlex = -(1.25 + 0.56 * cArm);
      // Negative sign*cArm sweeps arm slightly inward across front torso on forward drive and clear of hip on backswing
      const inwardAngle = -sign * 0.08 * cArm;

      let upperDir: Vec3 = [sign * 0.258, -0.966, 0];
      upperDir = normalize3(
        rotateY(rotateZ(rotateX(upperDir, shoulderPitch), inwardAngle), thoraxYaw),
      );
      const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

      let foreDir: Vec3 = [sign * 0.14, -0.990, 0];
      foreDir = normalize3(
        rotateY(rotateZ(rotateX(foreDir, shoulderPitch + elbowFlex), inwardAngle * 1.4), thoraxYaw),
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
