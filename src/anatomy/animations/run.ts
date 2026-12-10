/*
 * Purpose: Forward running gait cycle evaluation with counter-rotating torso and scapulohumeral rhythm.
 * Inputs: RunRigCache, gait phase (radians), active flag.
 * Outputs: RigPoseResult for the running cycle.
 * To add other animations, create sibling files in src/anatomy/animations/.
 */
import { add3, clamp, normalize3, scale3, sub3 } from '../math';
import type { Vec3 } from '../types';
import {
  evaluateRestPose,
  finalizeBoneMatrices,
  rotateX,
  rotateY,
  rotateZ,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const RUN_ANIMATION_META: AnimationMeta = {
  id: 'run',
  label: 'Run Cycle',
  description: 'Dynamic forward running gait with counter-rotating thorax and leg drive',
  basePhaseSpeed: 8.8,
  ovalLocomotion: true,
  aerialFraming: false,
};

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
  if (!active) {
    return evaluateRestPose(cache);
  }

  const { restJointMap } = cache;
  const outJoints = new Map<string, Vec3>();
  const pPelvis = restJointMap.get('pelvis')!;

  const halfPhase = ((phase % Math.PI) + Math.PI) % Math.PI;
  const strikeImpulse = Math.exp(-Math.pow((halfPhase - 0.35) / 0.28, 2));
  const bounceY = -0.022 + 0.052 * Math.abs(Math.sin(phase)) - 0.024 * strikeImpulse;
  const swayX = 0.013 * Math.cos(phase);
  const pelvisYaw = -0.13 * Math.cos(phase);
  const pelvisRoll = 0.055 * Math.sin(phase);
  const torsoForwardPitch = 0.15;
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

  for (const side of ['L', 'R'] as const) {
    const sign = side === 'L' ? 1 : -1;
    const pArm = side === 'L' ? phase + Math.PI : phase;
    const armForward = Math.cos(pArm);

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

    const hipRel = sub3(restJointMap.get(`hip${side}`)!, pPelvis);
    let h = rotateY(hipRel, pelvisYaw);
    h = rotateZ(h, pelvisRoll);
    outJoints.set(`hip${side}`, add3(pelvisPos, h));
  }

  const legFrontHints = new Map<string, Vec3>();
  const solveLeg = (side: 'L' | 'R', pLeg: number) => {
    const hip = outJoints.get(`hip${side}`)!;
    const cLeg = Math.cos(pLeg);
    const sLeg = Math.sin(pLeg);

    const hipPitch = -(0.12 + 0.56 * cLeg);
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

  const armFrontHints = new Map<string, Vec3>();
  const solveArm = (side: 'L' | 'R', pArm: number) => {
    const shoulder = outJoints.get(`shoulder${side}`)!;
    const sign = side === 'L' ? 1 : -1;
    const cArm = Math.cos(pArm);

    const shoulderPitch = -(0.06 + 0.56 * cArm);
    const elbowFlex = -(1.25 + 0.56 * cArm);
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

  return finalizeBoneMatrices(cache, outJoints, armFrontHints, legFrontHints, thoraxYaw, pelvisYaw);
}
