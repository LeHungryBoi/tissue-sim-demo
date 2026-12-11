/*
 * Purpose: Athletic forward running gait evaluation with airborne flight phase, high knee drive, and bent-arm pumping.
 * Inputs: RunRigCache, gait phase (radians), active flag.
 * Outputs: RigPoseResult for the running cycle.
 * To add other animations, create sibling files in src/anatomy/animations/.
 */
import { add3, clamp, normalize3, scale3, sub3 } from '../math';
import type { Vec3 } from '../types';
import {
  evalPeriodicCatmull,
  evaluateRestPose,
  finalizeBoneMatrices,
  lerp,
  rotateX,
  rotateY,
  rotateZ,
  wrap01,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const RUN_ANIMATION_META: AnimationMeta = {
  id: 'run',
  label: 'Run Cycle',
  description:
    'Dynamic forward running gait with true airborne flight phase, deep heel tuck, and bent-arm drive',
  basePhaseSpeed: 9.8,
  ovalLocomotion: true,
  ovalSpeed: 0.38,
  aerialFraming: false,
};

const DEG = Math.PI / 180;
const TAU = Math.PI * 2;

// Leg phase u in [0, 1): 0.00 strike -> 0.11 midstance -> 0.23 push-off -> 0.35 flight -> 0.58 heel-tuck -> 0.78 high-knee -> 0.90 paw-back
const HIP_FLEX_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 26],
  [0.11, 2],
  [0.23, -32],
  [0.35, -36],
  [0.50, -10],
  [0.64, 30],
  [0.78, 57],
  [0.90, 48],
];

const KNEE_BEND_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 18],
  [0.07, 30],
  [0.14, 36],
  [0.23, 14],
  [0.35, 42],
  [0.50, 110],
  [0.64, 116],
  [0.78, 76],
  [0.90, 42],
];

// Double-frequency vertical pelvis bounce (meters) over half-cycle u2 in [0, 1)
const PELVIS_BOUNCE_M_KEYS: readonly (readonly [number, number])[] = [
  [0.00, -0.036],
  [0.10, -0.024],
  [0.25, -0.062],
  [0.46, 0.006],
  [0.72, 0.082],
  [0.88, 0.030],
];

// Arm drive indexed by contralateral leg phase uOpp in [0, 1): forward pump aligns with contralateral high knee (uOpp=0.78..0.86)
const ARM_SHOULDER_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 24],
  [0.15, -18],
  [0.32, -56],
  [0.50, -28],
  [0.66, 16],
  [0.82, 48],
  [0.92, 38],
];

const ARM_ELBOW_DEG_KEYS: readonly (readonly [number, number])[] = [
  [0.00, 102],
  [0.15, 90],
  [0.32, 82],
  [0.50, 92],
  [0.66, 108],
  [0.82, 118],
  [0.92, 110],
];

/**
 * Evaluates a true athletic running stride as `phase` advances:
 * - Spring-mass stance absorption into propulsive rear extension and unmistakable airborne float
 * - Tight heel-to-glute swing tuck passing the stance knee, unfolding from high knee drive
 * - ~16 deg forward trunk lean, synchronized torso counter-twist, and bent-elbow (~82-118 deg) pumping.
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

  const uL = wrap01(phase / TAU);
  const uR = wrap01(uL + 0.5);
  const u2 = wrap01(phase / Math.PI);

  // Align torso/pelvis twist with actual peak leg split (max forward thigh occurs around u = 0.80 -> phase + 1.25)
  const strideCos = Math.cos(phase + 1.25);
  const strideSin = Math.sin(phase + 1.25);

  const bounceY = evalPeriodicCatmull(PELVIS_BOUNCE_M_KEYS, u2);
  const swayX = 0.011 * strideCos;
  const pelvisYaw = -0.15 * strideCos;
  const pelvisRoll = 0.065 * strideSin;
  const torsoForwardPitch = 0.28 + 0.022 * Math.cos(2 * phase + 0.6);
  const pelvisPitch = torsoForwardPitch * 0.48;
  const thoraxYaw = 0.21 * strideCos;

  const pelvisPos: Vec3 = [pPelvis[0] + swayX, pPelvis[1] + bounceY, pPelvis[2]];
  outJoints.set('pelvis', pelvisPos);

  const transformTorso = (id: string, extraYawScale: number): Vec3 => {
    const rel = sub3(restJointMap.get(id)!, pPelvis);
    const pitch = lerp(pelvisPitch, torsoForwardPitch, extraYawScale);
    let v = rotateX(rel, pitch);
    v = rotateY(v, pelvisYaw + (thoraxYaw - pelvisYaw) * extraYawScale);
    v = rotateZ(v, pelvisRoll * (1 - extraYawScale));
    return add3(pelvisPos, v);
  };

  outJoints.set('lumbar', transformTorso('lumbar', 0.38));
  outJoints.set('thorax', transformTorso('thorax', 0.85));
  const sternumTop = transformTorso('sternumTop', 0.96);
  outJoints.set('sternumTop', sternumTop);
  outJoints.set('neckBase', transformTorso('neckBase', 0.90));
  outJoints.set('neckCut', transformTorso('neckCut', 0.68));

  for (const side of ['L', 'R'] as const) {
    const sign = side === 'L' ? 1 : -1;
    // Left arm drives opposite Right leg (`uR`); Right arm drives opposite Left leg (`uL`)
    const uOpp = side === 'L' ? uR : uL;
    const shDeg = evalPeriodicCatmull(ARM_SHOULDER_DEG_KEYS, uOpp);
    const armFwd = clamp(shDeg / 50, -1.1, 1.0);

    const clavBase = transformTorso(`clavicle${side}`, 1.0);
    const clavLift =
      0.017 * Math.max(0, armFwd) - 0.005 * Math.max(0, -armFwd) + 0.004 * bounceY;
    const clavProtract = 0.024 * armFwd;
    const clavRotZ = sign * (0.16 * Math.max(0, armFwd) - 0.07 * Math.max(0, -armFwd));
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
      claviclePos[1] + relScap[1] + 0.011 * Math.max(0, armFwd),
      claviclePos[2] + relScap[2] + 0.018 * armFwd,
    ];
    outJoints.set(`shoulder${side}`, shoulderPos);

    const hipRel = sub3(restJointMap.get(`hip${side}`)!, pPelvis);
    let h = rotateX(hipRel, pelvisPitch);
    h = rotateY(h, pelvisYaw);
    h = rotateZ(h, pelvisRoll);
    outJoints.set(`hip${side}`, add3(pelvisPos, h));
  }

  const legFrontHints = new Map<string, Vec3>();
  const solveLeg = (side: 'L' | 'R', uLeg: number) => {
    const hip = outJoints.get(`hip${side}`)!;
    const hipFlex = evalPeriodicCatmull(HIP_FLEX_DEG_KEYS, uLeg) * DEG;
    const kneeBend = evalPeriodicCatmull(KNEE_BEND_DEG_KEYS, uLeg) * DEG;
    const hipPitch = -hipFlex;
    const legYaw = pelvisYaw * 0.45;

    const sign = side === 'L' ? 1 : -1;
    const adductX = -sign * clamp((Math.abs(hip[0]) - 0.072) * 0.34, 0.010, 0.036);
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

  solveLeg('L', uL);
  solveLeg('R', uR);

  const armFrontHints = new Map<string, Vec3>();
  const solveArm = (side: 'L' | 'R', uOpp: number) => {
    const shoulder = outJoints.get(`shoulder${side}`)!;
    const sign = side === 'L' ? 1 : -1;
    const shDeg = evalPeriodicCatmull(ARM_SHOULDER_DEG_KEYS, uOpp);
    const elbDeg = evalPeriodicCatmull(ARM_ELBOW_DEG_KEYS, uOpp);

    const shoulderPitch = -shDeg * DEG;
    const elbowFlex = -elbDeg * DEG;
    const fwdNorm = clamp(shDeg / 50, -1.1, 1.0);
    // Natural cross-chest inward swing on forward pump, tight near ribs on backswing
    const inwardAngle = -sign * (0.14 * Math.max(0, fwdNorm) - 0.04 * Math.max(0, -fwdNorm));

    let upperDir: Vec3 = [sign * 0.24, -0.971, 0];
    upperDir = normalize3(
      rotateY(rotateZ(rotateX(upperDir, shoulderPitch), inwardAngle), thoraxYaw),
    );
    const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

    let foreDir: Vec3 = [sign * 0.12, -0.993, 0];
    foreDir = normalize3(
      rotateY(rotateZ(rotateX(foreDir, shoulderPitch + elbowFlex), inwardAngle * 1.5), thoraxYaw),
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

  solveArm('L', uR);
  solveArm('R', uL);

  return finalizeBoneMatrices(cache, outJoints, armFrontHints, legFrontHints, thoraxYaw, pelvisYaw);
}
