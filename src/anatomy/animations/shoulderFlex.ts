/*
 * Purpose: Shoulder & bicep flex animation inspired by 肩膀_big_good樣式_07.gif for visual arm/shoulder anatomy checks.
 * Inputs: RunRigCache, phase (radians), active flag.
 * Outputs: SHOULDER_FLEX_META, evaluateShoulderFlexPose, and per-muscle recruitment signals.
 */
import { add3, clamp, normalize3, scale3 } from '../math';
import type { MuscleDef, Vec3 } from '../types';
import {
  buildArticulatedTorsoAndShoulders,
  evalPeriodicCatmull,
  evaluateRestPose,
  finalizeBoneMatrices,
  rotateX,
  rotateY,
  solveArticulatedLeg,
  wrap01,
} from './mathHelpers';
import type { AnimationMeta, RigPoseResult, RunRigCache } from './types';

export const SHOULDER_FLEX_META: AnimationMeta = {
  id: 'shoulderFlex',
  label: 'Shoulder Flex',
  description:
    'Alternating bicep flex and overhead arm raise sequence for shoulder, deltoid, and axilla anatomy checks',
  basePhaseSpeed: 1.8,
  ovalLocomotion: false,
  aerialFraming: false,
};

const DEG = Math.PI / 180;

// Keyframes matching 肩膀_big_good樣式_07.gif cycle over u in [0, 1):
// u=0.00: R down, L bicep flex -> u=0.25: R flex, L lifting -> u=0.48: R flex, L overhead
// -> u=0.70: double bicep flex -> u=0.86: R overhead, L down -> wraps to u=0.00
const ARM_L_ABDUCT_DEG: readonly (readonly [number, number])[] = [
  [0.00, 86],
  [0.24, 114],
  [0.48, 156],
  [0.70, 86],
  [0.86, 40],
];

const ARM_L_ELBOW_DEG: readonly (readonly [number, number])[] = [
  [0.00, 108],
  [0.24, 68],
  [0.48, 22],
  [0.70, 108],
  [0.86, 22],
];

const ARM_R_ABDUCT_DEG: readonly (readonly [number, number])[] = [
  [0.00, 22],
  [0.24, 78],
  [0.48, 86],
  [0.70, 86],
  [0.86, 156],
];

const ARM_R_ELBOW_DEG: readonly (readonly [number, number])[] = [
  [0.00, 20],
  [0.24, 94],
  [0.48, 108],
  [0.70, 108],
  [0.86, 22],
];

function smoothUnit(value: number): number {
  const t = clamp(value, 0, 1);
  return t * t * (3 - 2 * t);
}

function evaluateShoulderFlexArmAngles(side: 'L' | 'R', phase: number): {
  abductionDeg: number;
  elbowFlexDeg: number;
} {
  const u = wrap01(phase / (Math.PI * 2));
  return side === 'L'
    ? {
        abductionDeg: evalPeriodicCatmull(ARM_L_ABDUCT_DEG, u),
        elbowFlexDeg: evalPeriodicCatmull(ARM_L_ELBOW_DEG, u),
      }
    : {
        abductionDeg: evalPeriodicCatmull(ARM_R_ABDUCT_DEG, u),
        elbowFlexDeg: evalPeriodicCatmull(ARM_R_ELBOW_DEG, u),
      };
}

/**
 * Recruitment envelope for the shoulder-flex reference cycle. This is deliberately
 * separate from bone posing: target joint motion requests recruitment, then the
 * muscle solver uses this signal to add active tension/belly thickening.
 */
export function getShoulderFlexMuscleActivation(muscleId: string, phase: number): number {
  const side: 'L' | 'R' = muscleId.endsWith('_R') ? 'R' : 'L';
  const baseId = muscleId.replace(/_[LR]$/, '');
  const { abductionDeg, elbowFlexDeg } = evaluateShoulderFlexArmAngles(side, phase);
  const elevation = smoothUnit((abductionDeg - 18) / 125);
  const overhead = smoothUnit((abductionDeg - 88) / 75);
  const elbowCurl = smoothUnit((elbowFlexDeg - 18) / 95);
  const elbowExtension =
    smoothUnit((78 - elbowFlexDeg) / 62) * smoothUnit((abductionDeg - 42) / 70);

  switch (baseId) {
    case 'deltoid': return 0.06 + 0.78 * elevation;
    case 'deltoidAnt': return 0.06 + 0.30 * elevation;
    case 'deltoidPost': return 0.06 + 0.24 * elevation;
    case 'supraspinatus': return 0.12 + 0.50 * elevation;
    case 'infraspinatus': return 0.10 + 0.20 * elevation;
    case 'teresMinor': return 0.08 + 0.18 * elevation;
    case 'teresMajor': return 0.08 + 0.12 * (1 - elevation);
    case 'subscapularis': return 0.10 + 0.20 * elevation;
    case 'bicep':
    case 'bicepShort': return 0.05 + 0.82 * elbowCurl;
    case 'brachialis': return 0.05 + 0.68 * elbowCurl;
    case 'brachioradialis': return 0.04 + 0.56 * elbowCurl;
    case 'tricep':
    case 'tricepLat':
    case 'tricepMed': return 0.05 + 0.52 * elbowExtension;
    case 'serratus': return 0.08 + 0.62 * overhead;
    case 'serratusLower': return 0.06 + 0.44 * overhead;
    case 'trap': return 0.08 + 0.48 * overhead;
    case 'trapMid': return 0.08 + 0.30 * overhead;
    case 'trapLower': return 0.08 + 0.42 * overhead;
    case 'pecClav': return 0.08 + 0.20 * elevation;
    default: return 0;
  }
}

export function writeShoulderFlexMuscleActivations(
  muscles: readonly Pick<MuscleDef, 'id'>[],
  phase: number,
  out: Float32Array,
): void {
  out.fill(0);
  const count = Math.min(muscles.length, out.length);
  for (let i = 0; i < count; i++) {
    out[i] = getShoulderFlexMuscleActivation(muscles[i].id, phase);
  }
}

function rotateAroundAxis(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const dot = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
  const cross: Vec3 = [
    axis[1] * v[2] - axis[2] * v[1],
    axis[2] * v[0] - axis[0] * v[2],
    axis[0] * v[1] - axis[1] * v[0],
  ];
  return normalize3([
    v[0] * c + cross[0] * s + axis[0] * dot * (1 - c),
    v[1] * c + cross[1] * s + axis[1] * dot * (1 - c),
    v[2] * c + cross[2] * s + axis[2] * dot * (1 - c),
  ]);
}

function solveCoronalFlexArm(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  armFrontHints: Map<string, Vec3>,
  side: 'L' | 'R',
  abductDeg: number,
  elbowFlexDeg: number,
  thoraxYaw: number,
): void {
  const sign = side === 'L' ? 1 : -1;
  const shoulder = outJoints.get(`shoulder${side}`)!;
  const abductRad = clamp(abductDeg, 0, 178) * DEG;
  const elbowRad = clamp(elbowFlexDeg, 0, 130) * DEG;

  // Slight natural forward plane (~12 deg at flex, ~6 deg at hang/overhead)
  const flexBlend = clamp((abductDeg - 25) / 65, 0, 1) * (1 - clamp((abductDeg - 115) / 50, 0, 1));
  const fwdPlaneRad = (5 + 9 * flexBlend) * DEG;

  // Upper arm direction: 0 deg = straight down [0, -1, 0], 90 deg = horizontal [±1, 0, 0], 180 deg = up [0, 1, 0]
  const upperDirBase: Vec3 = [sign * Math.sin(abductRad), -Math.cos(abductRad), 0];
  const upperDirLocal = normalize3(rotateX(upperDirBase, -fwdPlaneRad));
  const upperDir = normalize3(rotateY(upperDirLocal, thoraxYaw));
  const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

  // Forearm bends upward/inward in the coronal plane (bicep curl) + slight forward tilt
  // At abduct=90, elbow=90 -> forearm points up (+Y) and slightly inward toward head
  const foreAngleFromDown = abductRad + elbowRad;
  const foreFwdTilt = fwdPlaneRad + 0.14 * (elbowRad / (Math.PI * 0.5));
  const foreDirBase: Vec3 = [sign * Math.sin(foreAngleFromDown), -Math.cos(foreAngleFromDown), 0];
  const foreDirLocal = normalize3(rotateX(foreDirBase, -foreFwdTilt));
  const foreDir = normalize3(rotateY(foreDirLocal, thoraxYaw));
  const wrist = add3(elbow, scale3(foreDir, cache.forearmLen));

  // Keep the anterior muscle surface facing forward while applying true axial roll
  // around each limb's own long axis (the previous global-Z rotation barely changed it).
  const overheadRoll = sign * 0.32 * smoothUnit((abductDeg - 105) / 65);
  const curlRoll = sign * 0.10 * smoothUnit((elbowFlexDeg - 35) / 75);
  const frontUpperLocal = rotateAroundAxis(
    rotateX([0, 0, 1], -fwdPlaneRad),
    upperDirLocal,
    overheadRoll + curlRoll,
  );
  const frontForeLocal = rotateAroundAxis(
    rotateX([0, 0, 1], -foreFwdTilt),
    foreDirLocal,
    overheadRoll + curlRoll * 0.55,
  );
  const frontUpper = normalize3(rotateY(frontUpperLocal, thoraxYaw));
  const frontFore = normalize3(rotateY(frontForeLocal, thoraxYaw));

  armFrontHints.set(`b_upperArm${side}`, frontUpper);
  armFrontHints.set(`b_forearm${side}`, frontFore);
  outJoints.set(`elbow${side}`, elbow);
  outJoints.set(`wristCut${side}`, wrist);
}

export function evaluateShoulderFlexPose(
  cache: RunRigCache,
  phase: number,
  active: boolean,
): RigPoseResult {
  if (!active) return evaluateRestPose(cache);

  const pPelvis = cache.restJointMap.get('pelvis')!;

  const leftAngles = evaluateShoulderFlexArmAngles('L', phase);
  const rightAngles = evaluateShoulderFlexArmAngles('R', phase);
  const abductL = leftAngles.abductionDeg;
  const elbowL = leftAngles.elbowFlexDeg;
  const abductR = rightAngles.abductionDeg;
  const elbowR = rightAngles.elbowFlexDeg;

  const elevL = clamp(abductL * DEG, 0, 3.0);
  const elevR = clamp(abductR * DEG, 0, 3.0);

  // Subtle natural chest-proud lean & counter-shift when one arm reaches overhead
  const reachBias = clamp((abductL - abductR) / 140, -1, 1);
  const outJoints = new Map<string, Vec3>();

  const torso = buildArticulatedTorsoAndShoulders(cache, outJoints, {
    pelvisPos: [pPelvis[0], pPelvis[1], pPelvis[2]],
    rootYaw: 0,
    pelvisPitch: -0.02,
    thoraxPitch: -0.04,
    thoraxRoll: -0.03 * reachBias,
    thoraxTwist: 0.04 * reachBias,
    armElevL: elevL,
    armElevR: elevR,
    shoulderGirdleGain: 1.75,
    armFwdL: 0.12,
    armFwdR: 0.12,
  });

  const legFrontHints = new Map<string, Vec3>();
  for (const side of ['L', 'R'] as const) {
    solveArticulatedLeg(cache, outJoints, legFrontHints, side, {
      flexFwdRad: 0.02,
      abductOutRad: 0.10,
      kneeBendRad: 0.04,
      rootYaw: torso.pelvisYaw,
    });
  }

  const armFrontHints = new Map<string, Vec3>();
  solveCoronalFlexArm(cache, outJoints, armFrontHints, 'L', abductL, elbowL, torso.thoraxYaw);
  solveCoronalFlexArm(cache, outJoints, armFrontHints, 'R', abductR, elbowR, torso.thoraxYaw);

  return finalizeBoneMatrices(
    cache,
    outJoints,
    armFrontHints,
    legFrontHints,
    torso.thoraxYaw,
    torso.pelvisYaw,
  );
}
