/*
 * Purpose: Pure biomechanical evaluator for static extreme-pose stress tests (Arm Up/Back, Legs Down, Arm Sweep 0..180, Stride Extremes).
 * Inputs: RunRigCache and StaticPoseSettings (preset id, manual cycle phase, and arm elevation angle).
 * Outputs: RigPoseResult with jointPositions and bone skinning transforms.
 * To add dynamic gait timing, edit runCycle.ts; this file strictly evaluates static check poses.
 */
import { add3, clamp, normalize3, scale3, sub3 } from './math';
import {
  evaluateRunPose,
  makeBasisMatrix4,
  mulMat4,
  rotateX,
  rotateY,
  rotateZ,
  type RigPoseResult,
  type RunRigCache,
} from './runCycle';
import type { StaticPoseId, StaticPoseSettings, Vec3 } from './types';

export interface StaticPosePresetInfo {
  id: StaticPoseId;
  label: string;
  description: string;
}

export const STATIC_POSE_PRESETS: readonly StaticPosePresetInfo[] = [
  {
    id: 'armUpBack',
    label: 'Arm Up / Back',
    description: 'Left arm raised overhead, right arm pulled back, extreme walk stride',
  },
  {
    id: 'legsDown',
    label: 'Legs Straight',
    description: 'Both legs straight down with upper-body arm-up / arm-back rigging check',
  },
  {
    id: 'armSweep',
    label: 'Arm Sweep (0°–180°)',
    description: 'Legs straight down while left arm sweeps from straight down (0°) to overhead (180°)',
  },
  {
    id: 'strideLeft',
    label: 'Stride Extreme L (0)',
    description: 'Walk/run extreme left-leg forward strike (phase 0)',
  },
  {
    id: 'strideRight',
    label: 'Stride Extreme R (π)',
    description: 'Walk/run extreme right-leg forward strike (phase π)',
  },
  {
    id: 'armReachBack',
    label: 'Reach / Arm Back',
    description: 'Left arm forward 90° reach, right arm pulled back, split stance',
  },
  {
    id: 'legLiftAbduct',
    label: 'Leg Lift / Open',
    description: 'Left thigh lifted and abducted outward to verify gluteal cheek separation',
  },
  {
    id: 'customPhase',
    label: 'Custom Phase',
    description: 'Manual walk/run cycle phase angle scrub',
  },
];

interface AsymmetricPoseParams {
  legsStraight?: boolean;
  legPhase: number;
  shoulderPitchL: number;
  elbowFlexL: number;
  shoulderAbductL: number;
  shoulderPitchR: number;
  elbowFlexR: number;
  shoulderAbductR: number;
  thoraxYaw: number;
  torsoForwardPitch: number;
}

function finalizeBoneMatrices(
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

function solveStraightLegs(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  legFrontHints: Map<string, Vec3>,
): void {
  for (const side of ['L', 'R'] as const) {
    const sign = side === 'L' ? 1 : -1;
    const hip = outJoints.get(`hip${side}`)!;
    // Slight anatomical medial femoral inclination (Q-angle) keeps knees & inner thighs naturally aligned
    const adductX = -sign * clamp((Math.abs(hip[0]) - 0.072) * 0.38, 0.012, 0.045);
    const thighDir = normalize3([adductX, -1, 0]);
    const knee = add3(hip, scale3(thighDir, cache.thighLen));
    const ankle = add3(knee, [0, -cache.shinLen, 0]);
    legFrontHints.set(`b_thigh${side}`, [0, 0, 1]);
    legFrontHints.set(`b_shin${side}`, [0, 0, 1]);
    outJoints.set(`knee${side}`, knee);
    outJoints.set(`ankleCut${side}`, ankle);
  }
}

function evaluateAsymmetricExtremePose(
  cache: RunRigCache,
  cfg: AsymmetricPoseParams,
): RigPoseResult {
  const { restJointMap } = cache;
  const outJoints = new Map<string, Vec3>();
  const pPelvis = restJointMap.get('pelvis')!;

  const straightLegs = Boolean(cfg.legsStraight);
  const cLeg = straightLegs ? 0 : Math.cos(cfg.legPhase);
  const sLeg = straightLegs ? 0 : Math.sin(cfg.legPhase);
  const pelvisYaw = straightLegs ? 0 : -0.15 * cLeg;
  const pelvisRoll = straightLegs ? 0 : 0.055 * sLeg;
  const bounceY = straightLegs ? 0 : -0.028;

  const pelvisPos: Vec3 = [pPelvis[0] + 0.012 * cLeg, pPelvis[1] + bounceY, pPelvis[2]];
  outJoints.set('pelvis', pelvisPos);

  const transformTorso = (id: string, extraYawScale: number): Vec3 => {
    const rel = sub3(restJointMap.get(id)!, pPelvis);
    let v = rotateX(rel, cfg.torsoForwardPitch * (0.4 + 0.6 * extraYawScale));
    v = rotateY(v, pelvisYaw + (cfg.thoraxYaw - pelvisYaw) * extraYawScale);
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
    const pitch = side === 'L' ? cfg.shoulderPitchL : cfg.shoulderPitchR;
    const elevRad = Math.max(0, -pitch);
    const extRad = Math.max(0, pitch);

    const clavBase = transformTorso(`clavicle${side}`, 1.0);
    const clavSpanRef = Math.max(0.185, Math.abs(restJointMap.get(`shoulder${side}`)![0] - restJointMap.get('sternumTop')![0]));
    const clavWidthNorm = clamp(0.185 / clavSpanRef, 0.50, 1.0);
    const clavLift = (0.007 * Math.min(1.1, elevRad / 1.8) - 0.007 * Math.min(1, extRad)) * clavWidthNorm;
    const clavProtract = 0.012 * Math.sin(Math.min(Math.PI * 0.5, elevRad)) - 0.020 * Math.min(1, extRad);
    const clavRotZ = sign * (0.33 * clavWidthNorm * Math.min(1.0, elevRad / 2.1) - 0.10 * Math.min(1, extRad));
    const relClav = sub3(clavBase, sternumTop);
    const clavSteered = add3(sternumTop, rotateZ(relClav, clavRotZ));
    const clavInward = -sign * 0.012 * Math.min(1.0, elevRad / 2.2);
    const claviclePos: Vec3 = [
      clavSteered[0] + clavInward,
      clavSteered[1] + clavLift,
      clavSteered[2] + clavProtract,
    ];
    outJoints.set(`clavicle${side}`, claviclePos);

    const shRestTransformed = transformTorso(`shoulder${side}`, 1.0);
    const relScap = rotateZ(sub3(shRestTransformed, clavBase), clavRotZ * 1.15);
    const shoulderPos: Vec3 = [
      claviclePos[0] + relScap[0],
      claviclePos[1] + relScap[1] + 0.006 * clavWidthNorm * Math.min(1.3, elevRad / 1.6),
      claviclePos[2] + relScap[2] + 0.009 * Math.sin(Math.min(Math.PI * 0.5, elevRad)) - 0.014 * Math.min(1, extRad),
    ];
    outJoints.set(`shoulder${side}`, shoulderPos);

    const hipRel = sub3(restJointMap.get(`hip${side}`)!, pPelvis);
    let h = rotateY(hipRel, pelvisYaw);
    h = rotateZ(h, pelvisRoll);
    outJoints.set(`hip${side}`, add3(pelvisPos, h));
  }

  const legFrontHints = new Map<string, Vec3>();
  if (straightLegs) {
    solveStraightLegs(cache, outJoints, legFrontHints);
  } else {
    const solveLeg = (side: 'L' | 'R', pLeg: number) => {
      const hip = outJoints.get(`hip${side}`)!;
      const c = Math.cos(pLeg);
      const s = Math.sin(pLeg);
      const hipPitch = -(0.12 + 0.60 * c);
      const swingTuck = Math.max(0, -s);
      const stanceCushion = Math.max(0, s) * 0.25;
      const kneeBend = 0.22 + 1.05 * swingTuck + stanceCushion;
      const legYaw = pelvisYaw * 0.45;

      const thighDir = normalize3(rotateY(rotateX([0, -1, 0], hipPitch), legYaw));
      const knee = add3(hip, scale3(thighDir, cache.thighLen));
      const shinDir = normalize3(rotateY(rotateX([0, -1, 0], hipPitch + kneeBend), legYaw));
      const ankle = add3(knee, scale3(shinDir, cache.shinLen));

      legFrontHints.set(`b_thigh${side}`, normalize3(rotateY(rotateX([0, 0, 1], hipPitch), legYaw)));
      legFrontHints.set(`b_shin${side}`, normalize3(rotateY(rotateX([0, 0, 1], hipPitch + kneeBend), legYaw)));
      outJoints.set(`knee${side}`, knee);
      outJoints.set(`ankleCut${side}`, ankle);
    };
    solveLeg('L', cfg.legPhase);
    solveLeg('R', cfg.legPhase + Math.PI);
  }

  const armFrontHints = new Map<string, Vec3>();
  const solveArm = (side: 'L' | 'R', shoulderPitch: number, elbowFlex: number, abduct: number) => {
    const shoulder = outJoints.get(`shoulder${side}`)!;
    const sign = side === 'L' ? 1 : -1;
    let upperDir: Vec3 = [sign * 0.258, -0.966, 0];
    upperDir = normalize3(rotateY(rotateZ(rotateX(upperDir, shoulderPitch), sign * abduct), cfg.thoraxYaw));
    const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

    let foreDir: Vec3 = [sign * 0.14, -0.990, 0];
    foreDir = normalize3(rotateY(rotateZ(rotateX(foreDir, shoulderPitch + elbowFlex), sign * abduct), cfg.thoraxYaw));
    const wrist = add3(elbow, scale3(foreDir, cache.forearmLen));

    armFrontHints.set(`b_upperArm${side}`, normalize3(rotateY(rotateX([0, 0, 1], shoulderPitch), cfg.thoraxYaw)));
    armFrontHints.set(`b_forearm${side}`, normalize3(rotateY(rotateX([0, 0, 1], shoulderPitch + elbowFlex), cfg.thoraxYaw)));
    outJoints.set(`elbow${side}`, elbow);
    outJoints.set(`wristCut${side}`, wrist);
  };

  solveArm('L', cfg.shoulderPitchL, cfg.elbowFlexL, cfg.shoulderAbductL);
  solveArm('R', cfg.shoulderPitchR, cfg.elbowFlexR, cfg.shoulderAbductR);

  return finalizeBoneMatrices(cache, outJoints, armFrontHints, legFrontHints, cfg.thoraxYaw, pelvisYaw);
}

/**
 * Evaluates straight-leg standing pose with left arm swept laterally from 0° (straight down)
 * through 45°, 90°, 135°, up to 180° (straight up overhead) with scapulohumeral rhythm.
 */
function evaluateArmSweepPose(cache: RunRigCache, armDeg: number): RigPoseResult {
  const { restJointMap } = cache;
  const deg = clamp(armDeg, 0, 180);
  const rad = (deg * Math.PI) / 180;
  const outJoints = new Map<string, Vec3>();

  for (const id of ['pelvis', 'lumbar', 'thorax', 'sternumTop', 'neckBase', 'neckCut', 'hipL', 'hipR']) {
    const p = restJointMap.get(id)!;
    outJoints.set(id, [p[0], p[1], p[2]]);
  }

  const sternumTop = outJoints.get('sternumTop')!;
  // Scapulohumeral rhythm engages smoothly above ~25° of arm elevation
  const scapT = clamp((deg - 25) / 155, 0, 1);
  const scapSmooth = scapT * scapT * (3 - 2 * scapT);

  // Left arm (active elevation sweep 0..180 deg) with breadth-normalized clavicular elevation & medial scapular glide
  const clavBaseL = restJointMap.get('clavicleL')!;
  const shBaseL = restJointMap.get('shoulderL')!;
  const clavSpanRefL = Math.max(0.185, shBaseL[0] - sternumTop[0]);
  const clavWidthNormL = clamp(0.185 / clavSpanRefL, 0.50, 1.0);
  const clavRotZL = 0.34 * clavWidthNormL * scapSmooth;
  const relClavL = sub3(clavBaseL, sternumTop);
  const clavSteeredL = add3(sternumTop, rotateZ(relClavL, clavRotZL));
  const medGlide = 0.014 * scapSmooth;
  const clavicleL: Vec3 = [
    clavSteeredL[0] - medGlide * 0.65,
    clavSteeredL[1] + 0.005 * clavWidthNormL * scapSmooth,
    clavSteeredL[2] + 0.006 * Math.sin(rad),
  ];
  outJoints.set('clavicleL', clavicleL);

  const relScapL = rotateZ(sub3(shBaseL, clavBaseL), clavRotZL * 1.12);
  const shoulderL: Vec3 = [
    clavicleL[0] + relScapL[0] - medGlide * 0.35,
    clavicleL[1] + relScapL[1] + 0.004 * clavWidthNormL * scapSmooth,
    clavicleL[2] + relScapL[2] + 0.005 * Math.sin(rad),
  ];
  outJoints.set('shoulderL', shoulderL);

  // Right arm (neutral straight down 0 deg reference)
  outJoints.set('clavicleR', [...restJointMap.get('clavicleR')!] as Vec3);
  outJoints.set('shoulderR', [...restJointMap.get('shoulderR')!] as Vec3);

  const legFrontHints = new Map<string, Vec3>();
  solveStraightLegs(cache, outJoints, legFrontHints);

  const armFrontHints = new Map<string, Vec3>();
  const upperDirL: Vec3 = [Math.sin(rad), -Math.cos(rad), 0];
  const elbowL = add3(shoulderL, scale3(upperDirL, cache.upperArmLen));
  const wristL = add3(elbowL, scale3(upperDirL, cache.forearmLen));
  outJoints.set('elbowL', elbowL);
  outJoints.set('wristCutL', wristL);
  armFrontHints.set('b_upperArmL', [0, 0, 1]);
  armFrontHints.set('b_forearmL', [0, 0, 1]);

  const shoulderR = outJoints.get('shoulderR')!;
  const downDir: Vec3 = [0, -1, 0];
  const elbowR = add3(shoulderR, scale3(downDir, cache.upperArmLen));
  const wristR = add3(elbowR, scale3(downDir, cache.forearmLen));
  outJoints.set('elbowR', elbowR);
  outJoints.set('wristCutR', wristR);
  armFrontHints.set('b_upperArmR', [0, 0, 1]);
  armFrontHints.set('b_forearmR', [0, 0, 1]);

  return finalizeBoneMatrices(cache, outJoints, armFrontHints, legFrontHints, 0, 0);
}

/**
 * Evaluates a static extreme pose preset or custom walk/run cycle phase for rigging inspection.
 */
export function evaluateStaticPose(
  cache: RunRigCache,
  settings: StaticPoseSettings,
): RigPoseResult {
  switch (settings.poseId) {
    case 'armUpBack':
      return evaluateAsymmetricExtremePose(cache, {
        legPhase: 0,
        shoulderPitchL: -2.42, // ~139 deg forward-up overhead raise
        elbowFlexL: -0.45,
        shoulderAbductL: -0.06,
        shoulderPitchR: 0.92, // ~53 deg backward extension
        elbowFlexR: -0.35,
        shoulderAbductR: 0.08,
        thoraxYaw: -0.18,
        torsoForwardPitch: 0.14,
      });
    case 'legsDown':
      return evaluateAsymmetricExtremePose(cache, {
        legsStraight: true,
        legPhase: 0,
        shoulderPitchL: -2.42,
        elbowFlexL: -0.35,
        shoulderAbductL: 0.04,
        shoulderPitchR: 0.92,
        elbowFlexR: -0.30,
        shoulderAbductR: 0.08,
        thoraxYaw: -0.10,
        torsoForwardPitch: 0.0,
      });
    case 'armSweep':
      return evaluateArmSweepPose(cache, settings.armDeg ?? 90);
    case 'armReachBack':
      return evaluateAsymmetricExtremePose(cache, {
        legPhase: Math.PI,
        shoulderPitchL: -1.52, // ~87 deg horizontal forward reach
        elbowFlexL: -0.32,
        shoulderAbductL: 0.04,
        shoulderPitchR: 0.96, // ~55 deg arm back
        elbowFlexR: -0.48,
        shoulderAbductR: 0.06,
        thoraxYaw: -0.16,
        torsoForwardPitch: 0.16,
      });
    case 'legLiftAbduct': {
      const base = evaluateAsymmetricExtremePose(cache, {
        legsStraight: true,
        legPhase: 0,
        shoulderPitchL: -0.25,
        elbowFlexL: -0.35,
        shoulderAbductL: 0.18,
        shoulderPitchR: -0.25,
        elbowFlexR: -0.35,
        shoulderAbductR: 0.18,
        thoraxYaw: 0.0,
        torsoForwardPitch: 0.04,
      });
      const hipL = base.jointPositions.get('hipL')!;
      const thighDirL = normalize3(rotateZ(rotateX([0, -1, 0], -0.92), 0.56));
      const kneeL = add3(hipL, scale3(thighDirL, cache.thighLen));
      const shinDirL = normalize3(rotateZ(rotateX([0, -1, 0], -0.92 + 1.05), 0.56));
      const ankleL = add3(kneeL, scale3(shinDirL, cache.shinLen));
      base.jointPositions.set('kneeL', kneeL);
      base.jointPositions.set('ankleCutL', ankleL);
      const legFrontHints = new Map<string, Vec3>([
        ['b_thighL', normalize3(rotateZ(rotateX([0, 0, 1], -0.92), 0.56))],
        ['b_shinL', normalize3(rotateZ(rotateX([0, 0, 1], -0.92 + 1.05), 0.56))],
        ['b_thighR', [0, 0, 1]],
        ['b_shinR', [0, 0, 1]],
      ]);
      const armFrontHints = new Map<string, Vec3>([
        ['b_upperArmL', rotateX([0, 0, 1], -0.25)],
        ['b_forearmL', rotateX([0, 0, 1], -0.60)],
        ['b_upperArmR', rotateX([0, 0, 1], -0.25)],
        ['b_forearmR', rotateX([0, 0, 1], -0.60)],
      ]);
      return finalizeBoneMatrices(cache, base.jointPositions, armFrontHints, legFrontHints, 0, 0);
    }
    case 'strideLeft':
      return evaluateRunPose(cache, 0, true);
    case 'strideRight':
      return evaluateRunPose(cache, Math.PI, true);
    case 'customPhase':
    default:
      return evaluateRunPose(cache, settings.phase, true);
  }
}
