/*
 * Purpose: Pure biomechanical evaluator for static extreme-pose stress tests (Arm Up/Back, Stride Extremes, Forward Reach).
 * Inputs: RunRigCache and StaticPoseSettings (preset id and manual cycle phase).
 * Outputs: RigPoseResult with jointPositions and bone skinning transforms.
 * To add dynamic gait timing, edit runCycle.ts; this file strictly evaluates static check poses.
 */
import { add3, normalize3, scale3, sub3 } from './math';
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
    id: 'customPhase',
    label: 'Custom Phase',
    description: 'Manual walk/run cycle phase angle scrub',
  },
];

interface AsymmetricPoseParams {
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

function evaluateAsymmetricExtremePose(
  cache: RunRigCache,
  cfg: AsymmetricPoseParams,
): RigPoseResult {
  const { bones, restJointMap, restInvMatrices } = cache;
  const outJoints = new Map<string, Vec3>();
  const pPelvis = restJointMap.get('pelvis')!;

  const cLeg = Math.cos(cfg.legPhase);
  const sLeg = Math.sin(cfg.legPhase);
  const pelvisYaw = -0.15 * cLeg;
  const pelvisRoll = 0.055 * sLeg;
  const bounceY = -0.028;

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
    // Flexion upward/forward (-pitch) drives scapulohumeral elevation & upward rotation
    const elevRad = Math.max(0, -pitch);
    const extRad = Math.max(0, pitch);

    const clavBase = transformTorso(`clavicle${side}`, 1.0);
    const clavLift = 0.022 * Math.min(1.5, elevRad / 1.5) - 0.008 * Math.min(1, extRad);
    const clavProtract = 0.018 * Math.sin(Math.min(Math.PI * 0.5, elevRad)) - 0.022 * Math.min(1, extRad);
    const clavRotZ = sign * (0.28 * Math.min(1.3, elevRad / 1.8) - 0.10 * Math.min(1, extRad));
    const relClav = sub3(clavBase, sternumTop);
    const clavSteered = add3(sternumTop, rotateZ(relClav, clavRotZ));
    const claviclePos: Vec3 = [
      clavSteered[0],
      clavSteered[1] + clavLift,
      clavSteered[2] + clavProtract,
    ];
    outJoints.set(`clavicle${side}`, claviclePos);

    const shRestTransformed = transformTorso(`shoulder${side}`, 1.0);
    const relScap = rotateZ(sub3(shRestTransformed, clavBase), clavRotZ * 0.65);
    const shoulderPos: Vec3 = [
      claviclePos[0] + relScap[0],
      claviclePos[1] + relScap[1] + 0.016 * Math.min(1.4, elevRad / 1.6),
      claviclePos[2] + relScap[2] + 0.014 * Math.sin(Math.min(Math.PI * 0.5, elevRad)) - 0.014 * Math.min(1, extRad),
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

  const boneSkinMatrices = new Float32Array(bones.length * 16);
  const boneCenters = new Float32Array(bones.length * 3);
  const boneUpDirs = new Float32Array(bones.length * 3);
  const animMat = new Float32Array(16);

  const thoraxHint: Vec3 = [Math.sin(cfg.thoraxYaw), 0, Math.cos(cfg.thoraxYaw)];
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
    case 'strideLeft':
      return evaluateRunPose(cache, 0, true);
    case 'strideRight':
      return evaluateRunPose(cache, Math.PI, true);
    case 'customPhase':
    default:
      return evaluateRunPose(cache, settings.phase, true);
  }
}
