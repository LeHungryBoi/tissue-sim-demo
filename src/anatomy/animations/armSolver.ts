/*
 * Purpose: Shared thorax-oriented arm kinematic solver (clavicle/scapula girdle + humerus/forearm chain).
 * Inputs: Torso orientation, anatomical shoulder/elbow angles, rest torso joints transformed by the animation.
 * Outputs: Updated clavicle, shoulder, elbow, wristCut joints plus arm bone front hints.
 * To add a new animation, call createTorsoOrientation + solveShoulderGirdle + solveArmChain from your sibling file.
 */
import { add3, clamp, cross3, dot3, normalize3, scale3, sub3 } from '../math';
import type { Vec3 } from '../types';
import { rotateX, rotateY, rotateZ } from './mathHelpers';
import type { RunRigCache } from './types';

export interface TorsoOrientation {
  /** Unit thorax anterior (+Z in upright bind pose). */
  anterior: Vec3;
  /** Unit thorax superior (+Y). */
  superior: Vec3;
  /** Unit thorax lateral (+X, character's left). */
  lateral: Vec3;
}

/** Builds the orthogonal thorax frame with the same XYZ rotation order used by torso transforms. */
export function createTorsoOrientation(pitch: number, yaw: number, roll = 0): TorsoOrientation {
  const rotate = (v: Vec3): Vec3 => rotateZ(rotateY(rotateX(v, pitch), yaw), roll);
  return {
    anterior: normalize3(rotate([0, 0, 1])),
    superior: normalize3(rotate([0, 1, 0])),
    lateral: normalize3(rotate([1, 0, 0])),
  };
}

/** Right-handed Rodrigues rotation around a unit axis (preserves vector length). */
function rotateAroundAxis(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const d = dot3(v, axis);
  const x = cross3(axis, v);
  return [
    v[0] * c + x[0] * s + axis[0] * d * (1 - c),
    v[1] * c + x[1] * s + axis[1] * d * (1 - c),
    v[2] * c + x[2] * s + axis[2] * d * (1 - c),
  ];
}

export interface ShoulderGirdleParams {
  sternumTop: Vec3;
  /** Rest clavicle joint transformed into the current thorax pose. */
  clavicleRest: Vec3;
  /** Rest shoulder joint transformed into the current thorax pose. */
  shoulderRest: Vec3;
  torso: TorsoOrientation;
  /** Clavicle upward rotation around the thorax anterior axis (rad, positive raises the shoulder). */
  elevateRad: number;
  /** Clavicle lift along the thorax superior axis (m). */
  liftM: number;
  /** Clavicle protraction along the thorax anterior axis (m). */
  protractM: number;
  /** Fraction of clavicle elevation carried by the scapula (default 0.55). */
  scapulaFollow?: number;
  /** Extra glenohumeral socket glide along thorax superior / anterior axes (m). */
  shoulderGlideUpM?: number;
  shoulderGlideFwdM?: number;
}

/**
 * Positions clavicle + shoulder from the animated thorax frame.
 * Elevation happens in the thorax frontal plane (about `anterior`), so it follows torso pitch/yaw/roll.
 */
export function solveShoulderGirdle(
  outJoints: Map<string, Vec3>,
  side: 'L' | 'R',
  cfg: ShoulderGirdleParams,
): Vec3 {
  const sign = side === 'L' ? 1 : -1;
  const elevation = sign * cfg.elevateRad;

  const relClav = sub3(cfg.clavicleRest, cfg.sternumTop);
  const steeredClav = rotateAroundAxis(relClav, cfg.torso.anterior, elevation);
  const claviclePos = add3(
    cfg.sternumTop,
    add3(
      steeredClav,
      add3(
        scale3(cfg.torso.superior, cfg.liftM),
        scale3(cfg.torso.anterior, cfg.protractM),
      ),
    ),
  );
  outJoints.set(`clavicle${side}`, claviclePos);

  const relScap = sub3(cfg.shoulderRest, cfg.clavicleRest);
  const steeredScap = rotateAroundAxis(
    relScap,
    cfg.torso.anterior,
    elevation * (cfg.scapulaFollow ?? 0.55),
  );
  const shoulderPos = add3(
    claviclePos,
    add3(
      steeredScap,
      add3(
        scale3(cfg.torso.superior, cfg.shoulderGlideUpM ?? 0),
        scale3(cfg.torso.anterior, cfg.shoulderGlideFwdM ?? 0),
      ),
    ),
  );
  outJoints.set(`shoulder${side}`, shoulderPos);
  return shoulderPos;
}

export interface ArmChainParams {
  torso: TorsoOrientation;
  /** Shoulder flexion in the thorax frame (rad); positive swings the humerus forward. */
  flexFwdRad: number;
  /** Shoulder abduction (rad); positive lifts the humerus laterally away from the ribs. */
  abductRad: number;
  /** Elbow flexion relative to the humerus (rad); 0 = straight arm, positive = forearm folds anteriorly. */
  elbowFlexRad: number;
}

/**
 * Solves the humerus + forearm in the sagittal plane of the thorax:
 * - Shoulder flexion/abduction rotate the upper arm inside the animated thorax frame.
 * - Elbow flexion is a hinge around the current upper arm's own lateral axis, so bending
 *   stays anatomically in-plane (matching the side-view arm raise/flex reference) regardless
 *   of torso lean or shoulder abduction.
 */
export function solveArmChain(
  cache: RunRigCache,
  outJoints: Map<string, Vec3>,
  armFrontHints: Map<string, Vec3>,
  side: 'L' | 'R',
  cfg: ArmChainParams,
): void {
  const sign = side === 'L' ? 1 : -1;
  const shoulder = outJoints.get(`shoulder${side}`)!;
  const { anterior, superior, lateral } = cfg.torso;

  // Neutral humerus hangs along thorax-down, abducted laterally in the coronal plane.
  const down = normalize3(scale3(superior, -1));
  const abducted = normalize3(rotateAroundAxis(down, anterior, sign * cfg.abductRad));
  const upperDir = normalize3(rotateAroundAxis(abducted, lateral, -cfg.flexFwdRad));
  const frontUpper = normalize3(rotateAroundAxis(anterior, lateral, -cfg.flexFwdRad));

  const elbow = add3(shoulder, scale3(upperDir, cache.upperArmLen));

  // Forearm starts aligned with the humerus; elbow flexion rotates around the arm's local hinge axis.
  const frontDot = dot3(upperDir, frontUpper);
  const frontUpperOrtho = normalize3(
    sub3(frontUpper, scale3(upperDir, frontDot)),
  );
  const elbowAxis = normalize3(cross3(upperDir, frontUpperOrtho));
  const elbowFlex = Math.max(0, cfg.elbowFlexRad);
  const foreDir = normalize3(rotateAroundAxis(upperDir, elbowAxis, elbowFlex));
  const frontFore = normalize3(rotateAroundAxis(frontUpperOrtho, elbowAxis, elbowFlex));
  const wrist = add3(elbow, scale3(foreDir, cache.forearmLen));

  armFrontHints.set(`b_upperArm${side}`, frontUpper);
  armFrontHints.set(`b_forearm${side}`, frontFore);
  outJoints.set(`elbow${side}`, elbow);
  outJoints.set(`wristCut${side}`, wrist);
}

function smoothUnit(value: number): number {
  const t = clamp(value, 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Coronal-plane bicep-flex arm pose: abduction raises the humerus sideways, then the
 * forearm folds upward/inward around the elbow (used by shoulderFlex and armFlex).
 */
export function solveCoronalFlexArm(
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
  const abductRad = clamp(abductDeg, 0, 178) * (Math.PI / 180);
  const elbowRad = clamp(elbowFlexDeg, 0, 130) * (Math.PI / 180);

  // Slight natural forward plane (~12 deg at flex, ~6 deg at hang/overhead)
  const flexBlend = clamp((abductDeg - 25) / 65, 0, 1) * (1 - clamp((abductDeg - 115) / 50, 0, 1));
  const fwdPlaneRad = (5 + 9 * flexBlend) * (Math.PI / 180);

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
