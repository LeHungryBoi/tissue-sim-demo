/*
 * Purpose: Pose-driven bilateral gluteal cheek cleft & inner-thigh root contact/opening corrective.
 * Inputs: Posed pelvic/thigh landmarks, vertex rest/posed positions, skin zones, medial reach.
 * Outputs: Openness factors (gluteOpenL/R) and zero-GC vertex apposition pass matching WebGPU shader.
 * To change capsule self-collision bounds, edit selfCollision.ts; not this module.
 */
import { clamp } from './math';
import {
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_PELVIS_ABDOMEN,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
} from './skinZoneRules';
import type { Vec3 } from './types';

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Computes per-side [0..1] gluteal/inner-thigh opening factor from posed thigh flexion & abduction.
 * Stays near 0 during straight standing & normal sagittal running (cheeks/inner thighs apposed)
 * and rises toward 1 when the thigh lifts forward and abducts outward.
 */
export function computeHipLiftAbductOpenness(
  pelvis: Vec3,
  thorax: Vec3,
  hipL: Vec3,
  hipR: Vec3,
  kneeL: Vec3,
  kneeR: Vec3,
): { openL: number; openR: number } {
  let rX = hipL[0] - hipR[0];
  let rY = hipL[1] - hipR[1];
  let rZ = hipL[2] - hipR[2];
  const rLen = Math.hypot(rX, rY, rZ) || 1;
  rX /= rLen; rY /= rLen; rZ /= rLen;

  let uX = thorax[0] - pelvis[0];
  let uY = thorax[1] - pelvis[1];
  let uZ = thorax[2] - pelvis[2];
  const ur = uX * rX + uY * rY + uZ * rZ;
  uX -= ur * rX; uY -= ur * rY; uZ -= ur * rZ;
  const uLen = Math.hypot(uX, uY, uZ) || 1;
  uX /= uLen; uY /= uLen; uZ /= uLen;

  const fX = rY * uZ - rZ * uY;
  const fY = rZ * uX - rX * uZ;
  const fZ = rX * uY - rY * uX;

  const evalSide = (hip: Vec3, knee: Vec3, sign: number): number => {
    const dx = knee[0] - hip[0];
    const dy = knee[1] - hip[1];
    const dz = knee[2] - hip[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    const tx = dx / len, ty = dy / len, tz = dz / len;
    const abduct = (tx * rX + ty * rY + tz * rZ) * sign;
    const flex = Math.max(0, tx * fX + ty * fY + tz * fZ);
    const liftGate = clamp((flex - 0.14) / 0.36, 0, 1);
    const abductGate = clamp((abduct - 0.08) / 0.22, 0, 1);
    const wideAbduct = clamp((abduct - 0.20) / 0.24, 0, 1);
    return clamp(Math.max(liftGate * abductGate, wideAbduct), 0, 1);
  };

  return {
    openL: evalSide(hipL, kneeL, 1),
    openR: evalSide(hipR, kneeR, -1),
  };
}

/**
 * Applies posed pelvic-frame gluteal cheek apposition (when standing/running) and
 * thigh-lift/abduction opening plus upper inner-thigh contact & midline anti-clipping.
 */
export function applyGluteAndInnerThighContact(
  contactVerts: Int32Array,
  positions: Float32Array,
  restPositions: Float32Array,
  skinZones: Uint8Array,
  pelvis: Vec3,
  thorax: Vec3,
  hipL: Vec3,
  hipR: Vec3,
  gluteOpenL: number,
  gluteOpenR: number,
  medialReach: number,
): void {
  const cvLen = contactVerts.length;
  if (cvLen === 0) return;

  let rX = hipL[0] - hipR[0], rY = hipL[1] - hipR[1], rZ = hipL[2] - hipR[2];
  const rLen = Math.hypot(rX, rY, rZ) || 1;
  rX /= rLen; rY /= rLen; rZ /= rLen;

  let uX = thorax[0] - pelvis[0], uY = thorax[1] - pelvis[1], uZ = thorax[2] - pelvis[2];
  const ur = uX * rX + uY * rY + uZ * rZ;
  uX -= ur * rX; uY -= ur * rY; uZ -= ur * rZ;
  const uLen = Math.hypot(uX, uY, uZ) || 1;
  uX /= uLen; uY /= uLen; uZ /= uLen;

  const fX = rY * uZ - rZ * uY;
  const fY = rZ * uX - rX * uZ;
  const fZ = rX * uY - rY * uX;
  const midHipX = (hipL[0] + hipR[0]) * 0.5;
  const midHipY = (hipL[1] + hipR[1]) * 0.5;
  const midHipZ = (hipL[2] + hipR[2]) * 0.5;
  const spAx = pelvis[0], spAy = pelvis[1], spAz = pelvis[2];

  const rCleft = 0.044 + medialReach * 0.40;
  const rOuter = 0.142;
  const rRoot = 0.042 + medialReach * 0.40;
  const rRootOut = 0.130;
  const wallX = 0.0018;

  for (let i = 0; i < cvLen; i++) {
    const v = contactVerts[i];
    const v3 = v * 3;
    const px = positions[v3], py = positions[v3 + 1], pz = positions[v3 + 2];
    const dxH = px - midHipX, dyH = py - midHipY, dzH = pz - midHipZ;
    const posedX = dxH * rX + dyH * rY + dzH * rZ;
    const posedY = (px - spAx) * uX + (py - spAy) * uY + (pz - spAz) * uZ;
    if (posedY <= -0.44 || posedY >= 0.080) continue;
    const posedZ = dxH * fX + dyH * fY + dzH * fZ;

    const restX = restPositions[v3];
    const absRestX = restX < 0 ? -restX : restX;
    const restSign = restX >= 0 ? 1 : -1;
    const signedX = posedX * restSign;

    const openSide = restSign > 0 ? gluteOpenL : gluteOpenR;
    const openOther = restSign > 0 ? gluteOpenR : gluteOpenL;
    const cleftClose = (1.0 - openSide) * (1.0 - 0.50 * openOther);

    const fatScale = Math.max(0, medialReach - 0.016);
    const yLowA = -0.155 - fatScale * 2.4;
    const yFloor = -0.132 - fatScale * 2.95;

    let pullA = 0;
    let openPushA = 0;
    let wallWeightA = 0;
    if (posedZ < 0.008 && posedY > yLowA && posedY < 0.080) {
      const yFade = smoothstep(yLowA, yLowA + 0.050, posedY) * (1.0 - smoothstep(0.015, 0.078, posedY));
      const zFade = smoothstep(0.008, -0.030, posedZ);
      const env = yFade * zFade;
      if (env > 1e-4) {
        wallWeightA = env * (1.0 - smoothstep(0.035, 0.085, absRestX));
        const closeA = cleftClose * env;
        if (closeA > 1e-4 && signedX > wallX && signedX < wallX + rOuter) {
          const d = signedX - wallX;
          const k0 = 1.0 - 0.74 * closeA;
          if (d <= rCleft) {
            const u = d / rCleft;
            pullA = d - d * (k0 + (1.0 - k0) * 0.16 * u * u);
          } else {
            const pullAtR = rCleft * (1.0 - k0) * 0.84;
            const falloff = 1.0 - smoothstep(rCleft, rOuter, d);
            pullA = pullAtR * falloff;
          }
        }
        if (openSide > 1e-4 && absRestX < 0.138) {
          const openBell = smoothstep(0.000, 0.008, absRestX) * (1.0 - smoothstep(0.068, 0.138, absRestX));
          openPushA = (0.024 + medialReach * 0.35) * openSide * openBell * env;
        }
      }
    }

    let pullB = 0;
    let wallWeightB = 0;
    const zId = skinZones[v];
    const isLegOrPelvis =
      zId === SKIN_ZONE_THIGH_L ||
      zId === SKIN_ZONE_THIGH_R ||
      zId === SKIN_ZONE_HIP_CREASE_L ||
      zId === SKIN_ZONE_HIP_CREASE_R ||
      (zId === SKIN_ZONE_PELVIS_ABDOMEN && posedY < -0.052);
    if (isLegOrPelvis && posedY > -0.44 && posedY < -0.045) {
      const yWall = smoothstep(-0.44, -0.34, posedY) * (1.0 - smoothstep(-0.075, -0.045, posedY));
      wallWeightB = clamp(1.0 - (openSide - 0.20) / 0.40, 0, 1) * yWall;
      if (posedY > -0.26 && Math.abs(posedZ) < 0.12) {
        const yRoot = smoothstep(-0.26, -0.14, posedY) * (1.0 - smoothstep(-0.080, -0.045, posedY));
        const zRoot = 1.0 - smoothstep(0.055, 0.12, Math.abs(posedZ));
        const closeB = cleftClose * yRoot * zRoot;
        if (closeB > 1e-4 && signedX > wallX && signedX < wallX + rRootOut) {
          const d = signedX - wallX;
          const k0 = 1.0 - 0.78 * closeB;
          if (d <= rRoot) {
            const u = d / rRoot;
            pullB = d - d * (k0 + (1.0 - k0) * 0.16 * u * u);
          } else {
            const pullAtR = rRoot * (1.0 - k0) * 0.84;
            const falloff = 1.0 - smoothstep(rRoot, rRootOut, d);
            pullB = pullAtR * falloff;
          }
        }
      }
    }

    let tuckY = 0;
    if (
      cleftClose > 1e-4 &&
      absRestX < 0.064 &&
      posedY > yFloor - 0.055 &&
      posedY < yFloor + 0.115 &&
      posedZ > -0.195 &&
      posedZ < 0.035
    ) {
      const xPerin = 1.0 - smoothstep(0.012, 0.064, absRestX);
      const yPerin =
        smoothstep(yFloor - 0.055, yFloor - 0.025, posedY) *
        (1.0 - smoothstep(yFloor + 0.020, yFloor + 0.115, posedY));
      const zPerin =
        smoothstep(-0.195, -0.125, posedZ) * (1.0 - smoothstep(-0.005, 0.035, posedZ));
      tuckY = (0.006 + fatScale * 1.25) * cleftClose * xPerin * yPerin * zPerin;
    }

    const totalPull = pullA > pullB ? pullA : pullB;
    const minWall = wallWeightA > wallWeightB ? wallWeightA : wallWeightB;
    let targetSignedX = signedX - totalPull + openPushA;
    if (minWall > 1e-4 && targetSignedX < wallX) {
      targetSignedX = targetSignedX + (wallX - targetSignedX) * minWall;
    }

    const deltaSigned = targetSignedX - signedX;
    if (deltaSigned > -1e-6 && deltaSigned < 1e-6 && tuckY < 1e-6) continue;
    const corr = deltaSigned * restSign;
    positions[v3] = px + rX * corr + uX * tuckY;
    positions[v3 + 1] = py + rY * corr + uY * tuckY;
    positions[v3 + 2] = pz + rZ * corr + uZ * tuckY;
  }
}
