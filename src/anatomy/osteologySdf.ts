/*
 * Purpose: Builds osteology proxies (ribcage, sternum, pelvis, scapulae) and bone SDFs.
 * Inputs: SkeletonJoint[] (optional) plus SkeletonBone[] for capsule distances.
 * Outputs: OsteologyProxy[], capsule/closest-point helpers, bone and visceral-core SDFs.
 * To change joint/bone landmarks themselves, edit skeleton.ts; not this file.
 */
import {
  BASE_KNEE_X,
  BASE_KNEE_Y,
  BASE_SHOULDER_X,
  BASE_SHOULDER_Y,
  BASE_SPINE_THORAX_Z,
  getJointMap,
  inferSkeletonFrameFromJoints,
} from './skeleton';
import type { OsteologyProxy, SkeletonBone, SkeletonJoint, Vec3 } from './types';

/**
 * Creates anatomical osteological proxies (ribcage barrel, sternum shield, iliac pelvic blades,
 * sacrum, scapulae, and patellae) anchored directly to the active skeleton joints.
 */
export function createOsteologyProxies(joints?: SkeletonJoint[]): OsteologyProxy[] {
  const jMap = joints ? getJointMap(joints) : null;
  const kneeL = jMap?.get('kneeL')?.position ?? [BASE_KNEE_X, BASE_KNEE_Y, -0.012];
  const kneeR = jMap?.get('kneeR')?.position ?? [-BASE_KNEE_X, BASE_KNEE_Y, -0.012];
  const hipL = jMap?.get('hipL')?.position ?? [0.094, 0.868, -0.008];
  const hipR = jMap?.get('hipR')?.position ?? [-0.094, 0.868, -0.008];
  const ankleL = jMap?.get('ankleCutL')?.position ?? [0.082, 0.086, -0.024];
  const ankleR = jMap?.get('ankleCutR')?.position ?? [-0.082, 0.086, -0.024];
  const shL = jMap?.get('shoulderL')?.position ?? [BASE_SHOULDER_X, BASE_SHOULDER_Y, -0.024];
  const shR = jMap?.get('shoulderR')?.position ?? [-BASE_SHOULDER_X, BASE_SHOULDER_Y, -0.024];

  const unitUp = (from: Vec3, to: Vec3): Vec3 => {
    const dx = from[0] - to[0];
    const dy = from[1] - to[1];
    const dz = from[2] - to[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    return [dx / len, dy / len, dz / len];
  };
  const thighUpL = unitUp(hipL, kneeL);
  const thighUpR = unitUp(hipR, kneeR);
  const shinUpL = unitUp(kneeL, ankleL);
  const shinUpR = unitUp(kneeR, ankleR);
  const zTilt = (up: Vec3): number => Math.atan2(-up[0], up[1]);

  const sf = inferSkeletonFrameFromJoints(joints);
  const ribZCenter = BASE_SPINE_THORAX_Z + (-0.008 - BASE_SPINE_THORAX_Z) * sf.ribScaleZ;
  const sternumZ = BASE_SPINE_THORAX_Z + (0.072 - BASE_SPINE_THORAX_Z) * sf.ribScaleZ;
  const pelZCenter = -0.056 + (-0.010 - -0.056) * sf.pelvisScaleZ;
  const scapZ = BASE_SPINE_THORAX_Z + (-0.068 - BASE_SPINE_THORAX_Z) * sf.ribScaleZ;
  const scapX = 0.114 * sf.ribScaleX + (Math.abs(shL[0]) - BASE_SHOULDER_X * sf.ribScaleX) * 0.45;
  const scapXAbs = Math.max(0.08, scapX);
  const rSc = sf.boneRadiusScale;

  return [
    {
      id: 'osteo_ribcage',
      kind: 'ribcage',
      boneId: 'b_thorax',
      side: 'C',
      center: [0, 1.258, ribZCenter],
      radii: [0.130 * sf.ribScaleX, 0.138, 0.088 * sf.ribScaleZ],
    },
    {
      id: 'osteo_sternum',
      kind: 'sternum',
      boneId: 'b_sternum',
      side: 'C',
      center: [0, 1.312, sternumZ],
      radii: [0.022 * Math.sqrt(sf.ribScaleX), 0.082, 0.015 * rSc],
      tilt: [-0.26, 0, 0],
    },
    {
      id: 'osteo_sacrum',
      kind: 'sacrum',
      boneId: 'b_lumbar',
      side: 'C',
      center: [0, 0.916, -0.056],
      radii: [0.044 * Math.sqrt(sf.pelvisScaleX), 0.062, 0.024 * rSc],
    },
    {
      id: 'osteo_pelvis_L',
      kind: 'pelvisWing',
      boneId: 'b_pelvisL',
      side: 'L',
      center: [0.082 * sf.pelvisScaleX, 0.915, pelZCenter],
      radii: [0.036 * Math.sqrt(sf.pelvisScaleX), 0.068, 0.054 * sf.pelvisScaleZ],
      tilt: [0.18, 0, -0.22],
    },
    {
      id: 'osteo_pelvis_R',
      kind: 'pelvisWing',
      boneId: 'b_pelvisR',
      side: 'R',
      center: [-0.082 * sf.pelvisScaleX, 0.915, pelZCenter],
      radii: [0.036 * Math.sqrt(sf.pelvisScaleX), 0.068, 0.054 * sf.pelvisScaleZ],
      tilt: [0.18, 0, 0.22],
    },
    {
      id: 'osteo_scapula_L',
      kind: 'scapula',
      boneId: 'b_scapL',
      side: 'L',
      center: [scapXAbs, shL[1] - 0.027, scapZ],
      radii: [0.044 * Math.sqrt(sf.ribScaleX), 0.064, 0.016 * rSc],
      tilt: [0.12, -0.22, -0.14],
    },
    {
      id: 'osteo_scapula_R',
      kind: 'scapula',
      boneId: 'b_scapR',
      side: 'R',
      center: [-scapXAbs, shR[1] - 0.027, scapZ],
      radii: [0.044 * Math.sqrt(sf.ribScaleX), 0.064, 0.016 * rSc],
      tilt: [0.12, 0.22, 0.14],
    },
    {
      id: 'osteo_patella_L',
      kind: 'patella',
      boneId: 'b_thighL',
      side: 'L',
      center: [kneeL[0] - thighUpL[0] * 0.002, kneeL[1] - thighUpL[1] * 0.002, kneeL[2] + 0.021 * rSc],
      radii: [0.019 * rSc, 0.023 * rSc, 0.012 * rSc],
      tilt: [0, 0, zTilt(thighUpL)],
    },
    {
      id: 'osteo_patella_R',
      kind: 'patella',
      boneId: 'b_thighR',
      side: 'R',
      center: [kneeR[0] - thighUpR[0] * 0.002, kneeR[1] - thighUpR[1] * 0.002, kneeR[2] + 0.021 * rSc],
      radii: [0.019 * rSc, 0.023 * rSc, 0.012 * rSc],
      tilt: [0, 0, zTilt(thighUpR)],
    },
    {
      id: 'osteo_knee_condyle_L',
      kind: 'patella',
      boneId: 'b_thighL',
      side: 'L',
      center: [kneeL[0] + thighUpL[0] * 0.010, kneeL[1] + thighUpL[1] * 0.010, kneeL[2] - 0.003],
      radii: [0.028 * rSc, 0.021 * rSc, 0.022 * rSc],
      tilt: [0, 0, zTilt(thighUpL)],
    },
    {
      id: 'osteo_knee_condyle_R',
      kind: 'patella',
      boneId: 'b_thighR',
      side: 'R',
      center: [kneeR[0] + thighUpR[0] * 0.010, kneeR[1] + thighUpR[1] * 0.010, kneeR[2] - 0.003],
      radii: [0.028 * rSc, 0.021 * rSc, 0.022 * rSc],
      tilt: [0, 0, zTilt(thighUpR)],
    },
    {
      id: 'osteo_knee_plateau_L',
      kind: 'patella',
      boneId: 'b_shinL',
      side: 'L',
      center: [kneeL[0] - shinUpL[0] * 0.016, kneeL[1] - shinUpL[1] * 0.016, kneeL[2] - 0.002],
      radii: [0.026 * rSc, 0.017 * rSc, 0.020 * rSc],
      tilt: [0, 0, zTilt(shinUpL)],
    },
    {
      id: 'osteo_knee_plateau_R',
      kind: 'patella',
      boneId: 'b_shinR',
      side: 'R',
      center: [kneeR[0] - shinUpR[0] * 0.016, kneeR[1] - shinUpR[1] * 0.016, kneeR[2] - 0.002],
      radii: [0.026 * rSc, 0.017 * rSc, 0.020 * rSc],
      tilt: [0, 0, zTilt(shinUpR)],
    },
  ];
}

export function capsuleSDF(p: Vec3, a: Vec3, b: Vec3, r: number): number {
  const pax = p[0] - a[0];
  const pay = p[1] - a[1];
  const paz = p[2] - a[2];

  const bax = b[0] - a[0];
  const bay = b[1] - a[1];
  const baz = b[2] - a[2];

  const dotBA = bax * bax + bay * bay + baz * baz;
  let h = 0;
  if (dotBA > 1e-8) {
    h = Math.max(0, Math.min(1, (pax * bax + pay * bay + paz * baz) / dotBA));
  }

  const dx = pax - bax * h;
  const dy = pay - bay * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
}

export function closestPointOnSegment(
  p: Vec3,
  a: Vec3,
  b: Vec3,
): { distSq: number; t: number; point: Vec3 } {
  const bax = b[0] - a[0];
  const bay = b[1] - a[1];
  const baz = b[2] - a[2];
  const dotBA = bax * bax + bay * bay + baz * baz;
  let t = 0;
  if (dotBA > 1e-8) {
    t = Math.max(
      0,
      Math.min(
        1,
        ((p[0] - a[0]) * bax + (p[1] - a[1]) * bay + (p[2] - a[2]) * baz) / dotBA,
      ),
    );
  }
  const cx = a[0] + bax * t;
  const cy = a[1] + bay * t;
  const cz = a[2] + baz * t;
  const dx = p[0] - cx;
  const dy = p[1] - cy;
  const dz = p[2] - cz;
  return { distSq: dx * dx + dy * dy + dz * dz, t, point: [cx, cy, cz] };
}

function evalEllipsoidSDF(
  px: number,
  py: number,
  pz: number,
  center: Vec3,
  radii: Vec3,
  taperY = 0,
  tilt?: Vec3,
): number {
  let dx = px - center[0];
  let dy = py - center[1];
  let dz = pz - center[2];

  if (tilt) {
    const tx = tilt[0];
    const ty = tilt[1];
    const tz = tilt[2];
    if (tz !== 0) {
      const c = Math.cos(-tz);
      const s = Math.sin(-tz);
      const nx = dx * c - dy * s;
      const ny = dx * s + dy * c;
      dx = nx;
      dy = ny;
    }
    if (ty !== 0) {
      const c = Math.cos(-ty);
      const s = Math.sin(-ty);
      const nx = dx * c + dz * s;
      const nz = -dx * s + dz * c;
      dx = nx;
      dz = nz;
    }
    if (tx !== 0) {
      const c = Math.cos(-tx);
      const s = Math.sin(-tx);
      const ny = dy * c - dz * s;
      const nz = dy * s + dz * c;
      dy = ny;
      dz = nz;
    }
  }

  const yNorm = Math.max(-1, Math.min(1, dy / Math.max(0.01, radii[1])));
  const scaleXZ = taperY !== 0 ? 1.0 - taperY * Math.max(0, yNorm) : 1.0;
  const rx = radii[0] * scaleXZ;
  const ry = radii[1];
  const rz = radii[2] * scaleXZ;
  const k0 = Math.hypot(dx / rx, dy / ry, dz / rz);
  if (k0 < 1e-6) return -Math.min(rx, ry, rz);
  const k1 = Math.hypot(dx / (rx * rx), dy / (ry * ry), dz / (rz * rz));
  return (k0 * (k0 - 1.0)) / Math.max(1e-6, k1);
}

let _defaultOsteoProxies: OsteologyProxy[] | null = null;

/**
 * Evaluates anatomical bone & osteology SDF (long bones + ribcage, sternum, pelvis wings, sacrum,
 * scapulae, patellae). Note: `b_sternum` bone is a kinematic rig link from posterior T7 to anterior
 * manubrium, so its geometric osteology uses the anterior `osteo_sternum` + `osteo_ribcage` rather
 * than a diagonal rod through the mediastinum.
 */
export function evaluateOsteologySDF(
  p: Vec3,
  bones: SkeletonBone[],
  jointMap: Map<string, SkeletonJoint>,
  proxies?: readonly OsteologyProxy[],
  boneSkinMatrices?: Float32Array,
  boneIdxById?: Map<string, number>,
): number {
  let minD = Infinity;

  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    if (b.id === 'b_sternum') continue;
    const ja = jointMap.get(b.from);
    const jb = jointMap.get(b.to);
    if (!ja || !jb) continue;
    const d = capsuleSDF(p, ja.position, jb.position, b.radius + 0.008);
    if (d < minD) minD = d;
  }

  const list = proxies ?? (_defaultOsteoProxies ??= createOsteologyProxies());
  for (let i = 0; i < list.length; i++) {
    const pr = list[i];
    let qx = p[0];
    let qy = p[1];
    let qz = p[2];

    if (boneSkinMatrices && boneIdxById) {
      const bi = boneIdxById.get(pr.boneId);
      if (bi !== undefined) {
        const mOff = bi * 16;
        const dx = qx - boneSkinMatrices[mOff + 12];
        const dy = qy - boneSkinMatrices[mOff + 13];
        const dz = qz - boneSkinMatrices[mOff + 14];
        qx = boneSkinMatrices[mOff + 0] * dx + boneSkinMatrices[mOff + 1] * dy + boneSkinMatrices[mOff + 2] * dz;
        qy = boneSkinMatrices[mOff + 4] * dx + boneSkinMatrices[mOff + 5] * dy + boneSkinMatrices[mOff + 6] * dz;
        qz = boneSkinMatrices[mOff + 8] * dx + boneSkinMatrices[mOff + 9] * dy + boneSkinMatrices[mOff + 10] * dz;
      }
    }

    const taper = pr.kind === 'ribcage' ? 0.24 : 0;
    const d = evalEllipsoidSDF(qx, qy, qz, pr.center, pr.radii, taper, pr.tilt);
    if (d < minD) minD = d;
  }

  return minD;
}

/**
 * Evaluates deep thoracic & abdominopelvic visceral cavity SDF (heart/lungs, GI viscera, pelvic floor)
 * strictly deep to rectus abdominis, obliques, and erector spinae so fat voxelization never fills
 * internal organ cavities with adipose voxels. Scales proportionally when `osteoProxies` is supplied.
 */
export function evaluateVisceralCoreSDF(
  p: Vec3,
  osteoProxies?: readonly OsteologyProxy[],
): number {
  let sx = 1.0;
  let sz = 1.0;
  let pxScale = 1.0;
  if (osteoProxies) {
    const rib = osteoProxies.find((pr) => pr.kind === 'ribcage');
    const pel = osteoProxies.find((pr) => pr.kind === 'pelvisWing');
    if (rib) {
      sx = rib.radii[0] / 0.130;
      sz = rib.radii[2] / 0.088;
    }
    if (pel) {
      pxScale = Math.abs(pel.center[0]) / 0.082;
    }
  }
  const px = p[0], py = p[1], pz = p[2];
  const thoraxZ = BASE_SPINE_THORAX_Z + (-0.010 - BASE_SPINE_THORAX_Z) * sz;
  const abdZ = -0.044 + (-0.004 - -0.044) * sz;
  const pelZ = -0.056 + (-0.015 - -0.056) * sz;
  const thoraxCore = evalEllipsoidSDF(px, py, pz, [0, 1.245, thoraxZ], [0.112 * sx, 0.130, 0.072 * sz], 0.20);
  const abdomenCore = evalEllipsoidSDF(px, py, pz, [0, 1.030, abdZ], [0.090 * (0.5 * (sx + pxScale)), 0.145, 0.056 * sz], 0.0);
  const pelvisCore = evalEllipsoidSDF(px, py, pz, [0, 0.905, pelZ], [0.095 * pxScale, 0.062, 0.056 * sz], 0.0);
  return Math.min(thoraxCore, abdomenCore, pelvisCore);
}

export function evaluateSkeletonSDF(
  p: Vec3,
  bones: SkeletonBone[],
  jointMap: Map<string, SkeletonJoint>,
): number {
  return evaluateOsteologySDF(p, bones, jointMap);
}
