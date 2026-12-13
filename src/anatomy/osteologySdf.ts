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
  const sx = dx / rx;
  const sy = dy / ry;
  const sz = dz / rz;
  const k0 = Math.sqrt(sx * sx + sy * sy + sz * sz);
  if (k0 < 1e-6) return -Math.min(rx, ry, rz);
  const ux = sx / rx;
  const uy = sy / ry;
  const uz = sz / rz;
  const k1 = Math.sqrt(ux * ux + uy * uy + uz * uz);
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

/** Flat per-frame cache for fast zero-GC repeated queries to `evalOsteoSdfFlat`. */
export interface OsteoSdfFlatCache {
  bonesRef: SkeletonBone[];
  proxiesRef: readonly OsteologyProxy[];
  boneCount: number;
  boneFromIdx: Int16Array;
  boneToIdx: Int16Array;
  boneFromId: string[];
  boneToId: string[];
  boneRadius: Float32Array;
  // 8 floats per bone: ax, ay, az, bax, bay, baz, invDotBA, r
  boneFrame: Float32Array;
  proxyCount: number;
  proxyBoneIdx: Int16Array;
  // Static 22 floats per proxy:
  //   0..8: T (row-major 3x3 tilt), 9..11: center, 12..14: radii,
  //   15..17: invRadii, 18..20: invRadiiSq, 21: taperY, 22: minR (stride 24)
  proxyStatic: Float32Array;
  // Frame 12 floats per proxy: m00, m01, m02, bx, m10, m11, m12, by, m20, m21, m22, bz
  proxyFrame: Float32Array;
}

export function createOsteoSdfFlatCache(
  bones: SkeletonBone[],
  proxies: readonly OsteologyProxy[],
  boneIdxById?: Map<string, number>,
  joints?: SkeletonJoint[],
): OsteoSdfFlatCache {
  const validBones: SkeletonBone[] = [];
  for (let i = 0; i < bones.length; i++) {
    if (bones[i].id !== 'b_sternum') validBones.push(bones[i]);
  }
  const bLen = validBones.length;
  const boneFromIdx = new Int16Array(bLen).fill(-1);
  const boneToIdx = new Int16Array(bLen).fill(-1);
  const boneFromId: string[] = new Array(bLen);
  const boneToId: string[] = new Array(bLen);
  const boneRadius = new Float32Array(bLen);

  let jIndexMap: Map<string, number> | null = null;
  if (joints) {
    jIndexMap = new Map<string, number>();
    for (let i = 0; i < joints.length; i++) jIndexMap.set(joints[i].id, i);
  }
  for (let i = 0; i < bLen; i++) {
    const b = validBones[i];
    boneFromId[i] = b.from;
    boneToId[i] = b.to;
    boneRadius[i] = b.radius + 0.008;
    if (jIndexMap) {
      boneFromIdx[i] = jIndexMap.get(b.from) ?? -1;
      boneToIdx[i] = jIndexMap.get(b.to) ?? -1;
    }
  }

  const pLen = proxies.length;
  const proxyBoneIdx = new Int16Array(pLen);
  const proxyStatic = new Float32Array(pLen * 24);
  for (let i = 0; i < pLen; i++) {
    const pr = proxies[i];
    proxyBoneIdx[i] = boneIdxById?.get(pr.boneId) ?? -1;

    // Build tilt rotation T = Rx(-tx) * Ry(-ty) * Rz(-tz)
    let t00 = 1, t01 = 0, t02 = 0;
    let t10 = 0, t11 = 1, t12 = 0;
    let t20 = 0, t21 = 0, t22 = 1;
    if (pr.tilt) {
      const tx = pr.tilt[0];
      const ty = pr.tilt[1];
      const tz = pr.tilt[2];
      if (tz !== 0) {
        const c = Math.cos(-tz);
        const s = Math.sin(-tz);
        t00 = c; t01 = -s; t02 = 0;
        t10 = s; t11 = c;  t12 = 0;
      }
      if (ty !== 0) {
        const c = Math.cos(-ty);
        const s = Math.sin(-ty);
        const n00 = t00 * c + t20 * s, n01 = t01 * c + t21 * s, n02 = t02 * c + t22 * s;
        const n20 = -t00 * s + t20 * c, n21 = -t01 * s + t21 * c, n22 = -t02 * s + t22 * c;
        t00 = n00; t01 = n01; t02 = n02;
        t20 = n20; t21 = n21; t22 = n22;
      }
      if (tx !== 0) {
        const c = Math.cos(-tx);
        const s = Math.sin(-tx);
        const n10 = t10 * c - t20 * s, n11 = t11 * c - t21 * s, n12 = t12 * c - t22 * s;
        const n20 = t10 * s + t20 * c, n21 = t11 * s + t21 * c, n22 = t12 * s + t22 * c;
        t10 = n10; t11 = n11; t12 = n12;
        t20 = n20; t21 = n21; t22 = n22;
      }
    }

    const sOff = i * 24;
    proxyStatic[sOff + 0] = t00; proxyStatic[sOff + 1] = t01; proxyStatic[sOff + 2] = t02;
    proxyStatic[sOff + 3] = t10; proxyStatic[sOff + 4] = t11; proxyStatic[sOff + 5] = t12;
    proxyStatic[sOff + 6] = t20; proxyStatic[sOff + 7] = t21; proxyStatic[sOff + 8] = t22;
    proxyStatic[sOff + 9] = pr.center[0];
    proxyStatic[sOff + 10] = pr.center[1];
    proxyStatic[sOff + 11] = pr.center[2];
    const rx = pr.radii[0];
    const ry = pr.radii[1];
    const rz = pr.radii[2];
    proxyStatic[sOff + 12] = rx;
    proxyStatic[sOff + 13] = ry;
    proxyStatic[sOff + 14] = rz;
    proxyStatic[sOff + 15] = 1 / rx;
    proxyStatic[sOff + 16] = 1 / ry;
    proxyStatic[sOff + 17] = 1 / rz;
    proxyStatic[sOff + 18] = 1 / (rx * rx);
    proxyStatic[sOff + 19] = 1 / (ry * ry);
    proxyStatic[sOff + 20] = 1 / (rz * rz);
    proxyStatic[sOff + 21] = pr.kind === 'ribcage' ? 0.24 : 0;
    proxyStatic[sOff + 22] = Math.min(rx, ry, rz);
    proxyStatic[sOff + 23] = 1 / Math.max(0.01, ry);
  }

  return {
    bonesRef: bones,
    proxiesRef: proxies,
    boneCount: bLen,
    boneFromIdx,
    boneToIdx,
    boneFromId,
    boneToId,
    boneRadius,
    boneFrame: new Float32Array(bLen * 8),
    proxyCount: pLen,
    proxyBoneIdx,
    proxyStatic,
    proxyFrame: new Float32Array(pLen * 12),
  };
}

export function prepareOsteoSdfFlatCache(
  cache: OsteoSdfFlatCache,
  joints: SkeletonJoint[],
  jointMap: Map<string, SkeletonJoint>,
  boneSkinMatrices?: Float32Array,
): void {
  const {
    boneCount,
    boneFromIdx,
    boneToIdx,
    boneFromId,
    boneToId,
    boneRadius,
    boneFrame,
    proxyCount,
    proxyBoneIdx,
    proxyStatic,
    proxyFrame,
  } = cache;

  for (let i = 0; i < boneCount; i++) {
    const fIdx = boneFromIdx[i];
    const tIdx = boneToIdx[i];
    const ja = fIdx >= 0 && joints[fIdx]?.id === boneFromId[i] ? joints[fIdx] : jointMap.get(boneFromId[i]);
    const jb = tIdx >= 0 && joints[tIdx]?.id === boneToId[i] ? joints[tIdx] : jointMap.get(boneToId[i]);
    const bOff = i * 8;
    if (!ja || !jb) {
      boneFrame[bOff + 7] = -1;
      continue;
    }
    const ax = ja.position[0], ay = ja.position[1], az = ja.position[2];
    const bax = jb.position[0] - ax, bay = jb.position[1] - ay, baz = jb.position[2] - az;
    const dotBA = bax * bax + bay * bay + baz * baz;
    boneFrame[bOff + 0] = ax;
    boneFrame[bOff + 1] = ay;
    boneFrame[bOff + 2] = az;
    boneFrame[bOff + 3] = bax;
    boneFrame[bOff + 4] = bay;
    boneFrame[bOff + 5] = baz;
    boneFrame[bOff + 6] = dotBA > 1e-8 ? 1 / dotBA : 0;
    boneFrame[bOff + 7] = boneRadius[i];
  }

  for (let i = 0; i < proxyCount; i++) {
    const sOff = i * 24;
    const fOff = i * 12;
    const t00 = proxyStatic[sOff + 0], t01 = proxyStatic[sOff + 1], t02 = proxyStatic[sOff + 2];
    const t10 = proxyStatic[sOff + 3], t11 = proxyStatic[sOff + 4], t12 = proxyStatic[sOff + 5];
    const t20 = proxyStatic[sOff + 6], t21 = proxyStatic[sOff + 7], t22 = proxyStatic[sOff + 8];
    const cx = proxyStatic[sOff + 9], cy = proxyStatic[sOff + 10], cz = proxyStatic[sOff + 11];

    const bi = proxyBoneIdx[i];
    if (boneSkinMatrices && bi >= 0) {
      const mOff = bi * 16;
      const b00 = boneSkinMatrices[mOff + 0], b01 = boneSkinMatrices[mOff + 1], b02 = boneSkinMatrices[mOff + 2];
      const b10 = boneSkinMatrices[mOff + 4], b11 = boneSkinMatrices[mOff + 5], b12 = boneSkinMatrices[mOff + 6];
      const b20 = boneSkinMatrices[mOff + 8], b21 = boneSkinMatrices[mOff + 9], b22 = boneSkinMatrices[mOff + 10];
      const tx = boneSkinMatrices[mOff + 12], ty = boneSkinMatrices[mOff + 13], tz = boneSkinMatrices[mOff + 14];

      const ux = b00 * tx + b01 * ty + b02 * tz + cx;
      const uy = b10 * tx + b11 * ty + b12 * tz + cy;
      const uz = b20 * tx + b21 * ty + b22 * tz + cz;

      proxyFrame[fOff + 0] = t00 * b00 + t01 * b10 + t02 * b20;
      proxyFrame[fOff + 1] = t00 * b01 + t01 * b11 + t02 * b21;
      proxyFrame[fOff + 2] = t00 * b02 + t01 * b12 + t02 * b22;
      proxyFrame[fOff + 3] = -(t00 * ux + t01 * uy + t02 * uz);

      proxyFrame[fOff + 4] = t10 * b00 + t11 * b10 + t12 * b20;
      proxyFrame[fOff + 5] = t10 * b01 + t11 * b11 + t12 * b21;
      proxyFrame[fOff + 6] = t10 * b02 + t11 * b12 + t12 * b22;
      proxyFrame[fOff + 7] = -(t10 * ux + t11 * uy + t12 * uz);

      proxyFrame[fOff + 8] = t20 * b00 + t21 * b10 + t22 * b20;
      proxyFrame[fOff + 9] = t20 * b01 + t21 * b11 + t22 * b21;
      proxyFrame[fOff + 10] = t20 * b02 + t21 * b12 + t22 * b22;
      proxyFrame[fOff + 11] = -(t20 * ux + t21 * uy + t22 * uz);
    } else {
      proxyFrame[fOff + 0] = t00; proxyFrame[fOff + 1] = t01; proxyFrame[fOff + 2] = t02;
      proxyFrame[fOff + 3] = -(t00 * cx + t01 * cy + t02 * cz);
      proxyFrame[fOff + 4] = t10; proxyFrame[fOff + 5] = t11; proxyFrame[fOff + 6] = t12;
      proxyFrame[fOff + 7] = -(t10 * cx + t11 * cy + t12 * cz);
      proxyFrame[fOff + 8] = t20; proxyFrame[fOff + 9] = t21; proxyFrame[fOff + 10] = t22;
      proxyFrame[fOff + 11] = -(t20 * cx + t21 * cy + t22 * cz);
    }
  }
}

export function evalOsteoSdfFlat(
  cache: OsteoSdfFlatCache,
  px: number,
  py: number,
  pz: number,
): number {
  const { boneCount, boneFrame, proxyCount, proxyStatic, proxyFrame } = cache;
  let minD = 1e9;

  for (let i = 0; i < boneCount; i++) {
    const bOff = i * 8;
    const r = boneFrame[bOff + 7];
    if (r < 0) continue;
    const pax = px - boneFrame[bOff];
    const pay = py - boneFrame[bOff + 1];
    const paz = pz - boneFrame[bOff + 2];
    const bax = boneFrame[bOff + 3];
    const bay = boneFrame[bOff + 4];
    const baz = boneFrame[bOff + 5];
    const invDot = boneFrame[bOff + 6];
    let h = 0;
    if (invDot > 0) {
      h = (pax * bax + pay * bay + paz * baz) * invDot;
      if (h < 0) h = 0;
      else if (h > 1) h = 1;
    }
    const dx = pax - bax * h;
    const dy = pay - bay * h;
    const dz = paz - baz * h;
    const dSq = dx * dx + dy * dy + dz * dz;
    const bound = minD + r;
    if (bound > 0 && dSq < bound * bound) {
      const d = Math.sqrt(dSq) - r;
      if (d < minD) minD = d;
    }
  }

  for (let i = 0; i < proxyCount; i++) {
    const fOff = i * 12;
    const sOff = i * 24;
    const dx = proxyFrame[fOff + 0] * px + proxyFrame[fOff + 1] * py + proxyFrame[fOff + 2] * pz + proxyFrame[fOff + 3];
    const dy = proxyFrame[fOff + 4] * px + proxyFrame[fOff + 5] * py + proxyFrame[fOff + 6] * pz + proxyFrame[fOff + 7];
    const dz = proxyFrame[fOff + 8] * px + proxyFrame[fOff + 9] * py + proxyFrame[fOff + 10] * pz + proxyFrame[fOff + 11];

    const taper = proxyStatic[sOff + 21];
    let sx: number, sy: number, sz: number, ux: number, uy: number, uz: number;
    if (taper !== 0) {
      let yNorm = dy * proxyStatic[sOff + 23];
      if (yNorm < -1) yNorm = -1;
      else if (yNorm > 1) yNorm = 1;
      const scaleXZ = yNorm > 0 ? 1.0 - taper * yNorm : 1.0;
      const rx = proxyStatic[sOff + 12] * scaleXZ;
      const ry = proxyStatic[sOff + 13];
      const rz = proxyStatic[sOff + 14] * scaleXZ;
      sx = dx / rx;
      sy = dy * proxyStatic[sOff + 16];
      sz = dz / rz;
      const k0 = Math.sqrt(sx * sx + sy * sy + sz * sz);
      if (k0 < 1e-6) {
        const d = -Math.min(rx, ry, rz);
        if (d < minD) minD = d;
        continue;
      }
      ux = sx / rx;
      uy = sy * proxyStatic[sOff + 16];
      uz = sz / rz;
      const k1 = Math.sqrt(ux * ux + uy * uy + uz * uz);
      const d = (k0 * (k0 - 1.0)) / (k1 > 1e-6 ? k1 : 1e-6);
      if (d < minD) minD = d;
    } else {
      sx = dx * proxyStatic[sOff + 15];
      sy = dy * proxyStatic[sOff + 16];
      sz = dz * proxyStatic[sOff + 17];
      const k0 = Math.sqrt(sx * sx + sy * sy + sz * sz);
      if (k0 < 1e-6) {
        const d = -proxyStatic[sOff + 22];
        if (d < minD) minD = d;
        continue;
      }
      ux = dx * proxyStatic[sOff + 18];
      uy = dy * proxyStatic[sOff + 19];
      uz = dz * proxyStatic[sOff + 20];
      const k1 = Math.sqrt(ux * ux + uy * uy + uz * uz);
      const d = (k0 * (k0 - 1.0)) / (k1 > 1e-6 ? k1 : 1e-6);
      if (d < minD) minD = d;
    }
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
