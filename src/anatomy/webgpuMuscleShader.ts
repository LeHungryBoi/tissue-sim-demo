/*
 * Purpose: WGSL shader and data packing for GPU muscle simulation and batched muscle mesh deformation.
 * Inputs: MuscleDef[], MuscleMeshData[], SkeletonBone[], SkeletonJoint[], OsteologyProxy[].
 * Outputs: WEBGPU_MUSCLE_SHADER plus packed static descriptors and CSR normal topology.
 * To change GPU dispatch or buffer management, edit webgpuMuscleSim.ts; not this file.
 */
import type { MuscleMeshData } from './muscleGeometry';
import { isShaftHuggingLimbMuscle } from './muscleDeformation';
import { isDeepOsteologyMuscle } from './muscles';
import { getJointMap } from './skeleton';
import { buildVertexTriCsr } from './webgpuDevice';
import type {
  MuscleDef,
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
} from './types';

export const WEBGPU_MUSCLE_DESC_FLOATS = 28; // 7 vec4s per muscle
export const WEBGPU_MUSCLE_STATE_FLOATS = 24; // 6 vec4s per muscle
export const WEBGPU_MUSCLE_VERT_FLOATS = 8; // 2 vec4s per vertex

export const WEBGPU_MUSCLE_SHADER = /* wgsl */ `
struct MuscleParams {
  dt: f32, invDt: f32, jiggleScale: f32, running: f32,
  firstFrame: f32, muscleCount: f32, boneCount: f32, capsuleCount: f32,
  proxyCount: f32, pokeActive: f32, pokeRadius: f32, pokeDepth: f32,
  pokeWorldPos: vec4<f32>,
  totalVerts: f32, isActive: f32, _pad0: f32, _pad1: f32,
};

struct MuscleDesc {
  // firstSt.xyz, restLength
  p0: vec4<f32>,
  // lastSt.xyz, rMid
  p1: vec4<f32>,
  // midSt.xyz, distW
  p2: vec4<f32>,
  // latSt.xyz, flags (bit0:mover, bit1:skipWrap, bit2:bridgesAxilla)
  p3: vec4<f32>,
  // proxBoneIdx, distBoneIdx, blendStart, blendSpan
  p4: vec4<f32>,
  // maxDistalWeight, crossJoint, 0, 0
  p5: vec4<f32>,
  // second station center, tension-bridge flag (latissimus)
  p6: vec4<f32>,
};

struct MuscleState {
  // stretchRatio, contractionBulge, pokeIndent, currentLength
  s0: vec4<f32>,
  // bellyLag.xyz, 0
  s1: vec4<f32>,
  // bellyVel.xyz, 0
  s2: vec4<f32>,
  // prevCenter.xyz, 0
  s3: vec4<f32>,
  // prevVel.xyz, 0
  s4: vec4<f32>,
  // boneWrapPush.xyz, 0
  s5: vec4<f32>,
};

struct OsteoHeader {
  // capsules start at index 0 (2 vec4s each: [ax,ay,az,r], [bx,by,bz,0])
  // proxies start at capsuleCount * 2 (4 vec4s each: [cx,cy,cz,taper], [rx,ry,rz,boneIdx], [tx,ty,tz,0], [0,0,0,0])
  data: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: MuscleParams;
// 0..31*4: boneMatrices (4 vec4 per bone), 32*4..32*4+32*2: boneDualQuats (2 vec4 per bone)
@group(0) @binding(1) var<storage, read> boneTransforms: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> osteoData: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> muscleDescs: array<MuscleDesc>;
@group(0) @binding(4) var<storage, read_write> muscleStates: array<MuscleState>;
// Compact 256-entry coupling table for Fat solver: vec4((bellyLag + boneWrapPush).xyz, contractionBulge * 0.024)
@group(0) @binding(5) var<storage, read_write> muscleCoupling: array<vec4<f32>>;
// Static vertex data (2 vec4s per vert): [restPos.xyz, axialT], [restNorm.xyz, f32(muscleIdx)]
@group(0) @binding(6) var<storage, read> meshVerts: array<vec4<f32>>;
// Triangle CSR for smooth deformed normal recomputation: [totalVerts, offBase, partBase, 0, ...offsets, ...partners]
@group(0) @binding(7) var<storage, read> meshTriCsr: array<u32>;
// Output: [0..totalVerts*2) interleaved: pos (vec4) at v*2, norm (vec4) at v*2+1
@group(0) @binding(8) var<storage, read_write> meshOut: array<vec4<f32>>;
// Per-muscle neural recruitment [0..1], updated every frame by the animation controller.
@group(0) @binding(9) var<storage, read> muscleActivations: array<f32>;

fn getBoneMatrix(b: u32) -> mat4x4<f32> {
  let o = b * 4u;
  return mat4x4<f32>(
    boneTransforms[o], boneTransforms[o + 1u], boneTransforms[o + 2u], boneTransforms[o + 3u]
  );
}

fn applyDualQuat(point: vec3<f32>, realQ: vec4<f32>, dualQ: vec4<f32>) -> vec3<f32> {
  let translation = 2.0 * vec3<f32>(
    -dualQ.w * realQ.x + dualQ.x * realQ.w - dualQ.y * realQ.z + dualQ.z * realQ.y,
    -dualQ.w * realQ.y + dualQ.x * realQ.z + dualQ.y * realQ.w - dualQ.z * realQ.x,
    -dualQ.w * realQ.z - dualQ.x * realQ.y + dualQ.y * realQ.x + dualQ.z * realQ.w
  );
  let rotated = cross(realQ.xyz, point) + realQ.w * point;
  return point + 2.0 * cross(realQ.xyz, rotated) + translation;
}

// Catmull-Rom centerline through four station anchors.
fn evalLatCenterlinePoints(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, rawT: f32) -> vec3<f32> {
  let scaled = clamp(rawT, 0.0, 1.0) * 3.0;
  let segment = min(u32(floor(scaled)), 2u);
  let u = scaled - f32(segment);
  var a: vec3<f32>;
  var b: vec3<f32>;
  var c: vec3<f32>;
  var d: vec3<f32>;
  if (segment == 0u) {
    a = p0; b = p0; c = p1; d = p2;
  } else if (segment == 1u) {
    a = p0; b = p1; c = p2; d = p3;
  } else {
    a = p1; b = p2; c = p3; d = p3;
  }
  let u2 = u * u;
  let u3 = u2 * u;
  return 0.5 * (
    2.0 * b + (-a + c) * u +
    (2.0 * a - 5.0 * b + 4.0 * c - d) * u2 +
    (-a + 3.0 * b - 3.0 * c + d) * u3
  );
}

fn evalLatCenterline(desc: MuscleDesc, rawT: f32) -> vec3<f32> {
  return evalLatCenterlinePoints(desc.p0.xyz, desc.p6.xyz, desc.p3.xyz, desc.p1.xyz, rawT);
}

fn evalEllipsoidSDF(p: vec3<f32>, center: vec3<f32>, radii: vec3<f32>, taperY: f32, tilt: vec3<f32>) -> f32 {
  var d = p - center;
  if (tilt.z != 0.0) {
    let c = cos(-tilt.z); let s = sin(-tilt.z);
    let nx = d.x * c - d.y * s; let ny = d.x * s + d.y * c;
    d.x = nx; d.y = ny;
  }
  if (tilt.y != 0.0) {
    let c = cos(-tilt.y); let s = sin(-tilt.y);
    let nx = d.x * c + d.z * s; let nz = -d.x * s + d.z * c;
    d.x = nx; d.z = nz;
  }
  if (tilt.x != 0.0) {
    let c = cos(-tilt.x); let s = sin(-tilt.x);
    let ny = d.y * c - d.z * s; let nz = d.y * s + d.z * c;
    d.y = ny; d.z = nz;
  }
  let yNorm = clamp(d.y / max(0.01, radii.y), -1.0, 1.0);
  let scaleXZ = select(1.0, 1.0 - taperY * max(0.0, yNorm), taperY != 0.0);
  let rx = radii.x * scaleXZ;
  let ry = radii.y;
  let rz = radii.z * scaleXZ;
  let k0 = length(vec3<f32>(d.x / rx, d.y / ry, d.z / rz));
  if (k0 < 1e-6) { return -min(rx, min(ry, rz)); }
  let k1 = length(vec3<f32>(d.x / (rx * rx), d.y / (ry * ry), d.z / (rz * rz)));
  return (k0 * (k0 - 1.0)) / max(1e-6, k1);
}

fn evalOsteoAt(p: vec3<f32>) -> f32 {
  var minD: f32 = 1e9;
  let capCount = u32(params.capsuleCount + 0.5);
  for (var i: u32 = 0u; i < capCount; i = i + 1u) {
    let c0 = osteoData[i * 2u];
    let c1 = osteoData[i * 2u + 1u];
    let a = c0.xyz;
    let b = c1.xyz;
    let r = c0.w;
    let pa = p - a;
    let ba = b - a;
    let dotBA = dot(ba, ba);
    var h: f32 = 0.0;
    if (dotBA > 1e-8) { h = clamp(dot(pa, ba) / dotBA, 0.0, 1.0); }
    let d = length(pa - ba * h) - r;
    if (d < minD) { minD = d; }
  }
  let proxyBase = capCount * 2u;
  let proxyCount = u32(params.proxyCount + 0.5);
  for (var i: u32 = 0u; i < proxyCount; i = i + 1u) {
    let po = proxyBase + i * 3u;
    let v0 = osteoData[po];
    let v1 = osteoData[po + 1u];
    let v2 = osteoData[po + 2u];
    let bi = i32(round(v1.w));
    var q = p;
    if (bi >= 0) {
      let m = getBoneMatrix(u32(bi));
      let d = p - m[3].xyz;
      q = vec3<f32>(dot(m[0].xyz, d), dot(m[1].xyz, d), dot(m[2].xyz, d));
    }
    let d = evalEllipsoidSDF(q, v0.xyz, v1.xyz, v0.w, v2.xyz);
    if (d < minD) { minD = d; }
  }
  return minD;
}

fn evalWrapPush(w: vec3<f32>, minClear: f32) -> vec4<f32> {
  let dOsteo = evalOsteoAt(w);
  if (dOsteo >= minClear) { return vec4<f32>(0.0); }
  let eps: f32 = 0.006;
  let gx = evalOsteoAt(w + vec3<f32>(eps, 0.0, 0.0)) - evalOsteoAt(w - vec3<f32>(eps, 0.0, 0.0));
  let gy = evalOsteoAt(w + vec3<f32>(0.0, eps, 0.0)) - evalOsteoAt(w - vec3<f32>(0.0, eps, 0.0));
  let gz = evalOsteoAt(w + vec3<f32>(0.0, 0.0, eps)) - evalOsteoAt(w - vec3<f32>(0.0, 0.0, eps));
  let g = vec3<f32>(gx, gy, gz);
  let gLen = length(g);
  if (gLen <= 1e-5) { return vec4<f32>(0.0); }
  let push = clamp(minClear - dOsteo, 0.0, 0.022);
  return vec4<f32>((g / gLen) * push, push);
}

@compute @workgroup_size(64)
fn stepMuscles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let mCount = u32(params.muscleCount + 0.5);
  if (i >= mCount) { return; }

  let desc = muscleDescs[i];
  var st = muscleStates[i];
  let pIdx = u32(round(desc.p4.x));
  let dIdx = u32(round(desc.p4.y));
  let mp = getBoneMatrix(pIdx);
  let md = getBoneMatrix(dIdx);

  let orig = (mp * vec4<f32>(desc.p0.xyz, 1.0)).xyz;
  let ins = (md * vec4<f32>(desc.p1.xyz, 1.0)).xyz;
  var curLen = length(ins - orig);
  if (desc.p6.w > 0.5) {
    let guide1 = (mp * vec4<f32>(desc.p6.xyz, 1.0)).xyz;
    let guide2 = (mp * vec4<f32>(desc.p3.xyz, 1.0)).xyz;
    curLen = length(guide1 - orig) + length(guide2 - guide1) + length(ins - guide2);
  }
  curLen = max(0.035, curLen);
  let restLength = desc.p0.w;
  let prevRatio = st.s0.x;
  let ratio = clamp(curLen / restLength, 0.72, 1.32);

  let running = params.running > 0.5;
  let firstFrame = params.firstFrame > 0.5;
  let bulgeAlpha = 1.0 - exp(-params.dt / 0.04);
  let pokeAlpha = 1.0 - exp(-params.dt / 0.05);
  let velFilterAlpha = 1.0 - exp(-params.dt / 0.032);

  let ratioRate = select(0.0, (ratio - prevRatio) * params.invDt, !firstFrame && running);
  let concentricImpulse = clamp(-ratioRate * 0.14, 0.0, 0.11);
  let isShort = ratio < 1.0;
  let poissonExp = select(-0.40, -0.68, isShort);
  let activeFlexBoost = select(0.0, 0.055 * clamp((1.0 - ratio) / 0.08, 0.0, 1.0), isShort);
  let activation = clamp(muscleActivations[i], 0.0, 1.0);
  let activationBulge = activation * (0.052 + 0.045 * clamp((1.0 - ratio) / 0.10, 0.0, 1.0));
  let flags = u32(round(desc.p3.w));
  let isMover = (flags & 1u) != 0u;
  let skipWrap = (flags & 2u) != 0u;
  let bridgesAxilla = (flags & 4u) != 0u;
  let postureTone = select(0.0, 0.032, running && isMover);
  let targetBulge = clamp(pow(ratio, poissonExp) - 1.0 + activeFlexBoost + activationBulge + concentricImpulse + postureTone, -0.14, 0.34);
  let bulge = st.s0.y + (targetBulge - st.s0.y) * bulgeAlpha;

  var mid = (mp * vec4<f32>(desc.p2.xyz, 1.0)).xyz;
  if (dIdx != pIdx) {
    let midD = (md * vec4<f32>(desc.p2.xyz, 1.0)).xyz;
    let distW = desc.p2.w;
    mid = mid * (1.0 - distW) + midD * distW;
  }

  var wrap = vec3<f32>(0.0);
  if (!skipWrap) {
    let mWrap = evalWrapPush(mid, 0.005);
    wrap = mWrap.xyz;
    if (bridgesAxilla) {
      let lp = (mp * vec4<f32>(desc.p3.xyz, 1.0)).xyz;
      let ld = (md * vec4<f32>(desc.p3.xyz, 1.0)).xyz;
      let lat = lp * 0.55 + ld * 0.45;
      let tWrap = evalWrapPush(lat, 0.008);
      if (tWrap.w > mWrap.w) { wrap = tWrap.xyz; }
    }
  }
  let nextWrap = st.s5.xyz + (wrap - st.s5.xyz) * 0.35;

  var prevCenter = st.s3.xyz;
  var prevVel = st.s4.xyz;
  var acc = vec3<f32>(0.0);
  if (firstFrame || !running) {
    prevCenter = mid;
    prevVel = vec3<f32>(0.0);
  } else {
    let vInst = (mid - prevCenter) * params.invDt;
    let sv = prevVel * (1.0 - velFilterAlpha) + vInst * velFilterAlpha;
    let rawA = (sv - prevVel) * params.invDt;
    acc = vec3<f32>(
      (rawA.x * 18.0) / length(vec2<f32>(18.0, rawA.x)),
      (rawA.y * 24.0) / length(vec2<f32>(24.0, rawA.y)),
      (rawA.z * 18.0) / length(vec2<f32>(18.0, rawA.z))
    );
    prevCenter = mid;
    prevVel = sv;
  }

  let omega: f32 = 56.0;
  let omegaSq: f32 = 3136.0;
  let zeta = select(1.25, 1.05, running);
  let damp = 2.0 * zeta * omega;
  let compliance = clamp(0.12 + desc.p1.w * 2.1, 0.11, 0.42) * params.jiggleScale;
  let denom = 1.0 + damp * params.dt + omegaSq * params.dt * params.dt;

  var bx = st.s1.xyz;
  var bv = st.s2.xyz;
  bv = (bv + (-acc * compliance - omegaSq * bx) * params.dt) / denom;
  bx += bv * params.dt;
  let lagLen = length(bx);
  if (lagLen > 0.011) {
    bx *= 0.011 / lagLen;
    bv *= 0.65;
  }

  var targetPoke: f32 = 0.0;
  if (params.pokeActive > 0.5) {
    let pokeReach = params.pokeRadius + 0.05;
    let dist = length(mid - params.pokeWorldPos.xyz);
    if (dist < pokeReach) {
      let falloff = 0.5 * (1.0 + cos(3.14159265359 * (dist / pokeReach)));
      targetPoke = clamp((params.pokeDepth - 0.018) * 0.32 * falloff, 0.0, 0.016);
    }
  }
  let pokeIndent = st.s0.z + (targetPoke - st.s0.z) * pokeAlpha;

  st.s0 = vec4<f32>(ratio, bulge, pokeIndent, curLen);
  st.s1 = vec4<f32>(bx, 0.0);
  st.s2 = vec4<f32>(bv, 0.0);
  st.s3 = vec4<f32>(prevCenter, 0.0);
  st.s4 = vec4<f32>(prevVel, 0.0);
  st.s5 = vec4<f32>(nextWrap, 0.0);
  muscleStates[i] = st;
  muscleCoupling[i] = vec4<f32>(bx + nextWrap, bulge * 0.024);
}

@compute @workgroup_size(64)
fn deformMuscles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let totalVerts = u32(params.totalVerts + 0.5);
  if (v >= totalVerts) { return; }

  let v0 = meshVerts[v * 2u];
  let v1 = meshVerts[v * 2u + 1u];
  if (params.isActive < 0.5) {
    meshOut[v * 2u] = vec4<f32>(v0.xyz, 1.0);
    meshOut[v * 2u + 1u] = vec4<f32>(v1.xyz, 0.0);
    return;
  }

  let mIdx = u32(round(v1.w));
  let desc = muscleDescs[mIdx];
  let st = muscleStates[mIdx];

  let pIdx = u32(round(desc.p4.x));
  let dIdx = u32(round(desc.p4.y));
  let dqBase = 128u; // 32 * 4 vec4s
  let r0 = boneTransforms[dqBase + pIdx * 2u];
  let d0 = boneTransforms[dqBase + pIdx * 2u + 1u];

  var br = r0;
  var bd = d0;
  if (desc.p5.y > 0.5) {
    let r1 = boneTransforms[dqBase + dIdx * 2u];
    let d1 = boneTransforms[dqBase + dIdx * 2u + 1u];
    let dqSign = select(1.0, -1.0, dot(r0, r1) < 0.0);
    let axialT = clamp(v0.w, 0.0, 1.0);
    let blendStart = desc.p4.z;
    let blendSpan = desc.p4.w;
    let maxDistal = desc.p5.x;
    let s = clamp((axialT - blendStart) / blendSpan, 0.0, 1.0);
    let wD = s * s * (3.0 - 2.0 * s) * maxDistal;
    let wP = 1.0 - wD;
    let wDs = wD * dqSign;
    br = r0 * wP + r1 * wDs;
    bd = d0 * wP + d1 * wDs;
    let invLen = 1.0 / max(length(br), 1e-8);
    br *= invLen;
    bd *= invLen;
  }

  let r = v0.xyz;
  let t = 2.0 * vec3<f32>(
    -bd.w * br.x + bd.x * br.w - bd.y * br.z + bd.z * br.y,
    -bd.w * br.y + bd.x * br.z + bd.y * br.w - bd.z * br.x,
    -bd.w * br.z - bd.x * br.y + bd.y * br.x + bd.z * br.w
  );
  let u = cross(br.xyz, r) + br.w * r;
  var w = r + 2.0 * cross(br.xyz, u) + t;

  let axialT = clamp(v0.w, 0.0, 1.0);
  if (desc.p6.w > 0.5) {
    // Thoracic stations remain attached to the thorax; only the final insertion
    // follows the humerus. Rebuild the centerline from those actual anchors and
    // use DQS only to orient the cross-section, not to invent a bowed centerline.
    let restCenter = evalLatCenterline(desc, axialT);
    let c0 = (getBoneMatrix(pIdx) * vec4<f32>(desc.p0.xyz, 1.0)).xyz;
    let c1 = (getBoneMatrix(pIdx) * vec4<f32>(desc.p6.xyz, 1.0)).xyz;
    let c2 = (getBoneMatrix(pIdx) * vec4<f32>(desc.p3.xyz, 1.0)).xyz;
    let c3 = (getBoneMatrix(dIdx) * vec4<f32>(desc.p1.xyz, 1.0)).xyz;
    let posedCenter = evalLatCenterlinePoints(c0, c1, c2, c3, axialT);
    let radialOffset = r - restCenter;
    w = posedCenter + applyDualQuat(radialOffset, br, vec4<f32>(0.0));
  }

  let bulge = st.s0.y;
  let pokeIn = st.s0.z;
  let flexBias = max(0.0, bulge);
  let tShaped = clamp(axialT - flexBias * 0.14 * sin(3.14159265 * axialT), 0.0, 1.0);
  let env = sin(3.14159265 * tShaped);
  let radialOffset = env * (bulge * 0.024 - pokeIn);
  let n = v1.xyz;
  let nu = cross(br.xyz, n) + br.w * n;
  let wn = n + 2.0 * cross(br.xyz, nu);
  if (abs(radialOffset) > 1e-6) {
    w += wn * radialOffset;
  }
  w += (st.s1.xyz + st.s5.xyz) * env;
  meshOut[v * 2u] = vec4<f32>(w, 1.0);
  meshOut[v * 2u + 1u] = vec4<f32>(wn, 0.0);
}

@compute @workgroup_size(64)
fn computeMuscleNormals(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let totalVerts = u32(params.totalVerts + 0.5);
  if (v >= totalVerts || params.isActive < 0.5) { return; }

  let offBase = meshTriCsr[1u];
  let partBase = meshTriCsr[2u];
  let start = meshTriCsr[offBase + v];
  let end = meshTriCsr[offBase + v + 1u];
  let pA = meshOut[v * 2u].xyz;
  var nSum = vec3<f32>(0.0);
  for (var idx: u32 = start; idx < end; idx = idx + 1u) {
    let b = meshTriCsr[partBase + idx * 2u];
    let c = meshTriCsr[partBase + idx * 2u + 1u];
    let pB = meshOut[b * 2u].xyz;
    let pC = meshOut[c * 2u].xyz;
    nSum += cross(pB - pA, pC - pA);
  }
  let len = length(nSum);
  if (len > 1e-8) {
    meshOut[v * 2u + 1u] = vec4<f32>(nSum / len, 0.0);
  }
}
`;

export function packMuscleDescriptors(
  muscles: MuscleDef[],
  boneIdxById: Map<string, number>,
): { descriptors: Float32Array; initialStates: Float32Array } {
  const mCount = muscles.length;
  const descriptors = new Float32Array(Math.max(1, mCount) * WEBGPU_MUSCLE_DESC_FLOATS);
  const initialStates = new Float32Array(Math.max(1, mCount) * WEBGPU_MUSCLE_STATE_FLOATS);

  for (let i = 0; i < mCount; i++) {
    const mus = muscles[i];
    const pIdx = boneIdxById.get(mus.boneId) ?? 0;
    const dIdx = boneIdxById.get(mus.distalBoneId ?? mus.boneId) ?? pIdx;
    const crossJoint = dIdx !== pIdx;

    const first = mus.stations[0]?.center ?? [0, 1, 0];
    const second = mus.stations[1]?.center ?? first;
    const last = mus.stations[mus.stations.length - 1]?.center ?? first;
    const midIdx = Math.floor(mus.stations.length / 2);
    const mid = mus.stations[midIdx]?.center ?? first;
    const latIdx = Math.max(midIdx, mus.stations.length - 2);
    const lat = mus.stations[latIdx]?.center ?? mid;
    const baseMuscleId = mus.id.replace(/_[LRC]$/, '');
    const latTensionBridge = crossJoint && (baseMuscleId === 'lat' || baseMuscleId === 'latLat');
    let restLen = Math.hypot(last[0] - first[0], last[1] - first[1], last[2] - first[2]);
    if (latTensionBridge && mus.stations.length >= 4) {
      restLen = 0;
      for (let station = 0; station < mus.stations.length - 1; station++) {
        const a = mus.stations[station].center;
        const b = mus.stations[station + 1].center;
        restLen += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      }
    }
    restLen = Math.max(0.04, restLen);
    const rMid = mus.stations[midIdx]?.radii[0] ?? 0.025;
    const shaftHugging = crossJoint && isShaftHuggingLimbMuscle(mus);
    const distW = shaftHugging ? 0.06 : 0.38;

    const isMover =
      mus.region === 'arm' ||
      mus.region === 'shoulder' ||
      mus.region === 'thorax' ||
      mus.region === 'abdomen' ||
      mus.region === 'back' ||
      mus.region === 'thigh' ||
      mus.region === 'calf' ||
      mus.region === 'pelvis';
    const skipWrap = mus.region === 'neck' || isDeepOsteologyMuscle(mus.id);
    const bridgesAxilla =
      crossJoint &&
      (mus.distalBoneId === 'b_upperArmL' || mus.distalBoneId === 'b_upperArmR') &&
      (mus.region === 'thorax' || mus.region === 'back' || mus.region === 'shoulder');
    const flags = (isMover ? 1 : 0) | (skipWrap ? 2 : 0) | (bridgesAxilla ? 4 : 0);

    const distalIsUpperArm = mus.distalBoneId === 'b_upperArmL' || mus.distalBoneId === 'b_upperArmR';
    const proximalIsUpperArm = mus.boneId === 'b_upperArmL' || mus.boneId === 'b_upperArmR';
    const isProximalShoulderBridge =
      crossJoint && distalIsUpperArm && !proximalIsUpperArm && mus.region !== 'arm' && mus.region !== 'forearm';
    const isScapularCuffBridge = isProximalShoulderBridge && mus.region === 'shoulder';
    const isMidShaftShoulderBridge =
      crossJoint && distalIsUpperArm && !proximalIsUpperArm && mus.region === 'arm';
    const isShoulderCap = crossJoint && proximalIsUpperArm && mus.region === 'shoulder';

    const blendStart = isScapularCuffBridge
      ? 0.45 : isProximalShoulderBridge ? 0.52 : isMidShaftShoulderBridge ? 0.35 : isShoulderCap ? 0.22 : shaftHugging ? 0.72 : 0.20;
    const blendSpan = isScapularCuffBridge
      ? 0.55 : isProximalShoulderBridge ? 0.48 : isMidShaftShoulderBridge ? 0.65 : isShoulderCap ? 0.60 : shaftHugging ? 0.26 : 0.68;
    const maxDistalWeight = isScapularCuffBridge
      ? 0.94 : isProximalShoulderBridge ? 0.85 : isMidShaftShoulderBridge ? 0.92 : 1.0;

    const o = i * WEBGPU_MUSCLE_DESC_FLOATS;
    descriptors[o + 0] = first[0]; descriptors[o + 1] = first[1]; descriptors[o + 2] = first[2]; descriptors[o + 3] = restLen;
    descriptors[o + 4] = last[0]; descriptors[o + 5] = last[1]; descriptors[o + 6] = last[2]; descriptors[o + 7] = rMid;
    descriptors[o + 8] = mid[0]; descriptors[o + 9] = mid[1]; descriptors[o + 10] = mid[2]; descriptors[o + 11] = distW;
    descriptors[o + 12] = lat[0]; descriptors[o + 13] = lat[1]; descriptors[o + 14] = lat[2]; descriptors[o + 15] = flags;
    descriptors[o + 16] = pIdx; descriptors[o + 17] = dIdx; descriptors[o + 18] = blendStart; descriptors[o + 19] = blendSpan;
    descriptors[o + 20] = maxDistalWeight; descriptors[o + 21] = crossJoint ? 1 : 0;
    descriptors[o + 24] = second[0];
    descriptors[o + 25] = second[1];
    descriptors[o + 26] = second[2];
    descriptors[o + 27] = latTensionBridge ? 1 : 0;

    const so = i * WEBGPU_MUSCLE_STATE_FLOATS;
    initialStates[so + 0] = 1.0;
    initialStates[so + 3] = restLen;
    initialStates[so + 12] = mid[0];
    initialStates[so + 13] = mid[1];
    initialStates[so + 14] = mid[2];
  }
  return { descriptors, initialStates };
}

export function packOsteologyData(
  bones: SkeletonBone[],
  joints: SkeletonJoint[],
  osteoProxies: readonly OsteologyProxy[],
  boneIdxById: Map<string, number>,
): { data: Float32Array; capsuleCount: number; proxyCount: number } {
  const jMap = getJointMap(joints);
  const capsules: { ax: number; ay: number; az: number; bx: number; by: number; bz: number; r: number }[] = [];
  for (const b of bones) {
    if (b.id === 'b_sternum') continue;
    const ja = jMap.get(b.from);
    const jb = jMap.get(b.to);
    if (!ja || !jb) continue;
    capsules.push({
      ax: ja.position[0], ay: ja.position[1], az: ja.position[2],
      bx: jb.position[0], by: jb.position[1], bz: jb.position[2],
      r: b.radius + 0.008,
    });
  }
  const vec4Count = Math.max(1, capsules.length * 2 + osteoProxies.length * 3);
  const data = new Float32Array(vec4Count * 4);
  for (let i = 0; i < capsules.length; i++) {
    const c = capsules[i];
    const o = i * 8;
    data[o + 0] = c.ax; data[o + 1] = c.ay; data[o + 2] = c.az; data[o + 3] = c.r;
    data[o + 4] = c.bx; data[o + 5] = c.by; data[o + 6] = c.bz; data[o + 7] = 0;
  }
  const proxyBase = capsules.length * 8;
  for (let i = 0; i < osteoProxies.length; i++) {
    const pr = osteoProxies[i];
    const o = proxyBase + i * 12;
    const bi = boneIdxById.get(pr.boneId);
    data[o + 0] = pr.center[0]; data[o + 1] = pr.center[1]; data[o + 2] = pr.center[2];
    data[o + 3] = pr.kind === 'ribcage' ? 0.24 : 0;
    data[o + 4] = pr.radii[0]; data[o + 5] = pr.radii[1]; data[o + 6] = pr.radii[2];
    data[o + 7] = bi !== undefined ? bi : -1;
    data[o + 8] = pr.tilt?.[0] ?? 0; data[o + 9] = pr.tilt?.[1] ?? 0; data[o + 10] = pr.tilt?.[2] ?? 0;
  }
  return { data, capsuleCount: capsules.length, proxyCount: osteoProxies.length };
}

export interface MuscleMeshRange {
  muscleId: string;
  vertexOffset: number;
  vertexCount: number;
}

export function packBatchedMuscleMeshes(
  muscles: MuscleDef[],
  restMeshes: Map<string, MuscleMeshData>,
): {
  totalVerts: number;
  verts: Float32Array;
  triCsr: Uint32Array;
  ranges: MuscleMeshRange[];
} {
  let totalVerts = 0;
  let totalIndices = 0;
  const ranges: MuscleMeshRange[] = [];
  for (const m of muscles) {
    const data = restMeshes.get(m.id);
    if (!data) continue;
    const vCount = data.positions.length / 3;
    ranges.push({ muscleId: m.id, vertexOffset: totalVerts, vertexCount: vCount });
    totalVerts += vCount;
    totalIndices += data.indices.length;
  }
  const verts = new Float32Array(Math.max(1, totalVerts) * WEBGPU_MUSCLE_VERT_FLOATS);
  const allIndices = new Uint32Array(totalIndices);
  let vCursor = 0;
  let iCursor = 0;
  for (let mi = 0; mi < muscles.length; mi++) {
    const data = restMeshes.get(muscles[mi].id);
    if (!data) continue;
    const vCount = data.positions.length / 3;
    for (let v = 0; v < vCount; v++) {
      const o = (vCursor + v) * WEBGPU_MUSCLE_VERT_FLOATS;
      const v3 = v * 3;
      verts[o + 0] = data.positions[v3];
      verts[o + 1] = data.positions[v3 + 1];
      verts[o + 2] = data.positions[v3 + 2];
      verts[o + 3] = Math.max(0, Math.min(1, (data.uvs[v * 2 + 1] ?? 0) / 3.0));
      verts[o + 4] = data.normals[v3];
      verts[o + 5] = data.normals[v3 + 1];
      verts[o + 6] = data.normals[v3 + 2];
      verts[o + 7] = mi;
    }
    const idx = data.indices;
    for (let k = 0; k < idx.length; k++) {
      allIndices[iCursor + k] = idx[k] + vCursor;
    }
    iCursor += idx.length;
    vCursor += vCount;
  }
  const { triOffsets, triPartners } = buildVertexTriCsr(totalVerts, allIndices);
  const headerWords = 4;
  const offBase = headerWords;
  const partBase = offBase + triOffsets.length;
  const triCsr = new Uint32Array(Math.max(headerWords + 4, partBase + triPartners.length));
  triCsr[0] = totalVerts;
  triCsr[1] = offBase;
  triCsr[2] = partBase;
  triCsr[3] = 0;
  triCsr.set(triOffsets, offBase);
  triCsr.set(triPartners, partBase);
  return { totalVerts, verts, triCsr, ranges };
}
