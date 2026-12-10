/*
 * Purpose: WGSL shader and packing helpers for GPU skin-to-fat coupling and skin/fascia mesh deformation.
 * Inputs: UnifiedSkinMeshData or FasciaMeshData plus voxel count.
 * Outputs: WEBGPU_SKIN_DEFORM_SHADER and packed GPU vertex/topology buffers.
 * To change pipeline dispatch or readback, edit webgpuSkinDeform.ts; not this file.
 */
import {
  SKIN_ZONE_FOREARM_L,
  SKIN_ZONE_FOREARM_R,
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_PELVIS_ABDOMEN,
  SKIN_ZONE_SHIN_L,
  SKIN_ZONE_SHIN_R,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_THIGH_L,
  SKIN_ZONE_THIGH_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
} from './skinZoneRules';
import type { FasciaMeshData, UnifiedSkinMeshData } from './types';
import { buildVertexEdgeCsr, buildVertexTriCsr } from './webgpuDevice';

// Per vertex static record: 9 vec4s = 36 floats (144 bytes)
// 0: restPos.xyz, fatMobility
// 1: restNorm.xyz, f32(skinZone)
// 2: boneIndices (4 x f32)
// 3: boneWeights (4 x f32)
// 4: voxelIndices0..3 (4 x f32, -1 if none)
// 5: voxelIndices4..5, muscleIndex, muscleWeight
// 6: voxelWeights0..3
// 7: voxelWeights4..5, tractStrength, 0
export const WEBGPU_MESH_VERT_VEC4S = 8;

export const WEBGPU_SKIN_DEFORM_SHADER = /* wgsl */ `
struct MeshParams {
  vCount: f32,
  voxelCount: f32,
  muscleCount: f32,
  isFascia: f32,
  isActive: f32,
  hasFatDisp: f32,
  fatOutputVec4Stride: f32,
  fatDispVec4Offset: f32,
  hasSelfCollision: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

struct SelfCollisionUniform {
  // 0: [activeCount, 0, 0, 0]
  // 1..7: pelvis, thorax, neckBase, shoulderL, shoulderR, hipL, hipR
  // 8..67: 12 capsules * 5 vec4s
  data: array<vec4<f32>, 68>,
};

@group(0) @binding(0) var<uniform> params: MeshParams;
@group(0) @binding(1) var<uniform> sc: SelfCollisionUniform;
@group(0) @binding(2) var<uniform> boneDqs: array<vec4<f32>, 64>;
@group(0) @binding(3) var<storage, read> meshVerts: array<vec4<f32>>;
// topology header (16 u32):
// [0]=vCount, [1]=voxelCount, [2]=triOffsetsOff, [3]=triPartnersOff,
// [4]=edgeOffsetsOff, [5]=edgeEntriesOff, [6]=voxSkinOffsetsOff, [7]=voxSkinEntriesOff
@group(0) @binding(4) var<storage, read> topology: array<u32>;
@group(0) @binding(5) var<storage, read> fatOutput: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> muscleStates: array<vec4<f32>>;
// workBuf:
// [0..vCount): posA
// [vCount..2*vCount): posB
// [2*vCount..3*vCount): auxA (xyz=fatDispA or vertexPull, w=activeA)
// [3*vCount..4*vCount): auxB (x=creaseGain, y=multiPassFlag, z=0, w=activeB)
@group(0) @binding(7) var<storage, read_write> workBuf: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> skinPullOut: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> meshOut: array<vec4<f32>>;

const PART_TORSO: u32 = 0u;
const PART_ARM_L: u32 = 1u;
const PART_ARM_R: u32 = 2u;
const PART_FOREARM_L: u32 = 3u;
const PART_FOREARM_R: u32 = 4u;
const PART_THIGH_L: u32 = 5u;
const PART_THIGH_R: u32 = 6u;
const PART_SHIN_L: u32 = 7u;
const PART_SHIN_R: u32 = 8u;

const ZONE_PELVIS_ABDOMEN: u32 = ${SKIN_ZONE_PELVIS_ABDOMEN}u;
const ZONE_TRAPS_NECK: u32 = ${SKIN_ZONE_TRAPS_NECK}u;
const ZONE_SHOULDER_L: u32 = ${SKIN_ZONE_SHOULDER_L}u;
const ZONE_UPPER_ARM_L: u32 = ${SKIN_ZONE_UPPER_ARM_L}u;
const ZONE_FOREARM_L: u32 = ${SKIN_ZONE_FOREARM_L}u;
const ZONE_SHOULDER_R: u32 = ${SKIN_ZONE_SHOULDER_R}u;
const ZONE_UPPER_ARM_R: u32 = ${SKIN_ZONE_UPPER_ARM_R}u;
const ZONE_FOREARM_R: u32 = ${SKIN_ZONE_FOREARM_R}u;
const ZONE_HIP_CREASE_L: u32 = ${SKIN_ZONE_HIP_CREASE_L}u;
const ZONE_THIGH_L: u32 = ${SKIN_ZONE_THIGH_L}u;
const ZONE_SHIN_L: u32 = ${SKIN_ZONE_SHIN_L}u;
const ZONE_HIP_CREASE_R: u32 = ${SKIN_ZONE_HIP_CREASE_R}u;
const ZONE_THIGH_R: u32 = ${SKIN_ZONE_THIGH_R}u;
const ZONE_SHIN_R: u32 = ${SKIN_ZONE_SHIN_R}u;

fn zoneToPart(z: u32) -> u32 {
  if (z == ZONE_UPPER_ARM_L || z == ZONE_SHOULDER_L) { return PART_ARM_L; }
  if (z == ZONE_UPPER_ARM_R || z == ZONE_SHOULDER_R) { return PART_ARM_R; }
  if (z == ZONE_FOREARM_L) { return PART_FOREARM_L; }
  if (z == ZONE_FOREARM_R) { return PART_FOREARM_R; }
  if (z == ZONE_THIGH_L || z == ZONE_HIP_CREASE_L) { return PART_THIGH_L; }
  if (z == ZONE_THIGH_R || z == ZONE_HIP_CREASE_R) { return PART_THIGH_R; }
  if (z == ZONE_SHIN_L) { return PART_SHIN_L; }
  if (z == ZONE_SHIN_R) { return PART_SHIN_R; }
  return PART_TORSO;
}

fn shouldPartsCollide(a: u32, b: u32) -> bool {
  if (a == b) { return false; }
  if ((a == 1u && b == 3u) || (a == 3u && b == 1u)) { return false; }
  if ((a == 2u && b == 4u) || (a == 4u && b == 2u)) { return false; }
  if ((a == 5u && b == 7u) || (a == 7u && b == 5u)) { return false; }
  if ((a == 6u && b == 8u) || (a == 8u && b == 6u)) { return false; }
  if ((a == 0u && (b == 7u || b == 8u)) || (b == 0u && (a == 7u || a == 8u))) { return false; }
  return true;
}

fn evalDqsVertex(v: u32, posOut: ptr<function, vec3<f32>>, normOut: ptr<function, vec3<f32>>) {
  let base = v * 8u;
  let v0 = meshVerts[base];
  let v1 = meshVerts[base + 1u];
  let bi = meshVerts[base + 2u];
  let bw = meshVerts[base + 3u];

  let b0 = u32(round(bi.x));
  let r0 = boneDqs[b0 * 2u];
  var br = vec4<f32>(0.0);
  var bd = vec4<f32>(0.0);

  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    let w = bw[k];
    if (w <= 0.0001) { continue; }
    let idx = u32(round(bi[k]));
    let qr = boneDqs[idx * 2u];
    let qd = boneDqs[idx * 2u + 1u];
    let s = select(w, -w, k > 0u && dot(r0, qr) < 0.0);
    br += qr * s;
    bd += qd * s;
  }
  let invR = 1.0 / max(length(br), 1e-8);
  br *= invR;
  bd *= invR;

  let t = 2.0 * vec3<f32>(
    -bd.w * br.x + bd.x * br.w - bd.y * br.z + bd.z * br.y,
    -bd.w * br.y + bd.x * br.z + bd.y * br.w - bd.z * br.x,
    -bd.w * br.z - bd.x * br.y + bd.y * br.x + bd.z * br.w
  );
  let r = v0.xyz;
  let u = cross(br.xyz, r) + br.w * r;
  *posOut = r + 2.0 * cross(br.xyz, u) + t;

  let n = v1.xyz;
  let nu = cross(br.xyz, n) + br.w * n;
  *normOut = n + 2.0 * cross(br.xyz, nu);
}

// --- Skin-to-Fat Coupling Kernels ---

@compute @workgroup_size(64)
fn skinCouplingPose(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc) { return; }
  var pos = vec3<f32>(0.0);
  var norm = vec3<f32>(0.0);
  evalDqsVertex(v, &pos, &norm);
  workBuf[v] = vec4<f32>(pos, 0.0);
}

@compute @workgroup_size(64)
fn skinCouplingStrain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc) { return; }
  let mob = meshVerts[v * 8u].w;
  if (mob <= 0.01) {
    workBuf[2u * vc + v] = vec4<f32>(0.0);
    return;
  }
  let eOffBase = topology[4u];
  let eEntBase = topology[5u];
  let start = topology[eOffBase + v];
  let end = topology[eOffBase + v + 1u];
  let pA = workBuf[v].xyz;
  var acc = vec3<f32>(0.0);
  var cnt: f32 = 0.0;
  for (var e: u32 = start; e < end; e = e + 1u) {
    let eb = eEntBase + e * 4u;
    let partner = topology[eb];
    let restLen = bitcast<f32>(topology[eb + 1u]);
    let delta = workBuf[partner].xyz - pA;
    let dSq = dot(delta, delta);
    let rSq = restLen * restLen;
    if (dSq < 1e-12 || (dSq > 0.964324 * rSq && dSq < 1.036324 * rSq)) { continue; }
    let curLen = sqrt(dSq);
    let strain = (curLen - restLen) / restLen;
    if (strain > -0.018 && strain < 0.018) { continue; }
    let pullScale = (clamp(strain, -0.55, 1.35) * 0.082) / curLen;
    acc += delta * pullScale;
    cnt += 1.0;
  }
  let pull = select(vec3<f32>(0.0), acc * (mob / cnt), cnt > 0.0);
  workBuf[2u * vc + v] = vec4<f32>(pull, 0.0);
}

@compute @workgroup_size(64)
fn skinCouplingScatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let nVox = u32(params.voxelCount + 0.5);
  if (i >= nVox) { return; }
  if (params.isActive < 0.5) {
    skinPullOut[i] = vec4<f32>(0.0);
    return;
  }
  let vc = u32(params.vCount + 0.5);
  let offBase = topology[6u];
  let entBase = topology[7u];
  let start = topology[offBase + i];
  let end = topology[offBase + i + 1u];
  var acc = vec3<f32>(0.0);
  var wSum: f32 = 0.0;
  for (var k: u32 = start; k < end; k = k + 1u) {
    let sv = topology[entBase + k * 2u];
    let w = bitcast<f32>(topology[entBase + k * 2u + 1u]);
    acc += workBuf[2u * vc + sv].xyz * w;
    wSum += w;
  }
  if (wSum <= 1e-5) {
    skinPullOut[i] = vec4<f32>(0.0);
    return;
  }
  var p = acc / max(1.0, wSum);
  let pLen = length(p);
  if (pLen > 0.105) { p *= 0.105 / pLen; }
  skinPullOut[i] = vec4<f32>(p, 0.0);
}

// --- Skin & Fascia Mesh Deformation Kernels ---

@compute @workgroup_size(64)
fn meshDeformInit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc) { return; }

  let base = v * 8u;
  let v0 = meshVerts[base];
  let v1 = meshVerts[base + 1u];
  if (params.isActive < 0.5) {
    meshOut[v * 2u] = vec4<f32>(v0.xyz, 1.0);
    meshOut[v * 2u + 1u] = vec4<f32>(v1.xyz, 0.0);
    return;
  }

  var pos = vec3<f32>(0.0);
  var wNorm = vec3<f32>(0.0);
  evalDqsVertex(v, &pos, &wNorm);

  let isFascia = params.isFascia > 0.5;
  let v4 = meshVerts[base + 4u];
  let v5 = meshVerts[base + 5u];
  let v6 = meshVerts[base + 6u];
  let v7 = meshVerts[base + 7u];

  if (isFascia) {
    let mIdx = i32(round(v5.z));
    let mCount = i32(params.muscleCount + 0.5);
    if (mIdx >= 0 && mIdx < mCount) {
      let ms0 = muscleStates[u32(mIdx) * 6u];
      let ms1 = muscleStates[u32(mIdx) * 6u + 1u];
      let mw = v5.w;
      let bulgeShift = (ms0.y * 0.0035 - ms0.z * 0.25) * mw;
      pos += wNorm * bulgeShift + ms1.xyz * (mw * 0.14);
    }
  }

  let stride = u32(params.fatOutputVec4Stride + 0.5);
  let dOff = u32(params.fatDispVec4Offset + 0.5);
  let nVox = i32(params.voxelCount + 0.5);
  var fatDisp = vec3<f32>(0.0);
  if (nVox > 0 && params.hasFatDisp > 0.5) {
    if (isFascia) {
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let vi = i32(round(v4[k]));
        if (vi < 0) { break; }
        if (vi < nVox) {
          fatDisp += fatOutput[u32(vi) * stride + dOff].xyz * v6[k];
        }
      }
      let mob = v0.w;
      let tract = v7.z;
      let fasciaFlex = 0.94 * mob * (1.0 - tract * 0.06);
      pos += fatDisp * fasciaFlex;
    } else {
      let mob = v0.w;
      if (mob > 0.005) {
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
          let vi = i32(round(v4[k]));
          if (vi < 0) { break; }
          if (vi < nVox) {
            fatDisp += fatOutput[u32(vi) * stride + dOff].xyz * v6[k];
          }
        }
        let vi4 = i32(round(v5.x));
        if (vi4 >= 0 && vi4 < nVox) {
          fatDisp += fatOutput[u32(vi4) * stride + dOff].xyz * v7.x;
          let vi5 = i32(round(v5.y));
          if (vi5 >= 0 && vi5 < nVox) {
            fatDisp += fatOutput[u32(vi5) * stride + dOff].xyz * v7.y;
          }
        }
        fatDisp *= mob;
      }
    }
  }

  workBuf[v] = vec4<f32>(pos, 0.0);
  workBuf[vc + v] = vec4<f32>(pos, 0.0);
  workBuf[2u * vc + v] = vec4<f32>(fatDisp, 0.0);
  workBuf[3u * vc + v] = vec4<f32>(0.0);
}

@compute @workgroup_size(64)
fn meshSmoothFatDisp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5 || params.isFascia > 0.5 || params.hasFatDisp < 0.5) { return; }

  let myDisp = workBuf[2u * vc + v].xyz;
  let mob = meshVerts[v * 8u].w;
  var smoothDisp = myDisp;
  if (mob > 0.005) {
    let eOffBase = topology[4u];
    let eEntBase = topology[5u];
    let start = topology[eOffBase + v];
    let end = topology[eOffBase + v + 1u];
    var sum = vec3<f32>(0.0);
    var cnt: f32 = 0.0;
    for (var e: u32 = start; e < end; e = e + 1u) {
      let partner = topology[eEntBase + e * 4u];
      sum += workBuf[2u * vc + partner].xyz;
      cnt += 1.0;
    }
    if (cnt > 0.0) {
      let avg = sum / cnt;
      smoothDisp = myDisp + (avg - myDisp) * 0.42;
    }
  }
  let pos = workBuf[v].xyz + smoothDisp;
  workBuf[v] = vec4<f32>(pos, 0.0);
  workBuf[vc + v] = vec4<f32>(pos, 0.0);
}

fn jacobiStretchStep(v: u32, vc: u32, srcSlot: u32, dstSlot: u32) {
  let pA = workBuf[srcSlot * vc + v].xyz;
  let eOffBase = topology[4u];
  let eEntBase = topology[5u];
  let start = topology[eOffBase + v];
  let end = topology[eOffBase + v + 1u];
  let stiffBoost = select(1.15, 1.6, params.isFascia > 0.5);
  let sHigh = min(0.98, 0.90 * stiffBoost);
  let sMid = min(0.92, 0.58 * stiffBoost);
  let sLow = min(0.45, 0.16 * stiffBoost);
  let sComp = min(0.65, 0.24 * stiffBoost);
  var sumCorr = vec3<f32>(0.0);
  var actDeg: f32 = 0.0;

  for (var e: u32 = start; e < end; e = e + 1u) {
    let eb = eEntBase + e * 4u;
    let partner = topology[eb];
    let restLen = bitcast<f32>(topology[eb + 1u]);
    let fa = bitcast<f32>(topology[eb + 2u]);
    let delta = workBuf[srcSlot * vc + partner].xyz - pA;
    let dSq = dot(delta, delta);
    let rSq = restLen * restLen;
    if (dSq < 1e-12 || (dSq <= 1.08 * rSq && dSq >= 0.25 * rSq)) { continue; }

    let curLen = sqrt(dSq);
    let ratio = curLen / restLen;
    var targetLen: f32 = restLen;
    var stiff: f32 = 0.0;
    if (ratio > 1.48) {
      targetLen = restLen * (1.40 + min(0.16, (ratio - 1.40) * 0.04));
      stiff = sHigh;
    } else if (ratio > 1.24) {
      targetLen = restLen * (1.20 + (ratio - 1.20) * 0.25);
      stiff = sMid;
    } else if (ratio > 1.03) {
      targetLen = restLen * (1.0 + (ratio - 1.0) * 0.45);
      stiff = sLow;
    } else if (ratio < 0.48) {
      targetLen = restLen * 0.50;
      stiff = sComp;
    } else {
      continue;
    }
    let corr = ((curLen - targetLen) / curLen) * stiff * fa;
    sumCorr += delta * corr;
    actDeg += 1.0;
  }
  let relax = select(0.0, 1.0 / max(1.0, actDeg * 0.48), actDeg > 0.0);
  workBuf[dstSlot * vc + v] = vec4<f32>(pA + sumCorr * relax, 0.0);
}

@compute @workgroup_size(64)
fn stretchMarkActive(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }

  let pA = workBuf[v].xyz;
  let eOffBase = topology[4u];
  let eEntBase = topology[5u];
  let start = topology[eOffBase + v];
  let end = topology[eOffBase + v + 1u];
  var active: f32 = 0.0;
  for (var e: u32 = start; e < end; e = e + 1u) {
    let eb = eEntBase + e * 4u;
    let partner = topology[eb];
    let restLen = bitcast<f32>(topology[eb + 1u]);
    let delta = workBuf[partner].xyz - pA;
    let dSq = dot(delta, delta);
    let rSq = restLen * restLen;
    if (dSq > 1.44 * rSq || dSq < 0.52 * rSq) {
      active = 1.0;
      break;
    }
  }
  workBuf[2u * vc + v].w = active;
  workBuf[3u * vc + v].w = active;
}

@compute @workgroup_size(64)
fn stretchExpandAB(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  var active = workBuf[2u * vc + v].w;
  if (active < 0.5) {
    let eOffBase = topology[4u];
    let eEntBase = topology[5u];
    let start = topology[eOffBase + v];
    let end = topology[eOffBase + v + 1u];
    for (var e: u32 = start; e < end; e = e + 1u) {
      let partner = topology[eEntBase + e * 4u];
      if (workBuf[2u * vc + partner].w > 0.5) {
        active = 1.0;
        break;
      }
    }
  }
  workBuf[3u * vc + v].w = active;
}

@compute @workgroup_size(64)
fn stretchExpandBA(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  var active = workBuf[3u * vc + v].w;
  if (active < 0.5) {
    let eOffBase = topology[4u];
    let eEntBase = topology[5u];
    let start = topology[eOffBase + v];
    let end = topology[eOffBase + v + 1u];
    for (var e: u32 = start; e < end; e = e + 1u) {
      let partner = topology[eEntBase + e * 4u];
      if (workBuf[3u * vc + partner].w > 0.5) {
        active = 1.0;
        break;
      }
    }
  }
  workBuf[2u * vc + v].w = active;
}

fn haloSmoothStep(v: u32, vc: u32, srcSlot: u32, dstSlot: u32, gain: f32) {
  let p = workBuf[srcSlot * vc + v].xyz;
  if (workBuf[2u * vc + v].w < 0.5) {
    workBuf[dstSlot * vc + v] = vec4<f32>(p, 0.0);
    return;
  }
  let mob = meshVerts[v * 8u].w;
  if (mob < 0.05) {
    workBuf[dstSlot * vc + v] = vec4<f32>(p, 0.0);
    return;
  }
  let eOffBase = topology[4u];
  let eEntBase = topology[5u];
  let start = topology[eOffBase + v];
  let end = topology[eOffBase + v + 1u];
  var acc = vec3<f32>(0.0);
  var cnt: f32 = 0.0;
  for (var e: u32 = start; e < end; e = e + 1u) {
    let partner = topology[eEntBase + e * 4u];
    acc += workBuf[srcSlot * vc + partner].xyz;
    cnt += 1.0;
  }
  if (cnt <= 0.0) {
    workBuf[dstSlot * vc + v] = vec4<f32>(p, 0.0);
    return;
  }
  let k = gain * (0.4 + 0.6 * mob);
  workBuf[dstSlot * vc + v] = vec4<f32>(p + (acc / cnt - p) * k, 0.0);
}

@compute @workgroup_size(64)
fn stretchHaloAB(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  haloSmoothStep(v, vc, 0u, 1u, 0.30);
}

@compute @workgroup_size(64)
fn stretchHaloBA(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  haloSmoothStep(v, vc, 1u, 0u, -0.18);
}

@compute @workgroup_size(64)
fn stretchJacobiAB(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  jacobiStretchStep(v, vc, 0u, 1u);
}

@compute @workgroup_size(64)
fn stretchJacobiBA(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  jacobiStretchStep(v, vc, 1u, 0u);
}

@compute @workgroup_size(64)
fn creaseDetect(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }

  let z = u32(round(meshVerts[v * 8u + 1u].w));
  let isCreaseZone = (z == ZONE_SHOULDER_L || z == ZONE_SHOULDER_R || z == ZONE_HIP_CREASE_L || z == ZONE_HIP_CREASE_R);
  let isFoldZone = isCreaseZone || z == ZONE_TRAPS_NECK || z == ZONE_UPPER_ARM_L || z == ZONE_UPPER_ARM_R;
  let isFascia = params.isFascia > 0.5;
  let baseRelaxGain = select(0.36, 0.24, isFascia);
  var localGain = select(0.0, baseRelaxGain, isCreaseZone);

  if (isFoldZone && params.hasSelfCollision > 0.5) {
    let eOffBase = topology[4u];
    let eEntBase = topology[5u];
    let start = topology[eOffBase + v];
    let end = topology[eOffBase + v + 1u];
    let p = workBuf[v].xyz;
    var minRatioSq: f32 = 1.0;
    for (var e: u32 = start; e < end; e = e + 1u) {
      let eb = eEntBase + e * 4u;
      if (topology[eb + 3u] == 0u) { continue; }
      let partner = topology[eb];
      let restLen = bitcast<f32>(topology[eb + 1u]);
      let d = workBuf[partner].xyz - p;
      let rSq = dot(d, d) / (restLen * restLen);
      if (rSq < minRatioSq) { minRatioSq = rSq; }
    }
    if (minRatioSq < 0.458058) {
      let comp = clamp((0.68 - sqrt(minRatioSq)) / 0.32, 0.0, 1.0);
      if (comp > 0.01) {
        let shL = sc.data[4u].xyz;
        let shR = sc.data[5u].xyz;
        let dl = p - shL;
        let dr = p - shR;
        let dShSq = min(dot(dl, dl), dot(dr, dr));
        if (dShSq < 0.0625) {
          let prox = clamp((0.25 - sqrt(dShSq)) / 0.09, 0.0, 1.0);
          let foldGainScale = select(0.64, 0.36, isFascia);
          let foldGain = foldGainScale * comp * prox;
          if (foldGain > localGain) { localGain = foldGain; }
        }
      }
    }
  }
  workBuf[3u * vc + v].x = localGain;
}

fn creaseRelaxStep(v: u32, vc: u32, srcSlot: u32, dstSlot: u32, multiPass: bool) {
  let p = workBuf[srcSlot * vc + v].xyz;
  let isFascia = params.isFascia > 0.5;
  let baseRelaxGain = select(0.36, 0.24, isFascia);
  let multiPassThresh = baseRelaxGain + 0.02;
  var gain = workBuf[3u * vc + v].x;
  let thresh = select(0.005, multiPassThresh, multiPass);
  if (gain <= thresh) {
    workBuf[dstSlot * vc + v] = vec4<f32>(p, 0.0);
    return;
  }
  if (multiPass) {
    gain = (gain - baseRelaxGain * 0.45) * 0.72;
    if (gain <= 0.005) {
      workBuf[dstSlot * vc + v] = vec4<f32>(p, 0.0);
      return;
    }
  }

  let tOffBase = topology[2u];
  let tPartBase = topology[3u];
  let start = topology[tOffBase + v];
  let end = topology[tOffBase + v + 1u];
  var acc = vec3<f32>(0.0);
  var cnt: f32 = 0.0;
  for (var idx: u32 = start; idx < end; idx = idx + 1u) {
    let b = topology[tPartBase + idx * 2u];
    let c = topology[tPartBase + idx * 2u + 1u];
    acc += workBuf[srcSlot * vc + b].xyz + workBuf[srcSlot * vc + c].xyz;
    cnt += 2.0;
  }
  if (cnt <= 0.0) {
    workBuf[dstSlot * vc + v] = vec4<f32>(p, 0.0);
    return;
  }
  workBuf[dstSlot * vc + v] = vec4<f32>(p + (acc / cnt - p) * gain, 0.0);
}

@compute @workgroup_size(64)
fn creaseRelax0AB(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  creaseRelaxStep(v, vc, 0u, 1u, false);
}

@compute @workgroup_size(64)
fn creaseRelaxNAB(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  creaseRelaxStep(v, vc, 0u, 1u, true);
}

@compute @workgroup_size(64)
fn creaseRelaxNBA(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }
  creaseRelaxStep(v, vc, 1u, 0u, true);
}

@compute @workgroup_size(64)
fn capsuleSelfCollisionAndCleft(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5 || params.hasSelfCollision < 0.5) { return; }

  let capCount = u32(round(sc.data[0u].x));
  if (capCount == 0u) { return; }

  let isFascia = params.isFascia > 0.5;
  let surfPad = select(0.005, 0.001, isFascia);
  let zoneId = u32(round(meshVerts[v * 8u + 1u].w));
  let partA = zoneToPart(zoneId);
  var p = workBuf[v].xyz;

  let pelvis = sc.data[1u].xyz;
  let thorax = sc.data[2u].xyz;
  let neckBase = sc.data[3u].xyz;
  let shL = sc.data[4u].xyz;
  let shR = sc.data[5u].xyz;
  let hipL = sc.data[6u].xyz;
  let hipR = sc.data[7u].xyz;
  let spB = neckBase - pelvis;
  let spLenSq = max(dot(spB, spB), 1e-8);

  let isCreaseZone = (zoneId == ZONE_SHOULDER_L || zoneId == ZONE_SHOULDER_R || zoneId == ZONE_HIP_CREASE_L || zoneId == ZONE_HIP_CREASE_R);
  if (isCreaseZone) {
    let partParity = partA & 1u;
    for (var ci: u32 = 0u; ci < capCount; ci = ci + 1u) {
      let cb = 8u + ci * 5u;
      let c0 = sc.data[cb];
      let c1 = sc.data[cb + 1u];
      let c2 = sc.data[cb + 2u];
      let c3 = sc.data[cb + 3u];
      let c4 = sc.data[cb + 4u];
      let partId = u32(round(c0.w));
      if (partId == PART_TORSO || (partId & 1u) == partParity) { continue; }
      if (p.x < c3.x - surfPad || p.x > c3.w + surfPad ||
          p.y < c3.y - surfPad || p.y > c4.x + surfPad ||
          p.z < c3.z - surfPad || p.z > c4.y + surfPad) { continue; }
      let minR = c1.w + surfPad;
      let t = clamp(dot(p - c0.xyz, c2.xyz) * c2.w, 0.0, 1.0);
      let r = p - (c0.xyz + c2.xyz * t);
      let dSq = dot(r, r);
      if (dSq >= minR * minR) { continue; }
      let d = sqrt(dSq);
      if (d > 1e-5) {
        p += r * (clamp(minR - d, 0.0, 0.025) / d);
      }
    }
  } else {
    for (var ci: u32 = 0u; ci < capCount; ci = ci + 1u) {
      let cb = 8u + ci * 5u;
      let c0 = sc.data[cb];
      let c1 = sc.data[cb + 1u];
      let c2 = sc.data[cb + 2u];
      let c3 = sc.data[cb + 3u];
      let c4 = sc.data[cb + 4u];
      let partId = u32(round(c0.w));
      if (!shouldPartsCollide(partA, partId)) { continue; }
      if (p.x < c3.x - surfPad || p.x > c3.w + surfPad ||
          p.y < c3.y - surfPad || p.y > c4.x + surfPad ||
          p.z < c3.z - surfPad || p.z > c4.y + surfPad) { continue; }
      let minR = c1.w + surfPad;
      let t = clamp(dot(p - c0.xyz, c2.xyz) * c2.w, 0.0, 1.0);
      let r = p - (c0.xyz + c2.xyz * t);
      let dSq = dot(r, r);
      if (dSq >= minR * minR) { continue; }

      var socketFade: f32 = 1.0;
      if (partA == PART_THIGH_L && partId == PART_TORSO) {
        socketFade = clamp((length(p - hipL) - 0.15) / 0.12, 0.0, 1.0);
      } else if (partA == PART_THIGH_R && partId == PART_TORSO) {
        socketFade = clamp((length(p - hipR) - 0.15) / 0.12, 0.0, 1.0);
      } else if (partA == PART_ARM_L && partId == PART_TORSO) {
        socketFade = clamp((length(p - shL) - 0.135) / 0.10, 0.0, 1.0);
      } else if (partA == PART_ARM_R && partId == PART_TORSO) {
        socketFade = clamp((length(p - shR) - 0.135) / 0.10, 0.0, 1.0);
      } else if (partA == PART_TORSO) {
        if (partId == PART_THIGH_L) { socketFade = clamp((length(p - hipL) - 0.18) / 0.15, 0.0, 1.0); }
        else if (partId == PART_THIGH_R) { socketFade = clamp((length(p - hipR) - 0.18) / 0.15, 0.0, 1.0); }
        else if (partId == PART_ARM_L) { socketFade = clamp((length(p - shL) - 0.13) / 0.10, 0.0, 1.0); }
        else if (partId == PART_ARM_R) { socketFade = clamp((length(p - shR) - 0.13) / 0.10, 0.0, 1.0); }
      }
      if (socketFade <= 1e-4) { continue; }

      let d = sqrt(dSq);
      let isArmTorso = ((partA == PART_ARM_L || partA == PART_ARM_R) && partId == PART_TORSO) ||
                       (partA == PART_TORSO && (partId == PART_ARM_L || partId == PART_ARM_R));
      let maxPush = select(select(0.026, 0.042, isArmTorso), select(0.018, 0.032, isArmTorso), partA == PART_TORSO);
      let push = clamp(minR - d, 0.0, maxPush) * socketFade;
      if (partA == PART_TORSO) {
        let tSp = clamp(dot(p - pelvis, spB) / spLenSq, 0.0, 1.0);
        let w = normalize(p - (pelvis + spB * tSp));
        var n = select(-w, r / d, d > 1e-5);
        let outDot = dot(n, w);
        if (outDot > -0.15) {
          n = normalize(n - w * ((outDot + 0.15) * 1.35));
        }
        p += n * push;
      } else if (d > 1e-5) {
        p += r * (push / d);
      }
    }
  }

  // Posed pelvic-frame gluteal cleft apposition/opening & upper inner-thigh contact
  if (!isFascia) {
    let restPos = meshVerts[v * 8u].xyz;
    let absRestX = abs(restPos.x);
    if (absRestX < 0.14 && restPos.y > 0.44 && restPos.y < 1.02) {
      let rAxis = normalize(hipL - hipR);
      var uAxis = thorax - pelvis;
      uAxis = normalize(uAxis - rAxis * dot(uAxis, rAxis));
      let fAxis = cross(rAxis, uAxis);
      let midHip = (hipL + hipR) * 0.5;
      let dH = p - midHip;
      let posedY = dot(p - pelvis, uAxis);
      if (posedY > -0.44 && posedY < 0.080) {
        let posedX = dot(dH, rAxis);
        let posedZ = dot(dH, fAxis);
        let restSign = select(-1.0, 1.0, restPos.x >= 0.0);
        let signedX = posedX * restSign;

        let gluteOpenL = sc.data[0u].y;
        let gluteOpenR = sc.data[0u].z;
        let medialReach = sc.data[0u].w;
        let openSide = select(gluteOpenR, gluteOpenL, restSign > 0.0);
        let openOther = select(gluteOpenL, gluteOpenR, restSign > 0.0);
        let cleftClose = (1.0 - openSide) * (1.0 - 0.50 * openOther);

        let rCleft = 0.044 + medialReach * 0.40;
        let rOuter: f32 = 0.142;
        let rRoot = 0.042 + medialReach * 0.40;
        let rRootOut: f32 = 0.130;
        let wallX: f32 = 0.0018;

        let fatScale = max(0.0, medialReach - 0.016);
        let yLowA = -0.155 - fatScale * 2.4;
        let yFloor = -0.132 - fatScale * 2.95;

        var pullA: f32 = 0.0;
        var openPushA: f32 = 0.0;
        var wallWeightA: f32 = 0.0;
        if (posedZ < 0.008 && posedY > yLowA && posedY < 0.080) {
          let yFade = smoothstep(yLowA, yLowA + 0.050, posedY) * (1.0 - smoothstep(0.015, 0.078, posedY));
          let zFade = smoothstep(0.008, -0.030, posedZ);
          let env = yFade * zFade;
          if (env > 1e-4) {
            wallWeightA = env * (1.0 - smoothstep(0.035, 0.085, absRestX));
            let closeA = cleftClose * env;
            if (closeA > 1e-4 && signedX > wallX && signedX < wallX + rOuter) {
              let d = signedX - wallX;
              let k0 = 1.0 - 0.74 * closeA;
              if (d <= rCleft) {
                let u = d / rCleft;
                pullA = d - d * (k0 + (1.0 - k0) * 0.16 * u * u);
              } else {
                let pullAtR = rCleft * (1.0 - k0) * 0.84;
                let falloff = 1.0 - smoothstep(rCleft, rOuter, d);
                pullA = pullAtR * falloff;
              }
            }
            if (openSide > 1e-4 && absRestX < 0.138) {
              let openBell = smoothstep(0.000, 0.008, absRestX) * (1.0 - smoothstep(0.068, 0.138, absRestX));
              openPushA = (0.024 + medialReach * 0.35) * openSide * openBell * env;
            }
          }
        }

        var pullB: f32 = 0.0;
        var wallWeightB: f32 = 0.0;
        let isLegOrPelvis =
          zoneId == ZONE_THIGH_L ||
          zoneId == ZONE_THIGH_R ||
          zoneId == ZONE_HIP_CREASE_L ||
          zoneId == ZONE_HIP_CREASE_R ||
          (zoneId == ZONE_PELVIS_ABDOMEN && posedY < -0.052);
        if (isLegOrPelvis && posedY > -0.44 && posedY < -0.045) {
          let yWall = smoothstep(-0.44, -0.34, posedY) * (1.0 - smoothstep(-0.075, -0.045, posedY));
          wallWeightB = clamp(1.0 - (openSide - 0.20) / 0.40, 0.0, 1.0) * yWall;
          if (posedY > -0.26 && abs(posedZ) < 0.12) {
            let yRoot = smoothstep(-0.26, -0.14, posedY) * (1.0 - smoothstep(-0.080, -0.045, posedY));
            let zRoot = 1.0 - smoothstep(0.055, 0.12, abs(posedZ));
            let closeB = cleftClose * yRoot * zRoot;
            if (closeB > 1e-4 && signedX > wallX && signedX < wallX + rRootOut) {
              let d = signedX - wallX;
              let k0 = 1.0 - 0.78 * closeB;
              if (d <= rRoot) {
                let u = d / rRoot;
                pullB = d - d * (k0 + (1.0 - k0) * 0.16 * u * u);
              } else {
                let pullAtR = rRoot * (1.0 - k0) * 0.84;
                let falloff = 1.0 - smoothstep(rRoot, rRootOut, d);
                pullB = pullAtR * falloff;
              }
            }
          }
        }

        var tuckY: f32 = 0.0;
        if (
          cleftClose > 1e-4 &&
          absRestX < 0.064 &&
          posedY > yFloor - 0.055 &&
          posedY < yFloor + 0.115 &&
          posedZ > -0.195 &&
          posedZ < 0.035
        ) {
          let xPerin = 1.0 - smoothstep(0.012, 0.064, absRestX);
          let yPerin =
            smoothstep(yFloor - 0.055, yFloor - 0.025, posedY) *
            (1.0 - smoothstep(yFloor + 0.020, yFloor + 0.115, posedY));
          let zPerin =
            smoothstep(-0.195, -0.125, posedZ) * (1.0 - smoothstep(-0.005, 0.035, posedZ));
          tuckY = (0.006 + fatScale * 1.25) * cleftClose * xPerin * yPerin * zPerin;
        }

        let totalPull = max(pullA, pullB);
        let minWall = max(wallWeightA, wallWeightB);
        var targetSignedX = signedX - totalPull + openPushA;
        if (minWall > 1e-4 && targetSignedX < wallX) {
          targetSignedX = targetSignedX + (wallX - targetSignedX) * minWall;
        }
        let deltaSigned = targetSignedX - signedX;
        if (abs(deltaSigned) >= 1e-6 || tuckY >= 1e-6) {
          p += rAxis * (deltaSigned * restSign) + uAxis * tuckY;
        }
      }
    }
  }
  workBuf[v] = vec4<f32>(p, 0.0);
}

@compute @workgroup_size(64)
fn computeMeshNormals(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  let vc = u32(params.vCount + 0.5);
  if (v >= vc || params.isActive < 0.5) { return; }

  let pA = workBuf[v].xyz;
  let tOffBase = topology[2u];
  let tPartBase = topology[3u];
  let start = topology[tOffBase + v];
  let end = topology[tOffBase + v + 1u];
  var nSum = vec3<f32>(0.0);
  for (var idx: u32 = start; idx < end; idx = idx + 1u) {
    let b = topology[tPartBase + idx * 2u];
    let c = topology[tPartBase + idx * 2u + 1u];
    let pB = workBuf[b].xyz;
    let pC = workBuf[c].xyz;
    nSum += cross(pB - pA, pC - pA);
  }
  let len = length(nSum);
  let norm = select(vec3<f32>(0.0, 1.0, 0.0), nSum / len, len > 1e-8);
  meshOut[v * 2u] = vec4<f32>(pA, 1.0);
  meshOut[v * 2u + 1u] = vec4<f32>(norm, 0.0);
}
`;

export function packSkinOrFasciaMesh(
  mesh: UnifiedSkinMeshData | FasciaMeshData,
  voxelCount: number,
  isFascia: boolean,
): { verts: Float32Array; topology: Uint32Array; vCount: number } {
  const vCount = mesh.restPositions.length / 3;
  const verts = new Float32Array(Math.max(1, vCount) * WEBGPU_MESH_VERT_VEC4S * 4);
  const fascia = isFascia ? (mesh as FasciaMeshData) : null;
  const skin = !isFascia ? (mesh as UnifiedSkinMeshData) : null;

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const v4 = v * 4;
    const v6 = v * 6;
    const o = v * WEBGPU_MESH_VERT_VEC4S * 4;

    verts[o + 0] = mesh.restPositions[v3];
    verts[o + 1] = mesh.restPositions[v3 + 1];
    verts[o + 2] = mesh.restPositions[v3 + 2];
    verts[o + 3] = mesh.fatMobility ? mesh.fatMobility[v] : 1.0;

    verts[o + 4] = mesh.restNormals[v3];
    verts[o + 5] = mesh.restNormals[v3 + 1];
    verts[o + 6] = mesh.restNormals[v3 + 2];
    verts[o + 7] = mesh.skinZones ? mesh.skinZones[v] : 0;

    verts[o + 8] = mesh.boneIndices[v4];
    verts[o + 9] = mesh.boneIndices[v4 + 1];
    verts[o + 10] = mesh.boneIndices[v4 + 2];
    verts[o + 11] = mesh.boneIndices[v4 + 3];

    verts[o + 12] = mesh.boneWeights[v4];
    verts[o + 13] = mesh.boneWeights[v4 + 1];
    verts[o + 14] = mesh.boneWeights[v4 + 2];
    verts[o + 15] = mesh.boneWeights[v4 + 3];

    if (skin) {
      verts[o + 16] = skin.voxelIndices[v6];
      verts[o + 17] = skin.voxelIndices[v6 + 1];
      verts[o + 18] = skin.voxelIndices[v6 + 2];
      verts[o + 19] = skin.voxelIndices[v6 + 3];
      verts[o + 20] = skin.voxelIndices[v6 + 4];
      verts[o + 21] = skin.voxelIndices[v6 + 5];
      verts[o + 22] = -1;
      verts[o + 23] = 0;

      verts[o + 24] = skin.voxelWeights[v6];
      verts[o + 25] = skin.voxelWeights[v6 + 1];
      verts[o + 26] = skin.voxelWeights[v6 + 2];
      verts[o + 27] = skin.voxelWeights[v6 + 3];
      verts[o + 28] = skin.voxelWeights[v6 + 4];
      verts[o + 29] = skin.voxelWeights[v6 + 5];
      verts[o + 30] = 0;
    } else if (fascia) {
      verts[o + 16] = fascia.voxelIndices[v4];
      verts[o + 17] = fascia.voxelIndices[v4 + 1];
      verts[o + 18] = fascia.voxelIndices[v4 + 2];
      verts[o + 19] = fascia.voxelIndices[v4 + 3];
      verts[o + 20] = -1;
      verts[o + 21] = -1;
      verts[o + 22] = fascia.muscleIndices[v];
      verts[o + 23] = fascia.muscleWeights[v];

      verts[o + 24] = fascia.voxelWeights[v4];
      verts[o + 25] = fascia.voxelWeights[v4 + 1];
      verts[o + 26] = fascia.voxelWeights[v4 + 2];
      verts[o + 27] = fascia.voxelWeights[v4 + 3];
      verts[o + 28] = 0;
      verts[o + 29] = 0;
      verts[o + 30] = fascia.tractStrength[v];
    }
  }

  const { triOffsets, triPartners } = buildVertexTriCsr(vCount, mesh.indices);
  const { edgeOffsets, edgeEntries } = buildVertexEdgeCsr(
    vCount,
    mesh.restPositions,
    mesh.indices,
    mesh.fatMobility,
    mesh.skinZones,
  );

  // Reverse voxel <- skin vertex CSR (only for skin coupling)
  let voxSkinOffsets = new Uint32Array(voxelCount + 1);
  let voxSkinEntries = new Uint32Array(0);
  if (skin && voxelCount > 0) {
    const counts = new Uint32Array(voxelCount);
    for (let v = 0; v < vCount; v++) {
      if (skin.fatMobility[v] <= 0.01) continue;
      const v6 = v * 6;
      for (let k = 0; k < 6; k++) {
        const vi = skin.voxelIndices[v6 + k];
        if (vi < 0 || vi >= voxelCount) break;
        if (skin.voxelWeights[v6 + k] > 1e-5) counts[vi]++;
      }
    }
    voxSkinOffsets = new Uint32Array(voxelCount + 1);
    for (let i = 0; i < voxelCount; i++) {
      voxSkinOffsets[i + 1] = voxSkinOffsets[i] + counts[i];
    }
    const cursor = new Uint32Array(voxSkinOffsets);
    voxSkinEntries = new Uint32Array(voxSkinOffsets[voxelCount] * 2);
    const floatView = new Float32Array(voxSkinEntries.buffer);
    for (let v = 0; v < vCount; v++) {
      if (skin.fatMobility[v] <= 0.01) continue;
      const v6 = v * 6;
      for (let k = 0; k < 6; k++) {
        const vi = skin.voxelIndices[v6 + k];
        if (vi < 0 || vi >= voxelCount) break;
        const w = skin.voxelWeights[v6 + k];
        if (w <= 1e-5) continue;
        const idx = cursor[vi]++ * 2;
        voxSkinEntries[idx] = v;
        floatView[idx + 1] = w;
      }
    }
  }

  const headerWords = 16;
  const triOffsetsOff = headerWords;
  const triPartnersOff = triOffsetsOff + triOffsets.length;
  const edgeOffsetsOff = triPartnersOff + triPartners.length;
  const edgeEntriesOff = edgeOffsetsOff + edgeOffsets.length;
  const voxSkinOffsetsOff = edgeEntriesOff + edgeEntries.length;
  const voxSkinEntriesOff = voxSkinOffsetsOff + voxSkinOffsets.length;
  const totalWords = Math.max(headerWords + 8, voxSkinEntriesOff + voxSkinEntries.length);

  const topology = new Uint32Array(totalWords);
  topology[0] = vCount;
  topology[1] = voxelCount;
  topology[2] = triOffsetsOff;
  topology[3] = triPartnersOff;
  topology[4] = edgeOffsetsOff;
  topology[5] = edgeEntriesOff;
  topology[6] = voxSkinOffsetsOff;
  topology[7] = voxSkinEntriesOff;
  topology.set(triOffsets, triOffsetsOff);
  topology.set(triPartners, triPartnersOff);
  topology.set(edgeOffsets, edgeOffsetsOff);
  topology.set(edgeEntries, edgeEntriesOff);
  topology.set(voxSkinOffsets, voxSkinOffsetsOff);
  topology.set(voxSkinEntries, voxSkinEntriesOff);

  return { verts, topology, vCount };
}
