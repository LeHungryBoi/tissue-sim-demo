/*
 * Purpose: WGSL shader source and buffer packing for the WebGPU fat solver.
 * Inputs: FatSimBuffers particles, anchors, and constraint topology.
 * Outputs: WEBGPU_FAT_SHADER plus packed Float32Array init buffers.
 * To change how the shader is dispatched, edit webgpuSoftBody.ts; not this file.
 */
import type { FatSimBuffers } from './softBody';
import {
  FAT_XPBD_TET_ALPHA_SCALE,
  FAT_XPBD_TET_SCALE,
} from './xpbdFatSolver';

export const WEBGPU_FAT_PARTICLE_FLOATS = 28;
export const WEBGPU_FAT_ANCHOR_FLOATS = 20;
export const WEBGPU_FAT_OUTPUT_FLOATS = 12;
export const WEBGPU_FAT_SUBSTEPS = 2;
export const WEBGPU_FAT_SOLVER_ITERS = 5;

const wgslF32 = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${v}`);
const MAX_STEP_CORR = 0.022 * WEBGPU_FAT_SOLVER_ITERS;

export const WEBGPU_FAT_SHADER = /* wgsl */ `
struct Params {
  dt: f32, invDt: f32, subDt: f32, jiggleScale: f32,
  softScale: f32, dampRatioBase: f32, couplingStrength: f32, boneCount: f32,
  pokeActive: f32, pokeRadius: f32, pokeRSq: f32, pokeDepth: f32,
  pokeWorldPos: vec4<f32>, pokeDir: vec4<f32>,
  running: f32, firstFrame: f32, count: f32, muscleCount: f32,
  fasciaBiasScale: f32, fasciaClampScale: f32, hasSelfCollision: f32, couplingCapDrop: f32,
  inertiaXZ: f32, inertiaY: f32, accelLimitXZ: f32, accelLimitY: f32,
  runDamping: f32, couplingStiff: f32, skinPullScale: f32, depthSwing: f32,
  depthAnchorDrop: f32, rawInnerCap: f32, maxSwingCap: f32, tetherKnee: f32,
};
struct AnchorState {
  world: vec4<f32>, normal: vec4<f32>, prevPos: vec4<f32>,
  prevVel: vec4<f32>, accel: vec4<f32>,
};
struct ParticleState {
  disp: vec4<f32>, vel: vec4<f32>, scratchDisp: vec4<f32>, scratchVel: vec4<f32>,
  muscleOffset: vec4<f32>,
  worldPos: vec4<f32>, solverOffset: vec4<f32>,
};
struct RenderOutput { disp: vec4<f32>, skinDisp: vec4<f32>, worldPos: vec4<f32> };
struct SelfCollisionUniform { data: array<vec4<f32>, 68> };

const PART_TORSO: u32 = 0u;
const PART_ARM_L: u32 = 1u;
const PART_ARM_R: u32 = 2u;
const PART_FOREARM_L: u32 = 3u;
const PART_FOREARM_R: u32 = 4u;
const PART_THIGH_L: u32 = 5u;
const PART_THIGH_R: u32 = 6u;
const PART_SHIN_L: u32 = 7u;
const PART_SHIN_R: u32 = 8u;

// Full 2-substep x 5-iter Jacobi XPBD constants (tet factors calibrated for CUBE2 topology)
const EDGE_ALPHA_SCALE: f32 = 1.0;
const TET_ALPHA_SCALE: f32 = ${wgslF32(FAT_XPBD_TET_ALPHA_SCALE)};
const TET_SCALE: f32 = ${wgslF32(FAT_XPBD_TET_SCALE)};
const JACOBI_D_SCALE: f32 = 0.50;
const MAX_ITER_CORR: f32 = 0.012;
const VEL_TRANSFER: f32 = 0.22;
const MAX_STEP_CORR: f32 = ${wgslF32(MAX_STEP_CORR)};

fn smoothLimit(value: f32, limit: f32) -> f32 {
  return value * limit / sqrt(limit * limit + value * value);
}
fn inverseMass(stiffness: f32) -> f32 { return 1.0 / (0.6 + stiffness * 1.4); }

fn shouldPartsCollide(a: u32, b: u32) -> bool {
  if (a == b) { return false; }
  if ((a == 1u && b == 3u) || (a == 3u && b == 1u)) { return false; }
  if ((a == 2u && b == 4u) || (a == 4u && b == 2u)) { return false; }
  if ((a == 5u && b == 7u) || (a == 7u && b == 5u)) { return false; }
  if ((a == 6u && b == 8u) || (a == 8u && b == 6u)) { return false; }
  if ((a == 0u && (b == 7u || b == 8u)) || (b == 0u && (a == 7u || a == 8u))) { return false; }
  return true;
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> voxelData: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> boneMatrices: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> topology: array<u32>;
@group(0) @binding(4) var<storage, read_write> anchors: array<AnchorState>;
@group(0) @binding(5) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(6) var<storage, read_write> constraintLambdas: array<f32>;
@group(0) @binding(7) var<storage, read_write> renderOutput: array<RenderOutput>;
@group(0) @binding(8) var<storage, read> skinPullForce: array<vec4<f32>>;
@group(0) @binding(9) var<uniform> sc: SelfCollisionUniform;

fn getBoneMatrix(b: u32) -> mat4x4<f32> {
  let o = b * 4u;
  return mat4x4<f32>(
    boneMatrices[o], boneMatrices[o + 1u], boneMatrices[o + 2u], boneMatrices[o + 3u]
  );
}

fn resolveVoxelSelfCollision(
  disp: ptr<function, vec3<f32>>,
  velocity: ptr<function, vec3<f32>>,
  partA: u32,
  anchorPos: vec3<f32>,
  worldNormal: vec3<f32>,
  stiffnessScale: f32,
) {
  if (params.hasSelfCollision < 0.5) { return; }
  let capCount = u32(round(sc.data[0u].x));
  if (capCount == 0u) { return; }

  let voxelPad: f32 = 0.011;
  let shL = sc.data[4u].xyz;
  let shR = sc.data[5u].xyz;
  let hipL = sc.data[6u].xyz;
  let hipR = sc.data[7u].xyz;
  var p = anchorPos + (*disp);

  for (var ci: u32 = 0u; ci < capCount; ci = ci + 1u) {
    let cb = 8u + ci * 5u;
    let c0 = sc.data[cb];
    let c1 = sc.data[cb + 1u];
    let c2 = sc.data[cb + 2u];
    let c3 = sc.data[cb + 3u];
    let c4 = sc.data[cb + 4u];
    let partId = u32(round(c0.w));
    if (!shouldPartsCollide(partA, partId)) { continue; }
    if (p.x < c3.x - voxelPad || p.x > c3.w + voxelPad ||
        p.y < c3.y - voxelPad || p.y > c4.x + voxelPad ||
        p.z < c3.z - voxelPad || p.z > c4.y + voxelPad) { continue; }

    let minR = c1.w + voxelPad;
    let t = clamp(dot(p - c0.xyz, c2.xyz) * c2.w, 0.0, 1.0);
    let r = p - (c0.xyz + c2.xyz * t);
    let dSq = dot(r, r);
    if (dSq >= minR * minR) { continue; }

    var socketFade: f32 = 1.0;
    let limbFadePad = select(0.0, (c1.w - 0.12) * 0.6, c1.w > 0.12);
    if (partA == PART_THIGH_L && partId == PART_TORSO) {
      socketFade = clamp((length(p - hipL) - (0.15 + limbFadePad)) / 0.12, 0.0, 1.0);
    } else if (partA == PART_THIGH_R && partId == PART_TORSO) {
      socketFade = clamp((length(p - hipR) - (0.15 + limbFadePad)) / 0.12, 0.0, 1.0);
    } else if (partA == PART_ARM_L && partId == PART_TORSO) {
      socketFade = clamp((length(p - shL) - (0.145 + limbFadePad)) / 0.10, 0.0, 1.0);
    } else if (partA == PART_ARM_R && partId == PART_TORSO) {
      socketFade = clamp((length(p - shR) - (0.145 + limbFadePad)) / 0.10, 0.0, 1.0);
    } else if (partA == PART_TORSO) {
      if (partId == PART_THIGH_L) { socketFade = clamp((length(p - hipL) - 0.16) / 0.14, 0.0, 1.0); }
      else if (partId == PART_THIGH_R) { socketFade = clamp((length(p - hipR) - 0.16) / 0.14, 0.0, 1.0); }
      else if (partId == PART_ARM_L) { socketFade = clamp((length(p - shL) - 0.15) / 0.13, 0.0, 1.0); }
      else if (partId == PART_ARM_R) { socketFade = clamp((length(p - shR) - 0.15) / 0.13, 0.0, 1.0); }
    }
    if (socketFade <= 1e-4) { continue; }

    let d = sqrt(dSq);
    let pen = min(0.026, (minR - d) * stiffnessScale * socketFade);
    if (pen <= 1e-5) { continue; }

    var n = select(-worldNormal, r / d, d > 1e-5);
    if (partA == PART_TORSO) {
      let outDot = dot(n, worldNormal);
      if (outDot > -0.15) {
        let cand = n - worldNormal * ((outDot + 0.15) * 1.35);
        let cLenSq = dot(cand, cand);
        n = select(-worldNormal, cand / sqrt(cLenSq), cLenSq > 1e-10);
      }
    }

    let corr = n * pen;
    *disp = *disp + corr;
    p += corr;

    let vn = dot(*velocity, n);
    if (vn < 0.0) {
      *velocity = *velocity - n * (vn * 0.85);
    }
  }
}

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let vd = voxelData[i * 4u];
  let material = voxelData[i * 4u + 1u];
  let bone = voxelData[i * 4u + 2u];
  let coupling = voxelData[i * 4u + 3u];
  let b1 = u32(bone.x + 0.5) & 255u;
  let b2 = u32(bone.y + 0.5);
  let w1 = bone.z;
  let w2 = 1.0 - w1;
  let localPos = vec4<f32>(vd.xyz, 1.0);
  let mat1 = getBoneMatrix(b1);
  let world1 = mat1 * localPos;
  var world = world1.xyz;
  if (w2 > 0.001 && b2 != b1) {
    let world2 = (getBoneMatrix(b2) * localPos).xyz;
    world = world1.xyz * w1 + world2 * w2;
  }
  let rotatedNormal = normalize((mat1 * vec4<f32>(material.xyz, 0.0)).xyz);
  let mIdx = i32(round(bone.w));
  let mInf = coupling.x;
  let mCount = i32(params.muscleCount + 0.5);
  var muscleOff = vec3<f32>(0.0);
  if (mIdx >= 0 && mIdx < mCount && mInf > 0.01) {
    let musVec = boneMatrices[u32(params.boneCount + 0.5) * 4u + u32(mIdx)];
    let env = sin(3.14159265 * coupling.w);
    muscleOff = rotatedNormal * (musVec.w * env * mInf) + musVec.xyz * (env * mInf);
    world += muscleOff;
  }
  anchors[i].world = vec4<f32>(world, 1.0);
  anchors[i].normal = vec4<f32>(rotatedNormal, 0.0);
  particles[i].muscleOffset = vec4<f32>(muscleOff, 0.0);
  particles[i].solverOffset = vec4<f32>(0.0);
  if (params.firstFrame > 0.5 || params.running < 0.5) {
    anchors[i].prevPos = vec4<f32>(world, 1.0);
    anchors[i].prevVel = vec4<f32>(0.0);
    anchors[i].accel = vec4<f32>(0.0);
  } else {
    let av = (world - anchors[i].prevPos.xyz) * params.invDt;
    let velocityAlpha = 1.0 - exp(-params.dt / 0.035);
    let sv = anchors[i].prevVel.xyz * (1.0 - velocityAlpha) + av * velocityAlpha;
    let rawAcceleration = (sv - anchors[i].prevVel.xyz) * params.invDt;
    anchors[i].accel = vec4<f32>(
      smoothLimit(rawAcceleration.x, params.accelLimitXZ),
      smoothLimit(rawAcceleration.y, params.accelLimitY),
      smoothLimit(rawAcceleration.z, params.accelLimitXZ), 0.0);
    anchors[i].prevPos = vec4<f32>(world, 1.0);
    anchors[i].prevVel = vec4<f32>(sv, 0.0);
  }
}
@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  if (params.softScale <= 1e-4 || params.jiggleScale <= 1e-4) {
    particles[i].disp = vec4<f32>(0.0);
    particles[i].vel = vec4<f32>(0.0);
    particles[i].scratchDisp = vec4<f32>(0.0);
    particles[i].scratchVel = vec4<f32>(0.0);
    return;
  }
  let vd = voxelData[i * 4u];
  let baseStiff = voxelData[i * 4u + 1u].w;
  let coupling = voxelData[i * 4u + 3u];
  let fasciaStiff = coupling.y;
  let stiff = clamp(baseStiff + max(0.0, fasciaStiff - 0.30) * params.fasciaBiasScale, 0.0, 0.96);
  let acceleration = anchors[i].accel.xyz;
  let compliance = (1.0 - stiff * 0.88) * params.jiggleScale;
  let thicknessNorm = clamp((vd.w - 0.004) / 0.11, 0.0, 1.0);
  let thicknessAnchorScale = 1.0 - params.depthAnchorDrop * thicknessNorm;
  let omega = ((28.0 + stiff * 48.0) / sqrt(0.55 + 0.45 * params.softScale)) *
    (1.0 + params.couplingStiff * params.couplingStrength) * thicknessAnchorScale;
  let omegaSq = omega * omega;
  let runDampFactor = select(1.0, params.runDamping, params.running > 0.5);
  let zeta = params.dampRatioBase * (1.13 + clamp(stiff, 0.0, 1.0) * 0.32) * runDampFactor;
  let damping = 2.0 * zeta * omega;
  let depthGain = 0.18 + params.depthSwing * thicknessNorm;
  let skinPullGain = omegaSq * (0.35 + 0.40 * params.couplingStrength) * params.skinPullScale * (1.0 - stiff * 0.68);
  var force = vec3<f32>(
    -acceleration.x * compliance * depthGain * params.inertiaXZ,
    -acceleration.y * compliance * depthGain * params.inertiaY,
    -acceleration.z * compliance * depthGain * params.inertiaXZ) + skinPullForce[i].xyz * skinPullGain;

  var disp = particles[i].disp.xyz;
  var velocity = particles[i].vel.xyz;
  if (params.pokeActive > 0.5) {
    let delta = anchors[i].world.xyz - params.pokeWorldPos.xyz;
    let distSq = dot(delta, delta);
    if (distSq < params.pokeRSq) {
      let t = sqrt(distSq) / params.pokeRadius;
      let falloff = 0.5 * (1.0 + cos(3.14159265359 * t));
      let targetIndent = params.pokeDepth * falloff * (1.0 - stiff * 0.72);
      let gap = targetIndent - dot(disp, params.pokeDir.xyz);
      if (gap > 0.0) {
        let kPoke = 11500.0 * (0.65 + 0.35 * params.softScale);
        force += params.pokeDir.xyz * (gap * kPoke);
      }
    }
  }

  let invDenom = 1.0 / (1.0 + damping * params.subDt + omegaSq * params.subDt * params.subDt);
  velocity = (velocity + (force - omegaSq * disp) * params.subDt) * invDenom;
  disp += velocity * params.subDt;
  particles[i].scratchDisp = vec4<f32>(disp, 0.0);
  particles[i].scratchVel = vec4<f32>(velocity, 0.0);
}
@compute @workgroup_size(64)
fn couple(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  var disp = particles[i].scratchDisp.xyz;
  var velocity = particles[i].scratchVel.xyz;
  let baseStiff = voxelData[i * 4u + 1u].w;
  let cWeight = params.couplingStrength * (1.0 - baseStiff * 0.58) * 0.16;
  if (cWeight > 0.001) {
    let nbrBase = topology[5u] + i * 6u;
    var sumDisp = vec3<f32>(0.0);
    var sumVel = vec3<f32>(0.0);
    var nCount: f32 = 0.0;
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
      let ni = bitcast<i32>(topology[nbrBase + k]);
      if (ni >= 0) {
        let uNi = u32(ni);
        sumDisp += particles[uNi].scratchDisp.xyz;
        sumVel += particles[uNi].scratchVel.xyz;
        nCount += 1.0;
      }
    }
    if (nCount > 0.0) {
      let invN = 1.0 / nCount;
      disp += (sumDisp * invN - disp) * cWeight;
      velocity += (sumVel * invN - velocity) * (cWeight * 0.12);
    }
  }
  let vd = voxelData[i * 4u];
  let coupling = voxelData[i * 4u + 3u];
  let normal = anchors[i].normal.xyz;
  let floorClear = min(vd.w, coupling.z + 0.012);
  let minProj = -max(0.003, floorClear * 0.72);
  let nProj = dot(disp, normal);
  if (nProj < minProj) {
    disp += (minProj - nProj) * normal;
    let vn = dot(velocity, normal);
    if (vn < 0.0) { velocity -= vn * normal * 0.96; }
  }
  particles[i].disp = vec4<f32>(disp, 0.0);
  particles[i].vel = vec4<f32>(velocity, 0.0);
}
@compute @workgroup_size(64)
fn resetConstraintLambdas(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let edgeOffsetsOffset = topology[8u];
  let tetOffsetsOffset = topology[12u];
  let edgeStart = topology[edgeOffsetsOffset + i];
  let edgeEnd = topology[edgeOffsetsOffset + i + 1u];
  let tetStart = topology[tetOffsetsOffset + i];
  let tetEnd = topology[tetOffsetsOffset + i + 1u];
  let edgeCount = topology[1u];
  for (var adj = edgeStart; adj < edgeEnd; adj = adj + 1u) {
    let encoded = topology[topology[9u] + adj];
    if ((encoded & 1u) == 0u) {
      let edgeIndex = encoded >> 1u;
      constraintLambdas[edgeIndex] = 0.0;
      constraintLambdas[edgeCount + edgeIndex] = 0.0;
    }
  }
  let tetraCount = topology[2u];
  for (var adj = tetStart; adj < tetEnd; adj = adj + 1u) {
    let encoded = topology[topology[13u] + adj];
    if ((encoded & 3u) == 0u) {
      let tetraIndex = encoded >> 2u;
      constraintLambdas[edgeCount * 2u + tetraIndex] = 0.0;
      constraintLambdas[edgeCount * 2u + tetraCount + tetraIndex] = 0.0;
    }
  }
  particles[i].solverOffset = vec4<f32>(0.0);
}
@compute @workgroup_size(64)
fn solveEdges(@builtin(global_invocation_id) gid: vec3<u32>) {
  let edgeIndex = gid.x;
  let edgeCount = topology[1u];
  if (edgeIndex >= edgeCount) { return; }
  let edgeOffset = topology[6u];
  let edgeRestOffset = topology[7u];
  let a = topology[edgeOffset + edgeIndex * 2u];
  let b = topology[edgeOffset + edgeIndex * 2u + 1u];
  let pA = anchors[a].world.xyz + particles[a].disp.xyz;
  let pB = anchors[b].world.xyz + particles[b].disp.xyz;
  let delta = pA - pB;
  let lenSq = dot(delta, delta);
  if (lenSq < 1e-14) {
    constraintLambdas[edgeCount + edgeIndex] = 0.0;
    return;
  }
  let edgeLength = sqrt(lenSq);
  let stiffnessA = voxelData[a * 4u + 1u].w;
  let stiffnessB = voxelData[b * 4u + 1u].w;
  let averageStiffness = (stiffnessA + stiffnessB) * 0.5;
  let inverseMassA = inverseMass(stiffnessA);
  let inverseMassB = inverseMass(stiffnessB);
  let compliance =
    (0.00065 * (1.15 - averageStiffness * 0.65) * (0.75 + params.softScale * 0.25)) /
    (0.03 + params.couplingStrength * params.couplingStrength * 2.1);
  let alpha = (compliance / (params.subDt * params.subDt)) * EDGE_ALPHA_SCALE;
  let restLength = bitcast<f32>(topology[edgeRestOffset + edgeIndex]);
  let constraint = edgeLength - restLength;
  let oldLambda = constraintLambdas[edgeIndex];
  let deltaLambda = (-constraint - alpha * oldLambda) / (inverseMassA + inverseMassB + alpha);
  constraintLambdas[edgeIndex] = oldLambda + deltaLambda;
  constraintLambdas[edgeCount + edgeIndex] = deltaLambda;
}
@compute @workgroup_size(64)
fn solveTetrahedra(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tetraIndex = gid.x;
  let tetraCount = topology[2u];
  if (tetraIndex >= tetraCount) { return; }
  let tetraOffset = topology[10u];
  let tetraRestOffset = topology[11u];
  let i0 = topology[tetraOffset + tetraIndex * 4u];
  let i1 = topology[tetraOffset + tetraIndex * 4u + 1u];
  let i2 = topology[tetraOffset + tetraIndex * 4u + 2u];
  let i3 = topology[tetraOffset + tetraIndex * 4u + 3u];
  let p0 = anchors[i0].world.xyz + particles[i0].disp.xyz;
  let p1 = anchors[i1].world.xyz + particles[i1].disp.xyz;
  let p2 = anchors[i2].world.xyz + particles[i2].disp.xyz;
  let p3 = anchors[i3].world.xyz + particles[i3].disp.xyz;
  let e10 = p1 - p0;
  let e20 = p2 - p0;
  let e30 = p3 - p0;
  let c23 = cross(e20, e30);
  let sixVol = dot(e10, c23);
  let restVolume = bitcast<f32>(topology[tetraRestOffset + tetraIndex]);
  if (restVolume < 1e-10 || sixVol <= 6e-10) {
    constraintLambdas[topology[1u] * 2u + tetraCount + tetraIndex] = 0.0;
    return;
  }
  let invSixRest = 1.0 / (6.0 * restVolume);
  let constraint = clamp(sixVol * invSixRest - 1.0, -0.65, 0.65);
  if (abs(constraint) < 2e-5) {
    constraintLambdas[topology[1u] * 2u + tetraCount + tetraIndex] = 0.0;
    return;
  }
  let g1 = c23 * invSixRest;
  let g2 = cross(e30, e10) * invSixRest;
  let g3 = cross(e10, e20) * invSixRest;
  let g0 = -(g1 + g2 + g3);
  let w0 = inverseMass(voxelData[i0 * 4u + 1u].w);
  let w1 = inverseMass(voxelData[i1 * 4u + 1u].w);
  let w2 = inverseMass(voxelData[i2 * 4u + 1u].w);
  let w3 = inverseMass(voxelData[i3 * 4u + 1u].w);
  let denominator =
    w0 * dot(g0, g0) + w1 * dot(g1, g1) +
    w2 * dot(g2, g2) + w3 * dot(g3, g3);
  let stiffnessAverage = (
    voxelData[i0 * 4u + 1u].w + voxelData[i1 * 4u + 1u].w +
    voxelData[i2 * 4u + 1u].w + voxelData[i3 * 4u + 1u].w) * 0.25;
  let volumeCompliance =
    (0.00065 * (1.0 - stiffnessAverage * 0.3) * (0.85 + params.softScale * 0.15)) /
    (0.03 + params.couplingStrength * params.couplingStrength * 2.1);
  let alpha = (volumeCompliance / (params.subDt * params.subDt)) * TET_ALPHA_SCALE;
  let lambdaOffset = topology[1u] * 2u;
  let oldLambda = constraintLambdas[lambdaOffset + tetraIndex];
  let deltaLambda = (-constraint - alpha * oldLambda) / (denominator + alpha);
  constraintLambdas[lambdaOffset + tetraIndex] = oldLambda + deltaLambda;
  constraintLambdas[lambdaOffset + tetraCount + tetraIndex] = deltaLambda;
}
@compute @workgroup_size(64)
fn solveConstraints(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let edgeAdjOffsetsOffset = topology[8u];
  let edgeAdjIndicesOffset = topology[9u];
  let tetOffset = topology[10u];
  let tetRestOffset = topology[11u];
  let tetAdjOffsetsOffset = topology[12u];
  let tetAdjIndicesOffset = topology[13u];
  let edgeStart = topology[edgeAdjOffsetsOffset + i];
  let edgeEnd = topology[edgeAdjOffsetsOffset + i + 1u];
  let tetStart = topology[tetAdjOffsetsOffset + i];
  let tetEnd = topology[tetAdjOffsetsOffset + i + 1u];
  let edgeCount = topology[1u];
  let currentPosition = anchors[i].world.xyz + particles[i].disp.xyz;
  let stiffness = voxelData[i * 4u + 1u].w;
  let wi = inverseMass(stiffness);
  var correction = vec3<f32>(0.0);
  for (var adj = edgeStart; adj < edgeEnd; adj = adj + 1u) {
    let encoded = topology[edgeAdjIndicesOffset + adj];
    let edgeIndex = encoded >> 1u;
    let deltaLambda = constraintLambdas[edgeCount + edgeIndex];
    if (deltaLambda == 0.0) { continue; }
    let endpoint = encoded & 1u;
    let a = topology[topology[6u] + edgeIndex * 2u];
    let b = topology[topology[6u] + edgeIndex * 2u + 1u];
    let other = select(a, b, endpoint == 0u);
    let otherPosition = anchors[other].world.xyz + particles[other].disp.xyz;
    let delta = currentPosition - otherPosition;
    let lenSq = dot(delta, delta);
    if (lenSq < 1e-14) { continue; }
    correction += delta * (wi * deltaLambda / sqrt(lenSq));
  }
  let tetLamBase = edgeCount * 2u + topology[2u];
  for (var adj = tetStart; adj < tetEnd; adj = adj + 1u) {
    let encoded = topology[tetAdjIndicesOffset + adj];
    let tetraIndex = encoded >> 2u;
    let deltaLambda = constraintLambdas[tetLamBase + tetraIndex];
    if (deltaLambda == 0.0) { continue; }
    let restVol = bitcast<f32>(topology[tetRestOffset + tetraIndex]);
    if (restVol < 1e-10) { continue; }
    let localVertex = encoded & 3u;
    let t4 = tetOffset + tetraIndex * 4u;
    let i0 = topology[t4];
    let i1 = topology[t4 + 1u];
    let i2 = topology[t4 + 2u];
    let i3 = topology[t4 + 3u];
    let p0 = anchors[i0].world.xyz + particles[i0].disp.xyz;
    let p1 = anchors[i1].world.xyz + particles[i1].disp.xyz;
    let p2 = anchors[i2].world.xyz + particles[i2].disp.xyz;
    let p3 = anchors[i3].world.xyz + particles[i3].disp.xyz;
    let e10 = p1 - p0;
    let e20 = p2 - p0;
    let e30 = p3 - p0;
    let invSixRest = 1.0 / (6.0 * restVol);
    let g1 = cross(e20, e30) * invSixRest;
    let g2 = cross(e30, e10) * invSixRest;
    let g3 = cross(e10, e20) * invSixRest;
    var localGradient = -(g1 + g2 + g3);
    if (localVertex == 1u) { localGradient = g1; }
    else if (localVertex == 2u) { localGradient = g2; }
    else if (localVertex == 3u) { localGradient = g3; }
    correction += localGradient * (wi * deltaLambda * TET_SCALE);
  }
  let deg = f32((edgeEnd - edgeStart) + (tetEnd - tetStart));
  correction *= 1.0 / max(1.0, deg * JACOBI_D_SCALE);
  let corrSq = dot(correction, correction);
  if (corrSq > MAX_ITER_CORR * MAX_ITER_CORR) {
    correction *= MAX_ITER_CORR / sqrt(corrSq);
  }
  particles[i].scratchDisp = vec4<f32>(correction, 0.0);
}
@compute @workgroup_size(64)
fn applyConstraintCorrection(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let correction = particles[i].scratchDisp.xyz;
  particles[i].disp = vec4<f32>(particles[i].disp.xyz + correction, 0.0);
  particles[i].solverOffset = vec4<f32>(particles[i].solverOffset.xyz + correction, 0.0);
}
@compute @workgroup_size(64)
fn updateConstraintVelocity(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let rawOff = particles[i].solverOffset.xyz;
  var off = rawOff;
  let offSq = dot(off, off);
  if (offSq > MAX_STEP_CORR * MAX_STEP_CORR) {
    off *= MAX_STEP_CORR / sqrt(offSq);
    particles[i].disp = vec4<f32>(particles[i].disp.xyz + (off - rawOff), 0.0);
  }
  let velocity = particles[i].vel.xyz + off * (VEL_TRANSFER / params.subDt);
  particles[i].vel = vec4<f32>(velocity, 0.0);
}
@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let muscleOff = particles[i].muscleOffset.xyz;
  if (params.softScale <= 1e-4 || params.jiggleScale <= 1e-4) {
    particles[i].disp = vec4<f32>(0.0);
    particles[i].vel = vec4<f32>(0.0);
    let worldPos = anchors[i].world.xyz;
    particles[i].worldPos = vec4<f32>(worldPos, 1.0);
    renderOutput[i].disp = vec4<f32>(0.0);
    renderOutput[i].skinDisp = vec4<f32>(muscleOff, 0.0);
    renderOutput[i].worldPos = vec4<f32>(worldPos, 1.0);
    return;
  }
  var disp = particles[i].disp.xyz;
  var velocity = particles[i].vel.xyz;
  let normal = anchors[i].normal.xyz;
  let partA = u32(voxelData[i * 4u + 2u].x + 0.5) >> 8u;
  resolveVoxelSelfCollision(&disp, &velocity, partA, anchors[i].world.xyz, normal, 0.85);
  let vd = voxelData[i * 4u];
  let coupling = voxelData[i * 4u + 3u];
  let floorClear = min(vd.w, coupling.z + 0.012);
  let nProj = dot(disp, normal);
  let minProj = -max(0.003, floorClear * 0.72);
  if (nProj < minProj) { disp += (minProj - nProj) * normal; }
  let fasciaBias = max(0.0, coupling.y - 0.30);
  let stiffness = clamp(voxelData[i * 4u + 1u].w + fasciaBias * params.fasciaClampScale, 0.0, 0.96);
  let stiffnessRetention = 1.0 - stiffness * 0.85;
  let reachScale = max(0.4 * min(1.0, params.softScale / 0.25), params.jiggleScale);
  let reachCap = min(1.35, 0.55 + 0.55 * reachScale);
  let capFactor = reachCap * (1.0 - params.couplingCapDrop * params.couplingStrength);
  let maxDisp = min(
    params.maxSwingCap,
    min(params.rawInnerCap, 0.006 + vd.w * 0.78) * capFactor * stiffnessRetention
  );
  let knee = maxDisp * params.tetherKnee;
  let dispLength = length(disp);
  if (dispLength > knee) {
    let span = maxDisp - knee;
    let over = dispLength - knee;
    var softLen = maxDisp;
    if (span > 1e-6) {
      softLen = min(maxDisp, knee + (over * span) / sqrt(span * span + over * over));
    }
    disp *= softLen / max(dispLength, 1e-8);
    if (dispLength > maxDisp) {
      velocity *= 0.72;
    }
  }
  particles[i].disp = vec4<f32>(disp, 0.0);
  particles[i].vel = vec4<f32>(velocity, 0.0);
  let worldPos = anchors[i].world.xyz + disp;
  particles[i].worldPos = vec4<f32>(worldPos, 1.0);
  renderOutput[i].disp = vec4<f32>(disp, 0.0);
  renderOutput[i].skinDisp = vec4<f32>(disp + muscleOff, 0.0);
  renderOutput[i].worldPos = vec4<f32>(worldPos, 1.0);
}
`;

export function packInitialState(sim: FatSimBuffers): Float32Array {
  const packed = new Float32Array(sim.voxelCount * WEBGPU_FAT_PARTICLE_FLOATS);
  for (let i = 0; i < sim.voxelCount; i++) {
    const i3 = i * 3, o = i * WEBGPU_FAT_PARTICLE_FLOATS;
    packed[o] = sim.voxelDisp[i3];
    packed[o + 1] = sim.voxelDisp[i3 + 1];
    packed[o + 2] = sim.voxelDisp[i3 + 2];
    packed[o + 4] = sim.voxelVel[i3];
    packed[o + 5] = sim.voxelVel[i3 + 1];
    packed[o + 6] = sim.voxelVel[i3 + 2];
    packed[o + 8] = sim.scratchDisp[i3];
    packed[o + 9] = sim.scratchDisp[i3 + 1];
    packed[o + 10] = sim.scratchDisp[i3 + 2];
    packed[o + 12] = sim.scratchVel[i3];
    packed[o + 13] = sim.scratchVel[i3 + 1];
    packed[o + 14] = sim.scratchVel[i3 + 2];
    packed[o + 16] = 0;
    packed[o + 20] = sim.voxelWorldPos[i3];
    packed[o + 21] = sim.voxelWorldPos[i3 + 1];
    packed[o + 22] = sim.voxelWorldPos[i3 + 2];
    packed[o + 23] = 1;
  }
  return packed;
}

export function packInitialAnchors(sim: FatSimBuffers): Float32Array {
  const packed = new Float32Array(sim.voxelCount * WEBGPU_FAT_ANCHOR_FLOATS);
  for (let i = 0; i < sim.voxelCount; i++) {
    const i3 = i * 3, o = i * WEBGPU_FAT_ANCHOR_FLOATS;
    packed[o + 8] = sim.prevAnchorPos[i3];
    packed[o + 9] = sim.prevAnchorPos[i3 + 1];
    packed[o + 10] = sim.prevAnchorPos[i3 + 2];
    packed[o + 12] = sim.prevAnchorVel[i3];
    packed[o + 13] = sim.prevAnchorVel[i3 + 1];
    packed[o + 14] = sim.prevAnchorVel[i3 + 2];
  }
  return packed;
}

export function packConstraintTopology(sim: FatSimBuffers): Uint32Array {
  const count = sim.voxelCount;
  const edgeCount = sim.constraintEdges.length / 2;
  const tetraCount = sim.tetrahedra.length / 4;
  const edgeAdjCount = sim.edgeAdjIndices.length;
  const tetraAdjCount = sim.tetraAdjIndices.length;
  const headerWords = 16;
  const neighborOffset = headerWords;
  const edgeOffset = neighborOffset + count * 6;
  const edgeRestOffset = edgeOffset + edgeCount * 2;
  const edgeAdjOffsetsOffset = edgeRestOffset + edgeCount;
  const edgeAdjIndicesOffset = edgeAdjOffsetsOffset + count + 1;
  const tetraOffset = edgeAdjIndicesOffset + edgeAdjCount;
  const tetraRestOffset = tetraOffset + tetraCount * 4;
  const tetraAdjOffsetsOffset = tetraRestOffset + tetraCount;
  const tetraAdjIndicesOffset = tetraAdjOffsetsOffset + count + 1;
  const totalWords = tetraAdjIndicesOffset + tetraAdjCount;
  const packed = new Uint32Array(totalWords);
  packed[0] = count;
  packed[1] = edgeCount;
  packed[2] = tetraCount;
  packed[3] = edgeAdjCount;
  packed[4] = tetraAdjCount;
  packed[5] = neighborOffset;
  packed[6] = edgeOffset;
  packed[7] = edgeRestOffset;
  packed[8] = edgeAdjOffsetsOffset;
  packed[9] = edgeAdjIndicesOffset;
  packed[10] = tetraOffset;
  packed[11] = tetraRestOffset;
  packed[12] = tetraAdjOffsetsOffset;
  packed[13] = tetraAdjIndicesOffset;
  packed[14] = totalWords;
  packed.set(new Uint32Array(sim.neighbors.buffer, sim.neighbors.byteOffset, sim.neighbors.length), neighborOffset);
  packed.set(new Uint32Array(sim.constraintEdges.buffer, sim.constraintEdges.byteOffset, sim.constraintEdges.length), edgeOffset);
  packed.set(sim.edgeAdjOffsets, edgeAdjOffsetsOffset);
  packed.set(sim.edgeAdjIndices, edgeAdjIndicesOffset);
  packed.set(sim.tetrahedra, tetraOffset);
  packed.set(sim.tetraAdjOffsets, tetraAdjOffsetsOffset);
  packed.set(sim.tetraAdjIndices, tetraAdjIndicesOffset);
  const floats = new Float32Array(packed.buffer);
  floats.set(sim.edgeRestLengths, edgeRestOffset);
  floats.set(sim.tetraRestVolumes, tetraRestOffset);
  return packed;
}
