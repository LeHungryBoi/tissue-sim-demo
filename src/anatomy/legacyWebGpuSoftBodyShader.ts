/*
 * Purpose: WGSL shader source and buffer packing for the legacy WebGPU fat solver.
 * Inputs: LegacyFatSimBuffers particles/anchors.
 * Outputs: LEGACY_WEBGPU_FAT_SHADER plus packed Float32Array init buffers.
 * To change the current fat shader, edit webgpuSoftBodyShader.ts; this file is legacy only.
 */
import type { LegacyFatSimBuffers } from './legacySoftBody';

export const LEGACY_WEBGPU_PARTICLE_FLOATS = 24;
export const LEGACY_WEBGPU_ANCHOR_FLOATS = 20;
export const LEGACY_WEBGPU_OUTPUT_FLOATS = 8;

export const LEGACY_WEBGPU_FAT_SHADER = /* wgsl */ `
struct Params {
  dt: f32, invDt: f32, subDt: f32, jiggleScale: f32,
  softScale: f32, dampRatioBase: f32, couplingStrength: f32, bulgeStrength: f32,
  pokeActive: f32, pokeRadius: f32, pokeRSq: f32, pokeDepth: f32,
  pokeWorldPos: vec4<f32>, pokeDir: vec4<f32>,
  running: f32, firstFrame: f32, count: f32, _pad: f32,
};
struct AnchorState {
  world: vec4<f32>, normal: vec4<f32>, prevPos: vec4<f32>,
  prevVel: vec4<f32>, accel: vec4<f32>,
};
struct ParticleState {
  disp: vec4<f32>, vel: vec4<f32>, scratchDisp: vec4<f32>, scratchVel: vec4<f32>,
  compEnergy: f32, _pad0: f32, _pad1: f32, _pad2: f32, worldPos: vec4<f32>,
};
struct RenderOutput { disp: vec4<f32>, worldPos: vec4<f32> };

fn smoothLimit(value: f32, limit: f32) -> f32 {
  return value * limit / sqrt(limit * limit + value * value);
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> voxelData: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> materialData: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> boneData: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> boneMatrices: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read> neighbors: array<i32>;
@group(0) @binding(6) var<storage, read_write> anchors: array<AnchorState>;
@group(0) @binding(7) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(8) var<storage, read_write> renderOutput: array<RenderOutput>;

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let vd = voxelData[i];
  let material = materialData[i];
  let bone = boneData[i];
  let b1 = u32(bone.x + 0.5);
  let b2 = u32(bone.y + 0.5);
  let w1 = bone.z;
  let w2 = 1.0 - w1;
  let localPos = vec4<f32>(vd.xyz, 1.0);
  let world1 = boneMatrices[b1] * localPos;
  var world = world1.xyz;
  if (w2 > 0.001 && b2 != b1) {
    let world2 = (boneMatrices[b2] * localPos).xyz;
    world = world1.xyz * w1 + world2 * w2;
  }
  let rotatedNormal = (boneMatrices[b1] * vec4<f32>(material.xyz, 0.0)).xyz;
  anchors[i].world = vec4<f32>(world, 1.0);
  anchors[i].normal = vec4<f32>(normalize(rotatedNormal), 0.0);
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
      smoothLimit(rawAcceleration.x, 58.0),
      smoothLimit(rawAcceleration.y, 72.0),
      smoothLimit(rawAcceleration.z, 58.0), 0.0);
    anchors[i].prevPos = vec4<f32>(world, 1.0);
    anchors[i].prevVel = vec4<f32>(sv, 0.0);
  }
}

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  if (params.softScale <= 1e-4) {
    particles[i].scratchDisp = vec4<f32>(0.0);
    particles[i].scratchVel = vec4<f32>(0.0);
    return;
  }
  let vd = voxelData[i];
  let stiff = materialData[i].w;
  let acceleration = anchors[i].accel.xyz;
  let compliance = (1.0 - stiff * 0.88) * params.jiggleScale;
  let omega = (34.0 + stiff * 52.0) / sqrt(0.55 + 0.45 * params.softScale);
  let omegaSq = omega * omega;
  let zeta = params.dampRatioBase * (1.13 + clamp(stiff, 0.0, 1.0) * 0.32);
  let damping = 2.0 * zeta * omega;
  let thicknessNorm = clamp((vd.w - 0.006) / 0.05, 0.0, 1.0);
  let depthGain = 0.16 + 0.92 * thicknessNorm;
  var force = vec3<f32>(
    -acceleration.x * compliance * depthGain * 1.45,
    -acceleration.y * compliance * depthGain * 1.85,
    -acceleration.z * compliance * depthGain * 1.45);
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
        force += params.pokeDir.xyz * (gap * 4600.0 * (0.65 + 0.35 * params.softScale));
      }
    }
  }
  let denom = 1.0 + damping * params.subDt + omegaSq * params.subDt * params.subDt;
  velocity = (velocity + (force - omegaSq * disp) * params.subDt) / denom;
  disp += velocity * params.subDt;
  particles[i].scratchDisp = vec4<f32>(disp, 0.0);
  particles[i].scratchVel = vec4<f32>(velocity, 0.0);
}

@compute @workgroup_size(64)
fn couple(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  let i6 = i * 6u;
  var sumDisp = vec3<f32>(0.0);
  var sumVel = vec3<f32>(0.0);
  var nCount = 0.0;
  for (var k = 0u; k < 6u; k++) {
    let ni = neighbors[i6 + k];
    if (ni >= 0) {
      sumDisp += particles[u32(ni)].scratchDisp.xyz;
      sumVel += particles[u32(ni)].scratchVel.xyz;
      nCount += 1.0;
    }
  }
  var disp = particles[i].scratchDisp.xyz;
  var velocity = particles[i].scratchVel.xyz;
  let stiff = materialData[i].w;
  let cWeight = params.couplingStrength * (1.0 - stiff * 0.58) * 0.16;
  if (nCount > 0.0 && cWeight > 0.001) {
    disp += (sumDisp / nCount - disp) * cWeight;
    velocity += (sumVel / nCount - velocity) * (cWeight * 0.08);
  }
  let normal = anchors[i].normal.xyz;
  let nProj = dot(disp, normal);
  let minProj = -max(0.003, voxelData[i].w * 0.72);
  if (nProj < minProj) {
    disp += (minProj - nProj) * normal;
    let vn = dot(velocity, normal);
    if (vn < 0.0) { velocity -= vn * normal * 0.96; }
  }
  particles[i].compEnergy = select(
    0.0, clamp(-nProj / max(0.014, voxelData[i].w), 0.0, 1.25), nProj < 0.0);
  particles[i].disp = vec4<f32>(disp, 0.0);
  particles[i].vel = vec4<f32>(velocity, 0.0);
}

@compute @workgroup_size(64)
fn bulge(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count) || params.bulgeStrength <= 0.01) { return; }
  let stiff = materialData[i].w;
  if (stiff > 0.92) { return; }
  let myComp = particles[i].compEnergy;
  let i6 = i * 6u;
  let world = anchors[i].world.xyz;
  let normal = anchors[i].normal.xyz;
  let bGain = params.bulgeStrength * 0.009;
  var push = vec3<f32>(0.0);
  for (var k = 0u; k < 6u; k++) {
    let ni = neighbors[i6 + k];
    if (ni < 0) { continue; }
    let neighborIndex = u32(ni);
    let diff = particles[neighborIndex].compEnergy - myComp;
    if (diff > 0.04) {
      let delta = world - anchors[neighborIndex].world.xyz;
      let localDir = delta / max(length(delta), 1e-8);
      let amount = diff * bGain * (1.0 - stiff * 0.65);
      push += (normal * 0.72 + localDir * 0.28) * amount;
    }
  }
  particles[i].disp = vec4<f32>(particles[i].disp.xyz + push, 0.0);
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count)) { return; }
  if (params.softScale <= 1e-4) {
    particles[i].disp = vec4<f32>(0.0);
    particles[i].vel = vec4<f32>(0.0);
    let worldPos = anchors[i].world.xyz;
    particles[i].worldPos = vec4<f32>(worldPos, 1.0);
    renderOutput[i].disp = vec4<f32>(0.0);
    renderOutput[i].worldPos = vec4<f32>(worldPos, 1.0);
    return;
  }
  var disp = particles[i].disp.xyz;
  var velocity = particles[i].vel.xyz;
  let normal = anchors[i].normal.xyz;
  let nProj = dot(disp, normal);
  let minProj = -max(0.003, voxelData[i].w * 0.72);
  if (nProj < minProj) { disp += (minProj - nProj) * normal; }
  let reachScale = max(0.4 * min(1.0, params.softScale / 0.25), params.jiggleScale);
  let maxDisp = min(0.065, min(0.058, 0.005 + voxelData[i].w * 0.88) * reachScale);
  let dispLength = length(disp);
  if (dispLength > maxDisp) {
    disp *= maxDisp / max(dispLength, 1e-8);
    velocity *= 0.75;
  }
  particles[i].disp = vec4<f32>(disp, 0.0);
  particles[i].vel = vec4<f32>(velocity, 0.0);
  let worldPos = anchors[i].world.xyz + disp;
  particles[i].worldPos = vec4<f32>(worldPos, 1.0);
  renderOutput[i].disp = vec4<f32>(disp, 0.0);
  renderOutput[i].worldPos = vec4<f32>(worldPos, 1.0);
}
`;

export function packLegacyInitialState(sim: LegacyFatSimBuffers): Float32Array {
  const packed = new Float32Array(sim.voxelCount * LEGACY_WEBGPU_PARTICLE_FLOATS);
  for (let i = 0; i < sim.voxelCount; i++) {
    const i3 = i * 3, o = i * LEGACY_WEBGPU_PARTICLE_FLOATS;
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
    packed[o + 16] = sim.compEnergy[i];
    packed[o + 20] = sim.voxelWorldPos[i3];
    packed[o + 21] = sim.voxelWorldPos[i3 + 1];
    packed[o + 22] = sim.voxelWorldPos[i3 + 2];
    packed[o + 23] = 1;
  }
  return packed;
}

export function packLegacyInitialAnchors(sim: LegacyFatSimBuffers): Float32Array {
  const packed = new Float32Array(sim.voxelCount * LEGACY_WEBGPU_ANCHOR_FLOATS);
  for (let i = 0; i < sim.voxelCount; i++) {
    const i3 = i * 3, o = i * LEGACY_WEBGPU_ANCHOR_FLOATS;
    packed[o + 8] = sim.prevAnchorPos[i3];
    packed[o + 9] = sim.prevAnchorPos[i3 + 1];
    packed[o + 10] = sim.prevAnchorPos[i3 + 2];
    packed[o + 12] = sim.prevAnchorVel[i3];
    packed[o + 13] = sim.prevAnchorVel[i3 + 1];
    packed[o + 14] = sim.prevAnchorVel[i3 + 2];
  }
  return packed;
}
