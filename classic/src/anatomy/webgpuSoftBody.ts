import type { FatPhysicsSettings, FatVoxel } from './types';
import {
  DEFAULT_FAT_PHYSICS,
  resetFatSimBuffers,
  stepFatSimulation,
  type ActivePokeInput,
  type FatSimBuffers,
} from './softBody';

const WORKGROUP_SIZE = 64;
const PARTICLE_FLOATS = 24;
const ANCHOR_FLOATS = 20;
const OUTPUT_FLOATS = 8;

const SHADER = /* wgsl */ `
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
  let vd = voxelData[i];
  let stiff = materialData[i].w;
  let acceleration = anchors[i].accel.xyz;
  let compliance = (1.0 - stiff * 0.88) * params.jiggleScale;
  let omega = (28.0 + stiff * 48.0) / sqrt(0.55 + 0.45 * params.softScale);
  let omegaSq = omega * omega;
  let zeta = params.dampRatioBase * (0.86 + stiff * 0.48);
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
  var disp = particles[i].disp.xyz;
  var velocity = particles[i].vel.xyz;
  let normal = anchors[i].normal.xyz;
  let nProj = dot(disp, normal);
  let minProj = -max(0.003, voxelData[i].w * 0.72);
  if (nProj < minProj) { disp += (minProj - nProj) * normal; }
  // Match CPU's absolute 6.5 cm displacement envelope.
  let maxDisp = min(0.065, min(0.058, 0.005 + voxelData[i].w * 0.88) * max(0.4, params.jiggleScale));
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

export interface WebGpuFatSimulation {
  step(
    sim: FatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: FatPhysicsSettings, poke: ActivePokeInput | null,
  ): Promise<number>;
  dispose(): void;
}

function packInitialState(sim: FatSimBuffers): Float32Array {
  const packed = new Float32Array(sim.voxelCount * PARTICLE_FLOATS);
  for (let i = 0; i < sim.voxelCount; i++) {
    const i3 = i * 3, o = i * PARTICLE_FLOATS;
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

function packInitialAnchors(sim: FatSimBuffers): Float32Array {
  const packed = new Float32Array(sim.voxelCount * ANCHOR_FLOATS);
  for (let i = 0; i < sim.voxelCount; i++) {
    const i3 = i * 3, o = i * ANCHOR_FLOATS;
    packed[o + 8] = sim.prevAnchorPos[i3];
    packed[o + 9] = sim.prevAnchorPos[i3 + 1];
    packed[o + 10] = sim.prevAnchorPos[i3 + 2];
    packed[o + 12] = sim.prevAnchorVel[i3];
    packed[o + 13] = sim.prevAnchorVel[i3 + 1];
    packed[o + 14] = sim.prevAnchorVel[i3 + 2];
  }
  return packed;
}

class WebGpuFatSimulationImpl implements WebGpuFatSimulation {
  private readonly count: number;
  private readonly paramsBuffer: any;
  private readonly voxelBuffer: any;
  private readonly materialBuffer: any;
  private readonly boneDataBuffer: any;
  private readonly boneMatrixBuffer: any;
  private readonly neighborBuffer: any;
  private readonly anchorBuffer: any;
  private readonly particleBuffer: any;
  private readonly outputBuffer: any;
  private readonly readbackBuffer: any;
  private readonly bindGroup: any;
  private readonly pipelines: Record<string, any>;
  private uploadedInitialState = false;
  private disposed = false;
  private lost = false;

  constructor(private readonly device: any, voxels: FatVoxel[], boneCount: number) {
    this.count = voxels.length;
    const usage = (globalThis as any).GPUBufferUsage;
    const shaderStage = (globalThis as any).GPUShaderStage;
    const storageCopy = usage.STORAGE | usage.COPY_DST | usage.COPY_SRC;
    const create = (size: number, flags: number) =>
      device.createBuffer({ size: Math.max(4, size), usage: flags });

    const voxelData = new Float32Array(this.count * 4);
    const materialData = new Float32Array(this.count * 4);
    const boneData = new Float32Array(this.count * 4);
    const neighbors = new Int32Array(this.count * 6);
    for (let i = 0; i < this.count; i++) {
      const v = voxels[i], o = i * 4;
      voxelData[o] = v.x; voxelData[o + 1] = v.y;
      voxelData[o + 2] = v.z; voxelData[o + 3] = v.muscleDist;
      materialData[o] = v.muscleNormal[0];
      materialData[o + 1] = v.muscleNormal[1];
      materialData[o + 2] = v.muscleNormal[2];
      materialData[o + 3] = v.stiffness;
      boneData[o] = v.boneIndex;
      boneData[o + 1] = v.secondaryBoneIndex;
      boneData[o + 2] = v.primaryBoneWeight;
    }

    const indexByGrid = new Map<string, number>();
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      indexByGrid.set(v.ix + ',' + v.iy + ',' + v.iz, i);
    }
    const offsets: readonly [number, number, number][] = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0],
      [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ];
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      for (let k = 0; k < 6; k++) {
        const [ox, oy, oz] = offsets[k];
        const neighbor = indexByGrid.get((v.ix + ox) + ',' + (v.iy + oy) + ',' + (v.iz + oz));
        neighbors[i * 6 + k] = neighbor === undefined ? -1 : neighbor;
      }
    }

    this.paramsBuffer = create(96, usage.UNIFORM | usage.COPY_DST);
    this.voxelBuffer = create(voxelData.byteLength, storageCopy);
    this.materialBuffer = create(materialData.byteLength, storageCopy);
    this.boneDataBuffer = create(boneData.byteLength, storageCopy);
    this.boneMatrixBuffer = create(Math.max(64, boneCount * 64), storageCopy);
    this.neighborBuffer = create(neighbors.byteLength, storageCopy);
    this.anchorBuffer = create(this.count * ANCHOR_FLOATS * 4, storageCopy);
    this.particleBuffer = create(this.count * PARTICLE_FLOATS * 4, storageCopy);
    this.outputBuffer = create(this.count * OUTPUT_FLOATS * 4, storageCopy);
    this.readbackBuffer = create(this.count * OUTPUT_FLOATS * 4, usage.MAP_READ | usage.COPY_DST);

    device.queue.writeBuffer(this.voxelBuffer, 0, voxelData);
    device.queue.writeBuffer(this.materialBuffer, 0, materialData);
    device.queue.writeBuffer(this.boneDataBuffer, 0, boneData);
    device.queue.writeBuffer(this.neighborBuffer, 0, neighbors);

    const shader = device.createShaderModule({ code: SHADER });
    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: shaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: shaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 8, visibility: shaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const pipeline = (entryPoint: string) => device.createComputePipeline({
      layout, compute: { module: shader, entryPoint },
    });
    this.pipelines = {
      prepare: pipeline('prepare'),
      integrate: pipeline('integrate'),
      couple: pipeline('couple'),
      bulge: pipeline('bulge'),
      finish: pipeline('finish'),
    };
    this.bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuffer } },
        { binding: 1, resource: { buffer: this.voxelBuffer } },
        { binding: 2, resource: { buffer: this.materialBuffer } },
        { binding: 3, resource: { buffer: this.boneDataBuffer } },
        { binding: 4, resource: { buffer: this.boneMatrixBuffer } },
        { binding: 5, resource: { buffer: this.neighborBuffer } },
        { binding: 6, resource: { buffer: this.anchorBuffer } },
        { binding: 7, resource: { buffer: this.particleBuffer } },
        { binding: 8, resource: { buffer: this.outputBuffer } },
      ],
    });
  }

  async step(
    sim: FatSimBuffers, _voxels: FatVoxel[], boneSkinMatrices: Float32Array,
    dtRaw: number, jiggleScale: number, running: boolean,
    fatPhysics: FatPhysicsSettings = DEFAULT_FAT_PHYSICS,
    poke: ActivePokeInput | null = null,
  ): Promise<number> {
    if (this.disposed || this.lost) throw new Error('WebGPU tissue simulation lost its device');
    if (!this.uploadedInitialState) {
      this.device.queue.writeBuffer(this.particleBuffer, 0, packInitialState(sim));
      this.device.queue.writeBuffer(this.anchorBuffer, 0, packInitialAnchors(sim));
      this.uploadedInitialState = true;
    }

    const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
    const subSteps = 4;
    const params = new Float32Array(24);
    params[0] = dt;
    params[1] = 1 / dt;
    params[2] = dt / subSteps;
    const softScale = Math.max(0.2, Math.min(2.0, fatPhysics.softness));
    params[3] = Math.max(0.1, jiggleScale) * softScale;
    params[4] = softScale;
    params[5] = Math.max(0.05, Math.min(1.6, fatPhysics.damping));
    params[6] = Math.max(0, Math.min(1, fatPhysics.coupling));
    params[7] = Math.max(0, Math.min(1, fatPhysics.bulge));
    params[8] = poke && poke.active && poke.depth > 0.0005 ? 1 : 0;
    params[9] = poke ? Math.max(0.02, poke.radius) : 0.08;
    params[10] = params[9] * params[9];
    params[11] = poke?.depth ?? 0;
    if (poke) {
      params[12] = poke.worldPos[0]; params[13] = poke.worldPos[1]; params[14] = poke.worldPos[2];
      params[16] = poke.dir[0]; params[17] = poke.dir[1]; params[18] = poke.dir[2];
    }
    params[20] = running ? 1 : 0;
    params[21] = sim.hasPrevFrame ? 0 : 1;
    params[22] = this.count;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, params);
    this.device.queue.writeBuffer(this.boneMatrixBuffer, 0, boneSkinMatrices);

    const encoder = this.device.createCommandEncoder();
    const dispatch = (computePipeline: any) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(computePipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(Math.ceil(this.count / WORKGROUP_SIZE));
      pass.end();
    };
    dispatch(this.pipelines.prepare);
    for (let s = 0; s < subSteps; s++) {
      dispatch(this.pipelines.integrate);
      dispatch(this.pipelines.couple);
      dispatch(this.pipelines.bulge);
    }
    dispatch(this.pipelines.finish);
    encoder.copyBufferToBuffer(this.outputBuffer, 0, this.readbackBuffer, 0, this.count * OUTPUT_FLOATS * 4);
    this.device.queue.submit([encoder.finish()]);

    await this.readbackBuffer.mapAsync((globalThis as any).GPUMapMode.READ);
    const mapped = new Float32Array(this.readbackBuffer.getMappedRange());
    let maxDisp = 0;
    for (let i = 0; i < this.count; i++) {
      const src = i * OUTPUT_FLOATS, dst = i * 3;
      const dx = mapped[src], dy = mapped[src + 1], dz = mapped[src + 2];
      sim.voxelDisp[dst] = dx; sim.voxelDisp[dst + 1] = dy; sim.voxelDisp[dst + 2] = dz;
      sim.voxelWorldPos[dst] = mapped[src + 4];
      sim.voxelWorldPos[dst + 1] = mapped[src + 5];
      sim.voxelWorldPos[dst + 2] = mapped[src + 6];
      maxDisp = Math.max(maxDisp, Math.hypot(dx, dy, dz));
    }
    this.readbackBuffer.unmap();
    sim.hasPrevFrame = true;
    return maxDisp;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buffer of [
      this.paramsBuffer, this.voxelBuffer, this.materialBuffer, this.boneDataBuffer,
      this.boneMatrixBuffer, this.neighborBuffer, this.anchorBuffer, this.particleBuffer,
      this.outputBuffer, this.readbackBuffer,
    ]) {
      try { buffer.destroy(); } catch { /* Device may already be lost. */ }
    }
  }

  markLost(): void { this.lost = true; }
}

export async function createWebGpuFatSimulation(
  voxels: FatVoxel[], boneCount: number,
): Promise<WebGpuFatSimulation | null> {
  try {
    const gpu = (navigator as Navigator & { gpu?: any }).gpu;
    if (!gpu || voxels.length === 0) return null;
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    device.pushErrorScope('validation');
    const simulation = new WebGpuFatSimulationImpl(device, voxels, boneCount);
    const validationError = await device.popErrorScope();
    if (validationError) {
      simulation.dispose();
      throw validationError;
    }
    device.lost.then(() => simulation.markLost());
    return simulation;
  } catch (error) {
    console.info('WebGPU tissue simulation unavailable; using CPU fallback.', error);
    return null;
  }
}

export async function stepFatSimulationWithFallback(
  backend: WebGpuFatSimulation | null, sim: FatSimBuffers, voxels: FatVoxel[],
  boneSkinMatrices: Float32Array, boneCenters: Float32Array, dtRaw: number,
  jiggleScale: number, running: boolean, fatPhysics: FatPhysicsSettings,
  poke: ActivePokeInput | null,
): Promise<{ maxDisp: number; webGpuFailed: boolean }> {
  if (backend) {
    try {
      const maxDisp = await backend.step(
        sim, voxels, boneSkinMatrices, dtRaw, jiggleScale, running, fatPhysics, poke,
      );
      return { maxDisp, webGpuFailed: false };
    } catch (error) {
      console.warn('WebGPU tissue simulation failed; switching to CPU fallback.', error);
      backend.dispose();
      resetFatSimBuffers(sim);
      const maxDisp = stepFatSimulation(
        sim, voxels, boneSkinMatrices, boneCenters, dtRaw, jiggleScale, running, fatPhysics, poke,
      );
      return { maxDisp, webGpuFailed: true };
    }
  }
  return {
    maxDisp: stepFatSimulation(
      sim, voxels, boneSkinMatrices, boneCenters, dtRaw, jiggleScale, running, fatPhysics, poke,
    ),
    webGpuFailed: false,
  };
}
