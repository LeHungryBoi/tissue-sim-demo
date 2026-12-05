/**
 * Archived Squish-Bulge implementation.
 *
 * This module is intentionally not imported by the application. The active
 * CPU and WebGPU solvers no longer execute this code.
 *
 * The pass used per-voxel muscle-wall compression energy to push neighboring
 * soft voxels laterally/outward. That energy was derived after one-sided muscle
 * contact:
 *
 *   normalOffset = dot(displacement, muscleNormal)
 *   energy = normalOffset < 0
 *     ? clamp(-normalOffset / max(0.014, muscleDist), 0, 1.25)
 *     : 0
 */

export interface ArchivedSquishBulgeVoxel {
  stiffness: number;
}

export interface ArchivedSquishBulgeBuffers {
  neighbors: Int32Array;
  anchorWorldPos: Float32Array;
  worldNormal: Float32Array;
  compEnergy: Float32Array;
  voxelDisp: Float32Array;
  constraintCorrection: Float32Array;
}

/** Original CPU Stage 2c lateral bulge pass. */
export function applyArchivedSquishBulge(
  sim: ArchivedSquishBulgeBuffers,
  voxels: ArchivedSquishBulgeVoxel[],
  bulgeStrength: number,
): void {
  if (bulgeStrength <= 0.01) return;

  const n = voxels.length;
  sim.constraintCorrection.fill(0);
  const bulgeGain = bulgeStrength * 0.006;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const i6 = i * 6;
    const stiffness = voxels[i].stiffness;
    if (stiffness > 0.92) continue;
    let pushX = 0, pushY = 0, pushZ = 0;
    for (let k = 0; k < 6; k++) {
      const ni = sim.neighbors[i6 + k];
      if (ni < 0) continue;
      const difference = sim.compEnergy[ni] - sim.compEnergy[i];
      if (difference <= 0.04) continue;
      const n3 = ni * 3;
      let lx = sim.anchorWorldPos[i3] - sim.anchorWorldPos[n3];
      let ly = sim.anchorWorldPos[i3 + 1] - sim.anchorWorldPos[n3 + 1];
      let lz = sim.anchorWorldPos[i3 + 2] - sim.anchorWorldPos[n3 + 2];
      const length = Math.hypot(lx, ly, lz) || 1;
      lx /= length; ly /= length; lz /= length;
      const amount = difference * bulgeGain * (1 - stiffness * 0.65);
      pushX += (sim.worldNormal[i3] * 0.42 + lx * 0.58) * amount;
      pushY += (sim.worldNormal[i3 + 1] * 0.42 + ly * 0.58) * amount;
      pushZ += (sim.worldNormal[i3 + 2] * 0.42 + lz * 0.58) * amount;
    }
    sim.constraintCorrection[i3] = pushX;
    sim.constraintCorrection[i3 + 1] = pushY;
    sim.constraintCorrection[i3 + 2] = pushZ;
  }
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    sim.voxelDisp[i3] += sim.constraintCorrection[i3];
    sim.voxelDisp[i3 + 1] += sim.constraintCorrection[i3 + 1];
    sim.voxelDisp[i3 + 2] += sim.constraintCorrection[i3 + 2];
  }
}

/** Original WGSL contact-compression energy calculation used as this kernel's input. */
export const ARCHIVED_WGSL_COMPRESSION_ENERGY = /* wgsl */ `
particles[i].compEnergy = select(
  0.0, clamp(-nProj / max(0.014, vd.w), 0.0, 1.25), nProj < 0.0);
`;

/** Original WebGPU bulge compute kernel, retained verbatim. */
export const ARCHIVED_SQUISH_BULGE_WGSL = /* wgsl */ `
@compute @workgroup_size(64)
fn bulge(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u32(params.count) || params.bulgeStrength <= 0.01) { return; }
  let stiff = voxelData[i * 3u + 1u].w;
  if (stiff > 0.92) { return; }
  let myComp = particles[i].compEnergy;
  let neighborOffset = topology[5u];
  let i6 = neighborOffset + i * 6u;
  let world = anchors[i].world.xyz;
  let normal = anchors[i].normal.xyz;
  let bGain = params.bulgeStrength * 0.006;
  var push = vec3<f32>(0.0);
  for (var k = 0u; k < 6u; k = k + 1u) {
    let ni = bitcast<i32>(topology[i6 + k]);
    if (ni < 0) { continue; }
    let neighborIndex = u32(ni);
    let diff = particles[neighborIndex].compEnergy - myComp;
    if (diff > 0.04) {
      let delta = world - anchors[neighborIndex].world.xyz;
      let localDir = delta / max(length(delta), 1e-8);
      let amount = diff * bGain * (1.0 - stiff * 0.65);
      push += (normal * 0.42 + localDir * 0.58) * amount;
    }
  }
  particles[i].disp = vec4<f32>(particles[i].disp.xyz + push, 0.0);
}
`;
