/*
 * Purpose: XPBD fat solver internals: viscoelastic integration and constraint projection.
 * Inputs: FatSimBuffers, MuscleSimBuffers, FatVoxel[], subDt, physics scales, poke input.
 * Outputs: Mutated voxel positions/velocities in the fat simulation buffers.
 * To change buffer layout or frame order, edit softBody.ts; not this solver file.
 */
import { clamp } from './math';
import type { MuscleSimBuffers } from './musclePhysics';
import { computeFatDampingRatio, type ActivePokeInput } from './pokeProbe';
import type { FatSimBuffers } from './softBody';
import type { FatVoxel } from './types';

export function integrateViscoelasticVoxels(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  subDt: number,
  softScale: number,
  dampRatioBase: number,
  couplingStrength: number,
  jScale: number,
  running: boolean,
  poke: ActivePokeInput | null,
  muscleSim: MuscleSimBuffers | null,
): void {
  const n = voxels.length;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);
  const pokeR = poke ? Math.max(0.02, poke.radius) : 0.08;
  const pokeRSq = pokeR * pokeR;

  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const fasciaBias = Math.max(0, (fv.fasciaStiffness ?? 0.30) - 0.30);
    const stiff = clamp(fv.stiffness + fasciaBias * 0.28, 0, 0.96);
    const compliance = (1.0 - stiff * 0.88) * jScale;
    const thicknessNorm = Math.min(1.0, Math.max(0.0, (fv.muscleDist - 0.004) / 0.11));
    // Thick subcutaneous fat relies on XPBD volume/stretch + skin tension rather than rigid bone anchors
    const thicknessAnchorScale = 1.0 - 0.42 * thicknessNorm;
    const omega =
      ((28.0 + stiff * 48.0) / Math.sqrt(0.55 + 0.45 * softScale)) *
      (1.0 - 0.22 * couplingStrength) *
      thicknessAnchorScale;
    const omegaSq = omega * omega;
    const zeta = computeFatDampingRatio(dampRatioBase, stiff) * (running ? 0.62 : 1.0);
    const damping = 2.0 * zeta * omega;
    const depthGain = 0.18 + 1.45 * thicknessNorm;
    const skinPullGain = omegaSq * (0.65 + 0.95 * couplingStrength) * (1.0 - stiff * 0.68);
    let fx = -sim.accelX[i] * compliance * depthGain * 1.65 + sim.skinPullForce[i3] * skinPullGain;
    let fy = -sim.accelY[i] * compliance * depthGain * 2.15 + sim.skinPullForce[i3 + 1] * skinPullGain;
    let fz = -sim.accelZ[i] * compliance * depthGain * 1.65 + sim.skinPullForce[i3 + 2] * skinPullGain;

    let dx = sim.voxelDisp[i3];
    let dy = sim.voxelDisp[i3 + 1];
    let dz = sim.voxelDisp[i3 + 2];
    let vx = sim.voxelVel[i3];
    let vy = sim.voxelVel[i3 + 1];
    let vz = sim.voxelVel[i3 + 2];

    if (pokeActive && poke) {
      const px = sim.anchorWorldPos[i3] - poke.worldPos[0];
      const py = sim.anchorWorldPos[i3 + 1] - poke.worldPos[1];
      const pz = sim.anchorWorldPos[i3 + 2] - poke.worldPos[2];
      const dSq = px * px + py * py + pz * pz;
      if (dSq < pokeRSq) {
        const t = Math.sqrt(dSq) / pokeR;
        const falloff = 0.5 * (1 + Math.cos(Math.PI * t));
        const targetIndent = poke.depth * falloff * (1.0 - stiff * 0.72);
        const curProj = dx * poke.dir[0] + dy * poke.dir[1] + dz * poke.dir[2];
        const gap = targetIndent - curProj;
        if (gap > 0) {
          const kPoke = 11500.0 * (0.65 + 0.35 * softScale);
          fx += poke.dir[0] * gap * kPoke;
          fy += poke.dir[1] * gap * kPoke;
          fz += poke.dir[2] * gap * kPoke;
        }
      }
    }

    const denom = 1.0 + damping * subDt + omegaSq * subDt * subDt;
    vx = (vx + (fx - omegaSq * dx) * subDt) / denom;
    vy = (vy + (fy - omegaSq * dy) * subDt) / denom;
    vz = (vz + (fz - omegaSq * dz) * subDt) / denom;
    dx += vx * subDt;
    dy += vy * subDt;
    dz += vz * subDt;

    sim.scratchDisp[i3] = dx;
    sim.scratchDisp[i3 + 1] = dy;
    sim.scratchDisp[i3 + 2] = dz;
    sim.scratchVel[i3] = vx;
    sim.scratchVel[i3 + 1] = vy;
    sim.scratchVel[i3 + 2] = vz;
  }

  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let dx = sim.scratchDisp[i3];
    let dy = sim.scratchDisp[i3 + 1];
    let dz = sim.scratchDisp[i3 + 2];
    let vx = sim.scratchVel[i3];
    let vy = sim.scratchVel[i3 + 1];
    let vz = sim.scratchVel[i3 + 2];
    const nx = sim.worldNormal[i3];
    const ny = sim.worldNormal[i3 + 1];
    const nz = sim.worldNormal[i3 + 2];
    const normalOffset = dx * nx + dy * ny + dz * nz;
    const fv = voxels[i];
    const mIdx = fv.nearestMuscleIndex ?? -1;
    const mPokeAllowance =
      muscleSim && mIdx >= 0 && mIdx < muscleSim.muscleCount
        ? (muscleSim.pokeIndent[mIdx] ?? 0) * 0.55 * (fv.muscleInfluence ?? 0)
        : 0;
    const floorClear = Math.min(fv.muscleDist, (fv.boneDist ?? fv.muscleDist) + 0.012);
    const minOffset = -Math.max(0.003, floorClear * 0.72 + mPokeAllowance);
    if (normalOffset < minOffset) {
      const correction = minOffset - normalOffset;
      dx += correction * nx;
      dy += correction * ny;
      dz += correction * nz;
      const normalVelocity = vx * nx + vy * ny + vz * nz;
      if (normalVelocity < 0) {
        vx -= normalVelocity * nx * 0.96;
        vy -= normalVelocity * ny * 0.96;
        vz -= normalVelocity * nz * 0.96;
      }
    }
    sim.voxelDisp[i3] = dx;
    sim.voxelDisp[i3 + 1] = dy;
    sim.voxelDisp[i3 + 2] = dz;
    sim.voxelVel[i3] = vx;
    sim.voxelVel[i3 + 1] = vy;
    sim.voxelVel[i3 + 2] = vz;
  }
}

export function solveXpbdFatConstraints(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  subDt: number,
  softScale: number,
  couplingStrength: number,
  solverIterations: number,
): void {
  const n = voxels.length;
  const invSubDtSq = 1 / (subDt * subDt);
  sim.edgeLambda.fill(0);
  sim.tetraLambda.fill(0);
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    sim.scratchDisp[i3] = sim.voxelDisp[i3];
    sim.scratchDisp[i3 + 1] = sim.voxelDisp[i3 + 1];
    sim.scratchDisp[i3 + 2] = sim.voxelDisp[i3 + 2];
  }

  for (let iteration = 0; iteration < solverIterations; iteration++) {
    sim.constraintCorrection.fill(0);
    const edgeComplianceScale =
      (0.00065 * (0.75 + softScale * 0.25)) /
      (0.03 + couplingStrength * couplingStrength * 2.1);
    const volumeComplianceScale =
      (0.00065 * (0.85 + softScale * 0.15)) /
      (0.03 + couplingStrength * couplingStrength * 2.1);

    for (let edge = 0; edge < sim.edgeRestLengths.length; edge++) {
      const a = sim.constraintEdges[edge * 2];
      const b = sim.constraintEdges[edge * 2 + 1];
      const a3 = a * 3, b3 = b * 3;
      const dx = sim.anchorWorldPos[a3] + sim.voxelDisp[a3] - sim.anchorWorldPos[b3] - sim.voxelDisp[b3];
      const dy = sim.anchorWorldPos[a3 + 1] + sim.voxelDisp[a3 + 1] - sim.anchorWorldPos[b3 + 1] - sim.voxelDisp[b3 + 1];
      const dz = sim.anchorWorldPos[a3 + 2] + sim.voxelDisp[a3 + 2] - sim.anchorWorldPos[b3 + 2] - sim.voxelDisp[b3 + 2];
      const length = Math.hypot(dx, dy, dz);
      if (length < 1e-7) continue;
      const stiffnessA = voxels[a].stiffness, stiffnessB = voxels[b].stiffness;
      const averageStiffness = (stiffnessA + stiffnessB) * 0.5;
      const inverseMassA = 1 / (0.6 + stiffnessA * 1.4);
      const inverseMassB = 1 / (0.6 + stiffnessB * 1.4);
      const compliance = edgeComplianceScale * (1.15 - averageStiffness * 0.65);
      const alpha = compliance * invSubDtSq;
      const constraint = length - sim.edgeRestLengths[edge];
      const deltaLambda = (-constraint - alpha * sim.edgeLambda[edge]) / (inverseMassA + inverseMassB + alpha);
      sim.edgeLambda[edge] += deltaLambda;
      const corrScale = deltaLambda / length;
      const cx = dx * corrScale;
      const cy = dy * corrScale;
      const cz = dz * corrScale;
      sim.constraintCorrection[a3] += inverseMassA * cx;
      sim.constraintCorrection[a3 + 1] += inverseMassA * cy;
      sim.constraintCorrection[a3 + 2] += inverseMassA * cz;
      sim.constraintCorrection[b3] -= inverseMassB * cx;
      sim.constraintCorrection[b3 + 1] -= inverseMassB * cy;
      sim.constraintCorrection[b3 + 2] -= inverseMassB * cz;
    }

    for (let tetra = 0; tetra < sim.tetraRestVolumes.length; tetra++) {
      const t4 = tetra * 4;
      const i0 = sim.tetrahedra[t4], i1 = sim.tetrahedra[t4 + 1];
      const i2 = sim.tetrahedra[t4 + 2], i3 = sim.tetrahedra[t4 + 3];
      const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3, o3 = i3 * 3;
      const x0 = sim.anchorWorldPos[o0] + sim.voxelDisp[o0];
      const y0 = sim.anchorWorldPos[o0 + 1] + sim.voxelDisp[o0 + 1];
      const z0 = sim.anchorWorldPos[o0 + 2] + sim.voxelDisp[o0 + 2];
      const e10x = sim.anchorWorldPos[o1] + sim.voxelDisp[o1] - x0;
      const e10y = sim.anchorWorldPos[o1 + 1] + sim.voxelDisp[o1 + 1] - y0;
      const e10z = sim.anchorWorldPos[o1 + 2] + sim.voxelDisp[o1 + 2] - z0;
      const e20x = sim.anchorWorldPos[o2] + sim.voxelDisp[o2] - x0;
      const e20y = sim.anchorWorldPos[o2 + 1] + sim.voxelDisp[o2 + 1] - y0;
      const e20z = sim.anchorWorldPos[o2 + 2] + sim.voxelDisp[o2 + 2] - z0;
      const e30x = sim.anchorWorldPos[o3] + sim.voxelDisp[o3] - x0;
      const e30y = sim.anchorWorldPos[o3 + 1] + sim.voxelDisp[o3 + 1] - y0;
      const e30z = sim.anchorWorldPos[o3 + 2] + sim.voxelDisp[o3 + 2] - z0;
      const cross23x = e20y * e30z - e20z * e30y;
      const cross23y = e20z * e30x - e20x * e30z;
      const cross23z = e20x * e30y - e20y * e30x;
      const currentVolume = (e10x * cross23x + e10y * cross23y + e10z * cross23z) / 6;
      const restVolume = sim.tetraRestVolumes[tetra];
      if (restVolume < 1e-10 || currentVolume <= 1e-10) continue;
      const constraint = clamp(currentVolume / restVolume - 1, -0.65, 0.65);
      if (Math.abs(constraint) < 2e-5) continue;
      const invSixRest = 1 / (6 * restVolume);
      const g1x = cross23x * invSixRest;
      const g1y = cross23y * invSixRest;
      const g1z = cross23z * invSixRest;
      const g2x = (e30y * e10z - e30z * e10y) * invSixRest;
      const g2y = (e30z * e10x - e30x * e10z) * invSixRest;
      const g2z = (e30x * e10y - e30y * e10x) * invSixRest;
      const g3x = (e10y * e20z - e10z * e20y) * invSixRest;
      const g3y = (e10z * e20x - e10x * e20z) * invSixRest;
      const g3z = (e10x * e20y - e10y * e20x) * invSixRest;
      const g0x = -(g1x + g2x + g3x);
      const g0y = -(g1y + g2y + g3y);
      const g0z = -(g1z + g2z + g3z);
      const s0 = voxels[i0].stiffness, s1 = voxels[i1].stiffness;
      const s2 = voxels[i2].stiffness, s3 = voxels[i3].stiffness;
      const w0 = 1 / (0.6 + s0 * 1.4);
      const w1 = 1 / (0.6 + s1 * 1.4);
      const w2 = 1 / (0.6 + s2 * 1.4);
      const w3 = 1 / (0.6 + s3 * 1.4);
      const denominator =
        w0 * (g0x * g0x + g0y * g0y + g0z * g0z) +
        w1 * (g1x * g1x + g1y * g1y + g1z * g1z) +
        w2 * (g2x * g2x + g2y * g2y + g2z * g2z) +
        w3 * (g3x * g3x + g3y * g3y + g3z * g3z);
      const stiffnessAverage = (s0 + s1 + s2 + s3) * 0.25;
      const volumeCompliance = volumeComplianceScale * (1.0 - stiffnessAverage * 0.3);
      const alpha = volumeCompliance * invSubDtSq;
      const deltaLambda = (-constraint - alpha * sim.tetraLambda[tetra]) / (denominator + alpha);
      sim.tetraLambda[tetra] += deltaLambda;
      const s0L = w0 * deltaLambda, s1L = w1 * deltaLambda, s2L = w2 * deltaLambda, s3L = w3 * deltaLambda;
      sim.constraintCorrection[o0] += s0L * g0x;
      sim.constraintCorrection[o0 + 1] += s0L * g0y;
      sim.constraintCorrection[o0 + 2] += s0L * g0z;
      sim.constraintCorrection[o1] += s1L * g1x;
      sim.constraintCorrection[o1 + 1] += s1L * g1y;
      sim.constraintCorrection[o1 + 2] += s1L * g1z;
      sim.constraintCorrection[o2] += s2L * g2x;
      sim.constraintCorrection[o2 + 1] += s2L * g2y;
      sim.constraintCorrection[o2 + 2] += s2L * g2z;
      sim.constraintCorrection[o3] += s3L * g3x;
      sim.constraintCorrection[o3 + 1] += s3L * g3y;
      sim.constraintCorrection[o3 + 2] += s3L * g3z;
    }

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const deg =
        sim.edgeAdjOffsets[i + 1] - sim.edgeAdjOffsets[i] +
        (sim.tetraAdjOffsets[i + 1] - sim.tetraAdjOffsets[i]);
      const jacobiWeight = 1.0 / Math.max(1.0, deg * 0.45);
      let cx = sim.constraintCorrection[i3] * jacobiWeight;
      let cy = sim.constraintCorrection[i3 + 1] * jacobiWeight;
      let cz = sim.constraintCorrection[i3 + 2] * jacobiWeight;
      const correctionLength = Math.hypot(cx, cy, cz);
      if (correctionLength > 0.007) {
        const scale = 0.007 / correctionLength;
        cx *= scale;
        cy *= scale;
        cz *= scale;
      }
      sim.voxelDisp[i3] += cx;
      sim.voxelDisp[i3 + 1] += cy;
      sim.voxelDisp[i3 + 2] += cz;
    }
  }

  const velTransfer = 0.04 + couplingStrength * 0.12;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const correctionX = sim.voxelDisp[i3] - sim.scratchDisp[i3];
    const correctionY = sim.voxelDisp[i3 + 1] - sim.scratchDisp[i3 + 1];
    const correctionZ = sim.voxelDisp[i3 + 2] - sim.scratchDisp[i3 + 2];
    sim.voxelVel[i3] += (correctionX / subDt) * velTransfer;
    sim.voxelVel[i3 + 1] += (correctionY / subDt) * velTransfer;
    sim.voxelVel[i3 + 2] += (correctionZ / subDt) * velTransfer;
  }
}
