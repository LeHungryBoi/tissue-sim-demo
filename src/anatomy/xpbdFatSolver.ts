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
  fasciaBiasScale = 0.55,
): void {
  const n = voxels.length;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);
  const pokeR = poke ? Math.max(0.02, poke.radius) : 0.08;
  const pokeRSq = pokeR * pokeR;

  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const fasciaBias = Math.max(0, (fv.fasciaStiffness ?? 0.30) - 0.30);
    const stiff = clamp(fv.stiffness + fasciaBias * fasciaBiasScale, 0, 0.96);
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

let _xpbdStiff = new Float32Array(0);
let _xpbdInvMass = new Float32Array(0);
let _xpbdJacobiW = new Float32Array(0);
let _xpbdWorldPos = new Float32Array(0);

export function solveXpbdFatConstraints(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  subDt: number,
  softScale: number,
  couplingStrength: number,
  solverIterations: number,
): void {
  const n = voxels.length;
  if (_xpbdStiff.length < n) {
    _xpbdStiff = new Float32Array(n);
    _xpbdInvMass = new Float32Array(n);
    _xpbdJacobiW = new Float32Array(n);
    _xpbdWorldPos = new Float32Array(n * 3);
  }
  const stiffArr = _xpbdStiff;
  const invMassArr = _xpbdInvMass;
  const jacobiWArr = _xpbdJacobiW;
  const worldPos = _xpbdWorldPos;

  const anchorWorldPos = sim.anchorWorldPos;
  const voxelDisp = sim.voxelDisp;
  const voxelVel = sim.voxelVel;
  const scratchDisp = sim.scratchDisp;
  const constraintCorrection = sim.constraintCorrection;
  const constraintEdges = sim.constraintEdges;
  const edgeRestLengths = sim.edgeRestLengths;
  const edgeLambda = sim.edgeLambda;
  const tetrahedra = sim.tetrahedra;
  const tetraRestVolumes = sim.tetraRestVolumes;
  const tetraLambda = sim.tetraLambda;
  const edgeAdjOffsets = sim.edgeAdjOffsets;
  const tetraAdjOffsets = sim.tetraAdjOffsets;

  const edgeCount = edgeRestLengths.length;
  const tetraCount = tetraRestVolumes.length;
  const invSubDtSq = 1 / (subDt * subDt);
  const denomCoupling = 0.03 + couplingStrength * couplingStrength * 2.1;
  const edgeComplianceAlpha = ((0.00065 * (0.75 + softScale * 0.25)) / denomCoupling) * invSubDtSq;
  const volumeComplianceAlpha = ((0.00065 * (0.85 + softScale * 0.15)) / denomCoupling) * invSubDtSq;
  const maxCorrSq = 0.007 * 0.007;

  edgeLambda.fill(0);
  tetraLambda.fill(0);
  for (let i = 0; i < n; i++) {
    const s = voxels[i].stiffness;
    stiffArr[i] = s;
    invMassArr[i] = 1 / (0.6 + s * 1.4);
    const deg =
      edgeAdjOffsets[i + 1] - edgeAdjOffsets[i] +
      (tetraAdjOffsets[i + 1] - tetraAdjOffsets[i]);
    const wDenom = deg * 0.45;
    jacobiWArr[i] = wDenom > 1.0 ? 1.0 / wDenom : 1.0;

    const i3 = i * 3;
    const dx = voxelDisp[i3];
    const dy = voxelDisp[i3 + 1];
    const dz = voxelDisp[i3 + 2];
    scratchDisp[i3] = dx;
    scratchDisp[i3 + 1] = dy;
    scratchDisp[i3 + 2] = dz;
    worldPos[i3] = anchorWorldPos[i3] + dx;
    worldPos[i3 + 1] = anchorWorldPos[i3 + 1] + dy;
    worldPos[i3 + 2] = anchorWorldPos[i3 + 2] + dz;
  }

  for (let iteration = 0; iteration < solverIterations; iteration++) {
    constraintCorrection.fill(0);

    for (let edge = 0; edge < edgeCount; edge++) {
      const e2 = edge * 2;
      const a = constraintEdges[e2];
      const b = constraintEdges[e2 + 1];
      const a3 = a * 3;
      const b3 = b * 3;
      const dx = worldPos[a3] - worldPos[b3];
      const dy = worldPos[a3 + 1] - worldPos[b3 + 1];
      const dz = worldPos[a3 + 2] - worldPos[b3 + 2];
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq < 1e-14) continue;
      const length = Math.sqrt(lenSq);
      const averageStiffness = (stiffArr[a] + stiffArr[b]) * 0.5;
      const inverseMassA = invMassArr[a];
      const inverseMassB = invMassArr[b];
      const alpha = edgeComplianceAlpha * (1.15 - averageStiffness * 0.65);
      const constraint = length - edgeRestLengths[edge];
      const prevLambda = edgeLambda[edge];
      const deltaLambda = (-constraint - alpha * prevLambda) / (inverseMassA + inverseMassB + alpha);
      edgeLambda[edge] = prevLambda + deltaLambda;
      const corrScale = deltaLambda / length;
      const cx = dx * corrScale;
      const cy = dy * corrScale;
      const cz = dz * corrScale;
      constraintCorrection[a3] += inverseMassA * cx;
      constraintCorrection[a3 + 1] += inverseMassA * cy;
      constraintCorrection[a3 + 2] += inverseMassA * cz;
      constraintCorrection[b3] -= inverseMassB * cx;
      constraintCorrection[b3 + 1] -= inverseMassB * cy;
      constraintCorrection[b3 + 2] -= inverseMassB * cz;
    }

    for (let tetra = 0; tetra < tetraCount; tetra++) {
      const restVolume = tetraRestVolumes[tetra];
      if (restVolume < 1e-10) continue;
      const t4 = tetra * 4;
      const i0 = tetrahedra[t4];
      const i1 = tetrahedra[t4 + 1];
      const i2 = tetrahedra[t4 + 2];
      const i3 = tetrahedra[t4 + 3];
      const o0 = i0 * 3;
      const o1 = i1 * 3;
      const o2 = i2 * 3;
      const o3 = i3 * 3;
      const x0 = worldPos[o0];
      const y0 = worldPos[o0 + 1];
      const z0 = worldPos[o0 + 2];
      const e10x = worldPos[o1] - x0;
      const e10y = worldPos[o1 + 1] - y0;
      const e10z = worldPos[o1 + 2] - z0;
      const e20x = worldPos[o2] - x0;
      const e20y = worldPos[o2 + 1] - y0;
      const e20z = worldPos[o2 + 2] - z0;
      const e30x = worldPos[o3] - x0;
      const e30y = worldPos[o3 + 1] - y0;
      const e30z = worldPos[o3 + 2] - z0;
      const cross23x = e20y * e30z - e20z * e30y;
      const cross23y = e20z * e30x - e20x * e30z;
      const cross23z = e20x * e30y - e20y * e30x;
      const sixVol = e10x * cross23x + e10y * cross23y + e10z * cross23z;
      if (sixVol <= 6e-10) continue;
      const invSixRest = 1 / (6 * restVolume);
      let constraint = sixVol * invSixRest - 1;
      if (constraint > 0.65) constraint = 0.65;
      else if (constraint < -0.65) constraint = -0.65;
      if (constraint > -2e-5 && constraint < 2e-5) continue;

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
      const w0 = invMassArr[i0];
      const w1 = invMassArr[i1];
      const w2 = invMassArr[i2];
      const w3 = invMassArr[i3];
      const denominator =
        w0 * (g0x * g0x + g0y * g0y + g0z * g0z) +
        w1 * (g1x * g1x + g1y * g1y + g1z * g1z) +
        w2 * (g2x * g2x + g2y * g2y + g2z * g2z) +
        w3 * (g3x * g3x + g3y * g3y + g3z * g3z);
      const stiffnessAverage = (stiffArr[i0] + stiffArr[i1] + stiffArr[i2] + stiffArr[i3]) * 0.25;
      const alpha = volumeComplianceAlpha * (1.0 - stiffnessAverage * 0.3);
      const prevLambda = tetraLambda[tetra];
      const deltaLambda = (-constraint - alpha * prevLambda) / (denominator + alpha);
      tetraLambda[tetra] = prevLambda + deltaLambda;
      const s0L = w0 * deltaLambda;
      const s1L = w1 * deltaLambda;
      const s2L = w2 * deltaLambda;
      const s3L = w3 * deltaLambda;
      constraintCorrection[o0] += s0L * g0x;
      constraintCorrection[o0 + 1] += s0L * g0y;
      constraintCorrection[o0 + 2] += s0L * g0z;
      constraintCorrection[o1] += s1L * g1x;
      constraintCorrection[o1 + 1] += s1L * g1y;
      constraintCorrection[o1 + 2] += s1L * g1z;
      constraintCorrection[o2] += s2L * g2x;
      constraintCorrection[o2 + 1] += s2L * g2y;
      constraintCorrection[o2 + 2] += s2L * g2z;
      constraintCorrection[o3] += s3L * g3x;
      constraintCorrection[o3 + 1] += s3L * g3y;
      constraintCorrection[o3 + 2] += s3L * g3z;
    }

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const jacobiWeight = jacobiWArr[i];
      let cx = constraintCorrection[i3] * jacobiWeight;
      let cy = constraintCorrection[i3 + 1] * jacobiWeight;
      let cz = constraintCorrection[i3 + 2] * jacobiWeight;
      const corrSq = cx * cx + cy * cy + cz * cz;
      if (corrSq > maxCorrSq) {
        const scale = 0.007 / Math.sqrt(corrSq);
        cx *= scale;
        cy *= scale;
        cz *= scale;
      }
      voxelDisp[i3] += cx;
      voxelDisp[i3 + 1] += cy;
      voxelDisp[i3 + 2] += cz;
      worldPos[i3] += cx;
      worldPos[i3 + 1] += cy;
      worldPos[i3 + 2] += cz;
    }
  }

  const invSubDtTransfer = (0.04 + couplingStrength * 0.12) / subDt;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    voxelVel[i3] += (voxelDisp[i3] - scratchDisp[i3]) * invSubDtTransfer;
    voxelVel[i3 + 1] += (voxelDisp[i3 + 1] - scratchDisp[i3 + 1]) * invSubDtTransfer;
    voxelVel[i3 + 2] += (voxelDisp[i3 + 2] - scratchDisp[i3 + 2]) * invSubDtTransfer;
  }
}
