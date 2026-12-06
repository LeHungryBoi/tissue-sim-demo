/*
 * Purpose: Legacy CPU fat substepping (neighbor-pressure bulge solver).
 * Inputs: LegacyFatSimBuffers, FatVoxel[], subDt, soft scale, and poke input.
 * Outputs: Mutated voxel positions/velocities in the legacy simulation buffers.
 * To change the current fat solver, edit xpbdFatSolver.ts; this file is legacy only.
 */
import { clamp } from './math';
import type { LegacyFatSimBuffers } from './legacySoftBody';
import { computeFatDampingRatio, type ActivePokeInput } from './pokeProbe';
import type { FatVoxel } from './types';

export function stepLegacyFatSubstep(
  sim: LegacyFatSimBuffers,
  voxels: FatVoxel[],
  subDt: number,
  softScale: number,
  dampRatioBase: number,
  couplingStrength: number,
  bulgeStrength: number,
  jScale: number,
  poke: ActivePokeInput | null,
): void {
  const n = voxels.length;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);
  const pokeR = poke ? Math.max(0.02, poke.radius) : 0.08;
  const pokeRSq = pokeR * pokeR;

  // 2a. Local viscoelastic force + external poke contact
  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const stiff = fv.stiffness;

    const compliance = (1.0 - stiff * 0.88) * jScale;
    const omega = (28.0 + stiff * 48.0) / Math.sqrt(0.55 + 0.45 * softScale);
    const omegaSq = omega * omega;
    const zeta = computeFatDampingRatio(dampRatioBase, stiff);
    const damping = 2.0 * zeta * omega;

    const thicknessNorm = Math.min(1.0, Math.max(0.0, (fv.muscleDist - 0.006) / 0.05));
    const depthGain = 0.16 + 0.92 * thicknessNorm;

    let fx = -sim.accelX[i] * compliance * depthGain * 1.45;
    let fy = -sim.accelY[i] * compliance * depthGain * 1.85;
    let fz = -sim.accelZ[i] * compliance * depthGain * 1.45;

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
          const kPoke = 4600.0 * (0.65 + 0.35 * softScale);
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

  // 2b. Interconnected neighbor push & pull + muscle-wall clamp
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const i6 = i * 6;
    const stiff = voxels[i].stiffness;
    const cWeight = couplingStrength * (1.0 - stiff * 0.58) * 0.16;

    let nCnt = 0;
    let sumDx = 0, sumDy = 0, sumDz = 0;
    let sumVx = 0, sumVy = 0, sumVz = 0;

    for (let k = 0; k < 6; k++) {
      const ni = sim.neighbors[i6 + k];
      if (ni < 0) continue;
      const n3 = ni * 3;
      sumDx += sim.scratchDisp[n3];
      sumDy += sim.scratchDisp[n3 + 1];
      sumDz += sim.scratchDisp[n3 + 2];
      sumVx += sim.scratchVel[n3];
      sumVy += sim.scratchVel[n3 + 1];
      sumVz += sim.scratchVel[n3 + 2];
      nCnt++;
    }

    let dx = sim.scratchDisp[i3];
    let dy = sim.scratchDisp[i3 + 1];
    let dz = sim.scratchDisp[i3 + 2];
    let vx = sim.scratchVel[i3];
    let vy = sim.scratchVel[i3 + 1];
    let vz = sim.scratchVel[i3 + 2];

    if (nCnt > 0 && cWeight > 0.001) {
      const invC = 1 / nCnt;
      dx += (sumDx * invC - dx) * cWeight;
      dy += (sumDy * invC - dy) * cWeight;
      dz += (sumDz * invC - dz) * cWeight;
      vx += (sumVx * invC - vx) * (cWeight * 0.08);
      vy += (sumVy * invC - vy) * (cWeight * 0.08);
      vz += (sumVz * invC - vz) * (cWeight * 0.08);
    }

    const wnx = sim.worldNormal[i3];
    const wny = sim.worldNormal[i3 + 1];
    const wnz = sim.worldNormal[i3 + 2];
    const nProj = dx * wnx + dy * wny + dz * wnz;
    const minProj = -Math.max(0.003, voxels[i].muscleDist * 0.72);

    if (nProj < minProj) {
      const corr = minProj - nProj;
      dx += corr * wnx;
      dy += corr * wny;
      dz += corr * wnz;

      const vn = vx * wnx + vy * wny + vz * wnz;
      if (vn < 0) {
        vx -= vn * wnx * 0.96;
        vy -= vn * wny * 0.96;
        vz -= vn * wnz * 0.96;
      }
    }

    sim.compEnergy[i] =
      nProj < 0 ? clamp(-nProj / Math.max(0.014, voxels[i].muscleDist), 0, 1.25) : 0;

    sim.voxelDisp[i3] = dx;
    sim.voxelDisp[i3 + 1] = dy;
    sim.voxelDisp[i3 + 2] = dz;
    sim.voxelVel[i3] = vx;
    sim.voxelVel[i3 + 1] = vy;
    sim.voxelVel[i3 + 2] = vz;
  }

  // 2d. Incompressible lateral bulge
  if (bulgeStrength > 0.01) {
    const bGain = bulgeStrength * 0.009;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i6 = i * 6;
      const myComp = sim.compEnergy[i];
      const stiff = voxels[i].stiffness;
      if (stiff > 0.92) continue;

      let pushX = 0, pushY = 0, pushZ = 0;
      for (let k = 0; k < 6; k++) {
        const ni = sim.neighbors[i6 + k];
        if (ni < 0) continue;
        const nComp = sim.compEnergy[ni];
        const diff = nComp - myComp;
        if (diff > 0.04) {
          const n3 = ni * 3;
          let lx = sim.anchorWorldPos[i3] - sim.anchorWorldPos[n3];
          let ly = sim.anchorWorldPos[i3 + 1] - sim.anchorWorldPos[n3 + 1];
          let lz = sim.anchorWorldPos[i3 + 2] - sim.anchorWorldPos[n3 + 2];
          const lLen = Math.hypot(lx, ly, lz) || 1;
          lx /= lLen;
          ly /= lLen;
          lz /= lLen;
          const amt = diff * bGain * (1 - stiff * 0.65);
          pushX += (sim.worldNormal[i3] * 0.72 + lx * 0.28) * amt;
          pushY += (sim.worldNormal[i3 + 1] * 0.72 + ly * 0.28) * amt;
          pushZ += (sim.worldNormal[i3 + 2] * 0.72 + lz * 0.28) * amt;
        }
      }
      sim.voxelDisp[i3] += pushX;
      sim.voxelDisp[i3 + 1] += pushY;
      sim.voxelDisp[i3 + 2] += pushZ;
    }
  }
}
