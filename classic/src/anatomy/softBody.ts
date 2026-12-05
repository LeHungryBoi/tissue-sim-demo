import { clamp } from './math';
import { computeVertexNormalsFast } from './surfaceNets';
import type {
  FatPhysicsSettings,
  FatVoxel,
  PokePreset,
  SkeletonBone,
  UnifiedSkinMeshData,
  Vec3,
} from './types';

export const DEFAULT_FAT_PHYSICS: FatPhysicsSettings = {
  softness: 1.9,
  damping: 0.2,
  coupling: 0.35,
  bulge: 0.75,
};

export interface ActivePokeInput {
  active: boolean;
  /** World-space contact center on skin surface */
  worldPos: Vec3;
  /** Unit vector pointing inward into the body */
  dir: Vec3;
  /** World-space center of the visible 3D poke probe tip */
  probePos: Vec3;
  /** Influence radius in meters */
  radius: number;
  /** Target indentation depth in meters */
  depth: number;
}

export interface FatSimBuffers {
  voxelCount: number;
  /** Per-voxel viscoelastic displacement in world space (3 * N) */
  voxelDisp: Float32Array;
  /** Per-voxel viscoelastic velocity in world space (3 * N) */
  voxelVel: Float32Array;
  /** Per-voxel animated world position including displacement (3 * N) */
  voxelWorldPos: Float32Array;
  /** Previous frame animated anchor position per voxel (3 * N) */
  prevAnchorPos: Float32Array;
  /** Previous frame animated anchor velocity per voxel (3 * N) */
  prevAnchorVel: Float32Array;
  /** 6-connected lattice neighbor indices per voxel (6 * N), -1 if boundary */
  neighbors: Int32Array;
  /** Normalized compression ratio from muscle contact and local volume strain (N) */
  compEnergy: Float32Array;
  /** Scratch buffer for neighbor coupling pass (3 * N) */
  scratchDisp: Float32Array;
  /** Scratch buffer for neighbor velocity coupling (3 * N) */
  scratchVel: Float32Array;
  /** Reused acceleration arrays; no per-frame allocation */
  accelX: Float32Array;
  accelY: Float32Array;
  accelZ: Float32Array;
  /** Animated world anchor cache per voxel (3 * N) */
  anchorWorldPos: Float32Array;
  /** Animated outward muscle normal cache per voxel (3 * N) */
  worldNormal: Float32Array;
  hasPrevFrame: boolean;
}

const NEIGHBOR_OFFSETS: readonly [number, number, number][] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

export function createFatSimBuffers(
  voxelsOrCount: FatVoxel[] | number,
  _boneCount = 17,
): FatSimBuffers {
  const voxels = Array.isArray(voxelsOrCount) ? voxelsOrCount : null;
  const voxelCount = voxels ? voxels.length : (voxelsOrCount as number);
  const neighbors = new Int32Array(voxelCount * 6).fill(-1);

  if (voxels && voxels.length > 0) {
    const map = new Map<string, number>();
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      map.set(`${v.ix},${v.iy},${v.iz}`, i);
    }
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      const i6 = i * 6;
      for (let k = 0; k < 6; k++) {
        const [ox, oy, oz] = NEIGHBOR_OFFSETS[k];
        const ni = map.get(`${v.ix + ox},${v.iy + oy},${v.iz + oz}`);
        neighbors[i6 + k] = ni !== undefined ? ni : -1;
      }
    }
  }

  const voxelWorldPos = new Float32Array(voxelCount * 3);
  if (voxels) {
    for (let i = 0; i < voxels.length; i++) {
      voxelWorldPos[i * 3] = voxels[i].x;
      voxelWorldPos[i * 3 + 1] = voxels[i].y;
      voxelWorldPos[i * 3 + 2] = voxels[i].z;
    }
  }

  return {
    voxelCount,
    voxelDisp: new Float32Array(voxelCount * 3),
    voxelVel: new Float32Array(voxelCount * 3),
    voxelWorldPos,
    prevAnchorPos: new Float32Array(voxelCount * 3),
    prevAnchorVel: new Float32Array(voxelCount * 3),
    neighbors,
    compEnergy: new Float32Array(voxelCount),
    scratchDisp: new Float32Array(voxelCount * 3),
    scratchVel: new Float32Array(voxelCount * 3),
    accelX: new Float32Array(voxelCount),
    accelY: new Float32Array(voxelCount),
    accelZ: new Float32Array(voxelCount),
    anchorWorldPos: new Float32Array(voxelCount * 3),
    worldNormal: new Float32Array(voxelCount * 3),
    hasPrevFrame: false,
  };
}

export function resetFatSimBuffers(sim: FatSimBuffers): void {
  sim.voxelDisp.fill(0);
  sim.voxelVel.fill(0);
  sim.prevAnchorVel.fill(0);
  sim.accelX.fill(0);
  sim.accelY.fill(0);
  sim.accelZ.fill(0);
  sim.compEnergy.fill(0);
  sim.hasPrevFrame = false;
}

/**
 * Computes an animated cycle poke target attached to the driving anatomical bone,
 * so pokes work both while standing still and during the full running motion.
 */
export function computeCyclePoke(
  preset: PokePreset,
  phase: number,
  force: number,
  bones: SkeletonBone[],
  boneSkinMatrices: Float32Array,
  bodyFat: number,
): ActivePokeInput | null {
  if (preset === 'none') return null;
  const f = clamp(bodyFat, 0, 1);

  let boneId = 'b_lumbar';
  let restPos: Vec3 = [0, 1.055, 0.105 + 0.118 * f];
  let restDir: Vec3 = [0, -0.05, -1];
  let radius = 0.082;

  if (preset === 'belly') {
    boneId = 'b_lumbar';
    restPos = [0.0, 1.055, 0.105 + 0.118 * f];
    restDir = [0, -0.06, -1];
    radius = 0.088;
  } else if (preset === 'chest') {
    boneId = 'b_sternum';
    restPos = [0.072, 1.245, 0.125 + 0.072 * f];
    restDir = [-0.14, -0.04, -1];
    radius = 0.074;
  } else if (preset === 'glute') {
    boneId = 'b_pelvisL';
    restPos = [0.095, 0.90, -(0.135 + 0.092 * f)];
    restDir = [-0.08, 0.04, 1];
    radius = 0.084;
  } else if (preset === 'thigh') {
    boneId = 'b_thighL';
    restPos = [0.185 + 0.042 * f, 0.69, 0.02];
    restDir = [-0.95, 0, -0.18];
    radius = 0.074;
  }

  const dLen = Math.hypot(restDir[0], restDir[1], restDir[2]) || 1;
  restDir = [restDir[0] / dLen, restDir[1] / dLen, restDir[2] / dLen];

  let bIdx = bones.findIndex((b) => b.id === boneId);
  if (bIdx < 0) bIdx = 0;
  const mOff = bIdx * 16;

  const wx =
    boneSkinMatrices[mOff + 0] * restPos[0] +
    boneSkinMatrices[mOff + 4] * restPos[1] +
    boneSkinMatrices[mOff + 8] * restPos[2] +
    boneSkinMatrices[mOff + 12];
  const wy =
    boneSkinMatrices[mOff + 1] * restPos[0] +
    boneSkinMatrices[mOff + 5] * restPos[1] +
    boneSkinMatrices[mOff + 9] * restPos[2] +
    boneSkinMatrices[mOff + 13];
  const wz =
    boneSkinMatrices[mOff + 2] * restPos[0] +
    boneSkinMatrices[mOff + 6] * restPos[1] +
    boneSkinMatrices[mOff + 10] * restPos[2] +
    boneSkinMatrices[mOff + 14];

  let dx =
    boneSkinMatrices[mOff + 0] * restDir[0] +
    boneSkinMatrices[mOff + 4] * restDir[1] +
    boneSkinMatrices[mOff + 8] * restDir[2];
  let dy =
    boneSkinMatrices[mOff + 1] * restDir[0] +
    boneSkinMatrices[mOff + 5] * restDir[1] +
    boneSkinMatrices[mOff + 9] * restDir[2];
  let dz =
    boneSkinMatrices[mOff + 2] * restDir[0] +
    boneSkinMatrices[mOff + 6] * restDir[1] +
    boneSkinMatrices[mOff + 10] * restDir[2];
  const wLen = Math.hypot(dx, dy, dz) || 1;
  dx /= wLen;
  dy /= wLen;
  dz /= wLen;

  // Crisp press-and-release pulse so viscoelastic squish & fast recovery read cleanly in real time
  const rawSin = Math.sin(phase);
  const pulse = rawSin > 0 ? Math.pow(rawSin, 1.15) : 0;
  const depth = clamp(force, 0.015, 0.095) * pulse;
  const probeOffset = depth - 0.022 * (1 - pulse);

  return {
    active: pulse > 0.01,
    worldPos: [wx, wy, wz],
    dir: [dx, dy, dz],
    probePos: [wx + dx * probeOffset, wy + dy * probeOffset, wz + dz * probeOffset],
    radius,
    depth,
  };
}

/**
 * Biomechanical Bone -> Muscle -> Fat viscoelastic soft-body simulation:
 * 1. Nearest muscle/bone chain drives each voxel's animated anchor & outward muscle normal.
 * 2. Heavily damped viscoelastic tissue response eliminates unrealistic spring "boing-yoing" bounce.
 * 3. 6-neighbor push/pull coupling propagates pokes and jiggle smoothly across neighboring fat.
 * 4. Hard muscle-wall contact prevents fat from collapsing through underlying muscle; compressed
 *    fat bulges laterally/outward into adjacent fat voxels.
 *
 * Returns max displacement magnitude so callers know if tissue is still settling.
 */
export function stepFatSimulation(
  sim: FatSimBuffers,
  voxels: FatVoxel[],
  boneSkinMatrices: Float32Array,
  _boneCenters: Float32Array,
  dtRaw: number,
  jiggleScale: number,
  running: boolean,
  fatPhysics: FatPhysicsSettings = DEFAULT_FAT_PHYSICS,
  poke: ActivePokeInput | null = null,
): number {
  const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
  const n = voxels.length;
  if (n === 0) return 0;

  const invDt = 1 / dt;
  const subSteps = 4;
  const subDt = dt / subSteps;
  const softScale = clamp(fatPhysics.softness, 0.2, 2.0);
  const dampRatioBase = clamp(fatPhysics.damping, 0.05, 1.6);
  const couplingStrength = clamp(fatPhysics.coupling, 0, 1);
  const bulgeStrength = clamp(fatPhysics.bulge, 0, 1);
  const jScale = Math.max(0.1, jiggleScale) * softScale;
  const firstFrame = !sim.hasPrevFrame;

  const accelX = sim.accelX;
  const accelY = sim.accelY;
  const accelZ = sim.accelZ;
  accelX.fill(0);
  accelY.fill(0);
  accelZ.fill(0);

  // Stage 1: Bone -> Muscle -> Fat anchor positions, rotated muscle normals & inertial forces
  for (let i = 0; i < n; i++) {
    const fv = voxels[i];
    const i3 = i * 3;
    const b1Off = fv.boneIndex * 16;
    const b2Off = fv.secondaryBoneIndex * 16;
    const w1 = fv.primaryBoneWeight;
    const w2 = 1.0 - w1;

    const rx = fv.x;
    const ry = fv.y;
    const rz = fv.z;

    const x1 =
      boneSkinMatrices[b1Off + 0] * rx +
      boneSkinMatrices[b1Off + 4] * ry +
      boneSkinMatrices[b1Off + 8] * rz +
      boneSkinMatrices[b1Off + 12];
    const y1 =
      boneSkinMatrices[b1Off + 1] * rx +
      boneSkinMatrices[b1Off + 5] * ry +
      boneSkinMatrices[b1Off + 9] * rz +
      boneSkinMatrices[b1Off + 13];
    const z1 =
      boneSkinMatrices[b1Off + 2] * rx +
      boneSkinMatrices[b1Off + 6] * ry +
      boneSkinMatrices[b1Off + 10] * rz +
      boneSkinMatrices[b1Off + 14];

    let bx = x1;
    let by = y1;
    let bz = z1;
    if (w2 > 0.001 && fv.secondaryBoneIndex !== fv.boneIndex) {
      const x2 =
        boneSkinMatrices[b2Off + 0] * rx +
        boneSkinMatrices[b2Off + 4] * ry +
        boneSkinMatrices[b2Off + 8] * rz +
        boneSkinMatrices[b2Off + 12];
      const y2 =
        boneSkinMatrices[b2Off + 1] * rx +
        boneSkinMatrices[b2Off + 5] * ry +
        boneSkinMatrices[b2Off + 9] * rz +
        boneSkinMatrices[b2Off + 13];
      const z2 =
        boneSkinMatrices[b2Off + 2] * rx +
        boneSkinMatrices[b2Off + 6] * ry +
        boneSkinMatrices[b2Off + 10] * rz +
        boneSkinMatrices[b2Off + 14];
      bx = x1 * w1 + x2 * w2;
      by = y1 * w1 + y2 * w2;
      bz = z1 * w1 + z2 * w2;
    }

    sim.anchorWorldPos[i3] = bx;
    sim.anchorWorldPos[i3 + 1] = by;
    sim.anchorWorldPos[i3 + 2] = bz;

    // Rotate outward muscle normal into animated pose space
    const mnx = fv.muscleNormal[0];
    const mny = fv.muscleNormal[1];
    const mnz = fv.muscleNormal[2];
    let wnx =
      boneSkinMatrices[b1Off + 0] * mnx +
      boneSkinMatrices[b1Off + 4] * mny +
      boneSkinMatrices[b1Off + 8] * mnz;
    let wny =
      boneSkinMatrices[b1Off + 1] * mnx +
      boneSkinMatrices[b1Off + 5] * mny +
      boneSkinMatrices[b1Off + 9] * mnz;
    let wnz =
      boneSkinMatrices[b1Off + 2] * mnx +
      boneSkinMatrices[b1Off + 6] * mny +
      boneSkinMatrices[b1Off + 10] * mnz;
    const nLen = Math.hypot(wnx, wny, wnz) || 1;
    sim.worldNormal[i3] = wnx / nLen;
    sim.worldNormal[i3 + 1] = wny / nLen;
    sim.worldNormal[i3 + 2] = wnz / nLen;

    if (firstFrame || !running) {
      sim.prevAnchorPos[i3] = bx;
      sim.prevAnchorPos[i3 + 1] = by;
      sim.prevAnchorPos[i3 + 2] = bz;
      sim.prevAnchorVel[i3] = 0;
      sim.prevAnchorVel[i3 + 1] = 0;
      sim.prevAnchorVel[i3 + 2] = 0;
    } else {
      const avx = (bx - sim.prevAnchorPos[i3]) * invDt;
      const avy = (by - sim.prevAnchorPos[i3 + 1]) * invDt;
      const avz = (bz - sim.prevAnchorPos[i3 + 2]) * invDt;

      // A time-based velocity filter avoids frame-rate-dependent spikes at normal/fast run speeds.
      const velocityAlpha = 1.0 - Math.exp(-dt / 0.035);
      const svx = sim.prevAnchorVel[i3] * (1.0 - velocityAlpha) + avx * velocityAlpha;
      const svy = sim.prevAnchorVel[i3 + 1] * (1.0 - velocityAlpha) + avy * velocityAlpha;
      const svz = sim.prevAnchorVel[i3 + 2] * (1.0 - velocityAlpha) + avz * velocityAlpha;

      // Soft saturation limits high-speed inertial impulses without muting slow, deliberate motion.
      const rawAx = (svx - sim.prevAnchorVel[i3]) * invDt;
      const rawAy = (svy - sim.prevAnchorVel[i3 + 1]) * invDt;
      const rawAz = (svz - sim.prevAnchorVel[i3 + 2]) * invDt;
      accelX[i] = (rawAx * 58) / Math.hypot(58, rawAx);
      accelY[i] = (rawAy * 72) / Math.hypot(72, rawAy);
      accelZ[i] = (rawAz * 58) / Math.hypot(58, rawAz);

      sim.prevAnchorPos[i3] = bx;
      sim.prevAnchorPos[i3 + 1] = by;
      sim.prevAnchorPos[i3 + 2] = bz;
      sim.prevAnchorVel[i3] = svx;
      sim.prevAnchorVel[i3 + 1] = svy;
      sim.prevAnchorVel[i3 + 2] = svz;
    }
  }

  // Stage 2: Sub-stepped viscoelastic tissue integration + neighbor push/pull + muscle-wall squish
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.0005);
  const pokeR = poke ? Math.max(0.02, poke.radius) : 0.08;
  const pokeRSq = pokeR * pokeR;

  for (let s = 0; s < subSteps; s++) {
    // 2a. Local viscoelastic force + external poke contact
    for (let i = 0; i < n; i++) {
      const fv = voxels[i];
      const i3 = i * 3;
      const stiff = fv.stiffness;

      const compliance = (1.0 - stiff * 0.88) * jScale;
      // Realistic human adipose + fascia frequency (~36-76 rad/s) so tissue snaps crisply rather than oozing in slow motion
      const omega = (28.0 + stiff * 48.0) / Math.sqrt(0.55 + 0.45 * softScale);
      const omegaSq = omega * omega;
      // Critically damped / crisp viscoelastic recovery (fast snap-back, zero spring oscillation)
      const zeta = dampRatioBase * (0.86 + stiff * 0.48);
      const damping = 2.0 * zeta * omega;

      const thicknessNorm = Math.min(1.0, Math.max(0.0, (fv.muscleDist - 0.006) / 0.05));
      const depthGain = 0.16 + 0.92 * thicknessNorm;

      let fx = -accelX[i] * compliance * depthGain * 1.45;
      let fy = -accelY[i] * compliance * depthGain * 1.85;
      let fz = -accelZ[i] * compliance * depthGain * 1.45;

      let dx = sim.voxelDisp[i3];
      let dy = sim.voxelDisp[i3 + 1];
      let dz = sim.voxelDisp[i3 + 2];
      let vx = sim.voxelVel[i3];
      let vy = sim.voxelVel[i3 + 1];
      let vz = sim.voxelVel[i3 + 2];

      // Apply localized inward poke pressure (probe pushes tissue inward without pulling back out)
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

      // Unconditionally stable backward-Euler spring-damper velocity step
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

    // 2b. Interconnected neighbor push & pull (elastic shear coupling without sluggish molasses drag)
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i6 = i * 6;
      const stiff = voxels[i].stiffness;
      const cWeight = couplingStrength * (1.0 - stiff * 0.58) * 0.16;

      let nCnt = 0;
      let sumDx = 0,
        sumDy = 0,
        sumDz = 0;
      let sumVx = 0,
        sumVy = 0,
        sumVz = 0;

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

      // 2c. Hard muscle-wall squish clamp: fat compresses against firm muscle, never passes through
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
          // Viscous inelastic contact against muscle wall (no bounce-back)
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

    // 2d. Incompressible lateral bulge: squished fat pushes surrounding neighbors outward & sideways
    if (bulgeStrength > 0.01) {
      const bGain = bulgeStrength * 0.009;
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        const i6 = i * 6;
        const myComp = sim.compEnergy[i];
        const stiff = voxels[i].stiffness;
        if (stiff > 0.92) continue;

        let pushX = 0,
          pushY = 0,
          pushZ = 0;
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

  // Stage 3: Final safety envelope & world position writeout
  let maxDisp = 0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    let dx = sim.voxelDisp[i3];
    let dy = sim.voxelDisp[i3 + 1];
    let dz = sim.voxelDisp[i3 + 2];

    // Re-enforce muscle-wall floor after bulge pass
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
    }

    // Absolute 6.5 cm envelope: softness and speed may shape the response, never its maximum reach.
    const localMaxDisp = Math.min(
      0.065,
      Math.min(0.058, 0.005 + voxels[i].muscleDist * 0.88) * Math.max(0.4, jScale),
    );
    const dLen = Math.hypot(dx, dy, dz);
    if (dLen > localMaxDisp) {
      const s = localMaxDisp / dLen;
      dx *= s;
      dy *= s;
      dz *= s;
      sim.voxelVel[i3] *= 0.75;
      sim.voxelVel[i3 + 1] *= 0.75;
      sim.voxelVel[i3 + 2] *= 0.75;
    }
    if (dLen > maxDisp) maxDisp = dLen;

    sim.voxelDisp[i3] = dx;
    sim.voxelDisp[i3 + 1] = dy;
    sim.voxelDisp[i3 + 2] = dz;

    sim.voxelWorldPos[i3] = sim.anchorWorldPos[i3] + dx;
    sim.voxelWorldPos[i3 + 1] = sim.anchorWorldPos[i3 + 1] + dy;
    sim.voxelWorldPos[i3 + 2] = sim.anchorWorldPos[i3 + 2] + dz;
  }

  sim.hasPrevFrame = true;
  return maxDisp;
}

const _dqBones = new Float32Array(32 * 8);

/**
 * Deforms the unified outer human skin mesh using Dual-Quaternion Skinning (DQS)
 * plus real-time 6-voxel weighted viscoelastic fat displacements (Bone -> Muscle -> Fat -> Skin).
 * DQS preserves joint volume cleanly at elbows, shoulders, hips, and knees without LBS candy-wrapper collapse.
 */
export function deformSkinMesh(
  skinData: UnifiedSkinMeshData,
  boneSkinMatrices: Float32Array,
  voxelDisp: Float32Array,
  outPositions: Float32Array,
  outNormals: Float32Array,
  active: boolean,
): void {
  if (!active) {
    outPositions.set(skinData.restPositions);
    outNormals.set(skinData.restNormals);
    return;
  }

  const boneCount = Math.min(32, (boneSkinMatrices.length / 16) | 0);
  for (let b = 0; b < boneCount; b++) {
    const mOff = b * 16;
    const dOff = b * 8;
    const m0 = boneSkinMatrices[mOff + 0],
      m1 = boneSkinMatrices[mOff + 1],
      m2 = boneSkinMatrices[mOff + 2];
    const m4 = boneSkinMatrices[mOff + 4],
      m5 = boneSkinMatrices[mOff + 5],
      m6 = boneSkinMatrices[mOff + 6];
    const m8 = boneSkinMatrices[mOff + 8],
      m9 = boneSkinMatrices[mOff + 9],
      m10 = boneSkinMatrices[mOff + 10];
    const tx = boneSkinMatrices[mOff + 12],
      ty = boneSkinMatrices[mOff + 13],
      tz = boneSkinMatrices[mOff + 14];

    const trace = m0 + m5 + m10;
    let qx = 0,
      qy = 0,
      qz = 0,
      qw = 1;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0);
      qw = 0.25 / s;
      qx = (m6 - m9) * s;
      qy = (m8 - m2) * s;
      qz = (m1 - m4) * s;
    } else if (m0 > m5 && m0 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m0 - m5 - m10));
      qw = (m6 - m9) / s;
      qx = 0.25 * s;
      qy = (m4 + m1) / s;
      qz = (m8 + m2) / s;
    } else if (m5 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m5 - m0 - m10));
      qw = (m8 - m2) / s;
      qx = (m4 + m1) / s;
      qy = 0.25 * s;
      qz = (m9 + m6) / s;
    } else {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m10 - m0 - m5));
      qw = (m1 - m4) / s;
      qx = (m8 + m2) / s;
      qy = (m9 + m6) / s;
      qz = 0.25 * s;
    }

    const qInvLen = 1.0 / (Math.hypot(qx, qy, qz, qw) || 1);
    qx *= qInvLen;
    qy *= qInvLen;
    qz *= qInvLen;
    qw *= qInvLen;

    _dqBones[dOff + 0] = qx;
    _dqBones[dOff + 1] = qy;
    _dqBones[dOff + 2] = qz;
    _dqBones[dOff + 3] = qw;
    _dqBones[dOff + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    _dqBones[dOff + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    _dqBones[dOff + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    _dqBones[dOff + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }

  const {
    restPositions,
    indices,
    boneIndices,
    boneWeights,
    voxelIndices,
    voxelWeights,
    fatMobility,
  } = skinData;
  const vCount = restPositions.length / 3;

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const rx = restPositions[v3];
    const ry = restPositions[v3 + 1];
    const rz = restPositions[v3 + 2];

    const v4 = v * 4;
    const b0Off = boneIndices[v4] * 8;
    const r0x = _dqBones[b0Off + 0],
      r0y = _dqBones[b0Off + 1],
      r0z = _dqBones[b0Off + 2],
      r0w = _dqBones[b0Off + 3];

    let brx = 0,
      bry = 0,
      brz = 0,
      brw = 0;
    let bdx = 0,
      bdy = 0,
      bdz = 0,
      bdw = 0;

    for (let k = 0; k < 4; k++) {
      const bw = boneWeights[v4 + k];
      if (bw <= 0.0001) continue;
      const dOff = boneIndices[v4 + k] * 8;
      const qrx = _dqBones[dOff + 0],
        qry = _dqBones[dOff + 1],
        qrz = _dqBones[dOff + 2],
        qrw = _dqBones[dOff + 3];
      const sign = r0x * qrx + r0y * qry + r0z * qrz + r0w * qrw < 0 ? -bw : bw;
      brx += qrx * sign;
      bry += qry * sign;
      brz += qrz * sign;
      brw += qrw * sign;
      bdx += _dqBones[dOff + 4] * sign;
      bdy += _dqBones[dOff + 5] * sign;
      bdz += _dqBones[dOff + 6] * sign;
      bdw += _dqBones[dOff + 7] * sign;
    }

    const normR = 1.0 / (Math.hypot(brx, bry, brz, brw) || 1);
    brx *= normR;
    bry *= normR;
    brz *= normR;
    brw *= normR;
    bdx *= normR;
    bdy *= normR;
    bdz *= normR;
    bdw *= normR;

    const tx = 2.0 * (-bdw * brx + bdx * brw - bdy * brz + bdz * bry);
    const ty = 2.0 * (-bdw * bry + bdx * brz + bdy * brw - bdz * brx);
    const tz = 2.0 * (-bdw * brz - bdx * bry + bdy * brx + bdz * brw);

    const ux = bry * rz - brz * ry + brw * rx;
    const uy = brz * rx - brx * rz + brw * ry;
    const uz = brx * ry - bry * rx + brw * rz;

    const sx = rx + 2.0 * (bry * uz - brz * uy) + tx;
    const sy = ry + 2.0 * (brz * ux - brx * uz) + ty;
    const sz = rz + 2.0 * (brx * uy - bry * ux) + tz;

    // 6-voxel smooth subcutaneous fat displacement
    let jx = 0,
      jy = 0,
      jz = 0;
    const mob = fatMobility[v];
    if (mob > 0.005) {
      const v6 = v * 6;
      for (let k = 0; k < 6; k++) {
        const vi = voxelIndices[v6 + k];
        if (vi < 0) break;
        const vw = voxelWeights[v6 + k];
        const vi3 = vi * 3;
        jx += voxelDisp[vi3] * vw;
        jy += voxelDisp[vi3 + 1] * vw;
        jz += voxelDisp[vi3 + 2] * vw;
      }
      jx *= mob;
      jy *= mob;
      jz *= mob;
    }

    outPositions[v3] = sx + jx;
    outPositions[v3 + 1] = sy + jy;
    outPositions[v3 + 2] = sz + jz;
  }

  computeVertexNormalsFast(outPositions, indices, outNormals);
}
