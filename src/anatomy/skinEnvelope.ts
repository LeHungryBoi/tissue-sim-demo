/*
 * Purpose: Pure anatomy-generative outer skin surface extraction from Skeleton + Viscera +
 *          219 Muscles + Parametric Fat Pads + Fascial Adhesion Creases via Surface Nets.
 * Inputs: SkinBranch[] (legacy param inference fallback), MuscleDef[], SkeletonJoint[], options.
 * Outputs: EnvelopedSkinSurface (positions/normals/indices/vertexZones) and muscle proxy grid helpers.
 * To tune body fat distribution, edit fatDistribution.ts; not this file.
 */
import {
  compileFatField,
  evalAdhesionCreaseDepth,
  type BodyCompartment,
} from './fatDistribution';
import { clamp, evalProgressBlend, smoothMin } from './math';
import { buildSkinSculptField } from './skinAnatomySculpt';
import { evalEnvelopeShapeParams } from './skinEnvelopeMounds';
import {
  buildTorsoSliceTable,
  evalTeardropCheekSDF,
  evalTorsoSliceCenterZ,
  evalTorsoSliceSDF,
} from './skinTorsoSlice';
import {
  buildMuscleSDFProxies,
  evalSingleMuscleProxy,
  type MuscleSDFProxy,
} from './muscleSdf';
import {
  capsuleSDF,
  createDefaultSkeleton,
  createOsteologyProxies,
  evaluateVisceralCoreSDF,
  getJointMap,
  inferSkeletonFrameFromJoints,
  mapMuscleMassToDelta,
} from './skeleton';
import {
  buildSkinSDFProxies,
  evalSingleBranchSDF,
  inferAnatomyParams,
  mapBodyFatToFactor,
  type SkinBranchSDFProxy,
} from './skin';
import {
  getHipCreaseY,
  SKIN_ZONE_CHEST_THORAX,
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
  SKIN_ZONE_WAIST_MID_TORSO,
} from './skinZoneRules';
import { extractSurfaceNetsMesh } from './surfaceNets';
import { fitSkinTopologyTemplate, type SkinSdfGrid } from './skinTopologyFit';
import type {
  MuscleDef,
  MuscleRegion,
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
  SkinBranch,
  Vec3,
} from './types';

export interface SkinEnvelopeOptions {
  /** Surface Nets voxel grid dimensions [nx, ny, nz] */
  resolution?: readonly [number, number, number];
  /** Legacy hint preserved for caller compatibility */
  subdivisionLevels?: number;
  /** Number of unique-edge Taubin smoothing passes */
  smoothingIterations?: number;
  bodyFat?: number;
  muscleMass?: number;
  fatRounding?: number;
  muscleSamplesPerBranch?: number;
  includeMuscleRelief?: boolean;
  minMuscleClearance?: number;
  bones?: SkeletonBone[];
  /** Diagnostic: also return the pre-fit Surface Nets target mesh for stage comparison tools. */
  debugTargetMesh?: boolean;
}

export interface EnvelopedSkinSurface {
  positions: Float32Array;
  normals: Float32Array;
  indices: Uint32Array;
  vertexZones: Uint8Array;
  bodyFat: number;
  muscleMass: number;
  /** Pre-fit Surface Nets target mesh + sampled grid, present only when `debugTargetMesh` is set. */
  targetMesh?: { positions: Float32Array; indices: Uint32Array };
  targetGrid?: SkinSdfGrid;
}

export interface MuscleProxyGrid {
  proxies: MuscleSDFProxy[];
  min: Vec3;
  max: Vec3;
  cellSize: number;
  nx: number;
  ny: number;
  nz: number;
  cells: (Int32Array | null)[];
}

interface CompiledBoneCap {
  a: Vec3;
  b: Vec3;
  r: number;
}

interface CompiledOsteoEllipsoid {
  cx: number; cy: number; cz: number;
  rx: number; ry: number; rz: number;
  taperY: number;
  hasTilt: boolean;
  r00: number; r01: number; r02: number;
  r10: number; r11: number; r12: number;
  r20: number; r21: number; r22: number;
}

function compileOsteoEllipsoids(list: readonly OsteologyProxy[]): CompiledOsteoEllipsoid[] {
  return list.map((pr) => {
    const tilt = pr.tilt;
    const hasTilt = Boolean(tilt && (tilt[0] !== 0 || tilt[1] !== 0 || tilt[2] !== 0));
    let r00 = 1, r01 = 0, r02 = 0;
    let r10 = 0, r11 = 1, r12 = 0;
    let r20 = 0, r21 = 0, r22 = 1;
    if (hasTilt && tilt) {
      const cx = Math.cos(-tilt[0]), sx = Math.sin(-tilt[0]);
      const cy = Math.cos(-tilt[1]), sy = Math.sin(-tilt[1]);
      const cz = Math.cos(-tilt[2]), sz = Math.sin(-tilt[2]);
      r00 = cy * cz; r01 = -cy * sz; r02 = sy;
      r10 = cx * sz + sx * sy * cz; r11 = cx * cz - sx * sy * sz; r12 = -sx * cy;
      r20 = sx * sz - cx * sy * cz; r21 = sx * cz + cx * sy * sz; r22 = cx * cy;
    }
    return {
      cx: pr.center[0], cy: pr.center[1], cz: pr.center[2],
      rx: pr.radii[0], ry: pr.radii[1], rz: pr.radii[2],
      taperY: pr.kind === 'ribcage' ? 0.24 : 0,
      hasTilt,
      r00, r01, r02, r10, r11, r12, r20, r21, r22,
    };
  });
}

function evalCompiledOsteoSDF(
  p: Vec3,
  caps: readonly CompiledBoneCap[],
  ellipsoids: readonly CompiledOsteoEllipsoid[],
): number {
  let minD = Infinity;
  for (let i = 0; i < caps.length; i++) {
    const c = caps[i];
    const d = capsuleSDF(p, c.a, c.b, c.r);
    if (d < minD) minD = d;
  }
  const px = p[0], py = p[1], pz = p[2];
  for (let i = 0; i < ellipsoids.length; i++) {
    const e = ellipsoids[i];
    const ox = px - e.cx, oy = py - e.cy, oz = pz - e.cz;
    let dx = ox, dy = oy, dz = oz;
    if (e.hasTilt) {
      dx = e.r00 * ox + e.r01 * oy + e.r02 * oz;
      dy = e.r10 * ox + e.r11 * oy + e.r12 * oz;
      dz = e.r20 * ox + e.r21 * oy + e.r22 * oz;
    }
    let rx = e.rx, rz = e.rz;
    if (e.taperY !== 0) {
      const yn = dy > 0 ? Math.min(1, dy / e.ry) : 0;
      const sc = 1 - e.taperY * yn;
      rx *= sc;
      rz *= sc;
    }
    const qx = dx / rx, qy = dy / e.ry, qz = dz / rz;
    const k0 = Math.sqrt(qx * qx + qy * qy + qz * qz);
    const d = k0 < 1e-6
      ? -Math.min(rx, e.ry, rz)
      : (k0 * (k0 - 1)) / Math.max(1e-6, Math.sqrt((qx / rx) ** 2 + (qy / e.ry) ** 2 + (qz / rz) ** 2));
    if (d < minD) minD = d;
  }
  return minD;
}

function smoothMax(a: number, b: number, k: number): number {
  if (k <= 0) return Math.max(a, b);
  const h = Math.max(k - Math.abs(a - b), 0.0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function taperedCapsuleSDF(
  p: Vec3,
  a: Vec3,
  b: Vec3,
  rA: number,
  rB: number,
): number {
  const bax = b[0] - a[0];
  const bay = b[1] - a[1];
  const baz = b[2] - a[2];
  const baLenSq = bax * bax + bay * bay + baz * baz;
  const pax = p[0] - a[0];
  const pay = p[1] - a[1];
  const paz = p[2] - a[2];
  const h = baLenSq > 1e-8 ? clamp((pax * bax + pay * bay + paz * baz) / baLenSq, 0, 1) : 0;
  const dx = pax - bax * h;
  const dy = pay - bay * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - (rA + (rB - rA) * h);
}

// TorsoSliceTable and evalTeardropCheekSDF live in skinTorsoSlice.ts.

export function buildMuscleProxyGrid(
  proxies: MuscleSDFProxy[],
  cellSize = 0.14,
  pad = 0,
): MuscleProxyGrid {
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    if (pr.min[0] - pad < min[0]) min[0] = pr.min[0] - pad;
    if (pr.min[1] - pad < min[1]) min[1] = pr.min[1] - pad;
    if (pr.min[2] - pad < min[2]) min[2] = pr.min[2] - pad;
    if (pr.max[0] + pad > max[0]) max[0] = pr.max[0] + pad;
    if (pr.max[1] + pad > max[1]) max[1] = pr.max[1] + pad;
    if (pr.max[2] + pad > max[2]) max[2] = pr.max[2] + pad;
  }
  if (proxies.length === 0) {
    return {
      proxies,
      min: [0, 0, 0],
      max: [0, 0, 0],
      cellSize,
      nx: 1,
      ny: 1,
      nz: 1,
      cells: [null],
    };
  }

  const nx = Math.max(1, Math.ceil((max[0] - min[0]) / cellSize));
  const ny = Math.max(1, Math.ceil((max[1] - min[1]) / cellSize));
  const nz = Math.max(1, Math.ceil((max[2] - min[2]) / cellSize));
  const rawCells: number[][] = new Array(nx * ny * nz);

  for (let i = 0; i < proxies.length; i++) {
    const pr = proxies[i];
    const ix0 = Math.max(0, Math.floor((pr.min[0] - pad - min[0]) / cellSize));
    const ix1 = Math.min(nx - 1, Math.floor((pr.max[0] + pad - min[0]) / cellSize));
    const iy0 = Math.max(0, Math.floor((pr.min[1] - pad - min[1]) / cellSize));
    const iy1 = Math.min(ny - 1, Math.floor((pr.max[1] + pad - min[1]) / cellSize));
    const iz0 = Math.max(0, Math.floor((pr.min[2] - pad - min[2]) / cellSize));
    const iz1 = Math.min(nz - 1, Math.floor((pr.max[2] + pad - min[2]) / cellSize));
    for (let ix = ix0; ix <= ix1; ix++) {
      for (let iy = iy0; iy <= iy1; iy++) {
        for (let iz = iz0; iz <= iz1; iz++) {
          const idx = ix + (iy + iz * ny) * nx;
          let arr = rawCells[idx];
          if (!arr) {
            arr = [];
            rawCells[idx] = arr;
          }
          arr.push(i);
        }
      }
    }
  }

  const cells = rawCells.map((arr) => (arr ? new Int32Array(arr) : null));
  return { proxies, min, max, cellSize, nx, ny, nz, cells };
}

function isMuscleCompatibleWithSkinZone(
  side: 'L' | 'R' | 'C',
  region: MuscleRegion | undefined,
  x: number,
  zone: number,
): boolean {
  const isLeftZone =
    zone === SKIN_ZONE_SHOULDER_L ||
    zone === SKIN_ZONE_UPPER_ARM_L ||
    zone === SKIN_ZONE_FOREARM_L ||
    zone === SKIN_ZONE_HIP_CREASE_L ||
    zone === SKIN_ZONE_THIGH_L ||
    zone === SKIN_ZONE_SHIN_L;
  const isRightZone =
    zone === SKIN_ZONE_SHOULDER_R ||
    zone === SKIN_ZONE_UPPER_ARM_R ||
    zone === SKIN_ZONE_FOREARM_R ||
    zone === SKIN_ZONE_HIP_CREASE_R ||
    zone === SKIN_ZONE_THIGH_R ||
    zone === SKIN_ZONE_SHIN_R;

  if (isLeftZone && side === 'R') return false;
  if (isRightZone && side === 'L') return false;
  if (!isLeftZone && !isRightZone) {
    if (x > 0.015 && side === 'R') return false;
    if (x < -0.015 && side === 'L') return false;
  }

  const isTorsoCore =
    zone === SKIN_ZONE_PELVIS_ABDOMEN ||
    zone === SKIN_ZONE_WAIST_MID_TORSO ||
    zone === SKIN_ZONE_CHEST_THORAX ||
    zone === SKIN_ZONE_TRAPS_NECK;
  if (
    isTorsoCore &&
    (region === 'arm' || region === 'forearm' || region === 'thigh' || region === 'calf')
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_UPPER_ARM_L ||
      zone === SKIN_ZONE_UPPER_ARM_R ||
      zone === SKIN_ZONE_FOREARM_L ||
      zone === SKIN_ZONE_FOREARM_R) &&
    region !== 'arm' &&
    region !== 'forearm'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_SHOULDER_L || zone === SKIN_ZONE_SHOULDER_R) &&
    region !== 'shoulder' &&
    region !== 'arm' &&
    region !== 'back' &&
    region !== 'thorax' &&
    region !== 'neck'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_SHIN_L || zone === SKIN_ZONE_SHIN_R) &&
    region !== 'thigh' &&
    region !== 'calf'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_THIGH_L || zone === SKIN_ZONE_THIGH_R) &&
    region !== 'thigh' &&
    region !== 'calf' &&
    region !== 'pelvis'
  ) {
    return false;
  }
  if (
    (zone === SKIN_ZONE_HIP_CREASE_L || zone === SKIN_ZONE_HIP_CREASE_R) &&
    region !== 'pelvis' &&
    region !== 'abdomen' &&
    region !== 'thigh'
  ) {
    return false;
  }
  return true;
}

const _tmpClosestCenter: Vec3 = [0, 0, 0];

export function evaluateCompatibleMuscleSDF(
  p: Vec3,
  zone: number,
  gridOrProxies: MuscleProxyGrid | MuscleSDFProxy[],
  outDir: Vec3,
  requiredNormal?: Vec3,
  minNormalAlign = 0.15,
): number {
  let minD = Infinity;
  let bestCx = p[0];
  let bestCy = p[1];
  let bestCz = p[2];

  const evalCandidate = (pr: MuscleSDFProxy) => {
    if (!isMuscleCompatibleWithSkinZone(pr.side, pr.region, p[0], zone)) return;
    if (
      p[0] < pr.min[0] || p[0] > pr.max[0] ||
      p[1] < pr.min[1] || p[1] > pr.max[1] ||
      p[2] < pr.min[2] || p[2] > pr.max[2]
    ) {
      return;
    }
    const d = evalSingleMuscleProxy(p, pr, _tmpClosestCenter);
    if (d >= minD) return;
    if (requiredNormal) {
      const dx = p[0] - _tmpClosestCenter[0];
      const dy = p[1] - _tmpClosestCenter[1];
      const dz = p[2] - _tmpClosestCenter[2];
      const len = Math.hypot(dx, dy, dz);
      if (len > 1e-4) {
        const align =
          (dx * requiredNormal[0] + dy * requiredNormal[1] + dz * requiredNormal[2]) / len;
        if (align < minNormalAlign) return;
      }
    }
    minD = d;
    bestCx = _tmpClosestCenter[0];
    bestCy = _tmpClosestCenter[1];
    bestCz = _tmpClosestCenter[2];
  };

  if (Array.isArray(gridOrProxies)) {
    for (let i = 0; i < gridOrProxies.length; i++) evalCandidate(gridOrProxies[i]);
  } else {
    const grid = gridOrProxies;
    const { min, max, cellSize, nx, ny, nz, cells, proxies } = grid;
    if (
      p[0] >= min[0] && p[0] <= max[0] &&
      p[1] >= min[1] && p[1] <= max[1] &&
      p[2] >= min[2] && p[2] <= max[2]
    ) {
      const ix = Math.max(0, Math.min(nx - 1, Math.floor((p[0] - min[0]) / cellSize)));
      const iy = Math.max(0, Math.min(ny - 1, Math.floor((p[1] - min[1]) / cellSize)));
      const iz = Math.max(0, Math.min(nz - 1, Math.floor((p[2] - min[2]) / cellSize)));
      const list = cells[ix + (iy + iz * ny) * nx];
      if (list) {
        for (let k = 0; k < list.length; k++) evalCandidate(proxies[list[k]]);
      }
    }
  }

  const dx = p[0] - bestCx;
  const dy = p[1] - bestCy;
  const dz = p[2] - bestCz;
  const len = Math.hypot(dx, dy, dz);
  if (len > 1e-5) {
    outDir[0] = dx / len;
    outDir[1] = dy / len;
    outDir[2] = dz / len;
  } else if (requiredNormal) {
    outDir[0] = requiredNormal[0];
    outDir[1] = requiredNormal[1];
    outDir[2] = requiredNormal[2];
  } else {
    outDir[0] = 0;
    outDir[1] = 0;
    outDir[2] = 1;
  }
  return minD;
}

function classifyMuscleCompartment(pr: MuscleSDFProxy): BodyCompartment {
  if (pr.region === 'arm' || pr.region === 'forearm') {
    return pr.side === 'R' ? 'armR' : 'armL';
  }
  if (pr.region === 'thigh' || pr.region === 'calf') {
    return pr.side === 'R' ? 'legR' : 'legL';
  }
  if (pr.region === 'shoulder') {
    if (pr.boneId === 'b_upperArmL') return 'armL';
    if (pr.boneId === 'b_upperArmR') return 'armR';
    return 'torso';
  }
  return 'torso';
}

// Reusable zero-allocation scratch slot for muscle grid evaluation
let _mExact = Infinity;

function evalBlendedMuscleGridFast(
  p: Vec3,
  grid: MuscleProxyGrid,
  blendK: number,
  padMargin: number,
): number {
  _mExact = Infinity;
  const { min, max, cellSize, nx, ny, nz, cells, proxies } = grid;
  const px = p[0], py = p[1], pz = p[2];
  if (
    proxies.length === 0 ||
    px < min[0] || px > max[0] ||
    py < min[1] || py > max[1] ||
    pz < min[2] || pz > max[2]
  ) {
    return Infinity;
  }
  const ix = Math.max(0, Math.min(nx - 1, Math.floor((px - min[0]) / cellSize)));
  const iy = Math.max(0, Math.min(ny - 1, Math.floor((py - min[1]) / cellSize)));
  const iz = Math.max(0, Math.min(nz - 1, Math.floor((pz - min[2]) / cellSize)));
  const list = cells[ix + (iy + iz * ny) * nx];
  if (!list) return Infinity;

  // Track the two closest muscles instead of chaining smoothMin across all overlapping
  // deep/superficial muscles in a cell (chained smoothMin accumulates 3-4 cm of phantom
  // outward inflation at dense junctions like the axilla / lateral ribcage).
  let d1 = Infinity;
  let d2 = Infinity;
  for (let i = 0; i < list.length; i++) {
    const pr = proxies[list[i]];
    if (
      px < pr.min[0] - padMargin || px > pr.max[0] + padMargin ||
      py < pr.min[1] - padMargin || py > pr.max[1] + padMargin ||
      pz < pr.min[2] - padMargin || pz > pr.max[2] + padMargin
    ) {
      continue;
    }
    const d = evalSingleMuscleProxy(p, pr);
    if (d < d1) {
      d2 = d1;
      d1 = d;
    } else if (d < d2) {
      d2 = d;
    }
  }
  _mExact = d1;
  if (d1 === Infinity) return Infinity;
  return d2 === Infinity ? d1 : smoothMin(d1, d2, blendK);
}

/**
 * Generates the continuous, watertight outer human skin manifold directly from underlying
 * osteology, visceral core, 219 muscles, declarative parametric fat pads, and fascial adhesion lines
 * via narrowband Surface Nets (zero hand-coded low-poly cage topology).
 */
export function buildEnvelopedSkinSurface(
  skinBranches: SkinBranch[],
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  options: SkinEnvelopeOptions = {},
): EnvelopedSkinSurface {
  const inferred = inferAnatomyParams(skinBranches, muscles);
  const muscleMass = options.muscleMass ?? inferred.muscleMass;
  const bodyFat = options.bodyFat ?? inferred.bodyFat;
  const fatRounding = clamp(options.fatRounding ?? 0.85, 0, 1);
  const fatCover = clamp((bodyFat - 0.10) / 0.55, 0, 1);
  const roundWeight = fatCover * fatRounding;
  const f = mapBodyFatToFactor(bodyFat);
  const fatExtra = Math.max(0, f - 1.0);
  const mDelta = mapMuscleMassToDelta(muscleMass);
  const musShift = Math.max(0, mDelta - 1.0);
  const minClearance = options.minMuscleClearance ?? 0.0055;

  const jMap = getJointMap(joints);
  const sf = inferSkeletonFrameFromJoints(joints);
  const rSc = sf.boneRadiusScale;

  // Subcutaneous fat shell thickness (m). Purely a function of bodyFat (times skeleton
  // scale) so the fat layer grows outward on top of the muscle surface regardless of
  // muscle size: high fat + high muscle keeps a slight outline, high fat + low muscle
  // smooths it away, low fat + high muscle leaves the muscle sharply visible.
  const fatShellLimb =
    evalProgressBlend(bodyFat, [
      [0.0, 0.004],
      [0.10, 0.012],
      [1.0, 0.032],
      [1.5, 0.041],
      [2.0, 0.050],
    ]) * rSc;
  const fatShellTorso =
    evalProgressBlend(bodyFat, [
      [0.0, 0.005],
      [0.10, 0.013],
      [1.0, 0.035],
      [1.5, 0.045],
      [2.0, 0.055],
    ]) * rSc;
  // Muscle-union and outer blend radii soften inter-muscle grooves as fat/rounding rises.
  const muscleShellKLimb = clamp(0.007 + fatExtra * 0.003 + roundWeight * 0.008, 0.005, 0.026);
  const muscleShellKTorso = clamp(0.009 + fatExtra * 0.004 + roundWeight * 0.010, 0.007, 0.030);
  const outerShellKLimb = clamp(muscleShellKLimb * 1.15, 0.008, 0.034);
  const outerShellKTorso = clamp(muscleShellKTorso * 1.15, 0.010, 0.040);
  const useMuscleShell = options.includeMuscleRelief !== false;
  const bones = options.bones ?? createDefaultSkeleton(bodyFat, muscleMass, 1.0).bones;
  const osteoProxies = createOsteologyProxies(joints);
  const fatField = compileFatField(joints, bodyFat);
  const skinProxies = buildSkinSDFProxies(skinBranches, 16);
  const proxyById = new Map<string, SkinBranchSDFProxy>();
  for (const sp of skinProxies) proxyById.set(sp.id, sp);
  const torsoBranch = skinBranches.find((b) => b.id === 'skin_torso');
  const torsoCapH = 0.019 * sf.pelvisScaleX + Math.min(fatExtra, 2.2) * 0.0045;
  const torsoSlices = torsoBranch ? buildTorsoSliceTable(torsoBranch, torsoCapH, 64) : null;
  const sculpt = buildSkinSculptField({
    torsoSlices,
    joints,
    bodyFat,
    muscleMass,
    fatRounding,
  });
  const proxyTorso = proxyById.get('skin_torso');
  const proxyArmL = proxyById.get('skin_arm_L');
  const proxyArmR = proxyById.get('skin_arm_R');
  const proxyLegL = proxyById.get('skin_leg_L');
  const proxyLegR = proxyById.get('skin_leg_R');

  // 7 interpolated segments per muscle keeps segment-SDF accuracy sub-millimeter while cutting cost ~2x
  const sampleCount = Math.min(9, Math.max(6, Math.round((options.muscleSamplesPerBranch ?? 12) * 0.6)));
  const muscleProxies =
    muscles.length > 0 ? buildMuscleSDFProxies(muscles, sampleCount) : [];
  const compLists: Record<BodyCompartment, MuscleSDFProxy[]> = {
    torso: [],
    armL: [],
    armR: [],
    legL: [],
    legR: [],
  };
  for (let i = 0; i < muscleProxies.length; i++) {
    // Neck muscles (platysma, SCM, straps...) are thin sheets seated on the cervical cage; if they
    // drive the envelope SDF their tapered ends stamp a horizontal collar ledge on the throat.
    // The neck surface is shaped by the cage rings + sculpted SCM/jugular landmarks instead.
    if (muscleProxies[i].region === 'neck') continue;
    compLists[classifyMuscleCompartment(muscleProxies[i])].push(muscleProxies[i]);
  }

  // Tight spatial hash cells + moderate pad cover smoothMin fascia radius without bloating cell lists
  const GRID_PAD = 0.032;
  const GRID_CELL = 0.075;
  const muscleGrids: Record<BodyCompartment, MuscleProxyGrid> = {
    torso: buildMuscleProxyGrid(compLists.torso, GRID_CELL, GRID_PAD),
    armL: buildMuscleProxyGrid(compLists.armL, GRID_CELL, GRID_PAD),
    armR: buildMuscleProxyGrid(compLists.armR, GRID_CELL, GRID_PAD),
    legL: buildMuscleProxyGrid(compLists.legL, GRID_CELL, GRID_PAD),
    legR: buildMuscleProxyGrid(compLists.legR, GRID_CELL, GRID_PAD),
  };

  // Precompile torso osteology capsules & ellipsoids (zero Map lookups inside inner voxel loop)
  const torsoCaps: CompiledBoneCap[] = [];
  for (const b of bones) {
    if (
      b.id === 'b_sternum' ||
      b.id === 'b_upperArmL' || b.id === 'b_forearmL' ||
      b.id === 'b_upperArmR' || b.id === 'b_forearmR' ||
      b.id === 'b_thighL' || b.id === 'b_shinL' ||
      b.id === 'b_thighR' || b.id === 'b_shinR'
    ) {
      continue;
    }
    const ja = jMap.get(b.from);
    const jb = jMap.get(b.to);
    if (ja && jb) torsoCaps.push({ a: ja.position, b: jb.position, r: b.radius + 0.008 });
  }
  const torsoEllipsoids = compileOsteoEllipsoids(
    osteoProxies.filter((pr) => pr.kind !== 'patella'),
  );

  // Key joint landmarks
  const neckBase = jMap.get('neckBase')?.position ?? [0, 1.448, -0.028];
  const neckCut = jMap.get('neckCut')?.position ?? [0, 1.508, -0.012];
  const thoraxJ = jMap.get('thorax')?.position ?? [0, 1.288, -0.068];
  const pelvisJ = jMap.get('pelvis')?.position ?? [0, 0.927, -0.056];
  const shoulderL = jMap.get('shoulderL')?.position ?? [0.176, 1.364, -0.024];
  const shoulderR = jMap.get('shoulderR')?.position ?? [-0.176, 1.364, -0.024];
  const elbowL = jMap.get('elbowL')?.position ?? [0.252, 1.088, -0.032];
  const elbowR = jMap.get('elbowR')?.position ?? [-0.252, 1.088, -0.032];
  const wristL = jMap.get('wristCutL')?.position ?? [0.304, 0.848, 0.014];
  const wristR = jMap.get('wristCutR')?.position ?? [-0.304, 0.848, 0.014];
  const hipL = jMap.get('hipL')?.position ?? [0.094, 0.868, -0.008];
  const hipR = jMap.get('hipR')?.position ?? [-0.094, 0.868, -0.008];
  const kneeL = jMap.get('kneeL')?.position ?? [0.084, 0.468, -0.012];
  const kneeR = jMap.get('kneeR')?.position ?? [-0.084, 0.468, -0.012];
  const ankleL = jMap.get('ankleCutL')?.position ?? [0.082, 0.086, -0.024];
  const ankleR = jMap.get('ankleCutR')?.position ?? [-0.082, 0.086, -0.024];

  const neckA: Vec3 = [neckBase[0], neckBase[1] - 0.018, neckBase[2] + 0.002];
  const neckB: Vec3 = [neckCut[0], neckCut[1] + 0.015, neckCut[2]];
  const neckR = 0.028 * rSc + 0.008 * f + Math.min(fatExtra, 2.0) * 0.005;

  const makeDir = (from: Vec3, to: Vec3): Vec3 => {
    const dx = to[0] - from[0], dy = to[1] - from[1], dz = to[2] - from[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    return [dx / len, dy / len, dz / len];
  };
  const upperDirL = makeDir(shoulderL, elbowL);
  const upperDirR = makeDir(shoulderR, elbowR);
  const wristDirL = makeDir(elbowL, wristL);
  const wristDirR = makeDir(elbowR, wristR);
  const thighDirL = makeDir(hipL, kneeL);
  const thighDirR = makeDir(hipR, kneeR);
  const shinDirL = makeDir(kneeL, ankleL);
  const shinDirR = makeDir(kneeR, ankleR);

  const shX = Math.abs(shoulderL[0]);
  const hipY = hipL[1];
  const torsoMinY = hipY - 0.28 - fatExtra * 0.08;
  const torsoMaxX = shX + 0.30 + fatExtra * 0.16;

  const makeLimbBoxXY = (a: Vec3, b: Vec3, c: Vec3, pad: number): [number, number, number, number] => [
    Math.min(a[0], b[0], c[0]) - pad,
    Math.min(a[1], b[1], c[1]) - pad,
    Math.max(a[0], b[0], c[0]) + pad,
    Math.max(a[1], b[1], c[1]) + pad,
  ];
  const armPad = 0.18 + fatExtra * 0.09 + musShift * 0.04;
  const legPad = 0.22 + fatExtra * 0.11 + musShift * 0.04;
  const armLBox = makeLimbBoxXY(shoulderL, elbowL, wristL, armPad);
  const armRBox = makeLimbBoxXY(shoulderR, elbowR, wristR, armPad);
  const legLBox = makeLimbBoxXY(hipL, kneeL, ankleL, legPad);
  const legRBox = makeLimbBoxXY(hipR, kneeR, ankleR, legPad);
  const legMaxY = Math.max(legLBox[3], legRBox[3]);

  const adhesions = fatField.adhesions;

  const upperArmR = 0.027 * rSc + fatExtra * 0.006;
  const foreArmR = 0.023 * rSc + fatExtra * 0.004;

  const deltRx = 0.022 + 0.006 * f + Math.min(fatExtra, 2.0) * 0.005 + musShift * 0.006;
  const deltRy = 0.026 + 0.004 * f + Math.min(fatExtra, 2.0) * 0.003 + musShift * 0.004;
  const deltRz = 0.026 + 0.007 * f + Math.min(fatExtra, 2.0) * 0.007 + musShift * 0.008;
  const deltCapOffX = 0.004 + musShift * 0.001 + Math.min(fatExtra, 2.0) * 0.001;

  const evalArm = (
    p: Vec3,
    proxy: SkinBranchSDFProxy | undefined,
    grid: MuscleProxyGrid,
    sh: Vec3,
    el: Vec3,
    wr: Vec3,
    wrDir: Vec3,
  ): number => {
    const px = p[0], py = p[1], pz = p[2];
    let dEnv = proxy
      ? evalSingleBranchSDF(p, proxy)
      : smoothMin(capsuleSDF(p, sh, el, upperArmR), capsuleSDF(p, el, wr, foreArmR), 0.022);

    // Rounded deltoid cap seated smoothly at shoulder head without drooping pouch
    if (py > sh[1] - deltRy * 1.65) {
      const armSign = sh[0] >= 0 ? 1 : -1;
      const dDeltCap = evalTeardropCheekSDF(
        px,
        py,
        pz,
        sh[0] + armSign * deltCapOffX,
        sh[1] - 0.015,
        sh[2] - 0.002,
        deltRx,
        deltRy,
        deltRz,
        -0.18,
      );
      // Keep the deltoid head connected, but avoid a broad spherical blend that erases the shoulder-to-arm contour.
      dEnv = smoothMin(dEnv, dDeltCap, 0.028);
    }

    const mBlended = evalBlendedMuscleGridFast(p, grid, muscleShellKLimb, GRID_PAD);
    const mExact = _mExact;
    let d = dEnv;
    if (useMuscleShell && mBlended < Infinity) {
      d = smoothMin(dEnv, mBlended - fatShellLimb, outerShellKLimb);
    }
    if (mExact < Infinity) d = smoothMin(d, mExact - minClearance, 0.006);
    d = sculpt.arm(p, d);

    const dWristPlane =
      (px - wr[0]) * wrDir[0] + (py - wr[1]) * wrDir[1] + (pz - wr[2]) * wrDir[2];
    return smoothMax(d, dWristPlane, 0.004);
  };

  const thighR = 0.040 * rSc + fatExtra * 0.008;
  const shinR = 0.030 * rSc + fatExtra * 0.004;

  const evalLeg = (
    p: Vec3,
    proxy: SkinBranchSDFProxy | undefined,
    grid: MuscleProxyGrid,
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
    ankleDir: Vec3,
    legSign: 1 | -1,
  ): number => {
    const px = p[0], py = p[1], pz = p[2];
    let dEnv = proxy
      ? evalSingleBranchSDF(p, proxy)
      : smoothMin(capsuleSDF(p, hip, knee, thighR), capsuleSDF(p, knee, ankle, shinR), 0.028);

    const mBlended = evalBlendedMuscleGridFast(p, grid, muscleShellKLimb, GRID_PAD);
    const mExact = _mExact;
    let d = dEnv;
    if (useMuscleShell && mBlended < Infinity) {
      d = smoothMin(dEnv, mBlended - fatShellLimb, outerShellKLimb);
    }
    if (mExact < Infinity) d = smoothMin(d, mExact - minClearance, 0.006);
    d = sculpt.leg(p, d);

    // Keep left and right thigh meshes strictly separated below the perineum arch in static setup (no mesh merge)
    if (py < hipY - 0.036) {
      const clipT = smoothstep01(hipY - 0.036, hipY - 0.070, py);
      const dMid = legSign > 0 ? 0.009 - px : px + 0.009;
      if (dMid > d - 0.02) {
        const clipped = smoothMax(d, dMid, 0.004);
        d += (clipped - d) * clipT;
      }
    }

    const dAnklePlane =
      (px - ankle[0]) * ankleDir[0] + (py - ankle[1]) * ankleDir[1] + (pz - ankle[2]) * ankleDir[2];
    return smoothMax(d, dAnklePlane, 0.004);
  };

  // Smooth neutral pelvic floor / mons pubis -> perineum arch (no organ/slit, no hard Y cutoff)
  const monsPubis: Vec3 = [0, hipY - 0.020, 0.034 + 0.014 * f + fatExtra * 0.018];
  const perineumMid: Vec3 = [0, hipY - 0.054, 0.002 + fatExtra * 0.004];
  const perineumR = 0.019 * sf.pelvisScaleX + Math.min(fatExtra, 2.4) * 0.005;

  const {
    gluteX,
    gluteY,
    gluteRx,
    gluteRy,
    gluteRz,
    gluteCenterZ,
    kGluteTorso,
    cleftHalfW,
    cleftDepth,
    spineHalfW,
    spineDepth,
    infraGluteY,
    infraGluteHalfH,
    infraGluteDepth,
    chestX,
    chestY,
    chestRx,
    chestRy,
    chestRz,
    chestCenterZ,
    kChestTorso,
    sternalHalfW,
    sternalDepth,
    infraPecY,
    infraPecHalfH,
    infraPecDepth,
    highBellyWeight,
    bellyY,
    bellyRx,
    bellyRy,
    bellyRz,
    bellyCenterZ,
  } = evalEnvelopeShapeParams(
    bodyFat,
    muscleMass,
    f,
    fatExtra,
    musShift,
    hipY,
    sf,
    (y) => (torsoSlices ? evalTorsoSliceCenterZ(y, torsoSlices) : -0.004),
  );

  const trapNeckX = 0.032 * sf.ribScaleX;
  const trapNeckY = neckBase[1] + 0.004 + musShift * 0.002;
  const trapNeckZ = neckBase[2] - 0.010;
  const trapAcromX = Math.max(trapNeckX + 0.06, shX + 0.002);
  const trapAcromY = shoulderL[1] + 0.014;
  const trapAcromZ = shoulderL[2] - 0.004;
  const trapStartL: Vec3 = [trapNeckX, trapNeckY, trapNeckZ];
  const trapEndL: Vec3 = [trapAcromX, trapAcromY, trapAcromZ];
  const trapStartR: Vec3 = [-trapNeckX, trapNeckY, trapNeckZ];
  const trapEndR: Vec3 = [-trapAcromX, trapAcromY, trapAcromZ];
  const trapNeckR = 0.014 + 0.002 * f + Math.min(fatExtra, 2.0) * 0.002 + musShift * 0.004;
  const trapAcromR = 0.018 + 0.002 * f + Math.min(fatExtra, 2.0) * 0.002 + musShift * 0.004;

  let _torsoExactMuscle = Infinity;
  const evalTorso = (p: Vec3): number => {
    const px = p[0], py = p[1], pz = p[2];
    let dEnv: number;
    let sliceCz = -0.01;
    if (torsoSlices) {
      dEnv = evalTorsoSliceSDF(p, torsoSlices);
      sliceCz = evalTorsoSliceCenterZ(py, torsoSlices);
      // Neck bridge (smoothly far away below shoulder height)
      const dNeck = capsuleSDF(p, neckA, neckB, neckR);
      dEnv = smoothMin(dEnv, dNeck, 0.028);
      // Continuous tapered trapezius-to-acromion shoulder ridge (~32 deg diagonal sweep keeping vertical neck clear)
      if (py > 1.28 && py < neckCut[1] - 0.002) {
        const dTrapL = taperedCapsuleSDF(p, trapStartL, trapEndL, trapNeckR, trapAcromR);
        const dTrapR = taperedCapsuleSDF(p, trapStartR, trapEndR, trapNeckR, trapAcromR);
        dEnv = smoothMin(dEnv, Math.min(dTrapL, dTrapR), 0.036);
      }
      // Smooth neutral mons pubis -> perineum bridge blended unconditionally (zero horizontal seam)
      const dPerineum = capsuleSDF(p, monsPubis, perineumMid, perineumR);
      dEnv = smoothMin(dEnv, dPerineum, 0.032);
      // Crotch gusset: the rounded downward-tapering perineal volume between the thighs
      // (reference-model triangular crotch panel; without it the template gusset collapses
      // into the thigh gap during fitting and the legs look pinched/janky).
      const fatG = Math.min(fatExtra, 2.4);
      const gussetRx = 0.042 + fatG * 0.012;
      const gussetRy = 0.062 + Math.min(fatExtra, 2.0) * 0.006;
      const gussetRz = 0.060 + fatG * 0.030;
      const gussetCy = hipY - 0.120 - Math.min(fatExtra, 2.0) * 0.002;
      const gussetCz = -0.018 + fatG * 0.012;
      const dGusset = evalTeardropCheekSDF(px, py, pz, 0, gussetCy, gussetCz, gussetRx, gussetRy, gussetRz, -0.7);
      dEnv = smoothMin(dEnv, dGusset, 0.020 + Math.min(fatExtra, 2.0) * 0.008);
      // Bilateral rounded gluteal cheeks (merge each side into torso, keeping midline separation)
      const dCheekL = evalTeardropCheekSDF(px, py, pz, gluteX, gluteY, gluteCenterZ, gluteRx, gluteRy, gluteRz, -0.06);
      const dCheekR = evalTeardropCheekSDF(px, py, pz, -gluteX, gluteY, gluteCenterZ, gluteRx, gluteRy, gluteRz, -0.06);
      const dCheek = Math.min(dCheekL, dCheekR);
      dEnv = smoothMin(dEnv, dCheek, kGluteTorso);

      // Bilateral chest / pectoral mounds (athletic plate-like pecs tucked smoothly inside lateral ribcage)
      if (py > 1.06 && py < 1.40 && pz > sliceCz - 0.02) {
        const dChestL = evalTeardropCheekSDF(px, py, pz, chestX, chestY, chestCenterZ, chestRx, chestRy, chestRz, 0.14);
        const dChestR = evalTeardropCheekSDF(px, py, pz, -chestX, chestY, chestCenterZ, chestRx, chestRy, chestRz, 0.14);
        dEnv = smoothMin(dEnv, Math.min(dChestL, dChestR), kChestTorso);
      }

      // Broad tall abdominal barrel for high fat presets (continuous convexity from lower sternum to pelvis)
      if (highBellyWeight > 0.01 && py > 0.78 && py < 1.28 && pz > sliceCz - 0.015) {
        const dBelly = evalTeardropCheekSDF(px, py, pz, 0, bellyY, bellyCenterZ, bellyRx, bellyRy, bellyRz, 0.0);
        dEnv = smoothMin(dEnv, dBelly, 0.086 + highBellyWeight * 0.038);
      }
    } else {
      const dOsteo = evalCompiledOsteoSDF(p, torsoCaps, torsoEllipsoids);
      const dVisc = evaluateVisceralCoreSDF(p, osteoProxies) - 0.012;
      dEnv = smoothMin(smoothMin(dOsteo, dVisc, 0.032), capsuleSDF(p, neckA, neckB, neckR), 0.032);
    }
    const mBlended = evalBlendedMuscleGridFast(p, muscleGrids.torso, muscleShellKTorso, GRID_PAD);
    const mExact = _mExact;
    _torsoExactMuscle = mExact;
    let d = dEnv;
    // Let the cervical cage + sculpted neck landmarks define the neck column: if hypertrophied
    // upper trapezius/shoulder muscles drive the envelope SDF they swallow the neck at 100% muscle.
    const neckMusFade = 1 - smoothstep01(neckBase[1] - 0.036, neckBase[1] - 0.004, py);
    const neckMusPush = (1 - neckMusFade) * 0.09;
    if (useMuscleShell && mBlended < Infinity && neckMusFade > 0.001) {
      d = smoothMin(dEnv, mBlended - fatShellTorso + neckMusPush, outerShellKTorso);
    }

    // Surface-tracking anterior midline sternal valley + smooth infrapectoral under-fold
    const antWeight = smoothstep01(sliceCz + 0.012, sliceCz + 0.070, pz);
    if (antWeight > 0.001) {
      const ax = px < 0 ? -px : px;
      const sternalEnvY =
        smoothstep01(chestY - chestRy * 0.72, chestY - chestRy * 0.18, py) *
        (1.0 - smoothstep01(chestY + chestRy * 0.25, chestY + chestRy * 0.82, py));
      if (sternalEnvY > 0.001 && ax < sternalHalfW * 3.0) {
        const u = ax / sternalHalfW;
        d += sternalDepth * Math.exp(-u * u * 1.15) * sternalEnvY * antWeight;
      }
      if (infraPecDepth > 0.0005) {
        const dyInfra = Math.abs(py - infraPecY);
        if (dyInfra < infraPecHalfH * 2.5) {
          const infraX =
            smoothstep01(0.020, 0.055, ax) *
            (1.0 - smoothstep01(chestX + chestRx * 0.55, chestX + chestRx * 1.15, ax));
          if (infraX > 0.001) {
            const uy = dyInfra / infraPecHalfH;
            d += infraPecDepth * Math.exp(-uy * uy * 1.35) * infraX * antWeight;
          }
        }
      }
    }

    // Surface-tracking posterior midline furrow (intergluteal cleft + lumbar/spinal groove)
    // Applies directly on posterior skin at ALL bodyFat levels (never buried inside at 142%–200%).
    const postWeight = smoothstep01(sliceCz - 0.01, sliceCz - 0.065, pz);
    if (postWeight > 0.001) {
      const ax = px < 0 ? -px : px;
      // Intergluteal cleft fades cleanly into smooth neutral perineum below and sacrum above
      const cleftEnvY =
        smoothstep01(hipY - 0.082 - Math.min(fatExtra, 2.2) * 0.012, hipY - 0.036, py) *
        (1.0 - smoothstep01(hipY + 0.048, hipY + 0.112, py));
      if (cleftEnvY > 0.001 && ax < cleftHalfW * 2.6) {
        const u = ax / cleftHalfW;
        d += cleftDepth * Math.exp(-u * u * 2.55) * cleftEnvY * postWeight;
      }
      // Subtle spinal / lumbar midline furrow above the sacrum
      const spineEnvY =
        smoothstep01(hipY + 0.055, hipY + 0.135, py) *
        (1.0 - smoothstep01(neckBase[1] - 0.14, neckBase[1] - 0.03, py));
      if (spineEnvY > 0.001 && ax < spineHalfW * 2.4) {
        const u = ax / spineHalfW;
        d += spineDepth * Math.exp(-u * u * 1.4) * spineEnvY * postWeight;
      }
      // Soft bilateral infragluteal fold under each butt cheek
      const dyFold = Math.abs(py - infraGluteY);
      if (dyFold < infraGluteHalfH * 2.2) {
        const foldX =
          smoothstep01(0.012, 0.048, ax) *
          (1.0 - smoothstep01(gluteX + gluteRx * 0.45, gluteX + gluteRx * 1.05, ax));
        if (foldX > 0.001) {
          const uy = dyFold / infraGluteHalfH;
          d += infraGluteDepth * Math.exp(-uy * uy * 1.6) * foldX * postWeight;
        }
      }
    }

    const crease = evalAdhesionCreaseDepth(px, py, pz, adhesions, 'torso');
    if (crease > 0 && pz >= sliceCz) {
      d += crease * 0.50 * (1.0 - roundWeight * 0.88);
    }

    if (mExact < Infinity && neckMusFade > 0.001) {
      d = smoothMin(d, mExact - minClearance + neckMusPush, 0.008);
    }
    // Anatomical landmark relief is carved on the final outer surface (after cage + muscle clamp)
    // so muscle bulges can never fill grooves such as the linea alba or tendinous intersections.
    d = sculpt.torso(p, d);
    return smoothMax(d, py - neckCut[1], 0.004);
  };

  const kLegMax = 0.050 + Math.min(fatExtra, 1.8) * 0.018;
  // A shoulder is a mobile joint, not a broad union of the upper arm and thorax.
  // Scale the blend modestly with fat/muscle so extreme bodies keep a readable deltoid transition.
  const kArmMax = 0.034 + Math.min(fatExtra, 1.8) * 0.012;

  const evalFullSkinSDF = (p: Vec3): number => {
    const px = p[0], py = p[1], pz = p[2];
    const xAbs = px < 0 ? -px : px;
    _torsoExactMuscle = Infinity;

    let dBody = py >= torsoMinY && xAbs <= torsoMaxX ? evalTorso(p) : Infinity;

    if (py <= legMaxY) {
      const inLegL = px >= legLBox[0] && px <= legLBox[2] && py >= legLBox[1] && py <= legLBox[3];
      const inLegR = px >= legRBox[0] && px <= legRBox[2] && py >= legRBox[1] && py <= legRBox[3];
      const dLegL = inLegL ? evalLeg(p, proxyLegL, muscleGrids.legL, hipL, kneeL, ankleL, shinDirL, 1) : Infinity;
      const dLegR = inLegR ? evalLeg(p, proxyLegR, muscleGrids.legR, hipR, kneeR, ankleR, shinDirR, -1) : Infinity;
      const legIsL = dLegL <= dLegR;
      const dLegs = legIsL ? dLegL : dLegR;
      if (dBody === Infinity) {
        dBody = dLegs;
      } else if (dLegs < Infinity) {
        const h = legIsL ? hipL : hipR;
        const td = legIsL ? thighDirL : thighDirR;
        const uLeg = (px - h[0]) * td[0] + (py - h[1]) * td[1] + (pz - h[2]) * td[2];
        const tLeg = 1 - clamp((uLeg - 0.01) / 0.160, 0, 1);
        const kLeg = kLegMax * tLeg * tLeg * (3 - 2 * tLeg);
        dBody = kLeg > 0.0005 ? smoothMin(dBody, dLegs, kLeg) : Math.min(dBody, dLegs);
      }

      if (py < hipY + 0.10 && py > hipY - 0.14 && xAbs <= torsoMaxX) {
        const crossCrease = evalAdhesionCreaseDepth(px, py, pz, adhesions);
        if (crossCrease > 0) {
          dBody += crossCrease * 0.36 * (1.0 - roundWeight * 0.88);
          if (_torsoExactMuscle < Infinity) {
            dBody = smoothMin(dBody, _torsoExactMuscle - minClearance, 0.008);
          }
        }
      }
    }

    const inArmL = px >= armLBox[0] && px <= armLBox[2] && py >= armLBox[1] && py <= armLBox[3];
    const inArmR = px >= armRBox[0] && px <= armRBox[2] && py >= armRBox[1] && py <= armRBox[3];
    if (inArmL || inArmR) {
      const dArmL = inArmL ? evalArm(p, proxyArmL, muscleGrids.armL, shoulderL, elbowL, wristL, wristDirL) : Infinity;
      const dArmR = inArmR ? evalArm(p, proxyArmR, muscleGrids.armR, shoulderR, elbowR, wristR, wristDirR) : Infinity;
      const armIsL = dArmL <= dArmR;
      const dArm = armIsL ? dArmL : dArmR;
      if (dBody === Infinity) {
        dBody = dArm;
      } else if (dArm < Infinity) {
        const sh = armIsL ? shoulderL : shoulderR;
        const ud = armIsL ? upperDirL : upperDirR;
        const uArm = (px - sh[0]) * ud[0] + (py - sh[1]) * ud[1] + (pz - sh[2]) * ud[2];
        const tArm = 1 - clamp((uArm - 0.008) / 0.135, 0, 1);
        const yArmT = clamp((py - (sh[1] - 0.145 - Math.min(fatExtra, 1.8) * 0.022)) / 0.120, 0, 1);
        const supBridgeT = smoothstep01(sh[1] - 0.030, sh[1] + 0.028, py);
        const kArmEff = kArmMax + supBridgeT * (0.016 + Math.min(musShift, 2.0) * 0.004);
        const kArm =
          kArmEff *
          (tArm * tArm * (3 - 2 * tArm)) *
          (yArmT * yArmT * (3 - 2 * yArmT));
        dBody = kArm > 0.0005 ? smoothMin(dBody, dArm, kArm) : Math.min(dBody, dArm);
      }
    }

    return dBody;
  };

  // Compute tight dynamic world-space bounding box
  const bMin: Vec3 = [Infinity, Infinity, Infinity];
  const bMax: Vec3 = [-Infinity, -Infinity, -Infinity];
  const expand = (v: Vec3, margin: number) => {
    if (v[0] - margin < bMin[0]) bMin[0] = v[0] - margin;
    if (v[1] - margin < bMin[1]) bMin[1] = v[1] - margin;
    if (v[2] - margin < bMin[2]) bMin[2] = v[2] - margin;
    if (v[0] + margin > bMax[0]) bMax[0] = v[0] + margin;
    if (v[1] + margin > bMax[1]) bMax[1] = v[1] + margin;
    if (v[2] + margin > bMax[2]) bMax[2] = v[2] + margin;
  };
  for (let i = 0; i < joints.length; i++) expand(joints[i].position, 0.09 + fatExtra * 0.035);
  const muscleBoxPad =
    0.035 + Math.max(0, Math.max(fatShellLimb, fatShellTorso) - 0.030);
  for (let i = 0; i < muscleProxies.length; i++) {
    const pr = muscleProxies[i];
    if (pr.min[0] - muscleBoxPad < bMin[0]) bMin[0] = pr.min[0] - muscleBoxPad;
    if (pr.min[1] - muscleBoxPad < bMin[1]) bMin[1] = pr.min[1] - muscleBoxPad;
    if (pr.min[2] - muscleBoxPad < bMin[2]) bMin[2] = pr.min[2] - muscleBoxPad;
    if (pr.max[0] + muscleBoxPad > bMax[0]) bMax[0] = pr.max[0] + muscleBoxPad;
    if (pr.max[1] + muscleBoxPad > bMax[1]) bMax[1] = pr.max[1] + muscleBoxPad;
    if (pr.max[2] + muscleBoxPad > bMax[2]) bMax[2] = pr.max[2] + muscleBoxPad;
  }
  for (let i = 0; i < skinBranches.length; i++) {
    const rings = skinBranches[i].rings;
    for (let j = 0; j < rings.length; j++) {
      const r = rings[j];
      const maxR = Math.max(r.radii[0], r.radii[1], r.radii[2], r.radii[3]);
      expand(r.center, maxR + 0.045);
    }
  }
  expand([gluteX, gluteY, gluteCenterZ], Math.max(gluteRx, gluteRy, gluteRz) + 0.045);
  expand([-gluteX, gluteY, gluteCenterZ], Math.max(gluteRx, gluteRy, gluteRz) + 0.045);
  expand([chestX, chestY, chestCenterZ], Math.max(chestRx, chestRy, chestRz) + 0.045);
  expand([-chestX, chestY, chestCenterZ], Math.max(chestRx, chestRy, chestRz) + 0.045);
  if (highBellyWeight > 0.01) {
    expand([0, bellyY, bellyCenterZ], Math.max(bellyRx, bellyRy, bellyRz) + 0.045);
  }
  bMin[1] = Math.min(bMin[1], Math.min(ankleL[1], ankleR[1]) - 0.035);
  bMax[1] = Math.max(bMax[1], neckCut[1] + 0.035);

  // Target uniform voxel pitch so wide Star/T-pose keeps crisp torso & limb resolution even at 200% fat
  const spanX = bMax[0] - bMin[0];
  const spanY = bMax[1] - bMin[1];
  const spanZ = bMax[2] - bMin[2];
  const isDense = Boolean(options.resolution);
  const targetPitch = isDense ? 0.012 : 0.0155;
  const res: [number, number, number] = isDense
    ? [
        Math.round(clamp(spanX / targetPitch, 76, 136)),
        Math.round(clamp(spanY / targetPitch, 96, 136)),
        Math.round(clamp(spanZ / targetPitch, 42, 76)),
      ]
    : [
        Math.round(clamp(spanX / targetPitch, 68, 108)),
        Math.round(clamp(spanY / targetPitch, 86, 108)),
        Math.round(clamp(spanZ / targetPitch, 36, 62)),
      ];
  const taubinPasses = Math.min(20, Math.round((options.smoothingIterations ?? 7) + roundWeight * 7));

  // Skip 4x finite-difference Newton projection: edge-crossing Surface Nets + volume-preserving Taubin
  // is already sub-millimeter accurate and avoids ~50,000 extra full-SDF evaluations.
  const extractedNets = extractSurfaceNetsMesh(
    evalFullSkinSDF,
    bMin,
    bMax,
    res[0],
    res[1],
    res[2],
    taubinPasses,
    false,
    true,
  );
  const debugTargetMesh = options.debugTargetMesh
    ? {
        positions: new Float32Array(extractedNets.positions),
        indices: new Uint32Array(extractedNets.indices),
      }
    : undefined;
  const debugTargetGrid = options.debugTargetMesh
    ? {
        field: new Float32Array(extractedNets.field),
        nx: extractedNets.nx,
        ny: extractedNets.ny,
        nz: extractedNets.nz,
        boundsMin: extractedNets.boundsMin,
        boundsMax: extractedNets.boundsMax,
      }
    : undefined;
  // Retopologize the skin surface to the project-owned quad-flow reference template,
  // fitted to the procedural skin SDF grid (including muscle/fat creases) instead of
  // shipping the unstructured Surface Nets dual topology.
  const fitJoints = {
    pelvis: pelvisJ,
    thorax: thoraxJ,
    neckBase,
    neckCut,
    shoulderL,
    elbowL,
    wristL,
    hipL,
    kneeL,
    ankleL,
    shoulderR,
    elbowR,
    wristR,
    hipR,
    kneeR,
    ankleR,
  };
  const extracted = fitSkinTopologyTemplate(
    extractedNets.positions,
    bodyFat,
    muscleMass,
    extractedNets,
    fitJoints,
    { targetIndices: extractedNets.indices },
  );

  // Fast pose-independent anatomical zone classification (O(1) per vertex using skeletal capsules + axial projection)
  const vCount = extracted.positions.length / 3;
  const vertexZones = new Uint8Array(vCount);
  const vp: Vec3 = [0, 0, 0];

  for (let v = 0; v < vCount; v++) {
    const v3 = v * 3;
    const x = extracted.positions[v3];
    const y = extracted.positions[v3 + 1];
    const z = extracted.positions[v3 + 2];
    vp[0] = x; vp[1] = y; vp[2] = z;

    const isLeft = x >= 0;
    const sh = isLeft ? shoulderL : shoulderR;
    const el = isLeft ? elbowL : elbowR;
    const wr = isLeft ? wristL : wristR;
    const uDir = isLeft ? upperDirL : upperDirR;
    const fDir = isLeft ? wristDirL : wristDirR;
    const hip = isLeft ? hipL : hipR;
    const knee = isLeft ? kneeL : kneeR;
    const ankle = isLeft ? ankleL : ankleR;
    const tDir = isLeft ? thighDirL : thighDirR;
    const sDir = isLeft ? shinDirL : shinDirR;

    const dTorsoAxis = capsuleSDF(vp, pelvisJ, neckCut, 0.095 * sf.ribScaleX);
    const dArmAxis = Math.min(
      capsuleSDF(vp, sh, el, 0.032),
      capsuleSDF(vp, el, wr, 0.025),
    );
    const dLegAxis = Math.min(
      capsuleSDF(vp, hip, knee, 0.042),
      capsuleSDF(vp, knee, ankle, 0.030),
    );
    const armProxy = isLeft ? proxyArmL : proxyArmR;
    const legProxy = isLeft ? proxyLegL : proxyLegR;
    const dTorsoB = proxyTorso ? evalSingleBranchSDF(vp, proxyTorso) : dTorsoAxis;
    const dArmB = armProxy ? evalSingleBranchSDF(vp, armProxy) : dArmAxis;
    const dLegB = legProxy ? evalSingleBranchSDF(vp, legProxy) : dLegAxis;
    const uArm = (x - sh[0]) * uDir[0] + (y - sh[1]) * uDir[1] + (z - sh[2]) * uDir[2];
    const uFore = (x - el[0]) * fDir[0] + (y - el[1]) * fDir[1] + (z - el[2]) * fDir[2];
    const uLeg = (x - hip[0]) * tDir[0] + (y - hip[1]) * tDir[1] + (z - hip[2]) * tDir[2];
    const uShin = (x - knee[0]) * sDir[0] + (y - knee[1]) * sDir[1] + (z - knee[2]) * sDir[2];
    const hipCreaseY = getHipCreaseY(vp);

    const isHighGluteMound = z < hip[2] - 0.028 && y > hip[1] - 0.025;
    const isMedialGluteBack = z < hip[2] - 0.015 && Math.abs(x) < 0.056 && y > hip[1] - 0.115;
    const shoulderCollarSpan = 0.100 + Math.min(fatExtra, 2.0) * 0.018;
    const hipCollarSpan = 0.088 + Math.min(fatExtra, 2.0) * 0.018;
    const armMinAxial = -0.058;
    if (
      dArmB < dTorsoB &&
      dArmB < dLegB &&
      uArm > armMinAxial &&
      dArmAxis < 0.16 + fatExtra * 0.065 + musShift * 0.03
    ) {
      if (uFore > 0.008) {
        vertexZones[v] = isLeft ? SKIN_ZONE_FOREARM_L : SKIN_ZONE_FOREARM_R;
      } else if (uArm < shoulderCollarSpan) {
        vertexZones[v] = isLeft ? SKIN_ZONE_SHOULDER_L : SKIN_ZONE_SHOULDER_R;
      } else {
        vertexZones[v] = isLeft ? SKIN_ZONE_UPPER_ARM_L : SKIN_ZONE_UPPER_ARM_R;
      }
    } else if (
      !isMedialGluteBack &&
      !isHighGluteMound &&
      dLegB < dTorsoB &&
      dLegB < dArmB &&
      (uLeg > -0.035 || y < hipCreaseY - 0.018)
    ) {
      if (uShin > 0.008) {
        vertexZones[v] = isLeft ? SKIN_ZONE_SHIN_L : SKIN_ZONE_SHIN_R;
      } else if (uLeg < hipCollarSpan || (y > hipCreaseY - 0.040 && uLeg < hipCollarSpan + 0.035)) {
        vertexZones[v] = isLeft ? SKIN_ZONE_HIP_CREASE_L : SKIN_ZONE_HIP_CREASE_R;
      } else {
        vertexZones[v] = isLeft ? SKIN_ZONE_THIGH_L : SKIN_ZONE_THIGH_R;
      }
    } else if (y < pelvisJ[1] + 0.088) {
      vertexZones[v] = SKIN_ZONE_PELVIS_ABDOMEN;
    } else if (y < thoraxJ[1] - 0.103) {
      vertexZones[v] = SKIN_ZONE_WAIST_MID_TORSO;
    } else if (y < neckBase[1] - 0.060) {
      vertexZones[v] = SKIN_ZONE_CHEST_THORAX;
    } else {
      vertexZones[v] = SKIN_ZONE_TRAPS_NECK;
    }
  }

  return {
    positions: extracted.positions,
    normals: extracted.normals,
    indices: extracted.indices,
    vertexZones,
    bodyFat,
    muscleMass,
    ...(debugTargetMesh ? { targetMesh: debugTargetMesh } : {}),
    ...(debugTargetGrid ? { targetGrid: debugTargetGrid } : {}),
  };
}
