/*
 * Purpose: Muscle soft-body simulation buffers plus per-frame stepping.
 * Inputs: MuscleDef[], skeleton bone/joint data, osteology proxies, poke input.
 * Outputs: MuscleSimBuffers and stepped per-vertex displacement state.
 * To change muscle rest-shape geometry, edit muscleGeometry.ts; not this file.
 */
import { clamp } from './math';
import { isShaftHuggingLimbMuscle } from './muscleDeformation';
import { isDeepOsteologyMuscle } from './muscles';
import {
  createOsteoSdfFlatCache,
  evalOsteoSdfFlat,
  getJointMap,
  prepareOsteoSdfFlatCache,
} from './skeleton';
import type { OsteoSdfFlatCache } from './skeleton';
import type { ActivePokeInput } from './pokeProbe';
import type {
  MuscleDef,
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
} from './types';

export { deformMuscleMeshData, prepareMuscleBoneDualQuats } from './muscleDeformation';

export interface MuscleSimBuffers {
  muscleCount: number;
  /** Rest origin-to-insertion chord length (m) for each muscle */
  restLengths: Float32Array;
  /** Current posed origin-to-insertion chord length (m) */
  currentLengths: Float32Array;
  /** L_current / L_rest ratio */
  stretchRatios: Float32Array;
  /** Volume-conserving radial contraction bulge (+ on shortening, - on stretch) */
  contractionBulges: Float32Array;
  /** Per-frame [0..1] neural recruitment signal supplied by the animation/controller. */
  activationLevels: Float32Array;
  /** World-space damped inertial muscle belly lag displacement (3 * M) */
  bellyLag: Float32Array;
  /** World-space muscle belly velocity (3 * M) */
  bellyVel: Float32Array;
  /** Previous posed mid-belly world center (3 * M) */
  prevCenters: Float32Array;
  /** Previous filtered mid-belly velocity (3 * M) */
  prevVel: Float32Array;
  /** Inward poke indentation transmitted through deep fat onto muscle belly (m) */
  pokeIndent: Float32Array;
  /** Live radial osteological clearance push so flexing muscles wrap cleanly around bones (3 * M) */
  boneWrapPush: Float32Array;
  /** Proximal bone index per muscle */
  proxBoneIndices: Int16Array;
  /** Distal insertion bone index per muscle (equals proxBoneIndices when mono-articular) */
  distBoneIndices: Int16Array;
  /** Packed static station endpoints (first/last/mid/lat, 12 floats per muscle). */
  stationCoords: Float32Array;
  /** Four centerline anchors for long thorax-to-humerus latissimus paths. */
  stationPathCoords: Float32Array;
  /** Precomputed base compliance `clamp(0.12 + rMid * 2.1, 0.11, 0.42)`. */
  baseCompliance: Float32Array;
  /** Bitflags per muscle: 1=mover, 2=shaftHugging, 4=checkOsteo, 8=bridgesAxilla, 16=latTensionPath. */
  flags: Uint8Array;
  stepCounter: number;
  hasPrevFrame: boolean;
  /** Flat per-frame osteology SDF cache prepared once per updateOsteoWrap step. */
  osteoFlatCache?: OsteoSdfFlatCache | null;
}

const FLAG_MOVER = 1;
const FLAG_SHAFT = 2;
const FLAG_CHECK_OSTEO = 4;
const FLAG_BRIDGES_AXILLA = 8;
const FLAG_LAT_TENSION_PATH = 16;

const _wrapScratch = new Float32Array(4);
const _boneIdxCache = new WeakMap<SkeletonBone[], Map<string, number>>();
const _jointMapCache = new WeakMap<SkeletonJoint[], Map<string, SkeletonJoint>>();

function getCachedBoneIndexMap(bones: SkeletonBone[]): Map<string, number> {
  let map = _boneIdxCache.get(bones);
  if (!map) {
    map = new Map<string, number>();
    for (let i = 0; i < bones.length; i++) {
      map.set(bones[i].id, i);
    }
    _boneIdxCache.set(bones, map);
  }
  return map;
}

function getCachedJointMap(joints: SkeletonJoint[]): Map<string, SkeletonJoint> {
  let map = _jointMapCache.get(joints);
  if (!map) {
    map = getJointMap(joints);
    _jointMapCache.set(joints, map);
  }
  return map;
}

function evalWrapPushInto(
  wx: number,
  wy: number,
  wz: number,
  minClear: number,
  cache: OsteoSdfFlatCache,
): number {
  const dOsteo = evalOsteoSdfFlat(cache, wx, wy, wz);
  if (dOsteo >= minClear) return 0;
  const eps = 0.006;
  const gx = evalOsteoSdfFlat(cache, wx + eps, wy, wz) - evalOsteoSdfFlat(cache, wx - eps, wy, wz);
  const gy = evalOsteoSdfFlat(cache, wx, wy + eps, wz) - evalOsteoSdfFlat(cache, wx, wy - eps, wz);
  const gz = evalOsteoSdfFlat(cache, wx, wy, wz + eps) - evalOsteoSdfFlat(cache, wx, wy, wz - eps);
  const gLen = Math.sqrt(gx * gx + gy * gy + gz * gz);
  if (gLen <= 1e-5) return 0;
  const push = clamp(minClear - dOsteo, 0, 0.022);
  const s = push / gLen;
  _wrapScratch[0] = gx * s;
  _wrapScratch[1] = gy * s;
  _wrapScratch[2] = gz * s;
  return push;
}

/**
 * Allocates zero-GC live biomechanical buffers for bone-driven muscle contraction,
 * inertial belly lag, live osteological wrapping, and deep poke compression feedback.
 */
export function createMuscleSimBuffers(
  muscles: MuscleDef[],
  bones: SkeletonBone[],
): MuscleSimBuffers {
  const mCount = muscles.length;
  const boneIdxById = getCachedBoneIndexMap(bones);

  const restLengths = new Float32Array(mCount);
  const currentLengths = new Float32Array(mCount);
  const stretchRatios = new Float32Array(mCount).fill(1);
  const proxBoneIndices = new Int16Array(mCount);
  const distBoneIndices = new Int16Array(mCount);
  const prevCenters = new Float32Array(mCount * 3);
  const stationCoords = new Float32Array(mCount * 12);
  const stationPathCoords = new Float32Array(mCount * 12);
  const baseCompliance = new Float32Array(mCount);
  const flags = new Uint8Array(mCount);

  for (let i = 0; i < mCount; i++) {
    const mus = muscles[i];
    const pIdx = boneIdxById.get(mus.boneId) ?? 0;
    const dIdx = boneIdxById.get(mus.distalBoneId ?? mus.boneId) ?? pIdx;
    proxBoneIndices[i] = pIdx;
    distBoneIndices[i] = dIdx;

    const stLen = mus.stations.length;
    const first = mus.stations[0]?.center ?? [0, 1, 0];
    const last = mus.stations[stLen - 1]?.center ?? first;
    const midIdx = stLen >> 1;
    const mid = mus.stations[midIdx]?.center ?? first;
    const latIdx = Math.max(midIdx, stLen - 2);
    const lat = mus.stations[latIdx]?.center ?? mid;

    const cOff = i * 12;
    const baseMuscleId = mus.id.replace(/_[LRC]$/, '');
    const latTensionPath = dIdx !== pIdx && (baseMuscleId === 'lat' || baseMuscleId === 'latLat');
    const pathIndices = latTensionPath
      ? [0, 1, stLen - 2, stLen - 1]
      : [0, Math.min(1, stLen - 1), midIdx, stLen - 1];
    for (let pathIndex = 0; pathIndex < 4; pathIndex++) {
      const point = mus.stations[pathIndices[pathIndex]]?.center ?? first;
      const pathOffset = cOff + pathIndex * 3;
      stationPathCoords[pathOffset] = point[0];
      stationPathCoords[pathOffset + 1] = point[1];
      stationPathCoords[pathOffset + 2] = point[2];
    }

    stationCoords[cOff] = first[0];
    stationCoords[cOff + 1] = first[1];
    stationCoords[cOff + 2] = first[2];
    stationCoords[cOff + 3] = last[0];
    stationCoords[cOff + 4] = last[1];
    stationCoords[cOff + 5] = last[2];
    stationCoords[cOff + 6] = mid[0];
    stationCoords[cOff + 7] = mid[1];
    stationCoords[cOff + 8] = mid[2];
    stationCoords[cOff + 9] = lat[0];
    stationCoords[cOff + 10] = lat[1];
    stationCoords[cOff + 11] = lat[2];

    let len = 0;
    if (latTensionPath) {
      for (let pathIndex = 0; pathIndex < 3; pathIndex++) {
        const a = cOff + pathIndex * 3;
        const b = a + 3;
        len += Math.hypot(
          stationPathCoords[b] - stationPathCoords[a],
          stationPathCoords[b + 1] - stationPathCoords[a + 1],
          stationPathCoords[b + 2] - stationPathCoords[a + 2],
        );
      }
    } else {
      len = Math.hypot(last[0] - first[0], last[1] - first[1], last[2] - first[2]);
    }
    len = Math.max(0.04, len);
    restLengths[i] = len;
    currentLengths[i] = len;

    prevCenters[i * 3] = mid[0];
    prevCenters[i * 3 + 1] = mid[1];
    prevCenters[i * 3 + 2] = mid[2];

    const rMid = mus.stations[midIdx]?.radii[0] ?? 0.025;
    baseCompliance[i] = clamp(0.12 + rMid * 2.1, 0.11, 0.42);

    let f = 0;
    const reg = mus.region;
    if (
      reg === 'arm' || reg === 'shoulder' || reg === 'thorax' || reg === 'abdomen' ||
      reg === 'back' || reg === 'thigh' || reg === 'calf' || reg === 'pelvis'
    ) {
      f |= FLAG_MOVER;
    }
    if (isShaftHuggingLimbMuscle(mus)) f |= FLAG_SHAFT;
    if (latTensionPath) f |= FLAG_LAT_TENSION_PATH;
    if (reg !== 'neck' && !isDeepOsteologyMuscle(mus.id)) {
      f |= FLAG_CHECK_OSTEO;
      if (
        dIdx !== pIdx &&
        (mus.distalBoneId === 'b_upperArmL' || mus.distalBoneId === 'b_upperArmR') &&
        (reg === 'thorax' || reg === 'back' || reg === 'shoulder')
      ) {
        f |= FLAG_BRIDGES_AXILLA;
      }
    }
    flags[i] = f;
  }

  return {
    muscleCount: mCount,
    restLengths,
    currentLengths,
    stretchRatios,
    contractionBulges: new Float32Array(mCount),
    activationLevels: new Float32Array(mCount),
    bellyLag: new Float32Array(mCount * 3),
    bellyVel: new Float32Array(mCount * 3),
    prevCenters,
    prevVel: new Float32Array(mCount * 3),
    pokeIndent: new Float32Array(mCount),
    boneWrapPush: new Float32Array(mCount * 3),
    proxBoneIndices,
    distBoneIndices,
    stationCoords,
    stationPathCoords,
    baseCompliance,
    flags,
    stepCounter: 0,
    hasPrevFrame: false,
  };
}

export function resetMuscleSimBuffers(sim: MuscleSimBuffers): void {
  sim.stretchRatios.fill(1);
  sim.currentLengths.set(sim.restLengths);
  sim.contractionBulges.fill(0);
  sim.activationLevels.fill(0);
  sim.bellyLag.fill(0);
  sim.bellyVel.fill(0);
  sim.prevVel.fill(0);
  sim.pokeIndent.fill(0);
  sim.boneWrapPush.fill(0);
  sim.stepCounter = 0;
  sim.hasPrevFrame = false;
}

/**
 * Steps Bone -> Muscle biomechanics with zero per-frame allocations.
 */
export function stepMuscleSimulation(
  sim: MuscleSimBuffers,
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
  boneSkinMatrices: Float32Array,
  osteoProxies: readonly OsteologyProxy[],
  dtRaw: number,
  jiggleScale: number,
  running: boolean,
  poke: ActivePokeInput | null = null,
): void {
  const mCount = muscles.length;
  if (mCount === 0 || mCount !== sim.muscleCount) return;

  const dt = Math.min(Math.max(dtRaw, 0.004), 0.04);
  const invDt = 1 / dt;
  const bulgeAlpha = 1 - Math.exp(-dt / 0.04);
  const pokeAlpha = 1 - Math.exp(-dt / 0.05);
  const velFilterAlpha = 1 - Math.exp(-dt / 0.032);
  const oneMinusVelAlpha = 1 - velFilterAlpha;
  const firstFrame = !sim.hasPrevFrame;
  const updateOsteoWrap = firstFrame || (sim.stepCounter % 3) === 0;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.018);

  let osteoCache = sim.osteoFlatCache ?? null;
  if (updateOsteoWrap) {
    const jointMap = getCachedJointMap(joints);
    if (!osteoCache || osteoCache.bonesRef !== bones || osteoCache.proxiesRef !== osteoProxies) {
      osteoCache = createOsteoSdfFlatCache(bones, osteoProxies, getCachedBoneIndexMap(bones), joints);
      sim.osteoFlatCache = osteoCache;
    }
    prepareOsteoSdfFlatCache(osteoCache, joints, jointMap, boneSkinMatrices);
  }

  const omega = 56.0;
  const omegaSq = omega * omega;
  const zeta = running ? 1.05 : 1.25;
  const damp = 2.0 * zeta * omega;
  const invDenom = 1.0 / (1.0 + damp * dt + omegaSq * dt * dt);
  const jScale = clamp(jiggleScale, 0, 2.5);

  const {
    proxBoneIndices,
    distBoneIndices,
    stationCoords,
    stationPathCoords,
    baseCompliance,
    flags,
    restLengths,
    currentLengths,
    stretchRatios,
    contractionBulges,
    activationLevels,
    boneWrapPush,
    prevCenters,
    prevVel,
    bellyLag,
    bellyVel,
    pokeIndent,
  } = sim;

  for (let i = 0; i < mCount; i++) {
    const pIdx = proxBoneIndices[i];
    const dIdx = distBoneIndices[i];
    const pOff = pIdx * 16;
    const dOff = dIdx * 16;
    const i3 = i * 3;
    const cOff = i * 12;
    const f = flags[i];

    const f0 = stationCoords[cOff], f1 = stationCoords[cOff + 1], f2 = stationCoords[cOff + 2];
    const l0 = stationCoords[cOff + 3], l1 = stationCoords[cOff + 4], l2 = stationCoords[cOff + 5];
    const m0 = stationCoords[cOff + 6], m1 = stationCoords[cOff + 7], m2 = stationCoords[cOff + 8];

    const ox = boneSkinMatrices[pOff] * f0 + boneSkinMatrices[pOff + 4] * f1 + boneSkinMatrices[pOff + 8] * f2 + boneSkinMatrices[pOff + 12];
    const oy = boneSkinMatrices[pOff + 1] * f0 + boneSkinMatrices[pOff + 5] * f1 + boneSkinMatrices[pOff + 9] * f2 + boneSkinMatrices[pOff + 13];
    const oz = boneSkinMatrices[pOff + 2] * f0 + boneSkinMatrices[pOff + 6] * f1 + boneSkinMatrices[pOff + 10] * f2 + boneSkinMatrices[pOff + 14];

    const ix = boneSkinMatrices[dOff] * l0 + boneSkinMatrices[dOff + 4] * l1 + boneSkinMatrices[dOff + 8] * l2 + boneSkinMatrices[dOff + 12];
    const iy = boneSkinMatrices[dOff + 1] * l0 + boneSkinMatrices[dOff + 5] * l1 + boneSkinMatrices[dOff + 9] * l2 + boneSkinMatrices[dOff + 13];
    const iz = boneSkinMatrices[dOff + 2] * l0 + boneSkinMatrices[dOff + 6] * l1 + boneSkinMatrices[dOff + 10] * l2 + boneSkinMatrices[dOff + 14];

    let curLen = Math.hypot(ix - ox, iy - oy, iz - oz);
    if ((f & FLAG_LAT_TENSION_PATH) !== 0) {
      let prevX = ox, prevY = oy, prevZ = oz;
      curLen = 0;
      for (let pathIndex = 1; pathIndex < 4; pathIndex++) {
        const pathOffset = cOff + pathIndex * 3;
        const anchorBone = pathIndex === 3 ? dIdx : pIdx;
        const px = boneSkinMatrices[anchorBone * 16] * stationPathCoords[pathOffset] +
          boneSkinMatrices[anchorBone * 16 + 4] * stationPathCoords[pathOffset + 1] +
          boneSkinMatrices[anchorBone * 16 + 8] * stationPathCoords[pathOffset + 2] +
          boneSkinMatrices[anchorBone * 16 + 12];
        const py = boneSkinMatrices[anchorBone * 16 + 1] * stationPathCoords[pathOffset] +
          boneSkinMatrices[anchorBone * 16 + 5] * stationPathCoords[pathOffset + 1] +
          boneSkinMatrices[anchorBone * 16 + 9] * stationPathCoords[pathOffset + 2] +
          boneSkinMatrices[anchorBone * 16 + 13];
        const pz = boneSkinMatrices[anchorBone * 16 + 2] * stationPathCoords[pathOffset] +
          boneSkinMatrices[anchorBone * 16 + 6] * stationPathCoords[pathOffset + 1] +
          boneSkinMatrices[anchorBone * 16 + 10] * stationPathCoords[pathOffset + 2] +
          boneSkinMatrices[anchorBone * 16 + 14];
        curLen += Math.hypot(px - prevX, py - prevY, pz - prevZ);
        prevX = px; prevY = py; prevZ = pz;
      }
    }
    curLen = Math.max(0.035, curLen);
    currentLengths[i] = curLen;

    const prevRatio = stretchRatios[i];
    const ratio = clamp(curLen / restLengths[i], 0.72, 1.32);
    stretchRatios[i] = ratio;

    const ratioRate = !firstFrame && running ? (ratio - prevRatio) * invDt : 0;
    const concentricImpulse = clamp(-ratioRate * 0.14, 0, 0.11);
    const isActiveShortening = ratio < 1.0;
    const poissonExp = isActiveShortening ? -0.68 : -0.40;
    const activeFlexBoost = isActiveShortening
      ? 0.055 * clamp((1.0 - ratio) / 0.08, 0, 1)
      : 0;
    const activation = clamp(activationLevels[i], 0, 1);
    const activationBulge = activation * (
      0.052 + 0.045 * clamp((1.0 - ratio) / 0.10, 0, 1)
    );
    const postureTone = running && (f & FLAG_MOVER) !== 0 ? 0.032 : 0;
    const targetBulge = clamp(
      Math.pow(ratio, poissonExp) - 1.0 + activeFlexBoost + activationBulge + concentricImpulse + postureTone,
      -0.14,
      0.34,
    );
    contractionBulges[i] += (targetBulge - contractionBulges[i]) * bulgeAlpha;

    let mx = boneSkinMatrices[pOff] * m0 + boneSkinMatrices[pOff + 4] * m1 + boneSkinMatrices[pOff + 8] * m2 + boneSkinMatrices[pOff + 12];
    let my = boneSkinMatrices[pOff + 1] * m0 + boneSkinMatrices[pOff + 5] * m1 + boneSkinMatrices[pOff + 9] * m2 + boneSkinMatrices[pOff + 13];
    let mz = boneSkinMatrices[pOff + 2] * m0 + boneSkinMatrices[pOff + 6] * m1 + boneSkinMatrices[pOff + 10] * m2 + boneSkinMatrices[pOff + 14];
    if (dIdx !== pIdx) {
      const mdx = boneSkinMatrices[dOff] * m0 + boneSkinMatrices[dOff + 4] * m1 + boneSkinMatrices[dOff + 8] * m2 + boneSkinMatrices[dOff + 12];
      const mdy = boneSkinMatrices[dOff + 1] * m0 + boneSkinMatrices[dOff + 5] * m1 + boneSkinMatrices[dOff + 9] * m2 + boneSkinMatrices[dOff + 13];
      const mdz = boneSkinMatrices[dOff + 2] * m0 + boneSkinMatrices[dOff + 6] * m1 + boneSkinMatrices[dOff + 10] * m2 + boneSkinMatrices[dOff + 14];
      const distW = (f & FLAG_SHAFT) !== 0 ? 0.06 : 0.38;
      const proxW = 1 - distW;
      mx = mx * proxW + mdx * distW;
      my = my * proxW + mdy * distW;
      mz = mz * proxW + mdz * distW;
    }

    if (updateOsteoWrap && osteoCache) {
      let wrapX = 0;
      let wrapY = 0;
      let wrapZ = 0;
      if ((f & FLAG_CHECK_OSTEO) !== 0) {
        const mPush = evalWrapPushInto(mx, my, mz, 0.005, osteoCache);
        if (mPush > 0) {
          wrapX = _wrapScratch[0];
          wrapY = _wrapScratch[1];
          wrapZ = _wrapScratch[2];
        }
        if ((f & FLAG_BRIDGES_AXILLA) !== 0) {
          const a0 = stationCoords[cOff + 9], a1 = stationCoords[cOff + 10], a2 = stationCoords[cOff + 11];
          const lpx = boneSkinMatrices[pOff] * a0 + boneSkinMatrices[pOff + 4] * a1 + boneSkinMatrices[pOff + 8] * a2 + boneSkinMatrices[pOff + 12];
          const lpy = boneSkinMatrices[pOff + 1] * a0 + boneSkinMatrices[pOff + 5] * a1 + boneSkinMatrices[pOff + 9] * a2 + boneSkinMatrices[pOff + 13];
          const lpz = boneSkinMatrices[pOff + 2] * a0 + boneSkinMatrices[pOff + 6] * a1 + boneSkinMatrices[pOff + 10] * a2 + boneSkinMatrices[pOff + 14];
          const ldx2 = boneSkinMatrices[dOff] * a0 + boneSkinMatrices[dOff + 4] * a1 + boneSkinMatrices[dOff + 8] * a2 + boneSkinMatrices[dOff + 12];
          const ldy2 = boneSkinMatrices[dOff + 1] * a0 + boneSkinMatrices[dOff + 5] * a1 + boneSkinMatrices[dOff + 9] * a2 + boneSkinMatrices[dOff + 13];
          const ldz2 = boneSkinMatrices[dOff + 2] * a0 + boneSkinMatrices[dOff + 6] * a1 + boneSkinMatrices[dOff + 10] * a2 + boneSkinMatrices[dOff + 14];
          const tPush = evalWrapPushInto(
            lpx * 0.55 + ldx2 * 0.45,
            lpy * 0.55 + ldy2 * 0.45,
            lpz * 0.55 + ldz2 * 0.45,
            0.008,
            osteoCache,
          );
          if (tPush > mPush) {
            wrapX = _wrapScratch[0];
            wrapY = _wrapScratch[1];
            wrapZ = _wrapScratch[2];
          }
        }
      }
      const wrapBlend = firstFrame ? 0.35 : 0.72;
      boneWrapPush[i3] += (wrapX - boneWrapPush[i3]) * wrapBlend;
      boneWrapPush[i3 + 1] += (wrapY - boneWrapPush[i3 + 1]) * wrapBlend;
      boneWrapPush[i3 + 2] += (wrapZ - boneWrapPush[i3 + 2]) * wrapBlend;
    }

    let ax = 0;
    let ay = 0;
    let az = 0;
    if (firstFrame || !running) {
      prevCenters[i3] = mx;
      prevCenters[i3 + 1] = my;
      prevCenters[i3 + 2] = mz;
      prevVel[i3] = 0;
      prevVel[i3 + 1] = 0;
      prevVel[i3 + 2] = 0;
    } else {
      const vxInst = (mx - prevCenters[i3]) * invDt;
      const vyInst = (my - prevCenters[i3 + 1]) * invDt;
      const vzInst = (mz - prevCenters[i3 + 2]) * invDt;
      const pvx = prevVel[i3], pvy = prevVel[i3 + 1], pvz = prevVel[i3 + 2];
      const svx = pvx * oneMinusVelAlpha + vxInst * velFilterAlpha;
      const svy = pvy * oneMinusVelAlpha + vyInst * velFilterAlpha;
      const svz = pvz * oneMinusVelAlpha + vzInst * velFilterAlpha;
      const rawAx = (svx - pvx) * invDt;
      const rawAy = (svy - pvy) * invDt;
      const rawAz = (svz - pvz) * invDt;
      ax = (rawAx * 18) / Math.sqrt(324 + rawAx * rawAx);
      ay = (rawAy * 24) / Math.sqrt(576 + rawAy * rawAy);
      az = (rawAz * 18) / Math.sqrt(324 + rawAz * rawAz);
      prevCenters[i3] = mx;
      prevCenters[i3 + 1] = my;
      prevCenters[i3 + 2] = mz;
      prevVel[i3] = svx;
      prevVel[i3 + 1] = svy;
      prevVel[i3 + 2] = svz;
    }

    const compliance = baseCompliance[i] * jScale;
    let bx = bellyLag[i3], by = bellyLag[i3 + 1], bz = bellyLag[i3 + 2];
    let bvx = bellyVel[i3], bvy = bellyVel[i3 + 1], bvz = bellyVel[i3 + 2];

    bvx = (bvx + (-ax * compliance - omegaSq * bx) * dt) * invDenom;
    bvy = (bvy + (-ay * compliance - omegaSq * by) * dt) * invDenom;
    bvz = (bvz + (-az * compliance - omegaSq * bz) * dt) * invDenom;
    bx += bvx * dt;
    by += bvy * dt;
    bz += bvz * dt;

    const lagSq = bx * bx + by * by + bz * bz;
    if (lagSq > 0.011 * 0.011) {
      const s = 0.011 / Math.sqrt(lagSq);
      bx *= s; by *= s; bz *= s;
      bvx *= 0.65; bvy *= 0.65; bvz *= 0.65;
    }
    bellyLag[i3] = bx;
    bellyLag[i3 + 1] = by;
    bellyLag[i3 + 2] = bz;
    bellyVel[i3] = bvx;
    bellyVel[i3 + 1] = bvy;
    bellyVel[i3 + 2] = bvz;

    let targetPoke = 0;
    if (pokeActive && poke) {
      const pokeReach = poke.radius + 0.05;
      const pdx = mx - poke.worldPos[0], pdy = my - poke.worldPos[1], pdz = mz - poke.worldPos[2];
      const pdSq = pdx * pdx + pdy * pdy + pdz * pdz;
      if (pdSq < pokeReach * pokeReach) {
        const falloff = 0.5 * (1 + Math.cos(Math.PI * (Math.sqrt(pdSq) / pokeReach)));
        targetPoke = clamp((poke.depth - 0.018) * 0.32 * falloff, 0, 0.016);
      }
    }
    pokeIndent[i] += (targetPoke - pokeIndent[i]) * pokeAlpha;
  }

  sim.hasPrevFrame = true;
  sim.stepCounter++;
}
