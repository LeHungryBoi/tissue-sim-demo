/*
 * Purpose: Muscle soft-body simulation buffers plus per-frame stepping.
 * Inputs: MuscleDef[], skeleton bone/joint data, osteology proxies, poke input.
 * Outputs: MuscleSimBuffers and stepped per-vertex displacement state.
 * To change muscle rest-shape geometry, edit muscleGeometry.ts; not this file.
 */
import { clamp } from './math';
import { isShaftHuggingLimbMuscle } from './muscleDeformation';
import { isDeepOsteologyMuscle } from './muscles';
import { evaluateOsteologySDF, getJointMap } from './skeleton';
import type { ActivePokeInput } from './pokeProbe';
import type {
  MuscleDef,
  OsteologyProxy,
  SkeletonBone,
  SkeletonJoint,
  Vec3,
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
  hasPrevFrame: boolean;
}

const _sdfScratch: Vec3 = [0, 0, 0];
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

function evalOsteoAt(
  x: number,
  y: number,
  z: number,
  bones: SkeletonBone[],
  jointMap: Map<string, SkeletonJoint>,
  osteoProxies: readonly OsteologyProxy[],
  boneSkinMatrices: Float32Array,
  boneIdxById: Map<string, number>,
): number {
  _sdfScratch[0] = x;
  _sdfScratch[1] = y;
  _sdfScratch[2] = z;
  return evaluateOsteologySDF(_sdfScratch, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById);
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

  for (let i = 0; i < mCount; i++) {
    const mus = muscles[i];
    const pIdx = boneIdxById.get(mus.boneId) ?? 0;
    const dIdx = boneIdxById.get(mus.distalBoneId ?? mus.boneId) ?? pIdx;
    proxBoneIndices[i] = pIdx;
    distBoneIndices[i] = dIdx;

    const first = mus.stations[0]?.center ?? [0, 1, 0];
    const last = mus.stations[mus.stations.length - 1]?.center ?? first;
    const mid = mus.stations[Math.floor(mus.stations.length / 2)]?.center ?? first;
    const len = Math.max(
      0.04,
      Math.hypot(last[0] - first[0], last[1] - first[1], last[2] - first[2]),
    );
    restLengths[i] = len;
    currentLengths[i] = len;

    prevCenters[i * 3] = mid[0];
    prevCenters[i * 3 + 1] = mid[1];
    prevCenters[i * 3 + 2] = mid[2];
  }

  return {
    muscleCount: mCount,
    restLengths,
    currentLengths,
    stretchRatios,
    contractionBulges: new Float32Array(mCount),
    bellyLag: new Float32Array(mCount * 3),
    bellyVel: new Float32Array(mCount * 3),
    prevCenters,
    prevVel: new Float32Array(mCount * 3),
    pokeIndent: new Float32Array(mCount),
    boneWrapPush: new Float32Array(mCount * 3),
    proxBoneIndices,
    distBoneIndices,
    hasPrevFrame: false,
  };
}

export function resetMuscleSimBuffers(sim: MuscleSimBuffers): void {
  sim.stretchRatios.fill(1);
  sim.currentLengths.set(sim.restLengths);
  sim.contractionBulges.fill(0);
  sim.bellyLag.fill(0);
  sim.bellyVel.fill(0);
  sim.prevVel.fill(0);
  sim.pokeIndent.fill(0);
  sim.boneWrapPush.fill(0);
  sim.hasPrevFrame = false;
}

/**
 * Steps Bone -> Muscle biomechanics:
 * 1. Computes joint-span fiber length ratio (`L_posed / L_rest`) -> volume-conserving Poisson bulge.
 * 2. Evaluates live osteological SDF wrapping so flexing muscles slide cleanly outside bones/ribcage.
 * 3. Integrates firm, fast-damped inertial belly wobble under stride acceleration.
 * 4. Propagates deep external poke excess into gentle muscle belly compression.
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
  const jointMap = getCachedJointMap(joints);
  const boneIdxById = getCachedBoneIndexMap(bones);
  const bulgeAlpha = 1 - Math.exp(-dt / 0.04);
  const pokeAlpha = 1 - Math.exp(-dt / 0.05);
  const velFilterAlpha = 1 - Math.exp(-dt / 0.032);
  const firstFrame = !sim.hasPrevFrame;
  const pokeActive = Boolean(poke && poke.active && poke.depth > 0.018);

  // Muscle belly is distinctly stiffer and more tightly damped than soft viscoelastic XPBD fat
  const omega = 56.0;
  const omegaSq = omega * omega;
  const zeta = running ? 1.05 : 1.25;
  const damp = 2.0 * zeta * omega;
  const jScale = clamp(jiggleScale, 0, 2.5);

  for (let i = 0; i < mCount; i++) {
    const mus = muscles[i];
    const pIdx = sim.proxBoneIndices[i];
    const dIdx = sim.distBoneIndices[i];
    const pOff = pIdx * 16;
    const dOff = dIdx * 16;
    const i3 = i * 3;

    const firstSt = mus.stations[0]?.center ?? [0, 1, 0];
    const lastSt = mus.stations[mus.stations.length - 1]?.center ?? firstSt;
    const midIdx = Math.floor(mus.stations.length / 2);
    const midSt = mus.stations[midIdx]?.center ?? firstSt;

    const ox = boneSkinMatrices[pOff + 0] * firstSt[0] + boneSkinMatrices[pOff + 4] * firstSt[1] + boneSkinMatrices[pOff + 8] * firstSt[2] + boneSkinMatrices[pOff + 12];
    const oy = boneSkinMatrices[pOff + 1] * firstSt[0] + boneSkinMatrices[pOff + 5] * firstSt[1] + boneSkinMatrices[pOff + 9] * firstSt[2] + boneSkinMatrices[pOff + 13];
    const oz = boneSkinMatrices[pOff + 2] * firstSt[0] + boneSkinMatrices[pOff + 6] * firstSt[1] + boneSkinMatrices[pOff + 10] * firstSt[2] + boneSkinMatrices[pOff + 14];

    const ix = boneSkinMatrices[dOff + 0] * lastSt[0] + boneSkinMatrices[dOff + 4] * lastSt[1] + boneSkinMatrices[dOff + 8] * lastSt[2] + boneSkinMatrices[dOff + 12];
    const iy = boneSkinMatrices[dOff + 1] * lastSt[0] + boneSkinMatrices[dOff + 5] * lastSt[1] + boneSkinMatrices[dOff + 9] * lastSt[2] + boneSkinMatrices[dOff + 13];
    const iz = boneSkinMatrices[dOff + 2] * lastSt[0] + boneSkinMatrices[dOff + 6] * lastSt[1] + boneSkinMatrices[dOff + 10] * lastSt[2] + boneSkinMatrices[dOff + 14];

    const curLen = Math.max(0.035, Math.hypot(ix - ox, iy - oy, iz - oz));
    sim.currentLengths[i] = curLen;

    const prevRatio = sim.stretchRatios[i];
    const ratio = clamp(curLen / sim.restLengths[i], 0.72, 1.32);
    sim.stretchRatios[i] = ratio;

    // Active biomechanical flex:
    // 1. Concentric shortening drives pennate fiber rotation & active recruitment bulge
    // 2. Shortening velocity (dRatio/dt < 0) adds concentric contraction impulse
    // 3. Running / posed prime-movers hold baseline athletic neural tone even near mid-stroke
    const ratioRate = !firstFrame && running ? (ratio - prevRatio) * invDt : 0;
    const concentricImpulse = clamp(-ratioRate * 0.14, 0, 0.11);
    const isActiveShortening = ratio < 1.0;
    const poissonExp = isActiveShortening ? -0.68 : -0.40;
    const activeFlexBoost = isActiveShortening
      ? 0.055 * clamp((1.0 - ratio) / 0.08, 0, 1)
      : 0;
    const isMoverGroup =
      mus.region === 'arm' ||
      mus.region === 'shoulder' ||
      mus.region === 'thorax' ||
      mus.region === 'back' ||
      mus.region === 'thigh' ||
      mus.region === 'calf' ||
      mus.region === 'pelvis';
    const postureTone = running && isMoverGroup ? 0.032 : 0;
    const targetBulge = clamp(
      Math.pow(ratio, poissonExp) - 1.0 + activeFlexBoost + concentricImpulse + postureTone,
      -0.14,
      0.34,
    );
    sim.contractionBulges[i] += (targetBulge - sim.contractionBulges[i]) * bulgeAlpha;

    // Posed mid-belly position (blend proximal & distal if cross-joint)
    let mx = boneSkinMatrices[pOff + 0] * midSt[0] + boneSkinMatrices[pOff + 4] * midSt[1] + boneSkinMatrices[pOff + 8] * midSt[2] + boneSkinMatrices[pOff + 12];
    let my = boneSkinMatrices[pOff + 1] * midSt[0] + boneSkinMatrices[pOff + 5] * midSt[1] + boneSkinMatrices[pOff + 9] * midSt[2] + boneSkinMatrices[pOff + 13];
    let mz = boneSkinMatrices[pOff + 2] * midSt[0] + boneSkinMatrices[pOff + 6] * midSt[1] + boneSkinMatrices[pOff + 10] * midSt[2] + boneSkinMatrices[pOff + 14];
    if (dIdx !== pIdx) {
      const mdx = boneSkinMatrices[dOff + 0] * midSt[0] + boneSkinMatrices[dOff + 4] * midSt[1] + boneSkinMatrices[dOff + 8] * midSt[2] + boneSkinMatrices[dOff + 12];
      const mdy = boneSkinMatrices[dOff + 1] * midSt[0] + boneSkinMatrices[dOff + 5] * midSt[1] + boneSkinMatrices[dOff + 9] * midSt[2] + boneSkinMatrices[dOff + 13];
      const mdz = boneSkinMatrices[dOff + 2] * midSt[0] + boneSkinMatrices[dOff + 6] * midSt[1] + boneSkinMatrices[dOff + 10] * midSt[2] + boneSkinMatrices[dOff + 14];
      const distW = isShaftHuggingLimbMuscle(mus) ? 0.06 : 0.38;
      const proxW = 1 - distW;
      mx = mx * proxW + mdx * distW;
      my = my * proxW + mdy * distW;
      mz = mz * proxW + mdz * distW;
    }

    // Live osteology clearance wrapping in posed bone space (mid-belly + lateral tendon check for torso-axilla sheets)
    let wrapX = 0;
    let wrapY = 0;
    let wrapZ = 0;
    if (mus.region !== 'neck' && !isDeepOsteologyMuscle(mus.id)) {
      const evalWrapPush = (wx: number, wy: number, wz: number, minClear: number): [number, number, number, number] => {
        const dOsteo = evalOsteoAt(wx, wy, wz, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById);
        if (dOsteo >= minClear) return [0, 0, 0, 0];
        const eps = 0.006;
        const gx =
          evalOsteoAt(wx + eps, wy, wz, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById) -
          evalOsteoAt(wx - eps, wy, wz, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById);
        const gy =
          evalOsteoAt(wx, wy + eps, wz, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById) -
          evalOsteoAt(wx, wy - eps, wz, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById);
        const gz =
          evalOsteoAt(wx, wy, wz + eps, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById) -
          evalOsteoAt(wx, wy, wz - eps, bones, jointMap, osteoProxies, boneSkinMatrices, boneIdxById);
        const gLen = Math.hypot(gx, gy, gz);
        if (gLen <= 1e-5) return [0, 0, 0, 0];
        const push = clamp(minClear - dOsteo, 0, 0.022);
        return [(gx / gLen) * push, (gy / gLen) * push, (gz / gLen) * push, push];
      };

      const [mwx, mwy, mwz, mPush] = evalWrapPush(mx, my, mz, 0.005);
      wrapX = mwx;
      wrapY = mwy;
      wrapZ = mwz;

      const bridgesAxilla =
        dIdx !== pIdx &&
        (mus.distalBoneId === 'b_upperArmL' || mus.distalBoneId === 'b_upperArmR') &&
        (mus.region === 'thorax' || mus.region === 'back' || mus.region === 'shoulder');
      if (bridgesAxilla) {
        const latIdx = Math.max(midIdx, mus.stations.length - 2);
        const latSt = mus.stations[latIdx]?.center ?? midSt;
        const lpx = boneSkinMatrices[pOff + 0] * latSt[0] + boneSkinMatrices[pOff + 4] * latSt[1] + boneSkinMatrices[pOff + 8] * latSt[2] + boneSkinMatrices[pOff + 12];
        const lpy = boneSkinMatrices[pOff + 1] * latSt[0] + boneSkinMatrices[pOff + 5] * latSt[1] + boneSkinMatrices[pOff + 9] * latSt[2] + boneSkinMatrices[pOff + 13];
        const lpz = boneSkinMatrices[pOff + 2] * latSt[0] + boneSkinMatrices[pOff + 6] * latSt[1] + boneSkinMatrices[pOff + 10] * latSt[2] + boneSkinMatrices[pOff + 14];
        const ldx = boneSkinMatrices[dOff + 0] * latSt[0] + boneSkinMatrices[dOff + 4] * latSt[1] + boneSkinMatrices[dOff + 8] * latSt[2] + boneSkinMatrices[dOff + 12];
        const ldy = boneSkinMatrices[dOff + 1] * latSt[0] + boneSkinMatrices[dOff + 5] * latSt[1] + boneSkinMatrices[dOff + 9] * latSt[2] + boneSkinMatrices[dOff + 13];
        const ldz = boneSkinMatrices[dOff + 2] * latSt[0] + boneSkinMatrices[dOff + 6] * latSt[1] + boneSkinMatrices[dOff + 10] * latSt[2] + boneSkinMatrices[dOff + 14];
        const lx = lpx * 0.55 + ldx * 0.45;
        const ly = lpy * 0.55 + ldy * 0.45;
        const lz = lpz * 0.55 + ldz * 0.45;
        const [twx, twy, twz, tPush] = evalWrapPush(lx, ly, lz, 0.008);
        if (tPush > mPush) {
          wrapX = twx;
          wrapY = twy;
          wrapZ = twz;
        }
      }
    }
    sim.boneWrapPush[i3] += (wrapX - sim.boneWrapPush[i3]) * 0.35;
    sim.boneWrapPush[i3 + 1] += (wrapY - sim.boneWrapPush[i3 + 1]) * 0.35;
    sim.boneWrapPush[i3 + 2] += (wrapZ - sim.boneWrapPush[i3 + 2]) * 0.35;

    // Firm inertial belly lag under gait acceleration
    if (firstFrame || !running) {
      sim.prevCenters[i3] = mx;
      sim.prevCenters[i3 + 1] = my;
      sim.prevCenters[i3 + 2] = mz;
      sim.prevVel[i3] = 0;
      sim.prevVel[i3 + 1] = 0;
      sim.prevVel[i3 + 2] = 0;
    }

    let ax = 0;
    let ay = 0;
    let az = 0;
    if (!firstFrame && running) {
      const vxInst = (mx - sim.prevCenters[i3]) * invDt;
      const vyInst = (my - sim.prevCenters[i3 + 1]) * invDt;
      const vzInst = (mz - sim.prevCenters[i3 + 2]) * invDt;
      const svx = sim.prevVel[i3] * (1 - velFilterAlpha) + vxInst * velFilterAlpha;
      const svy = sim.prevVel[i3 + 1] * (1 - velFilterAlpha) + vyInst * velFilterAlpha;
      const svz = sim.prevVel[i3 + 2] * (1 - velFilterAlpha) + vzInst * velFilterAlpha;
      const rawAx = (svx - sim.prevVel[i3]) * invDt;
      const rawAy = (svy - sim.prevVel[i3 + 1]) * invDt;
      const rawAz = (svz - sim.prevVel[i3 + 2]) * invDt;
      ax = (rawAx * 18) / Math.hypot(18, rawAx);
      ay = (rawAy * 24) / Math.hypot(24, rawAy);
      az = (rawAz * 18) / Math.hypot(18, rawAz);
      sim.prevCenters[i3] = mx;
      sim.prevCenters[i3 + 1] = my;
      sim.prevCenters[i3 + 2] = mz;
      sim.prevVel[i3] = svx;
      sim.prevVel[i3 + 1] = svy;
      sim.prevVel[i3 + 2] = svz;
    }

    const rMid = mus.stations[midIdx]?.radii[0] ?? 0.025;
    const compliance = clamp(0.12 + rMid * 2.1, 0.11, 0.42) * jScale;
    const denom = 1.0 + damp * dt + omegaSq * dt * dt;

    let bx = sim.bellyLag[i3];
    let by = sim.bellyLag[i3 + 1];
    let bz = sim.bellyLag[i3 + 2];
    let bvx = sim.bellyVel[i3];
    let bvy = sim.bellyVel[i3 + 1];
    let bvz = sim.bellyVel[i3 + 2];

    bvx = (bvx + (-ax * compliance - omegaSq * bx) * dt) / denom;
    bvy = (bvy + (-ay * compliance - omegaSq * by) * dt) / denom;
    bvz = (bvz + (-az * compliance - omegaSq * bz) * dt) / denom;
    bx += bvx * dt;
    by += bvy * dt;
    bz += bvz * dt;

    const maxLag = 0.011;
    const lagLen = Math.hypot(bx, by, bz);
    if (lagLen > maxLag) {
      const s = maxLag / lagLen;
      bx *= s;
      by *= s;
      bz *= s;
      bvx *= 0.65;
      bvy *= 0.65;
      bvz *= 0.65;
    }
    sim.bellyLag[i3] = bx;
    sim.bellyLag[i3 + 1] = by;
    sim.bellyLag[i3 + 2] = bz;
    sim.bellyVel[i3] = bvx;
    sim.bellyVel[i3 + 1] = bvy;
    sim.bellyVel[i3 + 2] = bvz;

    // Two-way poke transmission from compressed overlying fat onto stiffer underlying muscle belly
    let targetPoke = 0;
    if (pokeActive && poke) {
      const pokeReach = poke.radius + 0.05;
      const dist = Math.hypot(mx - poke.worldPos[0], my - poke.worldPos[1], mz - poke.worldPos[2]);
      if (dist < pokeReach) {
        const falloff = 0.5 * (1 + Math.cos(Math.PI * (dist / pokeReach)));
        // Muscle resists indentation until poke overcomes soft subcutaneous fat cushion
        targetPoke = clamp((poke.depth - 0.018) * 0.32 * falloff, 0, 0.016);
      }
    }
    sim.pokeIndent[i] += (targetPoke - sim.pokeIndent[i]) * pokeAlpha;
  }

  sim.hasPrevFrame = true;
}


