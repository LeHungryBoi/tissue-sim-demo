/*
 * Purpose: Anatomical surface landmark sculpting field (ridges, grooves, bony prominences and
 *          muscle bellies) evaluated in body-surface coordinates so definition survives every
 *          body-fat / muscle / skeleton preset and automatically scales with the underlying cage.
 * Inputs: TorsoSliceTable, joints, bodyFat/muscleMass/fatRounding.
 * Outputs: SkinSculptField with additive SDF delta evaluators for torso, arm and leg.
 * To change the base envelope silhouette, edit skinEnvelope.ts / skinEnvelopeMounds.ts; not this file.
 */
import { clamp } from './math';
import type { TorsoSliceTable } from './skinTorsoSlice';
import type { SkeletonJoint, Vec3 } from './types';

export interface SkinSculptOptions {
  torsoSlices: TorsoSliceTable | null;
  joints: SkeletonJoint[];
  bodyFat: number;
  muscleMass: number;
  fatRounding: number;
}

export interface SkinSculptField {
  /** Returns sculpted envelope SDF (adds landmark relief near the surface only). */
  torso(p: Vec3, dEnv: number): number;
  arm(p: Vec3, dEnv: number): number;
  leg(p: Vec3, dEnv: number): number;
}

type StrokeKind = 'skin' | 'bone' | 'muscle';

interface StrokeDef {
  /** Torso: [thetaDeg (0=front, 90=left, 180=back), designY meters].
   *  Limbs: [t (0=proximal joint, 1=mid joint, 2=distal), phiDeg (0=front, +90=medial, 180=back)]. */
  pts: [number, number][];
  /** Signed amplitude in meters at full definition (+ groove / inward, - bulge / outward). */
  amp: number;
  /** Influence radius in meters. */
  width: number;
  kind: StrokeKind;
}

interface CompiledStroke {
  /** Segments in surface metric coordinates (arc-length meters, normal meters). */
  a0: Float64Array;
  b0: Float64Array;
  a1: Float64Array;
  b1: Float64Array;
  count: number;
  amp: number;
  invW2: number;
  minA: number;
  maxA: number;
  minB: number;
  maxB: number;
}

// ============================================================================
// TORSO LANDMARKS (design coordinates: thetaDeg 0=front, 90=left, 180=back;
// y in baseline meters, remapped to the live skeleton frame at build time).
// ============================================================================
const TORSO_STROKES: StrokeDef[] = [
  // --- Anterior thoracic wall ---
  { pts: [[8, 1.386], [24, 1.392], [42, 1.392], [60, 1.382], [76, 1.368]], amp: -0.0038, width: 0.021, kind: 'bone' }, // clavicle
  { pts: [[28, 1.404], [46, 1.400], [60, 1.390]], amp: 0.0020, width: 0.017, kind: 'skin' }, // supraclavicular fossa
  { pts: [[0, 1.379]], amp: 0.0052, width: 0.021, kind: 'skin' }, // jugular notch
  { pts: [[0, 1.345]], amp: -0.0035, width: 0.028, kind: 'bone' }, // manubrium
  { pts: [[0, 1.300]], amp: -0.0022, width: 0.022, kind: 'bone' }, // sternal angle
  { pts: [[6, 1.198], [18, 1.188], [32, 1.186], [46, 1.196], [60, 1.212]], amp: 0.0048, width: 0.026, kind: 'muscle' }, // infrapectoral fold
  { pts: [[18, 1.260], [32, 1.252], [46, 1.260]], amp: -0.0034, width: 0.055, kind: 'muscle' }, // pec belly
  { pts: [[16, 1.332], [34, 1.334]], amp: -0.0026, width: 0.042, kind: 'muscle' }, // clavicular pec
  { pts: [[6, 1.205], [14, 1.170], [24, 1.135], [36, 1.110]], amp: -0.0028, width: 0.022, kind: 'bone' }, // costal arch
  { pts: [[40, 1.200], [30, 1.185]], amp: -0.0022, width: 0.016, kind: 'muscle' }, // serratus 1
  { pts: [[44, 1.166], [34, 1.151]], amp: -0.0020, width: 0.016, kind: 'muscle' }, // serratus 2
  // --- Anterior abdominal wall ---
  { pts: [[8, 0.940], [10, 1.020], [11, 1.100], [11, 1.170], [9, 1.220]], amp: -0.0046, width: 0.030, kind: 'muscle' }, // rectus column
  { pts: [[0.5, 0.900], [0.5, 1.000], [0.5, 1.100], [0.5, 1.200], [0.5, 1.270]], amp: 0.0056, width: 0.022, kind: 'skin' }, // linea alba
  { pts: [[1, 1.158], [11, 1.158], [21, 1.158]], amp: 0.0042, width: 0.019, kind: 'muscle' }, // tendinous intersection 1
  { pts: [[1, 1.078], [11, 1.078], [21, 1.078]], amp: 0.0042, width: 0.019, kind: 'muscle' }, // tendinous intersection 2
  { pts: [[1, 0.998], [11, 0.998], [21, 0.998]], amp: 0.0040, width: 0.019, kind: 'muscle' }, // tendinous intersection 3
  { pts: [[22, 0.950], [23, 1.050], [24, 1.140], [23, 1.200]], amp: 0.0034, width: 0.024, kind: 'skin' }, // linea semilunaris
  { pts: [[38, 1.120], [42, 1.040], [44, 0.980]], amp: -0.0012, width: 0.050, kind: 'muscle' }, // external oblique flank
  { pts: [[44, 0.998], [62, 1.012], [82, 1.012], [102, 0.996]], amp: -0.0018, width: 0.030, kind: 'bone' }, // iliac crest
  { pts: [[40, 0.985], [26, 0.935], [14, 0.895], [6, 0.872]], amp: 0.0042, width: 0.030, kind: 'skin' }, // inguinal crease
  { pts: [[0, 1.005]], amp: 0.0095, width: 0.020, kind: 'skin' }, // navel
  { pts: [[14, 0.945]], amp: -0.0016, width: 0.060, kind: 'muscle' }, // hypogastrium
  // --- Posterior trunk ---
  { pts: [[180, 0.960], [180, 1.050], [180, 1.150], [180, 1.250], [180, 1.340], [180, 1.420]], amp: 0.0055, width: 0.021, kind: 'skin' }, // spine furrow
  { pts: [[166, 0.960], [166, 1.060], [166, 1.160], [166, 1.260], [167, 1.340]], amp: -0.0046, width: 0.034, kind: 'muscle' }, // erector column
  { pts: [[150, 1.240], [151, 1.300], [152, 1.360]], amp: -0.0032, width: 0.019, kind: 'bone' }, // scapula medial border
  { pts: [[158, 1.365], [138, 1.378], [116, 1.388], [92, 1.386]], amp: -0.0042, width: 0.024, kind: 'bone' }, // scapular spine
  { pts: [[148, 1.225]], amp: -0.0040, width: 0.034, kind: 'bone' }, // inferior scapular angle
  { pts: [[140, 1.310]], amp: -0.0030, width: 0.038, kind: 'muscle' }, // infraspinatus
  { pts: [[104, 1.270], [118, 1.160], [132, 1.060], [142, 0.990]], amp: -0.0042, width: 0.048, kind: 'muscle' }, // latissimus sweep
  { pts: [[162, 0.925]], amp: 0.0030, width: 0.014, kind: 'skin' }, // sacral dimple
  { pts: [[158, 1.470], [142, 1.440], [120, 1.415], [96, 1.395], [84, 1.385]], amp: -0.0040, width: 0.034, kind: 'muscle' }, // trapezius ridge
  { pts: [[164, 1.060], [150, 1.170], [138, 1.260]], amp: -0.0024, width: 0.040, kind: 'muscle' }, // thoracolumbar / lower trap sweep
  // --- Neck ---
  { pts: [[14, 1.395], [24, 1.440], [36, 1.492]], amp: -0.0030, width: 0.018, kind: 'muscle' }, // sternocleidomastoid
];

// ============================================================================
// ARM LANDMARKS (t: 0=shoulder, 1=elbow, 2=wrist; phi: 0=front, +90=medial, 180=back)
// ============================================================================
const ARM_STROKES: StrokeDef[] = [
  { pts: [[0.22, -65], [0.36, -80], [0.48, -70]], amp: -0.0062, width: 0.036, kind: 'muscle' }, // deltoid
  { pts: [[0.58, -55], [0.60, -85], [0.58, -112]], amp: 0.0040, width: 0.020, kind: 'muscle' }, // deltoid insertion V
  { pts: [[0.45, 10], [0.62, 5]], amp: -0.0050, width: 0.030, kind: 'muscle' }, // biceps peak
  { pts: [[0.52, -32], [0.64, -26]], amp: 0.0022, width: 0.020, kind: 'skin' }, // lateral bicipital groove
  { pts: [[0.52, 52], [0.68, 46]], amp: 0.0020, width: 0.019, kind: 'skin' }, // medial bicipital groove
  { pts: [[0.25, -140], [0.45, -135], [0.62, -140]], amp: -0.0050, width: 0.028, kind: 'muscle' }, // triceps lateral
  { pts: [[0.30, 160], [0.50, 165], [0.70, 170]], amp: -0.0036, width: 0.030, kind: 'muscle' }, // triceps long
  { pts: [[1.00, 180]], amp: -0.0055, width: 0.024, kind: 'bone' }, // olecranon
  { pts: [[0.98, 0]], amp: 0.0045, width: 0.020, kind: 'skin' }, // cubital fossa
  { pts: [[1.12, -25], [1.28, -20], [1.45, -15]], amp: -0.0040, width: 0.024, kind: 'muscle' }, // brachioradialis
  { pts: [[1.15, 25], [1.35, 30]], amp: -0.0040, width: 0.028, kind: 'muscle' }, // forearm flexors
  { pts: [[1.15, -120], [1.35, -110]], amp: -0.0024, width: 0.024, kind: 'muscle' }, // forearm extensors
  { pts: [[1.20, 82], [1.35, 82]], amp: 0.0018, width: 0.020, kind: 'skin' }, // ulnar groove
  { pts: [[1.92, -65]], amp: -0.0024, width: 0.022, kind: 'bone' }, // radial styloid
  { pts: [[1.94, 112]], amp: -0.0024, width: 0.022, kind: 'bone' }, // ulnar styloid
];

// ============================================================================
// LEG LANDMARKS (t: 0=hip, 1=knee, 2=ankle; phi: 0=front, +90=medial, 180=back)
// ============================================================================
const LEG_STROKES: StrokeDef[] = [
  { pts: [[0.10, -90]], amp: -0.0042, width: 0.036, kind: 'bone' }, // greater trochanter
  { pts: [[0.23, -85]], amp: 0.0024, width: 0.024, kind: 'skin' }, // sub-trochanteric hollow
  { pts: [[0.28, 2], [0.50, 0], [0.72, -2]], amp: -0.0050, width: 0.044, kind: 'muscle' }, // rectus femoris
  { pts: [[0.26, -45], [0.48, -50], [0.72, -40]], amp: -0.0055, width: 0.048, kind: 'muscle' }, // vastus lateralis
  { pts: [[0.66, 32], [0.80, 38], [0.88, 30]], amp: -0.0058, width: 0.040, kind: 'muscle' }, // vastus medialis
  { pts: [[0.28, -86], [0.55, -88], [0.82, -84]], amp: 0.0026, width: 0.024, kind: 'skin' }, // IT band groove
  { pts: [[0.25, 86], [0.50, 88]], amp: 0.0020, width: 0.024, kind: 'skin' }, // adductor groove
  { pts: [[0.30, 165], [0.55, 160], [0.78, 155]], amp: -0.0040, width: 0.038, kind: 'muscle' }, // hamstring medial
  { pts: [[0.30, -160], [0.55, -155], [0.78, -150]], amp: -0.0036, width: 0.036, kind: 'muscle' }, // hamstring lateral
  { pts: [[0.97, 0]], amp: -0.0068, width: 0.040, kind: 'bone' }, // patella
  { pts: [[0.86, 0]], amp: 0.0040, width: 0.024, kind: 'skin' }, // suprapatellar depression
  { pts: [[1.10, 0], [1.16, 0]], amp: -0.0024, width: 0.022, kind: 'bone' }, // patellar tendon
  { pts: [[1.16, 3]], amp: -0.0028, width: 0.022, kind: 'bone' }, // tibial tuberosity
  { pts: [[1.10, 28]], amp: 0.0020, width: 0.022, kind: 'skin' }, // infrapatellar hollow medial
  { pts: [[1.10, -28]], amp: 0.0020, width: 0.022, kind: 'skin' }, // infrapatellar hollow lateral
  { pts: [[1.00, 180]], amp: 0.0066, width: 0.034, kind: 'skin' }, // popliteal fossa
  { pts: [[1.12, 155], [1.28, 158], [1.45, 160]], amp: -0.0058, width: 0.048, kind: 'muscle' }, // gastrocnemius medial
  { pts: [[1.12, -152], [1.26, -150], [1.42, -148]], amp: -0.0048, width: 0.038, kind: 'muscle' }, // gastrocnemius lateral
  { pts: [[1.52, 180], [1.75, 180], [1.92, 180]], amp: -0.0030, width: 0.022, kind: 'bone' }, // achilles tendon
  { pts: [[1.62, 152]], amp: 0.0030, width: 0.022, kind: 'skin' }, // retrocalcaneal hollow medial
  { pts: [[1.62, -152]], amp: 0.0030, width: 0.022, kind: 'skin' }, // retrocalcaneal hollow lateral
  { pts: [[1.14, 6], [1.45, 6], [1.75, 4]], amp: -0.0034, width: 0.020, kind: 'bone' }, // tibial crest
  { pts: [[1.95, 72]], amp: -0.0036, width: 0.024, kind: 'bone' }, // medial malleolus
  { pts: [[1.92, -72]], amp: -0.0036, width: 0.024, kind: 'bone' }, // lateral malleolus
];

const TORSO_RADIUS_M = 0.115;
const ARM_RADIUS_M = 0.05;
const LEG_RADIUS_M = 0.065;
const TWO_PI = Math.PI * 2;
const PI = Math.PI;

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function compileStrokes(
  defs: StrokeDef[],
  scaleFor: (kind: StrokeKind) => number,
  mapPoint: (pt: [number, number]) => [number, number],
  wrapHalfPeriod: number,
): CompiledStroke[] {
  const out: CompiledStroke[] = [];
  for (const def of defs) {
    const scale = scaleFor(def.kind);
    if (scale <= 0.02) continue;
    const mapped = def.pts.map(mapPoint);
    const amp = def.amp * scale;
    const width = def.width;
    const needWrap =
      wrapHalfPeriod > 0 && mapped.some(([, b]) => Math.abs(b) + width >= wrapHalfPeriod);
    const shifts = needWrap ? [0, wrapHalfPeriod * 2, -wrapHalfPeriod * 2] : [0];
    for (const shift of shifts) {
      const a0: number[] = [];
      const b0: number[] = [];
      const a1: number[] = [];
      const b1: number[] = [];
      const n = mapped.length;
      for (let i = 0; i < Math.max(1, n - 1); i++) {
        const p = mapped[i];
        const q = mapped[n === 1 ? 0 : i + 1];
        a0.push(p[0]);
        b0.push(p[1] + shift);
        a1.push(q[0]);
        b1.push(q[1] + shift);
      }
      let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
      for (let i = 0; i < a0.length; i++) {
        if (a0[i] < minA) minA = a0[i];
        if (a0[i] > maxA) maxA = a0[i];
        if (a1[i] < minA) minA = a1[i];
        if (a1[i] > maxA) maxA = a1[i];
        if (b0[i] < minB) minB = b0[i];
        if (b0[i] > maxB) maxB = b0[i];
        if (b1[i] < minB) minB = b1[i];
        if (b1[i] > maxB) maxB = b1[i];
      }
      out.push({
        a0: Float64Array.from(a0),
        b0: Float64Array.from(b0),
        a1: Float64Array.from(a1),
        b1: Float64Array.from(b1),
        count: a0.length,
        amp,
        invW2: 1 / (width * width),
        minA: minA - width,
        maxA: maxA + width,
        minB: minB - width,
        maxB: maxB + width,
      });
    }
  }
  return out;
}

function evalStrokes(strokes: CompiledStroke[], qa: number, qb: number, dEnv: number): number {
  let delta = 0;
  for (let s = 0; s < strokes.length; s++) {
    const st = strokes[s];
    if (qa < st.minA || qa > st.maxA || qb < st.minB || qb > st.maxB) continue;
    let bestD = Infinity;
    for (let i = 0; i < st.count; i++) {
      const ax = st.a0[i], ay = st.b0[i];
      const bx = st.a1[i], by = st.b1[i];
      const dx = bx - ax, dy = by - ay;
      const lenSq = dx * dx + dy * dy;
      let h = 0;
      if (lenSq > 1e-12) {
        h = ((qa - ax) * dx + (qb - ay) * dy) / lenSq;
        if (h < 0) h = 0;
        else if (h > 1) h = 1;
      }
      const px = qa - (ax + dx * h);
      const py = qb - (ay + dy * h);
      const d2 = px * px + py * py;
      if (d2 < bestD) bestD = d2;
    }
    const w2 = 1 - bestD * st.invW2;
    if (w2 > 0) delta += st.amp * w2 * w2;
  }
  const gate = 1 - smoothstep(0.015, 0.06, Math.abs(dEnv));
  if (delta > 0.013) delta = 0.013;
  else if (delta < -0.013) delta = -0.013;
  return delta * gate;
}

interface LimbRuntime {
  ax: number; ay: number; az: number;
  bx: number; by: number; bz: number;
  cx: number; cy: number; cz: number;
  l0: number;
  l1: number;
  t0x: number; t0y: number; t0z: number;
  t1x: number; t1y: number; t1z: number;
  f0x: number; f0y: number; f0z: number;
  m0x: number; m0y: number; m0z: number;
  f1x: number; f1y: number; f1z: number;
  m1x: number; m1y: number; m1z: number;
}

function makeLimbFrame(
  jMap: Map<string, SkeletonJoint>,
  idA: string, idB: string, idC: string,
  fallback: [Vec3, Vec3, Vec3],
): LimbRuntime {
  const a = jMap.get(idA)?.position ?? fallback[0];
  const b = jMap.get(idB)?.position ?? fallback[1];
  const c = jMap.get(idC)?.position ?? fallback[2];
  // Canonicalize onto the +X left limb so right-side limbs reuse the same landmark data.
  return makeLimbFrameFrom(
    a[0] < 0 ? [-a[0], a[1], a[2]] : a,
    b[0] < 0 ? [-b[0], b[1], b[2]] : b,
    c[0] < 0 ? [-c[0], c[1], c[2]] : c,
  );
}

function makeLimbFrameFrom(a: Vec3, b: Vec3, c: Vec3): LimbRuntime {
  const seg = (p: Vec3, q: Vec3) => {
    const dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
    const len = Math.hypot(dx, dy, dz) || 1e-5;
    const tx = dx / len, ty = dy / len, tz = dz / len;
    // front = +Z orthogonalized against tangent
    let fx = -tx * tz, fy = -ty * tz, fz = 1 - tz * tz;
    let fl = Math.hypot(fx, fy, fz);
    if (fl < 1e-4) { fx = 1; fy = 0; fz = 0; fl = 1; }
    fx /= fl; fy /= fl; fz /= fl;
    // medial = -X orthogonalized against tangent (canonical left limb)
    let mx = -1 + tx * tx, my = ty * tx, mz = tz * tx;
    const ml = Math.hypot(mx, my, mz) || 1;
    mx /= ml; my /= ml; mz /= ml;
    return { len, tx, ty, tz, fx, fy, fz, mx, my, mz };
  };
  const s0 = seg(a, b);
  const s1 = seg(b, c);
  return {
    ax: a[0], ay: a[1], az: a[2],
    bx: b[0], by: b[1], bz: b[2],
    cx: c[0], cy: c[1], cz: c[2],
    l0: s0.len,
    l1: s1.len,
    t0x: s0.tx, t0y: s0.ty, t0z: s0.tz,
    t1x: s1.tx, t1y: s1.ty, t1z: s1.tz,
    f0x: s0.fx, f0y: s0.fy, f0z: s0.fz,
    m0x: s0.mx, m0y: s0.my, m0z: s0.mz,
    f1x: s1.fx, f1y: s1.fy, f1z: s1.fz,
    m1x: s1.mx, m1y: s1.my, m1z: s1.mz,
  };
}

function evalLimbStrokes(
  limb: LimbRuntime,
  strokes: CompiledStroke[],
  radiusM: number,
  p: Vec3,
  dEnv: number,
): number {
  if (Math.abs(dEnv) > 0.06) return dEnv;
  const qx = p[0] < 0 ? -p[0] : p[0];
  const py = p[1], pz = p[2];
  // Segment 0: a -> b
  let abx = limb.bx - limb.ax, aby = limb.by - limb.ay, abz = limb.bz - limb.az;
  let l2 = abx * abx + aby * aby + abz * abz;
  let h0 = l2 > 1e-10 ? clamp(((qx - limb.ax) * abx + (py - limb.ay) * aby + (pz - limb.az) * abz) / l2, 0, 1) : 0;
  const c0x = limb.ax + abx * h0, c0y = limb.ay + aby * h0, c0z = limb.az + abz * h0;
  const d0 = (qx - c0x) * (qx - c0x) + (py - c0y) * (py - c0y) + (pz - c0z) * (pz - c0z);
  // Segment 1: b -> c
  abx = limb.cx - limb.bx; aby = limb.cy - limb.by; abz = limb.cz - limb.bz;
  l2 = abx * abx + aby * aby + abz * abz;
  const h1 = l2 > 1e-10 ? clamp(((qx - limb.bx) * abx + (py - limb.by) * aby + (pz - limb.bz) * abz) / l2, 0, 1) : 0;
  const c1x = limb.bx + abx * h1, c1y = limb.by + aby * h1, c1z = limb.bz + abz * h1;
  const d1 = (qx - c1x) * (qx - c1x) + (py - c1y) * (py - c1y) + (pz - c1z) * (pz - c1z);

  let vx: number, vy: number, vz: number;
  let fx: number, fy: number, fz: number, mx: number, my: number, mz: number;
  let sMeters: number;
  if (d0 <= d1) {
    vx = qx - c0x; vy = py - c0y; vz = pz - c0z;
    fx = limb.f0x; fy = limb.f0y; fz = limb.f0z;
    mx = limb.m0x; my = limb.m0y; mz = limb.m0z;
    sMeters = h0 * limb.l0;
  } else {
    vx = qx - c1x; vy = py - c1y; vz = pz - c1z;
    fx = limb.f1x; fy = limb.f1y; fz = limb.f1z;
    mx = limb.m1x; my = limb.m1y; mz = limb.m1z;
    sMeters = limb.l0 + h1 * limb.l1;
  }
  const med = vx * mx + vy * my + vz * mz;
  const fr = vx * fx + vy * fy + vz * fz;
  const phiM = Math.atan2(med, fr) * radiusM;
  return dEnv + evalStrokes(strokes, sMeters, phiM, dEnv);
}

export function buildSkinSculptField(opts: SkinSculptOptions): SkinSculptField {
  const jMap = new Map<string, SkeletonJoint>();
  for (const j of opts.joints) jMap.set(j.id, j);
  const hipY = jMap.get('hipL')?.position[1] ?? 0.868;
  const neckBaseY = jMap.get('neckBase')?.position[1] ?? 1.448;
  const sy = clamp((neckBaseY - hipY) / (1.448 - 0.868), 0.75, 1.6);
  const mapTorsoY = (designY: number): number => hipY + (designY - 0.868) * sy;

  const fatSmooth = smoothstep(0.10, 0.95, opts.bodyFat) * clamp(opts.fatRounding, 0, 1);
  const musFactor = 0.78 + 0.32 * clamp(opts.muscleMass / 1.2, 0, 1.2);
  // At high fat skin creases soften most, bony ridges fade, but muscle bellies/scapular/ab
  // landmarks stay readable (100% fat + 100% muscle is the reference build).
  const skinScale = 1 - 0.60 * fatSmooth;
  const boneScale = 1 - 0.62 * fatSmooth;
  const muscleScale = (1 - 0.50 * fatSmooth) * musFactor;
  const scaleFor = (kind: StrokeKind): number =>
    kind === 'skin' ? skinScale : kind === 'bone' ? boneScale : muscleScale;

  const torsoStrokes = compileStrokes(
    TORSO_STROKES,
    scaleFor,
    ([thetaDeg, designY]) => [(thetaDeg * PI / 180) * TORSO_RADIUS_M, mapTorsoY(designY)],
    0,
  );

  const armFrame = makeLimbFrame(jMap, 'shoulderL', 'elbowL', 'wristCutL', [
    [0.176, 1.364, -0.024], [0.252, 1.088, -0.032], [0.304, 0.848, 0.014],
  ]);
  const legFrame = makeLimbFrame(jMap, 'hipL', 'kneeL', 'ankleCutL', [
    [0.094, 0.868, -0.008], [0.084, 0.468, -0.012], [0.082, 0.086, -0.024],
  ]);

  const compileLimb = (frame: LimbRuntime, defs: StrokeDef[], radiusM: number): CompiledStroke[] => {
    const l0 = frame.l0;
    const l1 = frame.l1;
    const toS = (t: number): number => (t <= 1 ? t * l0 : l0 + (t - 1) * l1);
    return compileStrokes(
      defs,
      scaleFor,
      ([t, phiDeg]) => [toS(t), (phiDeg * PI / 180) * radiusM],
      PI * radiusM,
    );
  };
  const armStrokes = compileLimb(armFrame, ARM_STROKES, ARM_RADIUS_M);
  const legStrokes = compileLimb(legFrame, LEG_STROKES, LEG_RADIUS_M);

  const tbl = opts.torsoSlices;

  return {
    torso(p: Vec3, dEnv: number): number {
      if (!tbl || Math.abs(dEnv) > 0.06) return dEnv;
      const py = p[1];
      if (py < tbl.yMin - 0.03 || py > tbl.yMax + 0.01) return dEnv;
      const fIdx = clamp((py - tbl.yMin) * tbl.invStepY, 0, tbl.count - 1);
      const i0 = Math.min(tbl.count - 2, Math.floor(fIdx));
      const u = fIdx - i0;
      const cz = tbl.cz[i0] + (tbl.cz[i0 + 1] - tbl.cz[i0]) * u;
      const rF = Math.max(0.012, tbl.rFront[i0] + (tbl.rFront[i0 + 1] - tbl.rFront[i0]) * u);
      const rB = Math.max(0.012, tbl.rBack[i0] + (tbl.rBack[i0 + 1] - tbl.rBack[i0]) * u);
      const rS = Math.max(0.012, tbl.rSideL[i0] + (tbl.rSideL[i0 + 1] - tbl.rSideL[i0]) * u);
      const ax = p[0] < 0 ? -p[0] : p[0];
      const dz = p[2] - cz;
      const theta = Math.atan2(ax / rS, dz / (dz >= 0 ? rF : rB));
      return dEnv + evalStrokes(torsoStrokes, theta * TORSO_RADIUS_M, py, dEnv);
    },
    arm(p: Vec3, dEnv: number): number {
      return evalLimbStrokes(armFrame, armStrokes, ARM_RADIUS_M, p, dEnv);
    },
    leg(p: Vec3, dEnv: number): number {
      return evalLimbStrokes(legFrame, legStrokes, LEG_RADIUS_M, p, dEnv);
    },
  };
}
