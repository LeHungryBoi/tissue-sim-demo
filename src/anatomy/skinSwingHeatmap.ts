/*
 * Purpose: Live fat-tissue swing tuning definitions, presets, plain-English hover docs,
 *          and fast zero-allocation linear-RGB vertex-color heatmap evaluation for skin meshes.
 * Inputs: FatPhysicsSettings, UnifiedSkinMeshData, per-voxel displacement Float32Array.
 * Outputs: Resolved tuning constants, parameter documentation, presets, and RGB vertex colors.
 * To modify the XPBD solver equations themselves, edit xpbdFatSolver.ts & webgpuSoftBodyShader.ts.
 */
import { clamp } from './math';
import type {
  FatPhysicsSettings,
  FatVoxel,
  SwingHeatmapMetric,
  SwingLiveStats,
  UnifiedSkinMeshData,
} from './types';

/** Fully resolved fat-swing tuning values (all optional FatPhysicsSettings fields defaulted). */
export interface FatSwingTuning {
  inertiaXZ: number;
  inertiaY: number;
  accelLimitXZ: number;
  accelLimitY: number;
  runDamping: number;
  couplingStiff: number;
  skinPullScale: number;
  depthSwing: number;
  depthAnchorDrop: number;
  maxSwingCap: number;
  tetherKnee: number;
  couplingCapDrop: number;
}

/** Current Turn-3 defaults matching the calmed, positively-coupled tissue tuning. */
export const DEFAULT_FAT_SWING_TUNING: FatSwingTuning = {
  inertiaXZ: 1.25,
  inertiaY: 1.65,
  accelLimitXZ: 20,
  accelLimitY: 30,
  runDamping: 0.72,
  couplingStiff: 0.14,
  skinPullScale: 1.0,
  depthSwing: 1.25,
  depthAnchorDrop: 0.34,
  maxSwingCap: 0.088,
  tetherKnee: 0.75,
  couplingCapDrop: 0.24,
};

/** Reference pre-fix tuning values for side-by-side comparison and tooltips. */
export const ORIGINAL_FAT_SWING_TUNING: FatSwingTuning = {
  inertiaXZ: 1.65,
  inertiaY: 2.15,
  accelLimitXZ: 24,
  accelLimitY: 36,
  runDamping: 0.62,
  couplingStiff: -0.22,
  skinPullScale: 2.1,
  depthSwing: 1.45,
  depthAnchorDrop: 0.42,
  maxSwingCap: 0.15,
  tetherKnee: 1.0,
  couplingCapDrop: 0.0,
};

/** Resolve and safely clamp all optional swing-tuning fields from FatPhysicsSettings. */
export function resolveFatSwingTuning(fp: FatPhysicsSettings): FatSwingTuning {
  const d = DEFAULT_FAT_SWING_TUNING;
  return {
    inertiaXZ: clamp(fp.inertiaXZ ?? d.inertiaXZ, 0.2, 3.5),
    inertiaY: clamp(fp.inertiaY ?? d.inertiaY, 0.2, 4.0),
    accelLimitXZ: clamp(fp.accelLimitXZ ?? d.accelLimitXZ, 5, 80),
    accelLimitY: clamp(fp.accelLimitY ?? d.accelLimitY, 5, 100),
    runDamping: clamp(fp.runDamping ?? d.runDamping, 0.15, 1.5),
    couplingStiff: clamp(fp.couplingStiff ?? d.couplingStiff, -0.4, 0.6),
    skinPullScale: clamp(fp.skinPullScale ?? d.skinPullScale, 0, 3.0),
    depthSwing: clamp(fp.depthSwing ?? d.depthSwing, 0.2, 2.5),
    depthAnchorDrop: clamp(fp.depthAnchorDrop ?? d.depthAnchorDrop, 0, 0.75),
    maxSwingCap: clamp(fp.maxSwingCap ?? d.maxSwingCap, 0.02, 0.2),
    tetherKnee: clamp(fp.tetherKnee ?? d.tetherKnee, 0.35, 1.0),
    couplingCapDrop: clamp(fp.couplingCapDrop ?? d.couplingCapDrop, 0, 0.6),
  };
}

/** Computes the raw inner cap scaled proportionally to maxSwingCap (0.082m at 0.088m default). */
export function computeRawInnerCap(maxSwingCap: number): number {
  return maxSwingCap * (0.082 / 0.088);
}

export interface FatSwingPreset {
  id: 'calmed' | 'balanced' | 'lively' | 'original';
  label: string;
  summary: string;
  values: Partial<FatPhysicsSettings>;
}

export const FAT_SWING_PRESETS: FatSwingPreset[] = [
  {
    id: 'calmed',
    label: 'Calmed',
    summary: 'Current tight default: subtle motion at slow jog, strongly bounded at fast sprint.',
    values: { ...DEFAULT_FAT_SWING_TUNING },
  },
  {
    id: 'balanced',
    label: 'Balanced',
    summary: 'Natural everyday jiggle with proper positive tissue coupling and gentle tether braking.',
    values: {
      inertiaXZ: 1.48,
      inertiaY: 1.92,
      accelLimitXZ: 23,
      accelLimitY: 34,
      runDamping: 0.64,
      couplingStiff: 0.08,
      skinPullScale: 1.25,
      depthSwing: 1.38,
      depthAnchorDrop: 0.38,
      maxSwingCap: 0.112,
      tetherKnee: 0.78,
      couplingCapDrop: 0.16,
    },
  },
  {
    id: 'lively',
    label: 'Lively',
    summary: 'Pronounced, energetic swing on thick fat pads while staying coupled and smoothly capped.',
    values: {
      inertiaXZ: 1.72,
      inertiaY: 2.25,
      accelLimitXZ: 27,
      accelLimitY: 40,
      runDamping: 0.56,
      couplingStiff: 0.04,
      skinPullScale: 1.5,
      depthSwing: 1.52,
      depthAnchorDrop: 0.44,
      maxSwingCap: 0.134,
      tetherKnee: 0.84,
      couplingCapDrop: 0.1,
    },
  },
  {
    id: 'original',
    label: 'Original',
    summary: 'Pre-fix constants (including inverted coupling and 150 mm hard cap) for A/B comparison.',
    values: { ...ORIGINAL_FAT_SWING_TUNING },
  },
];

export type SwingParamKey = keyof FatPhysicsSettings;

export type SwingParamGroup = 'core' | 'inertia' | 'coupling' | 'cap';

export interface SwingParamDoc {
  key: SwingParamKey;
  group: SwingParamGroup;
  label: string;
  min: number;
  max: number;
  step: number;
  changedRecently?: boolean;
  defaultDisplay: string;
  previousDisplay?: string;
  format: (value: number) => string;
  what: string;
  lower: string;
  higher: string;
}

export const SWING_PARAM_GROUPS: { id: SwingParamGroup; title: string; subtitle: string }[] = [
  { id: 'core', title: 'Core Tissue', subtitle: 'Base material feel' },
  { id: 'inertia', title: 'Inertial Drive', subtitle: 'How hard motion pushes fat' },
  { id: 'coupling', title: 'Coupling & Depth', subtitle: 'Damping, pull & thick pads' },
  { id: 'cap', title: 'Anchor & Cap', subtitle: 'Outer tether & max travel' },
];

export const FAT_SWING_PARAM_DOCS: SwingParamDoc[] = [
  // Group 1: Core Tissue
  {
    key: 'softness',
    group: 'core',
    label: 'Softness',
    min: 0.2,
    max: 2.2,
    step: 0.05,
    defaultDisplay: '1.40x',
    format: (v) => `${v.toFixed(2)}x`,
    what: 'Overall adipose compliance. Scales both inertial push and how low the anchor spring frequency sits.',
    lower: 'Firmer, tighter body tissue that snaps back quickly with smaller swing.',
    higher: 'Softer, looser fat pads that lag further behind bone motion and reach farther.',
  },
  {
    key: 'damping',
    group: 'core',
    label: 'Damping',
    min: 0.05,
    max: 1.6,
    step: 0.05,
    defaultDisplay: '0.90',
    format: (v) => v.toFixed(2),
    what: 'Base viscoelastic energy dissipation ratio applied during both standing pokes and running.',
    lower: 'Under-damped: stronger rebound wobble, extra after-bounce, and longer settle time.',
    higher: 'Heavy viscous drag: syrupy, sluggish movement with little to no rebound.',
  },
  {
    key: 'coupling',
    group: 'core',
    label: 'Tissue Coupling',
    min: 0.0,
    max: 1.0,
    step: 0.02,
    defaultDisplay: '80%',
    format: (v) => `${Math.round(v * 100)}%`,
    what: 'XPBD stretch/volume link strength between neighboring fat voxels plus skin membrane pull.',
    lower: 'Independent, jelly-like pockets that shear and swing farther apart.',
    higher: 'Cohesive unified fat mass moving together with reduced stray outer peak fling.',
  },
  {
    key: 'fasciaStiffness',
    group: 'core',
    label: 'Fascia Bias',
    min: 0.0,
    max: 1.2,
    step: 0.05,
    defaultDisplay: '55%',
    format: (v) => `${Math.round(v * 100)}%`,
    what: 'Extra structural stiffness pinned over anatomical fascia bands (linea alba, IT band, hip rim, sternum).',
    lower: 'Uniform mobility across midline and outer thighs; looser abdominal center.',
    higher: 'Stronger holding seams along fascia tracts while softer pockets still move freely.',
  },

  // Group 2: Inertial Drive
  {
    key: 'inertiaXZ',
    group: 'inertia',
    label: 'Horiz. Swing',
    min: 0.5,
    max: 2.8,
    step: 0.01,
    changedRecently: true,
    defaultDisplay: '1.25x',
    previousDisplay: '1.65x',
    format: (v) => `${v.toFixed(2)}x`,
    what: 'Multiplies side-to-side (X) and front-to-back (Z) inertial force driven by limb and hip swing.',
    lower: 'Calmer lateral sway and less forward/backward thigh, arm, and belly lag.',
    higher: 'Bigger side-to-side sway and stronger front-back trailing momentum during stride.',
  },
  {
    key: 'inertiaY',
    group: 'inertia',
    label: 'Vertical Bounce',
    min: 0.5,
    max: 3.2,
    step: 0.01,
    changedRecently: true,
    defaultDisplay: '1.65x',
    previousDisplay: '2.15x',
    format: (v) => `${v.toFixed(2)}x`,
    what: 'Multiplies vertical (Y) inertial force from foot-strike impact and hip rise/drop.',
    lower: 'Flatter up-and-down motion with restrained chest, belly, and glute drop.',
    higher: 'Stronger foot-strike sag and livelier vertical bounce on every stride.',
  },
  {
    key: 'accelLimitXZ',
    group: 'inertia',
    label: 'Horiz. Accel Cap',
    min: 8,
    max: 50,
    step: 1,
    changedRecently: true,
    defaultDisplay: '20 m/s²',
    previousDisplay: '24 m/s²',
    format: (v) => `${Math.round(v)} m/s²`,
    what: 'Soft hyperbolic ceiling on horizontal bone acceleration before multiplying by swing force.',
    lower: 'Smooths out fast-sprint peaks early so 1.5x–2.0x speed stays close to 1.0x swing.',
    higher: 'Lets sharp high-speed limb reversals drive much stronger horizontal whip.',
  },
  {
    key: 'accelLimitY',
    group: 'inertia',
    label: 'Vert. Accel Cap',
    min: 12,
    max: 65,
    step: 1,
    changedRecently: true,
    defaultDisplay: '30 m/s²',
    previousDisplay: '36 m/s²',
    format: (v) => `${Math.round(v)} m/s²`,
    what: 'Soft hyperbolic ceiling on vertical bone acceleration during foot-strike and push-off.',
    lower: 'Compresses heavy vertical impacts at fast sprint speeds for steadier bounce.',
    higher: 'Preserves full vertical stomp acceleration at high run speed.',
  },

  // Group 3: Coupling & Depth
  {
    key: 'runDamping',
    group: 'coupling',
    label: 'Run Damping',
    min: 0.24,
    max: 1.1,
    step: 0.02,
    changedRecently: true,
    defaultDisplay: '0.72x',
    previousDisplay: '0.62x',
    format: (v) => `${v.toFixed(2)}x`,
    what: 'Multiplier applied to damping specifically while running (keeps idle pokes crisp).',
    lower: 'Faster, springier swing with clearer recoil waves and more visible bounce at low speed.',
    higher: 'Heavier braking during running, absorbing energy before pads build up momentum.',
  },
  {
    key: 'couplingStiff',
    group: 'coupling',
    label: 'Coupling Stiff.',
    min: -0.3,
    max: 0.45,
    step: 0.02,
    changedRecently: true,
    defaultDisplay: '+0.14',
    previousDisplay: '-0.22',
    format: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`,
    what: 'How Tissue Coupling shifts the anchor spring frequency. Previously negative (inverted bug).',
    lower: 'Looser anchor when coupling is high; negative values make higher coupling swing MORE.',
    higher: 'Tighter anchor as coupling increases, holding linked tissue closer to muscle/bone.',
  },
  {
    key: 'skinPullScale',
    group: 'coupling',
    label: 'Skin Pull Gain',
    min: 0.0,
    max: 2.5,
    step: 0.05,
    changedRecently: true,
    defaultDisplay: '1.00x',
    previousDisplay: '2.10x',
    format: (v) => `${v.toFixed(2)}x`,
    what: 'Strength of the dermal membrane feedback pulling subcutaneous fat along stretched skin.',
    lower: 'Weaker skin-to-fat tug; fat relies mainly on inertia and internal XPBD links.',
    higher: 'Stronger dermal pull; at very high values (2.0x+) adds extra whipping swing.',
  },
  {
    key: 'depthSwing',
    group: 'coupling',
    label: 'Outer Depth Gain',
    min: 0.5,
    max: 2.2,
    step: 0.01,
    changedRecently: true,
    defaultDisplay: '1.25',
    previousDisplay: '1.45',
    format: (v) => v.toFixed(2),
    what: 'Extra inertial gain granted to deep/thick outer fat layers far from the underlying muscle.',
    lower: 'Thick belly/thigh pads move closer in amplitude to thinner surface layers.',
    higher: 'Amplifies swing strongly on the thickest outer adipose pads (pannus, glutes, thighs).',
  },

  // Group 4: Anchor & Swing Cap
  {
    key: 'depthAnchorDrop',
    group: 'cap',
    label: 'Outer Anchor Drop',
    min: 0.0,
    max: 0.65,
    step: 0.02,
    changedRecently: true,
    defaultDisplay: '34%',
    previousDisplay: '42%',
    format: (v) => `${Math.round(v * 100)}%`,
    what: 'How much the restoring spring relaxes with thickness away from the muscle wall.',
    lower: 'Outer fat stays firmly spring-anchored to muscle with faster, shorter oscillation.',
    higher: 'Outer fat hangs slower and heavier with much larger low-frequency sway.',
  },
  {
    key: 'maxSwingCap',
    group: 'cap',
    label: 'Max Swing Cap',
    min: 0.03,
    max: 0.16,
    step: 0.002,
    changedRecently: true,
    defaultDisplay: '88 mm',
    previousDisplay: '150 mm',
    format: (v) => `${Math.round(v * 1000)} mm`,
    what: 'Outer safety displacement ceiling for the thickest softest voxels (also scales inner local caps).',
    lower: 'Tight leash preventing large excursions even during high-speed sprinting.',
    higher: 'Allows thick fat pads to travel much farther before hitting the collagen tether.',
  },
  {
    key: 'tetherKnee',
    group: 'cap',
    label: 'Soft-Knee Start',
    min: 0.4,
    max: 1.0,
    step: 0.01,
    changedRecently: true,
    defaultDisplay: '75%',
    previousDisplay: '100%',
    format: (v) => `${Math.round(v * 100)}%`,
    what: 'Fraction of each voxel’s local cap where progressive hyperbolic tether resistance begins.',
    lower: 'Braking starts early for very gradual cushiony saturation and noticeably smaller peaks.',
    higher: 'Full linear swing until near the limit; 100% disables soft cushion (hard wall only).',
  },
  {
    key: 'couplingCapDrop',
    group: 'cap',
    label: 'Coupling Cap Trim',
    min: 0.0,
    max: 0.5,
    step: 0.02,
    changedRecently: true,
    defaultDisplay: '24%',
    previousDisplay: '0%',
    format: (v) => `${Math.round(v * 100)}%`,
    what: 'Percentage that raising Tissue Coupling shrinks the maximum allowed local swing radius.',
    lower: 'Coupling only links neighbors without lowering their outer travel ceiling.',
    higher: 'High coupling visibly reins in outer peak displacement relative to low coupling.',
  },
];

/** CSS gradient matching the exact 6-stop perceptual heatmap LUT below. */
export const SWING_HEATMAP_GRADIENT_CSS =
  'linear-gradient(90deg, #1d2436 0%, #1877f2 20%, #06c8c0 42%, #7ee028 64%, #ff9e1b 82%, #ff2455 100%)';

/** CSS gradient for Cap Pressure mode (marking the soft-knee braking zone at the top end). */
export const SWING_CAP_GRADIENT_CSS =
  'linear-gradient(90deg, #1d2436 0%, #1877f2 25%, #06c8c0 50%, #f7c928 75%, #ff2455 94%, #ffd9e2 100%)';

const LUT_SIZE = 256;
const LUT_DISP_R = new Float32Array(LUT_SIZE + 1);
const LUT_DISP_G = new Float32Array(LUT_SIZE + 1);
const LUT_DISP_B = new Float32Array(LUT_SIZE + 1);

const LUT_CAP_R = new Float32Array(LUT_SIZE + 1);
const LUT_CAP_G = new Float32Array(LUT_SIZE + 1);
const LUT_CAP_B = new Float32Array(LUT_SIZE + 1);

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function bakeRamp(
  stops: [number, number, number, number][],
  outR: Float32Array,
  outG: Float32Array,
  outB: Float32Array,
): void {
  for (let i = 0; i <= LUT_SIZE; i++) {
    const t = i / LUT_SIZE;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = s1[0] - s0[0];
    const u = span > 1e-6 ? (t - s0[0]) / span : 0;
    const sr = (s0[1] + (s1[1] - s0[1]) * u) / 255;
    const sg = (s0[2] + (s1[2] - s0[2]) * u) / 255;
    const sb = (s0[3] + (s1[3] - s0[3]) * u) / 255;
    outR[i] = srgbToLinear(sr);
    outG[i] = srgbToLinear(sg);
    outB[i] = srgbToLinear(sb);
  }
}

bakeRamp(
  [
    [0.0, 29, 36, 54],     // #1d2436 still / bony
    [0.2, 24, 119, 242],   // #1877f2 subtle
    [0.42, 6, 200, 192],   // #06c8c0 gentle
    [0.64, 126, 224, 40],  // #7ee028 moderate
    [0.82, 255, 158, 27],  // #ff9e1b strong
    [0.96, 255, 36, 85],   // #ff2455 intense
    [1.0, 255, 209, 220],  // #ffd1dc over-range highlight
  ],
  LUT_DISP_R,
  LUT_DISP_G,
  LUT_DISP_B,
);

bakeRamp(
  [
    [0.0, 29, 36, 54],     // #1d2436 free
    [0.25, 24, 119, 242],  // #1877f2 low load
    [0.5, 6, 200, 192],    // #06c8c0 mid swing
    [0.75, 247, 201, 40],  // #f7c928 soft-knee onset
    [0.94, 255, 36, 85],   // #ff2455 braking hard
    [1.0, 255, 217, 226],  // #ffd9e2 pinned at cap
  ],
  LUT_CAP_R,
  LUT_CAP_G,
  LUT_CAP_B,
);

// Reusable scratch histogram (0..199 mm in 1mm bins) for O(N) allocation-free p95 readout
const _histBins = new Uint32Array(256);

/**
 * Evaluates live per-vertex swing intensity colors directly into `outLinearRgb` (3 * vCount).
 * Zero heap allocations per call; safe to run every animation frame on both CPU and WebGPU paths.
 */
export function writeSwingHeatmapLinearRgb(
  skinData: UnifiedSkinMeshData,
  voxelDisp: Float32Array | null,
  voxels: FatVoxel[],
  fatPhysics: FatPhysicsSettings,
  jiggleScale: number,
  metric: SwingHeatmapMetric,
  scaleMaxMm: number,
  outLinearRgb: Float32Array,
  computeStats: boolean,
): SwingLiveStats | null {
  const vCount = skinData.restPositions.length / 3;
  const voxIndices = skinData.voxelIndices;
  const voxWeights = skinData.voxelWeights;
  const mobility = skinData.fatMobility;
  const voxCount = voxelDisp ? Math.min(voxels.length, voxelDisp.length / 3) : 0;

  const lutR = metric === 'capPressure' ? LUT_CAP_R : LUT_DISP_R;
  const lutG = metric === 'capPressure' ? LUT_CAP_G : LUT_DISP_G;
  const lutB = metric === 'capPressure' ? LUT_CAP_B : LUT_DISP_B;

  if (!voxelDisp || voxCount === 0) {
    const r0 = lutR[0];
    const g0 = lutG[0];
    const b0 = lutB[0];
    for (let i = 0; i < vCount; i++) {
      const o = i * 3;
      outLinearRgb[o] = r0;
      outLinearRgb[o + 1] = g0;
      outLinearRgb[o + 2] = b0;
    }
    return computeStats ? { meanMm: 0, p95Mm: 0, maxMm: 0, atKneePct: 0 } : null;
  }

  const tuning = resolveFatSwingTuning(fatPhysics);
  const softScale = clamp(fatPhysics.softness, 0, 4);
  const couplingStrength = clamp(fatPhysics.coupling, 0, 1);
  const effJiggle = Math.max(0, jiggleScale) * softScale;
  const reachScale = Math.max(0.4 * Math.min(1, softScale / 0.25), effJiggle);
  const reachCap = Math.min(1.35, 0.55 + 0.55 * reachScale);
  const capFactor = reachCap * (1.0 - tuning.couplingCapDrop * couplingStrength);
  const fasciaClampScale = clamp(fatPhysics.fasciaStiffness, 0, 1.5) * 0.9;
  const rawInnerCap = computeRawInnerCap(tuning.maxSwingCap);
  const maxSwingCap = tuning.maxSwingCap;
  const kneeFrac = tuning.tetherKnee;

  const invScaleM = 1 / Math.max(0.01, scaleMaxMm * 0.001);
  const isCapMode = metric === 'capPressure';

  let sumM = 0;
  let maxM = 0;
  let mobileCount = 0;
  let kneeCount = 0;
  if (computeStats) _histBins.fill(0);

  for (let i = 0; i < vCount; i++) {
    const mob = mobility[i];
    const base6 = i * 6;
    let dx = 0;
    let dy = 0;
    let dz = 0;
    let wSum = 0;
    let capSum = 0;

    if (mob > 0.001) {
      for (let k = 0; k < 6; k++) {
        const vi = voxIndices[base6 + k];
        if (vi < 0 || vi >= voxCount) continue;
        const w = voxWeights[base6 + k];
        if (w <= 0) continue;
        const v3 = vi * 3;
        dx += voxelDisp[v3] * w;
        dy += voxelDisp[v3 + 1] * w;
        dz += voxelDisp[v3 + 2] * w;
        wSum += w;
        if (isCapMode || computeStats) {
          const fv = voxels[vi];
          const fBias = Math.max(0, (fv.fasciaStiffness ?? 0.3) - 0.3);
          const effStiff = Math.min(0.96, fv.stiffness + fBias * fasciaClampScale);
          const rawCap = 0.006 + fv.muscleDist * 0.78;
          const localCap = Math.min(
            maxSwingCap,
            Math.min(rawInnerCap, rawCap) * capFactor * (1.0 - effStiff * 0.85),
          );
          capSum += localCap * w;
        }
      }
    }

    let magM = 0;
    let norm = 0;
    if (wSum > 1e-5) {
      const invW = 1 / wSum;
      dx *= invW;
      dy *= invW;
      dz *= invW;
      const rawMag = Math.sqrt(dx * dx + dy * dy + dz * dz);
      magM = rawMag * mob;
      if (isCapMode) {
        const avgCap = capSum * invW;
        norm = avgCap > 0.002 ? (rawMag / avgCap) : 0;
      } else {
        norm = magM * invScaleM;
      }
      if (computeStats) {
        mobileCount++;
        sumM += magM;
        if (magM > maxM) maxM = magM;
        const bin = Math.min(255, Math.floor(magM * 1000));
        _histBins[bin]++;
        const avgCap = capSum * invW;
        if (avgCap > 0.002 && rawMag >= avgCap * kneeFrac * 0.96) {
          kneeCount++;
        }
      }
    }

    const idx = norm <= 0 ? 0 : norm >= 1 ? LUT_SIZE : (norm * LUT_SIZE) | 0;
    const o = i * 3;
    outLinearRgb[o] = lutR[idx];
    outLinearRgb[o + 1] = lutG[idx];
    outLinearRgb[o + 2] = lutB[idx];
  }

  if (!computeStats) return null;
  let p95Mm = 0;
  if (mobileCount > 0) {
    const target = Math.ceil(mobileCount * 0.95);
    let acc = 0;
    for (let b = 0; b < 256; b++) {
      acc += _histBins[b];
      if (acc >= target) {
        p95Mm = b;
        break;
      }
    }
  }
  return {
    meanMm: mobileCount > 0 ? (sumM / mobileCount) * 1000 : 0,
    p95Mm,
    maxMm: maxM * 1000,
    atKneePct: mobileCount > 0 ? (kneeCount / mobileCount) * 100 : 0,
  };
}
