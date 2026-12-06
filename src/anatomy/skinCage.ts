/*
 * Purpose: Builds the continuous quad skin cage surface and its preview wireframe.
 * Inputs: SkinBranch[] rings, bodyFat/muscleMass scaling, skin zone ids.
 * Outputs: ContinuousSkinCageResult (verts/quads/zone per vertex) and cage lines.
 * To change raw ring vertex generation, edit skinCageRings.ts; not this file.
 */
import { clamp, sub3 } from './math';
import { mapBodyFatToFactor } from './skin';
import {
  addOffsetToRing,
  appendCap12,
  appendNeckCap16,
  buildLeftArmRing12,
  buildLeftLegRing12,
  buildTorsoRing16,
  getRingTById,
  lerpRing,
  mirrorVertsX,
  sampleTorsoAt,
  shrinkRingToBevel,
} from './skinCageRings';
import {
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
import type { SkinBranch, Vec3 } from './types';

export interface ContinuousSkinCageResult {
  positions: Float32Array;
  quads: Uint32Array;
  faceZones: Uint8Array;
  wireSegments: Float32Array;
}

/**
 * Builds the single continuous, 100% all-quad, watertight human base manifold cage:
 * - Zero disconnected tubes or open caps
 * - Clean 16->12 perineum bridge splitting pelvis into Left & Right legs
 * - Clean 16->12 axilla/deltoid splits branching into Left & Right arms
 * - Tight cutoff bevels & all-quad 3x3 / 4x4 caps at C4 neck, wrists, and ankles.
 */
export function buildContinuousSkinCage(
  skinBranches: SkinBranch[],
  bodyFat = 0.10,
  muscleMass = 0.10,
): ContinuousSkinCageResult {
  const torso = skinBranches.find((b) => b.id === 'skin_torso') ?? skinBranches[0];
  const armL = skinBranches.find((b) => b.id === 'skin_arm_L');
  const legL = skinBranches.find((b) => b.id === 'skin_leg_L');
  if (!torso || !armL || !legL) {
    throw new Error('Continuous skin cage requires torso, arm_L, and leg_L branches.');
  }

  const f = mapBodyFatToFactor(bodyFat);

  const verts: number[] = [];
  const quads: number[] = [];
  const faceZones: number[] = [];
  const wireSegments: number[] = [];

  const pushVert = (p: Vec3): number => {
    const idx = verts.length / 3;
    verts.push(p[0], p[1], p[2]);
    return idx;
  };
  const pushRingVerts = (pts: Vec3[]): number[] => pts.map(pushVert);
  const pushQuad = (a: number, b: number, c: number, d: number, zone: number) => {
    quads.push(a, b, c, d);
    faceZones.push(zone);
  };
  const emitWireEdge = (ia: number, ib: number) => {
    wireSegments.push(
      verts[ia * 3], verts[ia * 3 + 1], verts[ia * 3 + 2],
      verts[ib * 3], verts[ib * 3 + 1], verts[ib * 3 + 2],
    );
  };

  // Sample torso axial parameters from SkinBranch
  const tPelvis = getRingTById(torso, 'pelvisFloor', 0);
  const tHips = getRingTById(torso, 'hips', 1);
  const tLowerBelly = getRingTById(torso, 'lowerBelly', 2);
  const tWaist = getRingTById(torso, 'waist', 3);
  const tUpperWaist = getRingTById(torso, 'upperWaist', 4);
  const tChest = getRingTById(torso, 'chest', 5);
  const tUpperChest = getRingTById(torso, 'upperChest', 6);
  const tShoulders = getRingTById(torso, 'shoulders', 7);
  const tTraps = getRingTById(torso, 'trapsSlope', 8);
  const tNeckBase = getRingTById(torso, 'neckBase', 9);
  const tNeckCut = getRingTById(torso, 'neckCut', 10);

  // Build 16-vert torso rings
  const rawPtsH = buildTorsoRing16(sampleTorsoAt(torso, tPelvis * 0.42 + tHips * 0.58), 0.05, bodyFat, muscleMass, {
    sideScale: 0.99,
    gluteBoost: 0.30,
  });
  // Sculpt diagonal inguinal / gluteal arch on H: higher at lateral trochanters (k=4,12), gentle curve medially (k=0,8)
  const hArchOffsets = [
    -0.014, -0.010, -0.002, 0.008, 0.016, 0.007, -0.003, -0.011,
    -0.014, -0.011, -0.003, 0.007, 0.016, 0.008, -0.002, -0.010,
  ];
  const ptsH: Vec3[] = rawPtsH.map((pt, k) => [pt[0], pt[1] + hArchOffsets[k], pt[2]]);
  const ptsHips = buildTorsoRing16(sampleTorsoAt(torso, tHips), tHips, bodyFat, muscleMass, { gluteBoost: 0.35 });
  const ptsIliac = buildTorsoRing16(sampleTorsoAt(torso, (tHips + tLowerBelly) * 0.5), (tHips + tLowerBelly) * 0.5, bodyFat, muscleMass);
  const ptsLowerBelly = buildTorsoRing16(sampleTorsoAt(torso, tLowerBelly), tLowerBelly, bodyFat, muscleMass);
  const ptsWaist = buildTorsoRing16(sampleTorsoAt(torso, tWaist), tWaist, bodyFat, muscleMass);
  const ptsUpperWaist = buildTorsoRing16(sampleTorsoAt(torso, tUpperWaist), tUpperWaist, bodyFat, muscleMass);
  const ptsAxilla = buildTorsoRing16(sampleTorsoAt(torso, tChest), tChest, bodyFat, muscleMass);
  const ptsMidHole = buildTorsoRing16(sampleTorsoAt(torso, tUpperChest), tUpperChest, bodyFat, muscleMass);
  const ptsShoulderTop = buildTorsoRing16(sampleTorsoAt(torso, tShoulders), tShoulders, bodyFat, muscleMass);
  const ptsTraps = buildTorsoRing16(sampleTorsoAt(torso, tTraps), tTraps, bodyFat, muscleMass);
  const ptsNeckBase = buildTorsoRing16(sampleTorsoAt(torso, tNeckBase), tNeckBase, bodyFat, muscleMass);
  const tNeckMid = tNeckBase + (tNeckCut - tNeckBase) * 0.55;
  const ptsNeckMid = buildTorsoRing16(sampleTorsoAt(torso, tNeckMid), tNeckMid, bodyFat, muscleMass);
  const ptsNeckCut = buildTorsoRing16(sampleTorsoAt(torso, tNeckCut), tNeckCut, bodyFat, muscleMass);
  const ptsNeckBevel = shrinkRingToBevel(ptsNeckCut, 0.985, [0, -0.004, 0]);

  const H = pushRingVerts(ptsH);
  const R_hips = pushRingVerts(ptsHips);
  const R_iliac = pushRingVerts(ptsIliac);
  const R_belly = pushRingVerts(ptsLowerBelly);
  const R_waist = pushRingVerts(ptsWaist);
  const R_uWaist = pushRingVerts(ptsUpperWaist);
  const A = pushRingVerts(ptsAxilla);

  // Mid-armhole anterior panel B[14,15,0,1,2] & posterior panel B[6,7,8,9,10]
  const B = new Array<number>(16).fill(-1);
  for (const idx of [14, 15, 0, 1, 2, 6, 7, 8, 9, 10]) {
    B[idx] = pushVert(ptsMidHole[idx]);
  }
  const C = pushRingVerts(ptsShoulderTop);
  const R_traps = pushRingVerts(ptsTraps);
  const R_neckBase = pushRingVerts(ptsNeckBase);
  const R_neckMid = pushRingVerts(ptsNeckMid);
  const R_neckBevel = pushRingVerts(ptsNeckBevel);
  const R_neckCut = pushRingVerts(ptsNeckCut);

  // Perineum centerline bridge connecting H[0] (anterior pubis) -> pFront -> pMid -> pBack -> H[8] (gluteal cleft)
  const h0 = ptsH[0];
  const h8 = ptsH[8];
  const perineumBaseY = Math.min(h0[1], h8[1]) - (0.022 + 0.004 * clamp(f, 0.6, 1.8));
  const pFront = pushVert([0, perineumBaseY + 0.015, h0[2] * 0.55 + h8[2] * 0.45 + 0.020]);
  const pMid = pushVert([0, perineumBaseY, h0[2] * 0.35 + h8[2] * 0.65]);
  const pBack = pushVert([0, perineumBaseY + 0.016, h0[2] * 0.15 + h8[2] * 0.85 - 0.016]);

  // Keep the editable cage useful: add real quad rows at a maximum ~35 mm axial spacing.
  // Intermediate rows are sampled from the same torso spline (not merely display-only wire lines).
  const maxAxialRowSpacing = 0.035;
  const meanRingCenter = (pts: Vec3[]): Vec3 => {
    const center: Vec3 = [0, 0, 0];
    for (const p of pts) {
      center[0] += p[0] / pts.length;
      center[1] += p[1] / pts.length;
      center[2] += p[2] / pts.length;
    }
    return center;
  };
  const axialSegments = (lowPts: Vec3[], highPts: Vec3[]): number => {
    const a = meanRingCenter(lowPts);
    const b = meanRingCenter(highPts);
    const distance = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    return Math.max(1, Math.ceil(distance / maxAxialRowSpacing));
  };
  const sampleIntermediateTorsoRing = (t: number): Vec3[] =>
    buildTorsoRing16(sampleTorsoAt(torso, t), t, bodyFat, muscleMass);

  const connectRingRows16 = (
    low: number[],
    high: number[],
    zone: number | ((edge: number) => number),
  ) => {
    for (let k = 0; k < 16; k++) {
      const kNext = (k + 1) & 15;
      pushQuad(low[k], low[kNext], high[kNext], high[k], typeof zone === 'number' ? zone : zone(k));
    }
  };

  const connectClosedRings16 = (
    low: number[],
    high: number[],
    lowPts: Vec3[],
    highPts: Vec3[],
    tLow: number,
    tHigh: number,
    zone: number | ((edge: number) => number),
    linearInterpolation = false,
  ) => {
    const segments = axialSegments(lowPts, highPts);
    let previous = low;
    for (let step = 1; step < segments; step++) {
      const amount = step / segments;
      const t = tLow + (tHigh - tLow) * amount;
      const points = linearInterpolation
        ? lerpRing(lowPts, highPts, amount)
        : sampleIntermediateTorsoRing(t);
      const current = pushRingVerts(points);
      connectRingRows16(previous, current, zone);
      previous = current;
    }
    connectRingRows16(previous, high, zone);
  };

  // Lower & Mid Torso: midline pelvis stays strict PELVIS_ABDOMEN while lateral hip arches transition cleanly into HIP_CREASE_L/R.
  const hipZoneForEdge = (edge: number): number => {
    if (edge >= 1 && edge <= 6) return SKIN_ZONE_HIP_CREASE_L;
    if (edge >= 9 && edge <= 14) return SKIN_ZONE_HIP_CREASE_R;
    return SKIN_ZONE_PELVIS_ABDOMEN;
  };
  const tPerineum = tPelvis * 0.42 + tHips * 0.58;
  connectClosedRings16(H, R_hips, ptsH, ptsHips, tPerineum, tHips, hipZoneForEdge, true);
  const tIliac = (tHips + tLowerBelly) * 0.5;
  connectClosedRings16(R_hips, R_iliac, ptsHips, ptsIliac, tHips, tIliac, SKIN_ZONE_PELVIS_ABDOMEN);
  connectClosedRings16(R_iliac, R_belly, ptsIliac, ptsLowerBelly, tIliac, tLowerBelly, SKIN_ZONE_PELVIS_ABDOMEN);
  connectClosedRings16(R_belly, R_waist, ptsLowerBelly, ptsWaist, tLowerBelly, tWaist, SKIN_ZONE_PELVIS_ABDOMEN);
  connectClosedRings16(R_waist, R_uWaist, ptsWaist, ptsUpperWaist, tWaist, tUpperWaist, SKIN_ZONE_WAIST_MID_TORSO);
  connectClosedRings16(R_uWaist, A, ptsUpperWaist, ptsAxilla, tUpperWaist, tChest, SKIN_ZONE_CHEST_THORAX);

  // Keep the armhole boundary as one continuous 12-vertex loop.
  // Central sternum & spine panels remain strict CHEST_THORAX; lateral armhole border strips belong
  // to SHOULDER_L / SHOULDER_R so upper-arm skinning blends smoothly across holeL/holeR without cliffs.
  const frontIndices = [14, 15, 0, 1, 2];
  for (let i = 0; i < frontIndices.length - 1; i++) {
    const k0 = frontIndices[i];
    const k1 = frontIndices[i + 1];
    const zFront =
      k0 === 1 && k1 === 2
        ? SKIN_ZONE_SHOULDER_L
        : k0 === 14 && k1 === 15
          ? SKIN_ZONE_SHOULDER_R
          : SKIN_ZONE_CHEST_THORAX;
    pushQuad(A[k0], A[k1], B[k1], B[k0], zFront);
    pushQuad(B[k0], B[k1], C[k1], C[k0], zFront);
  }

  const backIndices = [6, 7, 8, 9, 10];
  for (let i = 0; i < backIndices.length - 1; i++) {
    const k0 = backIndices[i];
    const k1 = backIndices[i + 1];
    const zBack =
      k0 === 6 && k1 === 7
        ? SKIN_ZONE_SHOULDER_L
        : k0 === 9 && k1 === 10
          ? SKIN_ZONE_SHOULDER_R
          : SKIN_ZONE_CHEST_THORAX;
    pushQuad(A[k0], A[k1], B[k1], B[k0], zBack);
    pushQuad(B[k0], B[k1], C[k1], C[k0], zBack);
  }

  // Lower acromion cap transition just above C stays SHOULDER_L/R over the deltoid top
  const shoulderCapZone = (edge: number): number => {
    if (edge >= 2 && edge <= 5) return SKIN_ZONE_SHOULDER_L;
    if (edge >= 10 && edge <= 13) return SKIN_ZONE_SHOULDER_R;
    return SKIN_ZONE_TRAPS_NECK;
  };
  const midTrapT = (tShoulders + tTraps) * 0.5;
  const ptsMidTrap = sampleIntermediateTorsoRing(midTrapT);
  const R_midTrap = pushRingVerts(ptsMidTrap);
  connectRingRows16(C, R_midTrap, shoulderCapZone);
  connectRingRows16(R_midTrap, R_traps, SKIN_ZONE_TRAPS_NECK);
  connectClosedRings16(R_traps, R_neckBase, ptsTraps, ptsNeckBase, tTraps, tNeckBase, SKIN_ZONE_TRAPS_NECK);
  connectClosedRings16(R_neckBase, R_neckMid, ptsNeckBase, ptsNeckMid, tNeckBase, tNeckMid, SKIN_ZONE_TRAPS_NECK);
  connectClosedRings16(R_neckMid, R_neckBevel, ptsNeckMid, ptsNeckBevel, tNeckMid, tNeckCut, SKIN_ZONE_TRAPS_NECK);
  connectClosedRings16(R_neckBevel, R_neckCut, ptsNeckBevel, ptsNeckCut, tNeckCut, tNeckCut, SKIN_ZONE_TRAPS_NECK, true);

  appendNeckCap16(R_neckCut, ptsNeckCut, SKIN_ZONE_TRAPS_NECK, pushVert, pushQuad);

  // --- ARMS (extruded seamlessly from 12-vertex Left/Right armholes) ---
  const holeL = [C[4], C[3], C[2], B[2], A[2], A[3], A[4], A[5], A[6], B[6], C[6], C[5]];
  const holeR = [C[12], C[11], C[10], B[10], A[10], A[11], A[12], A[13], A[14], B[14], C[14], C[13]];

  const armRings = armL.rings;
  const armCenters = armRings.map((r) => r.center);
  const armPtsList: { pts: Vec3[]; zoneL: number; zoneR: number }[] = [];

  for (let i = 0; i < armRings.length; i++) {
    const r = armRings[i];
    const tPrev = i === 0 ? armCenters[0] : armCenters[i - 1];
    const tNext = i === armRings.length - 1 ? armCenters[armRings.length - 1] : armCenters[i + 1];
    const tangent = sub3(tNext, tPrev);
    const id = r.id;
    const isShoulder = id.includes('armSocket') || id.includes('deltoid');
    const isElbow = id.includes('elbow');
    const isForearm = id.includes('forearm') || id.includes('lowerForearm') || id.includes('wrist');
    const sculpt = {
      deltoid: id.includes('deltoid') ? 1.0 : id.includes('armSocket') ? 0.5 : 0,
      elbow: isElbow ? 1.0 : 0,
      forearm: id.includes('forearm') ? 1.0 : id.includes('lowerForearm') ? 0.45 : 0,
      wrist: id.includes('wrist') ? 1.0 : 0,
    };
    const pts = buildLeftArmRing12(r, tangent, sculpt);
    // Insert intermediate biceps/triceps ring & flanking loops around elbow for knee-smooth joint bending
    if (i === 2) {
      const prevPts = armPtsList[armPtsList.length - 1].pts;
      armPtsList.push({
        pts: lerpRing(prevPts, pts, 0.5),
        zoneL: SKIN_ZONE_UPPER_ARM_L,
        zoneR: SKIN_ZONE_UPPER_ARM_R,
      });
    } else if (i === 3) {
      const prevPts = armPtsList[armPtsList.length - 1].pts;
      armPtsList.push({
        pts: lerpRing(prevPts, pts, 0.58),
        zoneL: SKIN_ZONE_UPPER_ARM_L,
        zoneR: SKIN_ZONE_UPPER_ARM_R,
      });
    } else if (i === 4) {
      const prevPts = armPtsList[armPtsList.length - 1].pts;
      armPtsList.push({
        pts: lerpRing(prevPts, pts, 0.42),
        zoneL: SKIN_ZONE_FOREARM_L,
        zoneR: SKIN_ZONE_FOREARM_R,
      });
    }
    const zL = isShoulder
      ? SKIN_ZONE_SHOULDER_L
      : isForearm
        ? SKIN_ZONE_FOREARM_L
        : SKIN_ZONE_UPPER_ARM_L;
    const zR = isShoulder
      ? SKIN_ZONE_SHOULDER_R
      : isForearm
        ? SKIN_ZONE_FOREARM_R
        : SKIN_ZONE_UPPER_ARM_R;

    if (i === armRings.length - 1) {
      armPtsList.push({
        pts: addOffsetToRing(shrinkRingToBevel(pts, 1.02), -0.002, 0.004, -0.001),
        zoneL: SKIN_ZONE_FOREARM_L,
        zoneR: SKIN_ZONE_FOREARM_R,
      });
    }
    armPtsList.push({ pts, zoneL: zL, zoneR: zR });
  }

  // Stitch Left & Right Arm rings cleanly onto holeL and holeR
  let prevArmL = holeL;
  let prevArmR = holeR;
  let lastArmPtsL: Vec3[] = [];
  let lastArmPtsR: Vec3[] = [];

  for (let i = 0; i < armPtsList.length; i++) {
    const entry = armPtsList[i];
    const ptsL = entry.pts;
    const ptsR = mirrorVertsX(ptsL);
    const loopL = pushRingVerts(ptsL);
    const loopR = pushRingVerts(ptsR);

    for (let k = 0; k < 12; k++) {
      const kNext = (k + 1) % 12;
      pushQuad(prevArmL[k], prevArmL[kNext], loopL[kNext], loopL[k], entry.zoneL);
      pushQuad(prevArmR[k], prevArmR[kNext], loopR[kNext], loopR[k], entry.zoneR);
    }

    prevArmL = loopL;
    prevArmR = loopR;
    lastArmPtsL = ptsL;
    lastArmPtsR = ptsR;
  }
  appendCap12(prevArmL, lastArmPtsL, SKIN_ZONE_FOREARM_L, false, pushVert, pushQuad);
  appendCap12(prevArmR, lastArmPtsR, SKIN_ZONE_FOREARM_R, false, pushVert, pushQuad);

  // --- LEGS (extruded seamlessly from perineum-split L_top & R_top) ---
  const L_top = [H[0], H[1], H[2], H[3], H[4], H[5], H[6], H[7], H[8], pBack, pMid, pFront];
  const R_top = [H[0], pFront, pMid, pBack, H[8], H[9], H[10], H[11], H[12], H[13], H[14], H[15]];

  const legRings = legL.rings;
  const legCenters = legRings.map((r) => r.center);
  const legPtsList: { pts: Vec3[]; zoneL: number; zoneR: number }[] = [];

  for (let i = 0; i < legRings.length; i++) {
    const r = legRings[i];
    const tPrev = i === 0 ? legCenters[0] : legCenters[i - 1];
    const tNext = i === legRings.length - 1 ? legCenters[legRings.length - 1] : legCenters[i + 1];
    const tangent = sub3(tNext, tPrev);
    const id = r.id;
    const isHip = id.includes('hipSocket');
    const isShin = id.includes('calf') || id.includes('lowerCalf') || id.includes('ankle');
    const isKnee = id.includes('knee');

    const pts = buildLeftLegRing12(r, tangent, {
      thigh: id.includes('thigh') || id.includes('upperThigh') ? 1.0 : 0,
      knee: isKnee ? 1.0 : 0,
      calf: id.includes('calf') ? 1.0 : id.includes('lowerCalf') ? 0.35 : 0,
      ankle: id.includes('ankle') ? 1.0 : 0,
    });

    if (i === 0) {
      // Sub-trochanteric / sub-gluteal transition loop sits cleanly below the diagonal H-arch with zero overhang
      const subGlute = pts.map((p, k) => {
        const yAdjust = k >= 8 || k === 0 ? -0.040 : k <= 2 ? -0.044 : -0.050;
        return [p[0], p[1] + yAdjust, p[2]] as Vec3;
      });
      legPtsList.push({ pts: subGlute, zoneL: SKIN_ZONE_HIP_CREASE_L, zoneR: SKIN_ZONE_HIP_CREASE_R });
      continue;
    }

    if (i === 1) {
      const prevSubGlute = legPtsList[legPtsList.length - 1].pts;
      legPtsList.push({
        pts: lerpRing(prevSubGlute, pts, 0.50),
        zoneL: SKIN_ZONE_HIP_CREASE_L,
        zoneR: SKIN_ZONE_HIP_CREASE_R,
      });
    }

    if (i === legRings.length - 1) {
      legPtsList.push({
        pts: addOffsetToRing(shrinkRingToBevel(pts, 1.02), 0, 0.005, 0),
        zoneL: SKIN_ZONE_SHIN_L,
        zoneR: SKIN_ZONE_SHIN_R,
      });
    }

    const zL = isHip ? SKIN_ZONE_HIP_CREASE_L : isShin ? SKIN_ZONE_SHIN_L : SKIN_ZONE_THIGH_L;
    const zR = isHip ? SKIN_ZONE_HIP_CREASE_R : isShin ? SKIN_ZONE_SHIN_R : SKIN_ZONE_THIGH_R;
    legPtsList.push({ pts, zoneL: zL, zoneR: zR });
  }

  let prevLegL = L_top;
  let prevLegR = R_top;
  let lastLegPtsL: Vec3[] = [];
  let lastLegPtsR: Vec3[] = [];

  for (let i = 0; i < legPtsList.length; i++) {
    const entry = legPtsList[i];
    const ptsL = entry.pts;
    const ptsR = mirrorVertsX(ptsL);
    const loopL = pushRingVerts(ptsL);
    const loopR = pushRingVerts(ptsR);

    for (let k = 0; k < 12; k++) {
      const kNext = (k + 1) % 12;
      pushQuad(loopL[k], loopL[kNext], prevLegL[kNext], prevLegL[k], entry.zoneL);
      pushQuad(loopR[k], loopR[kNext], prevLegR[kNext], prevLegR[k], entry.zoneR);
    }

    prevLegL = loopL;
    prevLegR = loopR;
    lastLegPtsL = ptsL;
    lastLegPtsR = ptsR;
  }
  appendCap12(prevLegL, lastLegPtsL, SKIN_ZONE_SHIN_L, true, pushVert, pushQuad);
  appendCap12(prevLegR, lastLegPtsR, SKIN_ZONE_SHIN_R, true, pushVert, pushQuad);

  // Deduplicate cage wireframe segments so Skin Cage mode displays the exact continuous quad topology cleanly
  const emittedWire = new Set<string>();
  const qCount = quads.length / 4;
  for (let q = 0; q < qCount; q++) {
    const idx = [quads[q * 4], quads[q * 4 + 1], quads[q * 4 + 2], quads[q * 4 + 3]];
    for (let k = 0; k < 4; k++) {
      const a = idx[k];
      const b = idx[(k + 1) & 3];
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = `${lo}:${hi}`;
      if (!emittedWire.has(key)) {
        emittedWire.add(key);
        emitWireEdge(lo, hi);
      }
    }
  }

  return {
    positions: new Float32Array(verts),
    quads: new Uint32Array(quads),
    faceZones: new Uint8Array(faceZones),
    wireSegments: new Float32Array(wireSegments),
  };
}

/**
 * Generates unified wireframe line segments for Skin Cage editing mode from the continuous quad manifold.
 */
export function buildContinuousSkinCageLines(
  skinBranches: SkinBranch[],
  bodyFat = 0.10,
  muscleMass = 0.10,
): Float32Array {
  return buildContinuousSkinCage(skinBranches, bodyFat, muscleMass).wireSegments;
}
