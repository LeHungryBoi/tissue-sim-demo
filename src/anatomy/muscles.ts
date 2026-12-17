/*
 * Purpose: Builds the default muscle set from skeleton data and applies node edits.
 * Inputs: bodyFat/muscleMass settings, SkeletonBone/SkeletonJoint arrays, edit payloads.
 * Outputs: MuscleDef[] via createDefaultMuscles plus edited stations/radii.
 * To change muscle station catalogues, edit musclePresets.ts; not this file.
 */
import { clamp, dist3, dot3, evalProgressBlend, len3, normalize3, sub3 } from './math';
import { getMuscleStationFrames } from './muscleGeometry';
import { buildBaselineMuscleTemplates } from './musclePresets';
import {
  BASE_HIP_X,
  BASE_SHOULDER_X,
  BASE_SPINE_THORAX_Z,
  computeSkeletonFrameParams,
  createDefaultSkeleton,
  createOsteologyProxies,
  evaluateOsteologySDF,
  getArmAxisOffsetX,
  getJointMap,
  getLegAxisOffsetX,
  mapMuscleMassToDelta,
} from './skeleton';
import type { MuscleDef, SkeletonBone, SkeletonJoint, Vec3 } from './types';

export const BASE_BICEP_FRONT_RADIUS = 0.021;

/**
 * Deep intracavitary, interosseous, and sub-osteological muscles whose anatomical seats lie inside
 * or flush against the ribcage, pelvic basin, anterior scapula, spine groove, or limb bones and
 * must not be pushed outward by the coarse osteology clearance SDF.
 */
const DEEP_OSTEOLOGY_ATTACHED_IDS = new Set([
  'diaphragm',
  'transversusThoracis',
  'intercostalExt',
  'intercostalPost',
  'subclavius',
  'subscapularis',
  'supraspinatus',
  'quadratusLumborum',
  'multifidus',
  'spinalis',
  'psoasMajor',
  'iliacus',
  'obturatorInt',
  'obturatorExt',
  'piriformis',
  'quadratusFem',
  'pelvicFloor',
  'pectineus',
  'gluteMin',
  'vastusInt',
  'popliteus',
  'tibialisPost',
  'flexDigLong',
  'flexHalLong',
  'extHalLong',
  'fibularisBrev',
  'supinator',
  'pronatorQuad',
  'flexDigProf',
  'flexPollicisLong',
]);

function getBaseMuscleKey(id: string): string {
  return id.replace(/_[LRC]$/, '');
}

export function isDeepOsteologyMuscle(id: string): boolean {
  return DEEP_OSTEOLOGY_ATTACHED_IDS.has(getBaseMuscleKey(id));
}

/**
 * Resolves any mild deep-bone intersection at rest by pushing station centers radially outward
 * from the active scaled osteological proxies (ribcage, pelvis, scapulae, spine, long bones)
 * so superficial muscles drape cleanly over bones at every body size.
 */
function ensureOsteologicalClearance(
  muscles: MuscleDef[],
  joints: SkeletonJoint[],
  bones: SkeletonBone[],
): MuscleDef[] {
  const jointMap = getJointMap(joints);
  const osteo = createOsteologyProxies(joints);
  const eps = 0.006;

  return muscles.map((mus) => {
    if (mus.region === 'neck' || DEEP_OSTEOLOGY_ATTACHED_IDS.has(getBaseMuscleKey(mus.id))) {
      return mus;
    }
    return {
      ...mus,
      stations: mus.stations.map((st) => {
        const c: Vec3 = [st.center[0], st.center[1], st.center[2]];
        const dBone = evaluateOsteologySDF(c, bones, jointMap, osteo);
        if (dBone >= 0.003) return st;

        // Finite-difference outward normal from osteology SDF
        const gx =
          evaluateOsteologySDF([c[0] + eps, c[1], c[2]], bones, jointMap, osteo) -
          evaluateOsteologySDF([c[0] - eps, c[1], c[2]], bones, jointMap, osteo);
        const gy =
          evaluateOsteologySDF([c[0], c[1] + eps, c[2]], bones, jointMap, osteo) -
          evaluateOsteologySDF([c[0], c[1] - eps, c[2]], bones, jointMap, osteo);
        const gz =
          evaluateOsteologySDF([c[0], c[1], c[2] + eps], bones, jointMap, osteo) -
          evaluateOsteologySDF([c[0], c[1], c[2] - eps], bones, jointMap, osteo);
        const gLen = Math.hypot(gx, gy, gz);
        if (gLen < 1e-5) return st;

        const push = 0.004 - dBone;
        return {
          center: [
            c[0] + (gx / gLen) * push,
            c[1] + (gy / gLen) * push,
            c[2] + (gz / gLen) * push,
          ] as Vec3,
          frontRef: [...st.frontRef] as Vec3,
          radii: [...st.radii] as [number, number, number, number],
        };
      }),
    };
  });
}

const MAJOR_IDS = new Set([
  'deltoid',
  'deltoidAnt',
  'deltoidPost',
  'bicep',
  'bicepShort',
  'tricep',
  'tricepLat',
  'rectusFem',
  'vastusLat',
  'glute',
  'calf',
  'gastrocLat',
  'soleus',
]);

const GAP_SENSITIVE_IDS = new Set([
  'adductor',
  'adductorLong',
  'adductorBrev',
  'gracilis',
  'pectineus',
  'transversusAbd',
  'sartorius',
  'coracobrachialis',
  'pecMinor',
  'pelvicFloor',
  'diaphragm',
  'transversusThoracis',
  'intercostalExt',
  'intercostalPost',
  'achilles',
  'plantaris',
]);

const LAT_RESTRAINED_IDS = new Set(['lat', 'latLat']);
const CORE_WAIST_IDS = new Set([
  'abs',
  'pyramidalis',
  'oblique',
  'obliqueInt',
  'erector',
  'iliocostalis',
]);

const DELTOID_IDS = new Set(['deltoid', 'deltoidAnt', 'deltoidPost']);

const UNIT_LIMB_BULK = { front: 1.0, back: 1.0, width: 1.0 } as const;

/**
 * Directional muscle-belly fill for limb regions at elevated muscleMass.
 * The Z-Anatomy templates are narrower in the coronal (side/lateral) plane than the
 * skin cage, so at 100% fat / 100% muscle the limbs read as thin muscles inside a
 * wide fat sleeve. These progress-blended scales grow the limb bellies toward
 * ~80% of the skin-cage radius (10-20% residual fat gap) while keeping the 10%
 * baseline and 0% slim regime untouched. Front/back depth is boosted more
 * selectively (forearm, anterior thigh, anterior calf) because several posterior
 * compartments already reach the cage at 100% muscle.
 */
function evalLimbBulkScale(
  m: number,
  region: string | undefined,
  isDeltoid: boolean,
  baseKey: string | undefined,
): { front: number; back: number; width: number } {
  if (baseKey && GAP_SENSITIVE_IDS.has(baseKey)) return UNIT_LIMB_BULK;
  if (isDeltoid) {
    const k = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.30],
      [1.5, 1.45],
      [2.0, 1.58],
    ]);
    return { front: k, back: k, width: k };
  }
  if (region === 'arm') {
    const depth = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.03],
      [1.5, 1.06],
      [2.0, 1.08],
    ]);
    const width = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.58],
      [1.5, 1.72],
      [2.0, 1.85],
    ]);
    return { front: depth, back: depth, width };
  }
  if (region === 'forearm') {
    const depth = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.38],
      [1.5, 1.48],
      [2.0, 1.55],
    ]);
    const width = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.50],
      [1.5, 1.68],
      [2.0, 1.82],
    ]);
    return { front: depth, back: depth, width };
  }
  if (region === 'thigh') {
    const front = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.14],
      [1.5, 1.22],
      [2.0, 1.28],
    ]);
    const width = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.58],
      [1.5, 1.72],
      [2.0, 1.85],
    ]);
    return { front, back: 1.0, width };
  }
  if (region === 'calf') {
    const front = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.08],
      [1.5, 1.14],
      [2.0, 1.18],
    ]);
    const width = evalProgressBlend(m, [
      [0.0, 1.0],
      [0.10, 1.0],
      [1.0, 1.30],
      [1.5, 1.42],
      [2.0, 1.52],
    ]);
    return { front, back: 1.0, width };
  }
  return UNIT_LIMB_BULK;
}
const PUBIC_ANCHORED_LEG_IDS = new Set([
  'adductor',
  'adductorLong',
  'adductorBrev',
  'gracilis',
  'pectineus',
]);

/**
 * Anatomically complete human écorché musculature (219 muscles: 109 bilateral pairs + 1 midline diaphragm).
 * Co-registered to the active scaled skeleton across `muscleMass` (0..2), `bodyFat` (0..2),
 * and `skeletonScale` (0.75..1.40) so long bones always stay centered inside limb muscle sleeves.
 */
export function createDefaultMuscles(
  muscleMass = 0.10,
  bodyFat = 0.10,
  skeletonScale = 1.0,
): MuscleDef[] {
  const m = clamp(muscleMass, 0, 2.0);
  const bf = clamp(bodyFat, 0, 2.0);
  const delta = mapMuscleMassToDelta(m); // 0.18 at 0%, 1.0 at 10%, 3.185 at 200%
  const deltaShift = delta - 1.0; // -0.82 .. 0.0 .. +2.185
  const frame = computeSkeletonFrameParams(bodyFat, muscleMass, skeletonScale);
  const { joints, bones } = createDefaultSkeleton(bodyFat, muscleMass, skeletonScale);

  const rawMuscles = buildBaselineMuscleTemplates();
  const isBaselineFrame =
    Math.abs(deltaShift) < 1e-4 &&
    Math.abs(frame.fatExtra) < 1e-4 &&
    Math.abs(frame.skeletonScale - 1.0) < 1e-4;
  if (isBaselineFrame) {
    return ensureOsteologicalClearance(rawMuscles, joints, bones);
  }

  // Structural postural/core support boost on high bodyFat regimes (keeps internal muscles proportional to big silhouettes)
  const fatSupportBoost = evalProgressBlend(bf, [
    [0.0, 0.0],
    [0.85, 0.0],
    [1.20, 0.06],
    [1.50, 0.14],
    [2.0, 0.24],
  ]);

  // Progress-blended hypertrophy scales: boost high-preset (150%..200%) muscle share to structurally fill big frames
  const majorScale =
    evalProgressBlend(m, [
      [0.0, 0.60],
      [0.10, 1.0],
      [1.0, 1.98],
      [1.50, 2.66],
      [2.0, 3.40],
    ]) *
    (1.0 + fatSupportBoost);
  const limbScale =
    evalProgressBlend(m, [
      [0.0, 0.62],
      [0.10, 1.0],
      [1.0, 1.94],
      [1.50, 2.58],
      [2.0, 3.28],
    ]) *
    (1.0 + fatSupportBoost * 0.72);
  const coreScale =
    evalProgressBlend(m, [
      [0.0, 0.64],
      [0.10, 1.0],
      [1.0, 1.82],
      [1.50, 2.40],
      [2.0, 3.02],
    ]) *
    (1.0 + fatSupportBoost * 0.95);
  const absScale =
    evalProgressBlend(m, [
      [0.0, 0.64],
      [0.10, 1.0],
      [1.0, 1.66],
      [1.50, 2.16],
      [2.0, 2.68],
    ]) *
    (1.0 + fatSupportBoost * 0.85);
  const mediumScale =
    evalProgressBlend(m, [
      [0.0, 0.64],
      [0.10, 1.0],
      [1.0, 1.72],
      [1.50, 2.26],
      [2.0, 2.84],
    ]) *
    (1.0 + fatSupportBoost * 0.82);
  const safeGapScale = evalProgressBlend(m, [
    [0.0, 0.75],
    [0.10, 1.0],
    [1.0, 1.38],
    [1.50, 1.68],
    [2.0, 1.96],
  ]);
  const latScale =
    evalProgressBlend(m, [
      [0.0, 0.68],
      [0.10, 1.0],
      [1.0, 1.24],
      [1.50, 1.44],
      [2.0, 1.64],
    ]) *
    (1.0 + fatSupportBoost * 0.35);
  const trapScale =
    evalProgressBlend(m, [
      [0.0, 0.68],
      [0.10, 1.0],
      [1.0, 1.48],
      [1.50, 1.80],
      [2.0, 2.12],
    ]) *
    (1.0 + fatSupportBoost * 0.45);
  const gluteSagittalScale =
    evalProgressBlend(m, [
      [0.0, 0.64],
      [0.10, 1.0],
      [1.0, 1.72],
      [1.50, 2.18],
      [2.0, 2.64],
    ]) *
    (1.0 + fatSupportBoost * 0.72);
  const gluteOuterScale =
    evalProgressBlend(m, [
      [0.0, 0.70],
      [0.10, 1.0],
      [1.0, 1.32],
      [1.50, 1.46],
      [2.0, 1.58],
    ]) *
    (1.0 + fatSupportBoost * 0.35);
  const gluteInnerScale =
    evalProgressBlend(m, [
      [0.0, 0.72],
      [0.10, 1.0],
      [1.0, 1.24],
      [1.50, 1.34],
      [2.0, 1.44],
    ]) *
    (1.0 + fatSupportBoost * 0.25);

  const scaled = rawMuscles.map((mus) => {
    const baseKey = getBaseMuscleKey(mus.id);
    const isLimbBellies =
      mus.region === 'arm' ||
      mus.region === 'forearm' ||
      mus.region === 'thigh' ||
      mus.region === 'calf';
    const s = LAT_RESTRAINED_IDS.has(baseKey)
      ? latScale
      : baseKey === 'trap' || baseKey === 'trapMid'
        ? trapScale
        : baseKey === 'glute'
          ? gluteSagittalScale
          : MAJOR_IDS.has(baseKey)
            ? majorScale
            : GAP_SENSITIVE_IDS.has(baseKey)
              ? safeGapScale
              : isLimbBellies
                ? limbScale
                : baseKey === 'abs' || baseKey === 'pyramidalis'
                  ? absScale
                  : CORE_WAIST_IDS.has(baseKey) || mus.region === 'abdomen'
                    ? coreScale
                    : mediumScale;
    const xSign = mus.side === 'L' ? 1 : mus.side === 'R' ? -1 : 0;
    const frames = getMuscleStationFrames(mus);
    const isDeltoid = DELTOID_IDS.has(baseKey);
    const isShoulderBridge =
      mus.region === 'shoulder' ||
      mus.boneId === 'b_clavL' ||
      mus.boneId === 'b_clavR' ||
      mus.boneId === 'b_scapL' ||
      mus.boneId === 'b_scapR' ||
      mus.distalBoneId === 'b_upperArmL' ||
      mus.distalBoneId === 'b_upperArmR';
    const isPubicLeg = PUBIC_ANCHORED_LEG_IDS.has(baseKey);

    return {
      ...mus,
      stations: mus.stations.map((st, stIdx) => {
        let cx = st.center[0];
        let cy = st.center[1];
        let cz = st.center[2];
        const absX = Math.abs(cx);
        const stSign = cx >= 0 ? 1 : -1;

        if (mus.group === 'arm') {
          const axisOff = getArmAxisOffsetX(cy, frame);
          if (isDeltoid) {
            // Deltoid stations run humeral insertion [0] -> mid belly [1] -> acromion/clavicle/spine origin [2]
            const origX =
              baseKey === 'deltoid' ? frame.shoulderShiftX * 0.90 : frame.clavicleShiftX * 1.05;
            const w = stIdx === 2 ? origX : stIdx === 1 ? axisOff * 0.94 : axisOff;
            cx += xSign * w;
            if (stIdx === 2) {
              cy += frame.musShift * 0.002 + frame.fatExtra * 0.001;
            } else if (stIdx === 1) {
              cy += frame.musShift * 0.002;
            }
          } else if (baseKey === 'coracobrachialis') {
            // Coracobrachialis runs coracoid origin [0] -> mid belly [1] -> humeral shaft [2]
            const w =
              stIdx === 0
                ? frame.clavicleShiftX * 0.92
                : stIdx === 1
                  ? (frame.clavicleShiftX * 0.92 + axisOff) * 0.5
                  : axisOff;
            cx += xSign * w;
          } else {
            // Keep all upper-arm & forearm muscle bellies centered directly around the humerus / radius-ulna axis
            cx += xSign * axisOff;
          }
          // Track glenohumeral shoulder elevation at proximal humeral attachments
          if (!isDeltoid && cy > 1.24) {
            const topW = clamp((cy - 1.24) / (1.364 - 1.24), 0, 1);
            cy += frame.musShift * 0.002 * topW;
          }
        } else if (mus.group === 'leg') {
          const legOff = getLegAxisOffsetX(cy, frame);
          if (isPubicLeg && stIdx === 0 && absX < 0.068) {
            // Keep medial pubic origin anchored near pubic symphysis/pelvis scale while distal shaft follows femur
            cx *= frame.pelvisScaleX;
          } else if (baseKey === 'pelvicFloor') {
            cx *= frame.pelvisScaleX;
          } else if (baseKey === 'glute') {
            // Keep sacral origin near pelvis and bias mid-belly posteriorly without flaring past the greater trochanter
            const gluteOffW = stIdx === 0 ? 0.35 : stIdx === 1 ? 0.55 : 0.85;
            cx += xSign * legOff * gluteOffW;
            cz -= frame.musShift * (stIdx === 1 ? 0.010 : 0.005);
          } else {
            cx += xSign * legOff;
          }
        } else {
          // Torso, neck, pelvis, and shoulder-girdle bridging muscles
          if (mus.region === 'neck') {
            const neckScaleX = 1.0 + (frame.ribScaleX - 1.0) * 0.35;
            cx *= neckScaleX;
          } else if (isShoulderBridge) {
            // Interpolate smoothly from midline/ribcage scale to the shifted glenohumeral/acromial socket
            const isTrapLateral = (baseKey === 'trap' || baseKey === 'trapMid') && stIdx === mus.stations.length - 1;
            const tLat = isTrapLateral ? 1.0 : clamp((absX - 0.045) / (BASE_SHOULDER_X - 0.045), 0, 1);
            const ribTarget = absX * frame.ribScaleX;
            const shTarget = absX + frame.shoulderShiftX * (isTrapLateral ? 0.94 : 1.0);
            cx = (cx === 0 ? 0 : stSign) * (ribTarget + (shTarget - ribTarget) * tLat);
            cz = BASE_SPINE_THORAX_Z + (cz - BASE_SPINE_THORAX_Z) * frame.ribScaleZ;
          } else {
            // Blend local horizontal osteology scale between pelvis (y <= 0.98) and ribcage (y >= 1.18)
            const tThorax = clamp((cy - 0.98) / (1.18 - 0.98), 0, 1);
            const localScaleX = frame.pelvisScaleX + (frame.ribScaleX - frame.pelvisScaleX) * tThorax;
            const localScaleZ = frame.pelvisScaleZ + (frame.ribScaleZ - frame.pelvisScaleZ) * tThorax;
            cx *= localScaleX;
            const anchorZ = -0.056 + (BASE_SPINE_THORAX_Z - -0.056) * tThorax;
            cz = anchorZ + (cz - anchorZ) * localScaleZ;

            // Anchor lateral pelvic/hip-rotator insertions to the shifted femur greater trochanter
            if (
              (baseKey === 'glute' ||
                baseKey === 'gluteMed' ||
                baseKey === 'gluteMin' ||
                baseKey === 'tfl' ||
                baseKey === 'piriformis' ||
                baseKey === 'quadratusFem' ||
                baseKey === 'obturatorInt' ||
                baseKey === 'obturatorExt') &&
              absX > BASE_HIP_X * 0.85
            ) {
              cx = stSign * (absX + frame.hipShiftX);
            }
          }

          // Hypertrophy projection accents on major superficial torso groups
          if (baseKey === 'pec' || baseKey === 'pecClav' || baseKey === 'pecAbd') {
            cz += frame.musShift * (baseKey === 'pec' ? 0.008 : 0.004);
          } else if (baseKey === 'abs' || baseKey === 'pyramidalis') {
            cz += frame.musShift * 0.010;
          } else if (baseKey === 'oblique' || baseKey === 'obliqueInt') {
            const ribAnchorFactor = stIdx === 0 ? 0.42 : stIdx === 1 ? 1.0 : 0.72;
            cx += xSign * frame.musShift * 0.015 * ribAnchorFactor;
            cz += frame.musShift * 0.008 * ribAnchorFactor;
          } else if (baseKey === 'erector' || baseKey === 'iliocostalis') {
            cz -= frame.musShift * 0.012;
          } else if (baseKey === 'glute') {
            cz -= frame.musShift * 0.018;
          } else if (baseKey === 'trap' || baseKey === 'trapMid') {
            cy += frame.musShift * (stIdx === 0 ? 0.0 : stIdx === 1 ? 0.001 : 0.002);
          } else if (LAT_RESTRAINED_IDS.has(baseKey)) {
            if (stIdx === mus.stations.length - 1) {
              cx = xSign * (absX + frame.shoulderShiftX * 0.85);
            } else if (stIdx === 2) {
              cx -= xSign * frame.musShift * 0.004;
            }
          }
        }

        const isPec = baseKey === 'pec' || baseKey === 'pecClav' || baseKey === 'pecAbd';
        const pecDepthScale =
          evalProgressBlend(m, [
            [0.0, 0.68],
            [0.10, 1.0],
            [1.0, 1.62],
            [1.50, 2.02],
            [2.0, 2.38],
          ]) *
          (1.0 + fatSupportBoost * 0.55);
        const pecSpanScale =
          evalProgressBlend(m, [
            [0.0, 0.72],
            [0.10, 1.0],
            [1.0, 1.32],
            [1.50, 1.50],
            [2.0, 1.66],
          ]) *
          (1.0 + fatSupportBoost * 0.40);
        const innerCap =
          baseKey === 'glute'
            ? gluteInnerScale
            : isPec
              ? pecSpanScale
              : GAP_SENSITIVE_IDS.has(baseKey)
                ? safeGapScale
                : mus.group === 'arm'
                  ? evalProgressBlend(m, [
                      [0.0, 0.72],
                      [0.10, 1.0],
                      [1.0, 1.66],
                      [1.50, 2.18],
                      [2.0, 2.68],
                    ]) *
                    (1.0 + fatSupportBoost * 0.45)
                  : s;
        const outerCap =
          baseKey === 'glute'
            ? gluteOuterScale
            : isPec
              ? pecSpanScale
              : isDeltoid && stIdx === 2
                ? evalProgressBlend(m, [
                    [0.0, 0.68],
                    [0.10, 1.0],
                    [1.0, 1.76],
                    [1.50, 2.22],
                    [2.0, 2.64],
                  ]) *
                  (1.0 + fatSupportBoost * 0.65)
                : isDeltoid && stIdx === 1
                  ? evalProgressBlend(m, [
                      [0.0, 0.68],
                      [0.10, 1.0],
                      [1.0, 1.88],
                      [1.50, 2.44],
                      [2.0, 2.98],
                    ]) *
                    (1.0 + fatSupportBoost * 0.80)
                  : s;

        const sideVec = frames[stIdx]?.side ?? [1, 0, 0];
        const sideDotOutward = sideVec[0] * xSign;
        const r2Scale = isPec ? pecSpanScale : sideDotOutward < -0.35 ? innerCap : outerCap;
        const r3Scale = isPec ? pecSpanScale : sideDotOutward > 0.35 ? innerCap : outerCap;

        const fbScale = isPec ? pecDepthScale : s;
        const limbBulk = evalLimbBulkScale(m, mus.region, isDeltoid, baseKey);
        return {
          center: [cx, cy, cz] as Vec3,
          frontRef: [...st.frontRef] as Vec3,
          radii: [
            st.radii[0] * fbScale * limbBulk.front,
            st.radii[1] * fbScale * limbBulk.back,
            st.radii[2] * r2Scale * limbBulk.width,
            st.radii[3] * r3Scale * limbBulk.width,
          ] as [number, number, number, number],
        };
      }),
    };
  });

  return ensureOsteologicalClearance(scaled, joints, bones);
}

export function applyMuscleNodeEdit(
  muscles: MuscleDef[],
  muscleId: string,
  stationIndex: number,
  nodeIndex: number,
  worldPoint: Vec3,
  mirrorX: boolean,
): MuscleDef[] {
  const target = muscles.find((m) => m.id === muscleId);
  if (!target) return muscles;
  const frames = getMuscleStationFrames(target);
  const frame = frames[stationIndex];
  const st = target.stations[stationIndex];
  if (!frame || !st) return muscles;

  const updated = muscles.map((m) => ({
    ...m,
    stations: m.stations.map((s) => ({
      center: [...s.center] as Vec3,
      frontRef: [...s.frontRef] as Vec3,
      radii: [...s.radii] as [number, number, number, number],
    })),
  }));

  const mEdit = updated.find((m) => m.id === muscleId)!;
  const mMirror =
    mirrorX && target.mirrorId ? updated.find((m) => m.id === target.mirrorId) : undefined;

  if (nodeIndex === -1) {
    mEdit.stations[stationIndex].center = [...worldPoint];
    if (mMirror) {
      mMirror.stations[stationIndex].center = [-worldPoint[0], worldPoint[1], worldPoint[2]];
    }
  } else if (nodeIndex >= 0 && nodeIndex < 4) {
    const dir = frame.nodeDirs[nodeIndex];
    const proj = dot3(sub3(worldPoint, frame.center), dir);
    const clampedR = Math.max(0.008, Math.min(0.18, proj));
    mEdit.stations[stationIndex].radii[nodeIndex] = clampedR;
    if (mMirror) {
      const mirrorNodeIdx = nodeIndex === 2 ? 3 : nodeIndex === 3 ? 2 : nodeIndex;
      mMirror.stations[stationIndex].radii[mirrorNodeIdx] = clampedR;
    }
  }

  return updated;
}

export { dist3, len3, normalize3 };
export { buildMuscleLatticeLines, buildMuscleMeshData, computeSmoothNormals, getMuscleStationFrames } from './muscleGeometry';
export type { MuscleMeshData, StationFrame } from './muscleGeometry';
export { buildMuscleSDFProxies, evaluateMuscleProxiesSDF, evaluateNearestMuscle } from './muscleSdf';
export type { MuscleSDFProxy, MuscleSDFSample } from './muscleSdf';
