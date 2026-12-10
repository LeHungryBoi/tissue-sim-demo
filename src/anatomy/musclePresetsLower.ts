/*
 * Purpose: Abdomen, pelvis/hip, thigh, and calf muscle templates (44 bilateral pairs).
 * Inputs: None; uses makeBilateralPair with left-leg skeleton landmarks.
 * Outputs: MuscleDef[] lower-body templates.
 * To change arm/forearm templates, edit musclePresetsArm.ts; not this file.
 */
import { makeBilateralPair } from './musclePresetHelpers';
import type { MuscleDef } from './types';

/**
 * Lower-body Z-Anatomy calibrated baseline (10% setting) muscle templates:
 * Abdomen (6 pairs), Pelvis & Hip (11 pairs), Thigh (13 pairs), Lower Leg / Calf (14 pairs)
 * = 44 bilateral pairs = 88 muscles.
 * Aligned to left leg skeleton:
 *   pelvis [0, 0.927, -0.056] -> hipL [0.094, 0.868, -0.008]
 *   -> kneeL [0.084, 0.468, -0.012] -> ankleCutL [0.082, 0.086, -0.024].
 *
 * Invariant: for every cross-joint muscle (`distalBoneId` defined), `stations[0]` anchors near
 * `boneId` and `stations[last]` anchors near `distalBoneId`.
 */
export function buildLowerBodyMuscleTemplates(): MuscleDef[] {
  const out: MuscleDef[] = [];
  const addPair = (...args: Parameters<typeof makeBilateralPair>) => {
    const [l, r] = makeBilateralPair(...args);
    out.push(l, r);
  };

  // ==================== ABDOMEN (6 pairs) ====================
  // 1. Rectus Abdominis (existing ID `abs`: pubic crest/lumbar [0] -> costal cartilages/thorax [3])
  addPair('abs', 'Rectus Abdominis', 'torso', 'abdomen', 'b_lumbar', 'b_lumbar', [
    { center: [0.020, 0.902, 0.068], frontRef: [0, 0, 1], radii: [0.013, 0.011, 0.022, 0.019] },
    { center: [0.028, 1.022, 0.086], frontRef: [0, 0, 1], radii: [0.015, 0.013, 0.028, 0.024] },
    { center: [0.031, 1.132, 0.094], frontRef: [0, 0, 1], radii: [0.015, 0.013, 0.030, 0.026] },
    { center: [0.032, 1.238, 0.092], frontRef: [0, 0, 1], radii: [0.014, 0.012, 0.030, 0.026] },
  ], 'b_thorax', 'b_thorax');

  // 2. Pyramidalis (small triangular lower-anterior midline muscle anterior to rectus insertion)
  addPair('pyramidalis', 'Pyramidalis', 'torso', 'abdomen', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.014, 0.876, 0.066], frontRef: [0, 0, 1], radii: [0.006, 0.005, 0.012, 0.010] },
    { center: [0.011, 0.908, 0.072], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.009, 0.008] },
    { center: [0.008, 0.938, 0.076], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.006, 0.005] },
  ], 'b_lumbar', 'b_lumbar');

  // 3. External Abdominal Oblique (existing ID `oblique`: lower ribs 7-12 / thorax -> iliac crest / pelvis)
  addPair('oblique', 'External Oblique', 'torso', 'abdomen', 'b_thorax', 'b_thorax', [
    { center: [0.116, 1.218, 0.012], frontRef: [0, 0, 1], radii: [0.020, 0.018, 0.012, 0.014] },
    { center: [0.108, 1.084, 0.032], frontRef: [0, 0, 1], radii: [0.028, 0.025, 0.017, 0.015] },
    { center: [0.104, 0.964, 0.030], frontRef: [0, 0, 1], radii: [0.024, 0.022, 0.014, 0.013] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 4. Internal Abdominal Oblique (middle flank sheet crossing superomedially: costal arch -> iliac crest)
  addPair('obliqueInt', 'Internal Oblique', 'torso', 'abdomen', 'b_thorax', 'b_thorax', [
    { center: [0.096, 1.174, 0.034], frontRef: [0, 0, 1], radii: [0.020, 0.018, 0.009, 0.009] },
    { center: [0.094, 1.064, 0.030], frontRef: [0, 0, 1], radii: [0.027, 0.023, 0.012, 0.010] },
    { center: [0.104, 0.962, 0.016], frontRef: [0, 0, 1], radii: [0.022, 0.020, 0.010, 0.009] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 5. Transversus Abdominis (deep horizontal anterior-lateral abdominal corset: costal cartilages -> pelvis)
  addPair('transversusAbd', 'Transversus Abdominis', 'torso', 'abdomen', 'b_thorax', 'b_thorax', [
    { center: [0.084, 1.164, 0.038], frontRef: [0, 0, 1], radii: [0.022, 0.020, 0.008, 0.007] },
    { center: [0.082, 1.052, 0.036], frontRef: [0, 0, 1], radii: [0.031, 0.027, 0.009, 0.008] },
    { center: [0.088, 0.950, 0.028], frontRef: [0, 0, 1], radii: [0.024, 0.020, 0.008, 0.007] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 6. Psoas Major (deep hip flexor: T12-L5 vertebral bodies -> lesser trochanter of femur)
  addPair('psoasMajor', 'Psoas Major', 'torso', 'abdomen', 'b_lumbar', 'b_lumbar', [
    { center: [0.028, 1.124, -0.022], frontRef: [0, 0, 1], radii: [0.012, 0.012, 0.013, 0.012] },
    { center: [0.044, 1.016, -0.014], frontRef: [0, 0, 1], radii: [0.016, 0.015, 0.016, 0.015] },
    { center: [0.068, 0.916, 0.006], frontRef: [0, 0, 1], radii: [0.015, 0.014, 0.015, 0.014] },
    { center: [0.082, 0.822, -0.006], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.011, 0.010] },
  ], 'b_thighL', 'b_thighR');

  // ==================== PELVIS & HIP (11 pairs) ====================
  // 7. Iliacus (deep hip flexor lining internal iliac fossa -> lesser trochanter)
  addPair('iliacus', 'Iliacus', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.094, 0.978, -0.008], frontRef: [0, 0, 1], radii: [0.014, 0.012, 0.022, 0.018] },
    { center: [0.092, 0.910, 0.010], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.020, 0.018] },
    { center: [0.084, 0.824, -0.004], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.012, 0.011] },
  ], 'b_thighL', 'b_thighR');

  // 8. Gluteus Maximus (existing ID `glute`: sacrum/ilium -> gluteal tuberosity & IT tract)
  addPair('glute', 'Gluteus Maximus', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.058, 0.946, -0.080], frontRef: [0, 0, 1], radii: [0.020, 0.027, 0.052, 0.046] },
    { center: [0.080, 0.866, -0.084], frontRef: [0, 0, 1], radii: [0.023, 0.032, 0.056, 0.050] },
    { center: [0.086, 0.778, -0.056], frontRef: [0, 0, 1], radii: [0.018, 0.023, 0.044, 0.038] },
  ], 'b_thighL', 'b_thighR');

  // 9. Gluteus Medius (existing ID `gluteMed`: outer iliac blade -> greater trochanter)
  addPair('gluteMed', 'Gluteus Medius', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.104, 0.974, -0.028], frontRef: [0, 0, 1], radii: [0.018, 0.020, 0.020, 0.015] },
    { center: [0.124, 0.916, -0.024], frontRef: [0, 0, 1], radii: [0.022, 0.023, 0.022, 0.016] },
    { center: [0.126, 0.858, -0.016], frontRef: [0, 0, 1], radii: [0.014, 0.015, 0.015, 0.013] },
  ], 'b_thighL', 'b_thighR');

  // 10. Gluteus Minimus (deep hip abductor beneath gluteus medius -> anterior greater trochanter)
  addPair('gluteMin', 'Gluteus Minimus', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.100, 0.942, -0.018], frontRef: [0, 0, 1], radii: [0.014, 0.014, 0.014, 0.012] },
    { center: [0.114, 0.900, -0.014], frontRef: [0, 0, 1], radii: [0.015, 0.014, 0.014, 0.012] },
    { center: [0.120, 0.858, -0.010], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.011, 0.010] },
  ], 'b_thighL', 'b_thighR');

  // 11. Tensor Fasciae Latae (existing ID `tfl`: ASIS/iliac crest -> IT tract on proximal thigh)
  addPair('tfl', 'Tensor Fasciae Latae', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.118, 0.946, 0.026], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.011, 0.010] },
    { center: [0.128, 0.888, 0.024], frontRef: [0, 0, 1], radii: [0.013, 0.012, 0.012, 0.011] },
    { center: [0.130, 0.812, 0.014], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.010, 0.009] },
  ], 'b_thighL', 'b_thighR');

  // 12. Piriformis (deep gluteal external rotator: anterior sacrum -> superior greater trochanter)
  addPair('piriformis', 'Piriformis', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.036, 0.906, -0.056], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.014, 0.012] },
    { center: [0.078, 0.888, -0.046], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.013, 0.012] },
    { center: [0.118, 0.868, -0.020], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.009, 0.008] },
  ], 'b_thighL', 'b_thighR');

  // 13. Obturator Internus & Gemelli (deep hip rotator complex: lesser sciatic notch -> trochanter)
  addPair('obturatorInt', 'Obturator Internus & Gemelli', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.052, 0.862, -0.036], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.012, 0.011] },
    { center: [0.086, 0.860, -0.034], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.011, 0.010] },
    { center: [0.116, 0.858, -0.020], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.009, 0.008] },
  ], 'b_thighL', 'b_thighR');

  // 14. Obturator Externus (deep anterior-inferior obturator membrane -> trochanteric fossa)
  addPair('obturatorExt', 'Obturator Externus', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.048, 0.848, 0.010], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.011, 0.010] },
    { center: [0.082, 0.848, -0.002], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.010, 0.010] },
    { center: [0.112, 0.852, -0.014], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.008, 0.008] },
  ], 'b_thighL', 'b_thighR');

  // 15. Quadratus Femoris (deep horizontal rotator: ischial tuberosity -> intertrochanteric crest)
  addPair('quadratusFem', 'Quadratus Femoris', 'leg', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.064, 0.824, -0.038], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.014, 0.013] },
    { center: [0.090, 0.828, -0.032], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.014, 0.013] },
    { center: [0.114, 0.832, -0.020], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.012, 0.011] },
  ], 'b_thighL', 'b_thighR');

  // 16. Pectineus (anterior hip flexor/adductor: proximal medial femur [0] -> superior pubic ramus [2])
  addPair('pectineus', 'Pectineus', 'leg', 'pelvis', 'b_thighL', 'b_thighR', [
    { center: [0.084, 0.798, 0.006], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.011, 0.010] },
    { center: [0.068, 0.832, 0.022], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.013, 0.011] },
    { center: [0.046, 0.864, 0.036], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.012, 0.010] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 17. Pelvic Floor (Levator Ani & Coccygeus sling inside inferior pelvic outlet)
  addPair('pelvicFloor', 'Levator Ani & Coccygeus', 'torso', 'pelvis', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.024, 0.836, 0.026], frontRef: [0, 1, 0], radii: [0.008, 0.007, 0.016, 0.014] },
    { center: [0.034, 0.826, -0.012], frontRef: [0, 1, 0], radii: [0.009, 0.008, 0.020, 0.016] },
    { center: [0.022, 0.842, -0.048], frontRef: [0, 1, 0], radii: [0.008, 0.007, 0.016, 0.014] },
  ]);

  // ==================== THIGH (13 pairs) ====================
  // 18. Rectus Femoris (existing ID `rectusFem`: AIIS -> patellar tendon/shin)
  addPair('rectusFem', 'Rectus Femoris', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.098, 0.848, 0.028], frontRef: [0, 0, 1], radii: [0.020, 0.016, 0.021, 0.020] },
    { center: [0.094, 0.694, 0.032], frontRef: [0, 0, 1], radii: [0.025, 0.018, 0.024, 0.023] },
    { center: [0.088, 0.562, 0.022], frontRef: [0, 0, 1], radii: [0.019, 0.014, 0.019, 0.019] },
    { center: [0.085, 0.478, 0.012], frontRef: [0, 0, 1], radii: [0.013, 0.010, 0.014, 0.014] },
  ], 'b_shinL', 'b_shinR');

  // 19. Vastus Lateralis (existing ID `vastusLat`: lateral thigh quad)
  addPair('vastusLat', 'Vastus Lateralis', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.122, 0.804, 0.000], frontRef: [0, 0, 1], radii: [0.020, 0.019, 0.022, 0.019] },
    { center: [0.120, 0.662, 0.002], frontRef: [0, 0, 1], radii: [0.026, 0.023, 0.026, 0.022] },
    { center: [0.106, 0.526, 0.000], frontRef: [0, 0, 1], radii: [0.018, 0.016, 0.018, 0.016] },
  ]);

  // 20. Vastus Medialis (existing ID `vastusMed`: teardrop medial quad)
  addPair('vastusMed', 'Vastus Medialis', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.068, 0.708, 0.010], frontRef: [0, 0, 1], radii: [0.017, 0.014, 0.017, 0.015] },
    { center: [0.065, 0.566, 0.012], frontRef: [0, 0, 1], radii: [0.020, 0.016, 0.019, 0.017] },
    { center: [0.070, 0.486, 0.008], frontRef: [0, 0, 1], radii: [0.015, 0.012, 0.015, 0.014] },
  ]);

  // 21. Vastus Intermedius (deep central anterior quad against femoral shaft)
  addPair('vastusInt', 'Vastus Intermedius', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.094, 0.782, 0.008], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.018, 0.017] },
    { center: [0.090, 0.654, 0.008], frontRef: [0, 0, 1], radii: [0.019, 0.016, 0.020, 0.019] },
    { center: [0.086, 0.532, 0.004], frontRef: [0, 0, 1], radii: [0.015, 0.012, 0.016, 0.015] },
  ]);

  // 22. Sartorius (existing ID `sartorius`: ASIS oblique strap -> medial tibia pes anserinus)
  addPair('sartorius', 'Sartorius', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.116, 0.912, 0.034], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.011, 0.010] },
    { center: [0.072, 0.692, 0.032], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.011, 0.011] },
    { center: [0.056, 0.450, -0.006], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.009, 0.009] },
  ], 'b_shinL', 'b_shinR');

  // 23. Gracilis (slender medial strap; x kept >= 0.048 to preserve clean inner-thigh gap)
  addPair('gracilis', 'Gracilis', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.048, 0.808, 0.004], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.008, 0.007] },
    { center: [0.050, 0.642, -0.008], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.008, 0.007] },
    { center: [0.056, 0.452, -0.016], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.006, 0.006] },
  ], 'b_shinL', 'b_shinR');

  // 24. Adductor Magnus (existing ID `adductor`: distal adductor tubercle [0] -> ischial ramus [2])
  addPair('adductor', 'Adductor Magnus', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.072, 0.564, -0.014], frontRef: [0, 0, 1], radii: [0.013, 0.015, 0.014, 0.012] },
    { center: [0.064, 0.688, -0.016], frontRef: [0, 0, 1], radii: [0.017, 0.019, 0.016, 0.014] },
    { center: [0.058, 0.810, -0.014], frontRef: [0, 0, 1], radii: [0.018, 0.019, 0.017, 0.014] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 25. Adductor Longus (superficial anterior medial thigh: mid linea aspera [0] -> pubis [2])
  addPair('adductorLong', 'Adductor Longus', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.074, 0.632, 0.004], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.011, 0.010] },
    { center: [0.062, 0.728, 0.012], frontRef: [0, 0, 1], radii: [0.013, 0.012, 0.012, 0.010] },
    { center: [0.050, 0.822, 0.022], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.011, 0.009] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 26. Adductor Brevis (deep upper medial thigh between adductor longus & magnus)
  addPair('adductorBrev', 'Adductor Brevis', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.078, 0.722, -0.002], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.011, 0.010] },
    { center: [0.066, 0.776, 0.004], frontRef: [0, 0, 1], radii: [0.012, 0.011, 0.012, 0.010] },
    { center: [0.052, 0.830, 0.010], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.010, 0.009] },
  ], 'b_pelvisL', 'b_pelvisR');

  // 27. Biceps Femoris - Long Head (existing ID `ham`: lateral hamstring, ischium -> fibular head)
  addPair('ham', 'Biceps Femoris (Long Head)', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.094, 0.794, -0.046], frontRef: [0, 0, 1], radii: [0.018, 0.024, 0.024, 0.022] },
    { center: [0.100, 0.658, -0.050], frontRef: [0, 0, 1], radii: [0.020, 0.027, 0.025, 0.023] },
    { center: [0.102, 0.538, -0.038], frontRef: [0, 0, 1], radii: [0.016, 0.020, 0.019, 0.018] },
    { center: [0.102, 0.452, -0.026], frontRef: [0, 0, 1], radii: [0.010, 0.012, 0.012, 0.011] },
  ], 'b_shinL', 'b_shinR');

  // 28. Biceps Femoris - Short Head (deep distal lateral hamstring: linea aspera -> fibular head)
  addPair('bicepsFemShort', 'Biceps Femoris (Short Head)', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.096, 0.652, -0.034], frontRef: [0, 0, 1], radii: [0.014, 0.016, 0.018, 0.017] },
    { center: [0.098, 0.556, -0.032], frontRef: [0, 0, 1], radii: [0.014, 0.016, 0.018, 0.016] },
    { center: [0.100, 0.458, -0.024], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.012, 0.011] },
  ], 'b_shinL', 'b_shinR');

  // 29. Semitendinosus (superficial posteromedial hamstring: ischium -> pes anserinus)
  addPair('semitendinosus', 'Semitendinosus', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.078, 0.794, -0.046], frontRef: [0, 0, 1], radii: [0.016, 0.022, 0.021, 0.018] },
    { center: [0.076, 0.658, -0.050], frontRef: [0, 0, 1], radii: [0.018, 0.024, 0.022, 0.019] },
    { center: [0.070, 0.538, -0.038], frontRef: [0, 0, 1], radii: [0.012, 0.015, 0.014, 0.012] },
    { center: [0.064, 0.452, -0.022], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.009, 0.008] },
  ], 'b_shinL', 'b_shinR');

  // 30. Semimembranosus (deep broad posteromedial hamstring: ischium -> medial tibial condyle)
  addPair('semimembranosus', 'Semimembranosus', 'leg', 'thigh', 'b_thighL', 'b_thighR', [
    { center: [0.078, 0.774, -0.036], frontRef: [0, 0, 1], radii: [0.015, 0.018, 0.021, 0.018] },
    { center: [0.076, 0.632, -0.038], frontRef: [0, 0, 1], radii: [0.018, 0.022, 0.023, 0.020] },
    { center: [0.072, 0.514, -0.032], frontRef: [0, 0, 1], radii: [0.016, 0.020, 0.020, 0.018] },
    { center: [0.068, 0.448, -0.022], frontRef: [0, 0, 1], radii: [0.011, 0.013, 0.013, 0.012] },
  ], 'b_shinL', 'b_shinR');

  // ==================== LOWER LEG / CALF (14 pairs) ====================
  // 31. Gastrocnemius - Medial Head (existing ID `calf`: Achilles [0] -> medial femoral condyle [3])
  addPair('calf', 'Gastrocnemius (Medial Head)', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.080, 0.214, -0.044], frontRef: [0, 0, 1], radii: [0.012, 0.017, 0.016, 0.015] },
    { center: [0.072, 0.308, -0.056], frontRef: [0, 0, 1], radii: [0.017, 0.028, 0.023, 0.020] },
    { center: [0.070, 0.386, -0.050], frontRef: [0, 0, 1], radii: [0.017, 0.026, 0.022, 0.019] },
    { center: [0.074, 0.464, -0.028], frontRef: [0, 0, 1], radii: [0.013, 0.017, 0.016, 0.015] },
  ], 'b_thighL', 'b_thighR');

  // 32. Gastrocnemius - Lateral Head (Achilles [0] -> lateral femoral condyle [3])
  addPair('gastrocLat', 'Gastrocnemius (Lateral Head)', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.086, 0.228, -0.044], frontRef: [0, 0, 1], radii: [0.011, 0.015, 0.015, 0.014] },
    { center: [0.096, 0.322, -0.054], frontRef: [0, 0, 1], radii: [0.016, 0.025, 0.021, 0.019] },
    { center: [0.098, 0.394, -0.048], frontRef: [0, 0, 1], radii: [0.015, 0.023, 0.019, 0.017] },
    { center: [0.096, 0.466, -0.028], frontRef: [0, 0, 1], radii: [0.012, 0.015, 0.015, 0.014] },
  ], 'b_thighL', 'b_thighR');

  // 33. Soleus (existing ID `soleus`: deep broad calf sheet beneath gastrocnemius)
  addPair('soleus', 'Soleus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.086, 0.388, -0.034], frontRef: [0, 0, 1], radii: [0.014, 0.018, 0.023, 0.021] },
    { center: [0.085, 0.268, -0.042], frontRef: [0, 0, 1], radii: [0.015, 0.022, 0.025, 0.023] },
    { center: [0.083, 0.148, -0.032], frontRef: [0, 0, 1], radii: [0.009, 0.012, 0.013, 0.012] },
  ]);

  // 34. Plantaris (slender accessory posterior knee/calf belly + long tendon to Achilles)
  addPair('plantaris', 'Plantaris', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.076, 0.220, -0.040], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.004, 0.004] },
    { center: [0.088, 0.392, -0.036], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.007, 0.007] },
    { center: [0.096, 0.466, -0.024], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.008, 0.007] },
  ], 'b_thighL', 'b_thighR');

  // 35. Calcaneal (Achilles) Tendon (distinct distal posterior ankle cord down to ankle cut)
  addPair('achilles', 'Calcaneal (Achilles) Tendon', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.082, 0.246, -0.044], frontRef: [0, 0, 1], radii: [0.007, 0.009, 0.014, 0.013] },
    { center: [0.082, 0.162, -0.042], frontRef: [0, 0, 1], radii: [0.008, 0.010, 0.009, 0.009] },
    { center: [0.082, 0.092, -0.044], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.009, 0.009] },
  ]);

  // 36. Popliteus (deep triangular posterior knee muscle: posterior tibia [0] -> lateral femur [2])
  addPair('popliteus', 'Popliteus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.072, 0.416, -0.024], frontRef: [0, 0, 1], radii: [0.007, 0.008, 0.011, 0.010] },
    { center: [0.086, 0.448, -0.024], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.011, 0.010] },
    { center: [0.102, 0.478, -0.022], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.009, 0.008] },
  ], 'b_thighL', 'b_thighR');

  // 37. Tibialis Anterior (existing ID `tibialis`: lateral side of anterior tibial crest)
  addPair('tibialis', 'Tibialis Anterior', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.092, 0.414, 0.008], frontRef: [0, 0, 1], radii: [0.012, 0.010, 0.012, 0.010] },
    { center: [0.090, 0.286, 0.003], frontRef: [0, 0, 1], radii: [0.013, 0.011, 0.013, 0.010] },
    { center: [0.082, 0.102, -0.008], frontRef: [0, 0, 1], radii: [0.007, 0.006, 0.008, 0.007] },
  ]);

  // 38. Extensor Digitorum Longus (anterolateral shin beside tibialis anterior)
  addPair('extDigLong', 'Extensor Digitorum Longus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.106, 0.398, -0.004], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.009, 0.008] },
    { center: [0.104, 0.268, -0.008], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.009, 0.008] },
    { center: [0.094, 0.102, -0.014], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
  ]);

  // 39. Extensor Hallucis Longus (deep distal anterior shin between tibialis anterior & EDL)
  addPair('extHalLong', 'Extensor Hallucis Longus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.098, 0.282, -0.004], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.008, 0.007] },
    { center: [0.094, 0.188, -0.008], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.008, 0.007] },
    { center: [0.088, 0.100, -0.010], frontRef: [0, 0, 1], radii: [0.006, 0.005, 0.006, 0.006] },
  ]);

  // 40. Fibularis (Peroneus) Longus (existing ID `fibularis`: lateral fibular compartment)
  addPair('fibularis', 'Fibularis Longus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.112, 0.394, -0.022], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.010, 0.009] },
    { center: [0.112, 0.272, -0.028], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.010, 0.009] },
    { center: [0.104, 0.104, -0.032], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.006, 0.006] },
  ]);

  // 41. Fibularis (Peroneus) Brevis (deep distal lateral compartment along lower fibula)
  addPair('fibularisBrev', 'Fibularis Brevis', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.108, 0.286, -0.022], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.008, 0.007] },
    { center: [0.106, 0.194, -0.026], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.008, 0.007] },
    { center: [0.102, 0.102, -0.028], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.006, 0.006] },
  ]);

  // 42. Tibialis Posterior (deep central posterior interosseous membrane compartment)
  addPair('tibialisPost', 'Tibialis Posterior', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.088, 0.368, -0.022], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.012, 0.011] },
    { center: [0.084, 0.246, -0.024], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.012, 0.011] },
    { center: [0.070, 0.104, -0.028], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
  ]);

  // 43. Flexor Digitorum Longus (deep posteromedial posterior compartment)
  addPair('flexDigLong', 'Flexor Digitorum Longus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.072, 0.342, -0.022], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.009, 0.008] },
    { center: [0.070, 0.228, -0.026], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.009, 0.008] },
    { center: [0.068, 0.102, -0.030], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.006, 0.006] },
  ]);

  // 44. Flexor Hallucis Longus (deep posterolateral posterior compartment along fibula)
  addPair('flexHalLong', 'Flexor Hallucis Longus', 'leg', 'calf', 'b_shinL', 'b_shinR', [
    { center: [0.100, 0.312, -0.028], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.010, 0.009] },
    { center: [0.094, 0.206, -0.030], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.010, 0.009] },
    { center: [0.078, 0.102, -0.032], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
  ]);

  return out;
}
