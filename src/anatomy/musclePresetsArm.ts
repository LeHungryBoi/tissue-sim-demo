/*
 * Purpose: Upper-arm and forearm muscle templates (23 bilateral pairs).
 * Inputs: None; uses makeBilateralPair with left-arm skeleton landmarks.
 * Outputs: MuscleDef[] arm templates.
 * To change torso/back/shoulder templates, edit musclePresetsUpper.ts; not this file.
 */
import { makeBilateralPair } from './musclePresetHelpers';
import type { MuscleDef } from './types';

/**
 * Upper-limb Z-Anatomy calibrated baseline (10% setting) muscle templates:
 * Upper Arm (7 pairs) + Forearm (16 pairs) = 23 bilateral pairs = 46 muscles.
 * Aligned to left arm skeleton:
 *   shoulderL [0.176, 1.372, -0.024] -> elbowL [0.252, 1.088, -0.032] -> wristCutL [0.304, 0.848, 0.014].
 *
 * Invariant: for every cross-joint muscle (`distalBoneId` defined), `stations[0]` anchors near
 * `boneId` and `stations[last]` anchors near `distalBoneId`.
 */
export function buildArmMuscleTemplates(): MuscleDef[] {
  const out: MuscleDef[] = [];
  const addPair = (...args: Parameters<typeof makeBilateralPair>) => {
    const [l, r] = makeBilateralPair(...args);
    out.push(l, r);
  };

  // ==================== UPPER ARM (7 pairs) ====================
  // 1. Biceps Brachii - Long Head (existing primary ID `bicep`; anterolateral anterior arm)
  addPair('bicep', 'Biceps Brachii (Long Head)', 'arm', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.194, 1.336, -0.006], frontRef: [0, 0, 1], radii: [0.012, 0.011, 0.015, 0.013] },
    { center: [0.220, 1.216, -0.003], frontRef: [0, 0, 1], radii: [0.021, 0.014, 0.017, 0.015] },
    { center: [0.244, 1.096, -0.012], frontRef: [0, 0, 1], radii: [0.011, 0.009, 0.013, 0.011] },
  ], 'b_forearmL', 'b_forearmR');

  // 2. Biceps Brachii - Short Head (coracoid process -> anteromedial anterior arm -> radial tuberosity)
  addPair('bicepShort', 'Biceps Brachii (Short Head)', 'arm', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.174, 1.346, -0.002], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.011, 0.011] },
    { center: [0.204, 1.222, -0.002], frontRef: [0, 0, 1], radii: [0.015, 0.012, 0.013, 0.012] },
    { center: [0.238, 1.102, -0.012], frontRef: [0, 0, 1], radii: [0.009, 0.008, 0.011, 0.010] },
  ], 'b_forearmL', 'b_forearmR');

  // 3. Coracobrachialis (lateral axillary wall: coracoid process -> medial mid-humerus)
  addPair('coracobrachialis', 'Coracobrachialis', 'arm', 'arm', 'b_scapL', 'b_scapR', [
    { center: [0.156, 1.368, -0.002], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.010, 0.009] },
    { center: [0.180, 1.304, -0.012], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.011, 0.010] },
    { center: [0.204, 1.232, -0.020], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.010, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 4. Brachialis (deep anterior distal humerus -> ulnar tuberosity)
  addPair('brachialis', 'Brachialis', 'arm', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.216, 1.242, -0.018], frontRef: [0, 0, 1], radii: [0.014, 0.012, 0.020, 0.018] },
    { center: [0.236, 1.158, -0.022], frontRef: [0, 0, 1], radii: [0.016, 0.014, 0.023, 0.021] },
    { center: [0.252, 1.070, -0.022], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.015, 0.014] },
  ], 'b_forearmL', 'b_forearmR');

  // 5. Triceps Brachii - Long Head (existing ID `tricep`; infraglenoid posteromedial -> olecranon)
  addPair('tricep', 'Triceps Brachii (Long Head)', 'arm', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.180, 1.344, -0.042], frontRef: [0, 0, 1], radii: [0.011, 0.016, 0.015, 0.014] },
    { center: [0.210, 1.224, -0.050], frontRef: [0, 0, 1], radii: [0.013, 0.021, 0.017, 0.015] },
    { center: [0.244, 1.102, -0.046], frontRef: [0, 0, 1], radii: [0.010, 0.014, 0.013, 0.012] },
  ], 'b_forearmL', 'b_forearmR');

  // 6. Triceps Brachii - Lateral Head (posterolateral humerus -> olecranon tendon)
  addPair('tricepLat', 'Triceps Brachii (Lateral Head)', 'arm', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.208, 1.318, -0.036], frontRef: [0, 0, 1], radii: [0.013, 0.017, 0.017, 0.014] },
    { center: [0.232, 1.222, -0.040], frontRef: [0, 0, 1], radii: [0.015, 0.021, 0.019, 0.016] },
    { center: [0.252, 1.112, -0.042], frontRef: [0, 0, 1], radii: [0.010, 0.014, 0.014, 0.012] },
  ], 'b_forearmL', 'b_forearmR');

  // 7. Triceps Brachii - Medial Head (deep distal posterior humerus -> olecranon)
  addPair('tricepMed', 'Triceps Brachii (Medial Head)', 'arm', 'arm', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.210, 1.246, -0.038], frontRef: [0, 0, 1], radii: [0.010, 0.012, 0.014, 0.014] },
    { center: [0.232, 1.164, -0.042], frontRef: [0, 0, 1], radii: [0.011, 0.015, 0.016, 0.015] },
    { center: [0.250, 1.092, -0.042], frontRef: [0, 0, 1], radii: [0.009, 0.012, 0.013, 0.012] },
  ], 'b_forearmL', 'b_forearmR');

  // ==================== FOREARM (16 pairs) ====================
  // Cross-joint elbow/forearm muscles orient distal [0] (`b_forearmL`) -> proximal [2] (`b_upperArmL`).

  // 8. Brachioradialis (lateral radial styloid -> lateral supracondylar ridge)
  addPair('brachioradialis', 'Brachioradialis', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.304, 0.892, 0.012], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.007, 0.006] },
    { center: [0.280, 1.016, -0.008], frontRef: [0, 0, 1], radii: [0.013, 0.012, 0.013, 0.010] },
    { center: [0.254, 1.134, -0.022], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.011, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 9. Flexor Digitorum Superficialis (existing primary ID `forearm`; central anterior forearm)
  addPair('forearm', 'Flexor Digitorum Superficialis', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.296, 0.862, 0.018], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.011, 0.010] },
    { center: [0.274, 0.968, -0.001], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.014, 0.013] },
    { center: [0.252, 1.078, -0.020], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.013, 0.012] },
  ]);

  // 10. Flexor Digitorum Profundus (deep anterior ulnar forearm)
  addPair('flexDigProf', 'Flexor Digitorum Profundus', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.292, 0.864, 0.010], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.011, 0.010] },
    { center: [0.268, 0.968, -0.012], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.013, 0.012] },
    { center: [0.246, 1.064, -0.028], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.012, 0.011] },
  ]);

  // 11. Flexor Carpi Radialis (medial epicondyle -> anterolateral radial wrist)
  addPair('flexCarpiRad', 'Flexor Carpi Radialis', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.300, 0.862, 0.022], frontRef: [0, 0, 1], radii: [0.006, 0.005, 0.007, 0.006] },
    { center: [0.274, 0.980, 0.006], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.010, 0.009] },
    { center: [0.240, 1.092, -0.022], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.009, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 12. Palmaris Longus (slender superficial anterior forearm strap)
  addPair('palmarisLongus', 'Palmaris Longus', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.292, 0.860, 0.024], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.005, 0.005] },
    { center: [0.266, 0.992, 0.005], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.008, 0.007] },
    { center: [0.238, 1.092, -0.024], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.007] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 13. Flexor Carpi Ulnaris (medial/ulnar border of anterior forearm)
  addPair('flexCarpiUln', 'Flexor Carpi Ulnaris', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.284, 0.862, 0.014], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
    { center: [0.258, 0.978, -0.010], frontRef: [0, 0, 1], radii: [0.011, 0.011, 0.010, 0.009] },
    { center: [0.236, 1.090, -0.032], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.009, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 14. Pronator Teres (oblique proximal anterior forearm: mid radius -> medial epicondyle)
  addPair('pronatorTeres', 'Pronator Teres', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.282, 0.994, 0.002], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.009, 0.008] },
    { center: [0.262, 1.046, -0.008], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.011, 0.010] },
    { center: [0.238, 1.098, -0.022], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.009, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 15. Pronator Quadratus (deep transverse square muscle near distal wrist)
  addPair('pronatorQuad', 'Pronator Quadratus', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.286, 0.876, 0.010], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.012, 0.011] },
    { center: [0.298, 0.878, 0.011], frontRef: [0, 0, 1], radii: [0.006, 0.005, 0.013, 0.012] },
    { center: [0.310, 0.880, 0.012], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.011, 0.010] },
  ]);

  // 16. Flexor Pollicis Longus (deep anterior radial forearm)
  addPair('flexPollicisLong', 'Flexor Pollicis Longus', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.304, 0.864, 0.016], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
    { center: [0.284, 0.952, -0.002], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.009, 0.008] },
    { center: [0.268, 1.028, -0.018], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.008, 0.008] },
  ]);

  // 17. Extensor Carpi Radialis Longus (posterolateral radial forearm)
  addPair('extCarpiRadLong', 'Extensor Carpi Radialis Longus', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.310, 0.868, 0.006], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
    { center: [0.288, 1.002, -0.018], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.011, 0.009] },
    { center: [0.262, 1.116, -0.030], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.010, 0.008] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 18. Extensor Carpi Radialis Brevis (lateral posterior forearm beneath ECRL)
  addPair('extCarpiRadBrev', 'Extensor Carpi Radialis Brevis', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.306, 0.864, 0.000], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.007, 0.006] },
    { center: [0.284, 0.986, -0.024], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.010, 0.009] },
    { center: [0.264, 1.096, -0.036], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.009, 0.008] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 19. Extensor Digitorum & Digiti Minimi (central posterior forearm extensor belly)
  addPair('extDigitorum', 'Extensor Digitorum', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.296, 0.860, -0.002], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.011, 0.010] },
    { center: [0.276, 0.976, -0.028], frontRef: [0, 0, 1], radii: [0.010, 0.012, 0.013, 0.012] },
    { center: [0.260, 1.092, -0.042], frontRef: [0, 0, 1], radii: [0.008, 0.010, 0.011, 0.010] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 20. Extensor Carpi Ulnaris (posteromedial ulnar border of forearm)
  addPair('extCarpiUln', 'Extensor Carpi Ulnaris', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.284, 0.862, 0.000], frontRef: [0, 0, 1], radii: [0.005, 0.006, 0.007, 0.006] },
    { center: [0.262, 0.976, -0.028], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.009, 0.008] },
    { center: [0.248, 1.088, -0.044], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.009, 0.008] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 21. Abductor Pollicis Longus & Extensor Pollicis (deep oblique dorsal outcropping muscles)
  addPair('abdPollicisLong', 'Abductor & Extensor Pollicis', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.310, 0.866, 0.010], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.008, 0.007] },
    { center: [0.288, 0.934, -0.012], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.010, 0.009] },
    { center: [0.268, 1.008, -0.026], frontRef: [0, 0, 1], radii: [0.007, 0.008, 0.009, 0.008] },
  ]);

  // 22. Supinator (deep proximal forearm wrapping lateral radius neck)
  addPair('supinator', 'Supinator', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.274, 1.016, -0.020], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.010, 0.009] },
    { center: [0.266, 1.052, -0.028], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.011, 0.010] },
    { center: [0.258, 1.086, -0.036], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.010, 0.009] },
  ]);

  // 23. Anconeus (small triangular posterior elbow extensor: ulna -> lateral epicondyle)
  addPair('anconeus', 'Anconeus', 'arm', 'forearm', 'b_forearmL', 'b_forearmR', [
    { center: [0.256, 1.044, -0.042], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.009, 0.008] },
    { center: [0.260, 1.076, -0.044], frontRef: [0, 0, 1], radii: [0.007, 0.008, 0.010, 0.009] },
    { center: [0.264, 1.104, -0.040], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.008, 0.007] },
  ], 'b_upperArmL', 'b_upperArmR');

  return out;
}
