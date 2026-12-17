/*
 * Purpose: Neck, thorax, back, and shoulder muscle templates (42 pairs + 1 midline).
 * Inputs: None; uses makeBilateralPair / makeMidlineMuscle.
 * Outputs: MuscleDef[] upper-body templates.
 * To change hip/thigh/calf templates, edit musclePresetsLower.ts; not this file.
 */
import { makeBilateralPair, makeMidlineMuscle } from './musclePresetHelpers';
import type { MuscleDef } from './types';

/**
 * Upper-body Z-Anatomy calibrated baseline (10% setting) muscle templates:
 * Neck (10 pairs), Anterior/Lateral Thorax (10 pairs + midline Diaphragm),
 * Back (14 pairs), Shoulder & Axilla (8 pairs) = 42 bilateral pairs + 1 midline = 85 muscles.
 *
 * Invariant: for every cross-joint muscle (`distalBoneId` defined), `stations[0]` anchors near
 * `boneId` and `stations[last]` anchors near `distalBoneId`.
 */
export function buildUpperBodyMuscleTemplates(): MuscleDef[] {
  const out: MuscleDef[] = [];
  const addPair = (...args: Parameters<typeof makeBilateralPair>) => {
    const [l, r] = makeBilateralPair(...args);
    out.push(l, r);
  };

  // ==================== NECK (10 pairs) ====================
  // 1. Sternocleidomastoid (C4 mastoid direction -> manubrium/clavicle)
  addPair('scm', 'Sternocleidomastoid', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.036, 1.498, -0.008], frontRef: [0, 0, 1], radii: [0.009, 0.008, 0.010, 0.008] },
    { center: [0.029, 1.448, 0.020], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.011, 0.010] },
    { center: [0.016, 1.394, 0.054], frontRef: [0, 0, 1], radii: [0.008, 0.007, 0.009, 0.008] },
  ], 'b_sternum', 'b_sternum');

  // 2. Platysma (superficial anterolateral neck sheet, C4 -> clavicle)
  addPair('platysma', 'Platysma', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.032, 1.496, 0.020], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.018, 0.016] },
    { center: [0.038, 1.452, 0.032], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.020, 0.018] },
    { center: [0.046, 1.404, 0.044], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.022, 0.018] },
  ], 'b_clavL', 'b_clavR');

  // 3. Sternohyoid (anterior midline infrahyoid strap: hyoid/C4 -> manubrium)
  addPair('sternohyoid', 'Sternohyoid', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.010, 1.496, 0.026], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.008, 0.007] },
    { center: [0.011, 1.446, 0.032], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.009, 0.008] },
    { center: [0.012, 1.394, 0.046], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.009, 0.008] },
  ], 'b_sternum', 'b_sternum');

  // 4. Sternothyroid (deep anterior infrahyoid strap: thyroid cartilage -> manubrium)
  addPair('sternothyroid', 'Sternothyroid', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.014, 1.478, 0.018], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.008, 0.007] },
    { center: [0.014, 1.434, 0.025], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.008, 0.007] },
    { center: [0.013, 1.388, 0.040], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.008, 0.007] },
  ], 'b_sternum', 'b_sternum');

  // 5. Omohyoid (oblique lateral neck strap: hyoid -> superior scapular notch)
  addPair('omohyoid', 'Omohyoid', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.020, 1.492, 0.020], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.006, 0.006] },
    { center: [0.044, 1.436, 0.002], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.006, 0.006] },
    { center: [0.088, 1.396, -0.036], frontRef: [0, 0, 1], radii: [0.004, 0.004, 0.006, 0.006] },
  ], 'b_scapL', 'b_scapR');

  // 6. Scalenus Anterior & Medius (C4-C6 transverse processes -> 1st rib)
  addPair('scalenusAnt', 'Scalenus Anterior & Medius', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.028, 1.496, -0.014], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.008, 0.008] },
    { center: [0.036, 1.454, -0.006], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.009, 0.009] },
    { center: [0.048, 1.412, 0.004], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.010, 0.009] },
  ], 'b_thorax', 'b_thorax');

  // 7. Scalenus Posterior (C5-C7 transverse processes -> 2nd rib)
  addPair('scalenusPost', 'Scalenus Posterior', 'torso', 'neck', 'b_neckBase', 'b_neckBase', [
    { center: [0.032, 1.476, -0.026], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.007, 0.007] },
    { center: [0.044, 1.438, -0.020], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.008, 0.008] },
    { center: [0.058, 1.398, -0.012], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.008, 0.008] },
  ], 'b_thorax', 'b_thorax');

  // 8. Longus Colli (deep prevertebral anterior neck along C4-T3)
  addPair('longusColli', 'Longus Colli', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.012, 1.498, -0.006], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.008, 0.007] },
    { center: [0.013, 1.448, -0.012], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.009, 0.008] },
    { center: [0.013, 1.396, -0.024], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.008, 0.007] },
  ], 'b_thorax', 'b_thorax');

  // 9. Splenius Capitis & Cervicis (deep posterior neck: C4 -> T1-T4 spinous processes)
  addPair('splenius', 'Splenius Capitis & Cervicis', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.024, 1.498, -0.032], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.014, 0.012] },
    { center: [0.020, 1.442, -0.052], frontRef: [0, 0, 1], radii: [0.010, 0.012, 0.016, 0.014] },
    { center: [0.016, 1.368, -0.078], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.013, 0.012] },
  ], 'b_thorax', 'b_thorax');

  // 10. Levator Scapulae (C4 transverse processes -> superior medial scapular angle)
  addPair('levatorScap', 'Levator Scapulae', 'torso', 'neck', 'b_neckCut', 'b_neckCut', [
    { center: [0.034, 1.494, -0.028], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.009, 0.009] },
    { center: [0.050, 1.442, -0.048], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.011, 0.010] },
    { center: [0.068, 1.392, -0.072], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.011, 0.010] },
  ], 'b_scapL', 'b_scapR');

  // ==================== ANTERIOR & LATERAL THORAX (9 pairs + Diaphragm) ====================
  // 11. Pectoralis Major - Sternocostal Head (existing primary ID `pec`)
  addPair('pec', 'Pectoralis Major (Sternocostal)', 'torso', 'thorax', 'b_sternum', 'b_sternum', [
    { center: [0.030, 1.262, 0.070], frontRef: [0, 0, 1], radii: [0.013, 0.010, 0.041, 0.028] },
    { center: [0.046, 1.286, 0.078], frontRef: [0, 0, 1], radii: [0.015, 0.011, 0.048, 0.035] },
    { center: [0.108, 1.288, 0.064], frontRef: [0, 0, 1], radii: [0.016, 0.012, 0.046, 0.032] },
    { center: [0.156, 1.310, 0.020], frontRef: [0, 0, 1], radii: [0.013, 0.011, 0.029, 0.022] },
    { center: [0.186, 1.328, -0.012], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.018, 0.015] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 12. Pectoralis Major - Clavicular Head (medial clavicle -> bicipital groove)
  addPair('pecClav', 'Pectoralis Major (Clavicular)', 'torso', 'thorax', 'b_clavL', 'b_clavR', [
    { center: [0.044, 1.352, 0.062], frontRef: [0, 0, 1], radii: [0.011, 0.009, 0.018, 0.014] },
    { center: [0.106, 1.344, 0.042], frontRef: [0, 0, 1], radii: [0.012, 0.010, 0.018, 0.014] },
    { center: [0.164, 1.326, 0.002], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.014, 0.012] },
    { center: [0.186, 1.320, -0.014], frontRef: [0, 0, 1], radii: [0.009, 0.008, 0.012, 0.010] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 13. Pectoralis Major - Abdominal Part (lower costal arch/rectus sheath -> bicipital groove)
  addPair('pecAbd', 'Pectoralis Major (Abdominal)', 'torso', 'thorax', 'b_thorax', 'b_thorax', [
    { center: [0.056, 1.228, 0.072], frontRef: [0, 0, 1], radii: [0.011, 0.009, 0.021, 0.017] },
    { center: [0.108, 1.262, 0.044], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.017, 0.014] },
    { center: [0.172, 1.298, 0.000], frontRef: [0, 0, 1], radii: [0.009, 0.008, 0.014, 0.012] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 14. Pectoralis Minor (deep anterior chest / anterior axillary wall: ribs 3-5 -> coracoid)
  addPair('pecMinor', 'Pectoralis Minor', 'torso', 'thorax', 'b_thorax', 'b_thorax', [
    { center: [0.088, 1.268, 0.062], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.022, 0.020] },
    { center: [0.118, 1.324, 0.036], frontRef: [0, 0, 1], radii: [0.009, 0.008, 0.018, 0.016] },
    { center: [0.148, 1.376, 0.004], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.010, 0.010] },
  ], 'b_scapL', 'b_scapR');

  // 15. Subclavius (1st rib costal junction -> underside of clavicle)
  addPair('subclavius', 'Subclavius', 'torso', 'thorax', 'b_sternum', 'b_sternum', [
    { center: [0.036, 1.390, 0.044], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.006, 0.006] },
    { center: [0.078, 1.398, 0.018], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.007, 0.007] },
    { center: [0.120, 1.402, -0.014], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.006, 0.006] },
  ], 'b_clavL', 'b_clavR');

  // 16. Serratus Anterior - Upper/Mid (medial axilla wall: lateral ribs 1-5 -> medial scapula)
  addPair('serratus', 'Serratus Anterior', 'torso', 'thorax', 'b_thorax', 'b_thorax', [
    { center: [0.118, 1.298, 0.028], frontRef: [0, 0, 1], radii: [0.014, 0.013, 0.016, 0.014] },
    { center: [0.132, 1.318, -0.012], frontRef: [0, 0, 1], radii: [0.015, 0.014, 0.018, 0.016] },
    { center: [0.100, 1.346, -0.062], frontRef: [0, 0, 1], radii: [0.012, 0.012, 0.020, 0.018] },
  ], 'b_scapL', 'b_scapR');

  // 17. Serratus Anterior - Lower Digitations (ribs 5-9 -> inferior scapular angle)
  addPair('serratusLower', 'Serratus Anterior (Lower)', 'torso', 'thorax', 'b_thorax', 'b_thorax', [
    { center: [0.116, 1.186, 0.032], frontRef: [0, 0, 1], radii: [0.013, 0.012, 0.014, 0.012] },
    { center: [0.134, 1.236, -0.008], frontRef: [0, 0, 1], radii: [0.014, 0.013, 0.016, 0.014] },
    { center: [0.104, 1.276, -0.064], frontRef: [0, 0, 1], radii: [0.012, 0.011, 0.016, 0.014] },
  ], 'b_scapL', 'b_scapR');

  // 18. External & Internal Intercostals - Anterolateral (ribcage intercostal sheet)
  // Broad chest-wall sheet that hugs the ribcage so the pec/abs/serratus sit on a continuous
  // muscular body wall instead of floating over an empty rib basket.
  addPair('intercostalExt', 'External & Internal Intercostals', 'torso', 'thorax', 'b_thorax', 'b_thorax', [
    { center: [0.076, 1.372, 0.018], frontRef: [0, 0, 1], radii: [0.036, 0.034, 0.060, 0.030] },
    { center: [0.080, 1.288, 0.022], frontRef: [0, 0, 1], radii: [0.050, 0.044, 0.072, 0.034] },
    { center: [0.078, 1.196, 0.022], frontRef: [0, 0, 1], radii: [0.048, 0.042, 0.068, 0.032] },
    { center: [0.072, 1.130, 0.018], frontRef: [0, 0, 1], radii: [0.038, 0.034, 0.054, 0.026] },
  ]);

  // 19. Posterior Intercostals (posterolateral ribcage intercostal sheet)
  addPair('intercostalPost', 'Posterior Intercostals', 'torso', 'thorax', 'b_thorax', 'b_thorax', [
    { center: [0.072, 1.378, -0.056], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.036, 0.030] },
    { center: [0.088, 1.272, -0.066], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.044, 0.036] },
    { center: [0.082, 1.162, -0.060], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.038, 0.032] },
  ]);

  // 20. Transversus Thoracis (deep inner anterior chest wall behind sternum)
  addPair('transversusThoracis', 'Transversus Thoracis', 'torso', 'thorax', 'b_sternum', 'b_sternum', [
    { center: [0.014, 1.246, 0.076], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.016, 0.014] },
    { center: [0.042, 1.288, 0.072], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.022, 0.018] },
    { center: [0.068, 1.334, 0.058], frontRef: [0, 0, 1], radii: [0.005, 0.005, 0.018, 0.016] },
  ]);

  // Midline Thoracic Diaphragm dome inside lower ribcage (Z-Anatomy ctr=[-0.004, 1.177, 0.010])
  out.push(
    makeMidlineMuscle('diaphragm_C', 'Thoracic Diaphragm', 'torso', 'thorax', 'b_thorax', [
      { center: [-0.092, 1.148, 0.002], frontRef: [0, 1, 0], radii: [0.014, 0.010, 0.052, 0.050] },
      { center: [0.0, 1.192, 0.010], frontRef: [0, 1, 0], radii: [0.016, 0.012, 0.058, 0.054] },
      { center: [0.092, 1.148, 0.002], frontRef: [0, 1, 0], radii: [0.014, 0.010, 0.052, 0.050] },
    ]),
  );

  // ==================== BACK (14 pairs) ====================
  // 21. Trapezius - Upper / Descending Part (existing ID `trap`: C4/nuchal -> lateral clavicle/acromion)
  addPair('trap', 'Trapezius (Descending)', 'torso', 'back', 'b_neckCut', 'b_neckCut', [
    { center: [0.024, 1.490, -0.044], frontRef: [0, 0, 1], radii: [0.008, 0.010, 0.011, 0.010] },
    { center: [0.058, 1.456, -0.042], frontRef: [0, 0, 1], radii: [0.012, 0.014, 0.017, 0.015] },
    { center: [0.106, 1.424, -0.038], frontRef: [0, 0, 1], radii: [0.016, 0.018, 0.022, 0.019] },
    { center: [0.158, 1.394, -0.028], frontRef: [0, 0, 1], radii: [0.016, 0.017, 0.021, 0.018] },
  ], 'b_scapL', 'b_scapR');

  // 22. Trapezius - Middle / Transverse Part (C7-T3 spinous processes -> acromion & scapular spine)
  addPair('trapMid', 'Trapezius (Transverse)', 'torso', 'back', 'b_neckBase', 'b_neckBase', [
    { center: [0.016, 1.410, -0.092], frontRef: [0, 0, 1], radii: [0.012, 0.014, 0.036, 0.034] },
    { center: [0.084, 1.402, -0.086], frontRef: [0, 0, 1], radii: [0.014, 0.016, 0.034, 0.032] },
    { center: [0.160, 1.394, -0.040], frontRef: [0, 0, 1], radii: [0.015, 0.016, 0.023, 0.021] },
  ], 'b_scapL', 'b_scapR');

  // 23. Trapezius - Lower / Ascending Part (T4-T12 spinous processes -> medial scapular spine)
  addPair('trapLower', 'Trapezius (Ascending)', 'torso', 'back', 'b_thorax', 'b_thorax', [
    { center: [0.016, 1.158, -0.086], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.022, 0.018] },
    { center: [0.042, 1.268, -0.096], frontRef: [0, 0, 1], radii: [0.009, 0.011, 0.038, 0.032] },
    { center: [0.072, 1.354, -0.094], frontRef: [0, 0, 1], radii: [0.009, 0.011, 0.036, 0.030] },
    { center: [0.106, 1.380, -0.078], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.022, 0.018] },
  ], 'b_scapL', 'b_scapR');

  // 24. Rhomboid Minor (C7-T1 -> medial border at root of scapular spine)
  addPair('rhomboidMinor', 'Rhomboid Minor', 'torso', 'back', 'b_neckBase', 'b_neckBase', [
    { center: [0.014, 1.428, -0.082], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.016, 0.015] },
    { center: [0.044, 1.406, -0.092], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.017, 0.016] },
    { center: [0.072, 1.386, -0.090], frontRef: [0, 0, 1], radii: [0.007, 0.008, 0.015, 0.014] },
  ], 'b_scapL', 'b_scapR');

  // 25. Rhomboid Major (T2-T5 -> medial scapular border below spine)
  addPair('rhomboidMajor', 'Rhomboid Major', 'torso', 'back', 'b_thorax', 'b_thorax', [
    { center: [0.016, 1.368, -0.096], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.036, 0.034] },
    { center: [0.052, 1.348, -0.100], frontRef: [0, 0, 1], radii: [0.011, 0.012, 0.036, 0.034] },
    { center: [0.086, 1.326, -0.092], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.030, 0.028] },
  ], 'b_scapL', 'b_scapR');

  // 26. Serratus Posterior Superior (deep to rhomboids: C7-T3 -> ribs 2-5)
  addPair('serratusPostSup', 'Serratus Posterior Superior', 'torso', 'back', 'b_thorax', 'b_thorax', [
    { center: [0.018, 1.418, -0.074], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.024, 0.022] },
    { center: [0.056, 1.396, -0.084], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.026, 0.024] },
    { center: [0.092, 1.368, -0.074], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.022, 0.020] },
  ]);

  // 27. Serratus Posterior Inferior (T11-L2 -> lower 4 ribs)
  addPair('serratusPostInf', 'Serratus Posterior Inferior', 'torso', 'back', 'b_lumbar', 'b_lumbar', [
    { center: [0.020, 1.092, -0.072], frontRef: [0, 0, 1], radii: [0.006, 0.007, 0.026, 0.024] },
    { center: [0.056, 1.116, -0.076], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.024, 0.022] },
    { center: [0.078, 1.136, -0.068], frontRef: [0, 0, 1], radii: [0.006, 0.006, 0.017, 0.016] },
  ], 'b_thorax', 'b_thorax');

  // 28. Latissimus Dorsi - Main Sheet (thoracolumbar fascia -> humeral bicipital groove / posterior axilla)
  addPair('lat', 'Latissimus Dorsi', 'torso', 'back', 'b_thorax', 'b_thorax', [
    { center: [0.040, 0.962, -0.070], frontRef: [0, 0, 1], radii: [0.010, 0.014, 0.040, 0.028] },
    { center: [0.058, 1.094, -0.074], frontRef: [0, 0, 1], radii: [0.011, 0.016, 0.044, 0.032] },
    { center: [0.092, 1.232, -0.062], frontRef: [0, 0, 1], radii: [0.011, 0.016, 0.032, 0.024] },
    { center: [0.154, 1.300, -0.038], frontRef: [0, 0, 1], radii: [0.010, 0.014, 0.020, 0.016] },
    { center: [0.178, 1.326, -0.022], frontRef: [0, 0, 1], radii: [0.008, 0.010, 0.013, 0.012] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 29. Latissimus Dorsi - Lateral Costal / Axillary Fold (lower ribs/iliac crest -> posterior axillary wall)
  addPair('latLat', 'Latissimus Dorsi (Lateral)', 'torso', 'back', 'b_thorax', 'b_thorax', [
    { center: [0.074, 1.012, -0.048], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.015, 0.013] },
    { center: [0.092, 1.150, -0.046], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.016, 0.014] },
    { center: [0.112, 1.262, -0.040], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.014, 0.012] },
    { center: [0.180, 1.324, -0.020], frontRef: [0, 0, 1], radii: [0.007, 0.007, 0.011, 0.010] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 30. Longissimus Thoracis / Erector Spinae (existing ID `erector`: sacral/lumbar -> thoracic spine)
  addPair('erector', 'Longissimus Thoracis', 'torso', 'back', 'b_lumbar', 'b_lumbar', [
    { center: [0.032, 0.946, -0.072], frontRef: [0, 0, 1], radii: [0.015, 0.017, 0.020, 0.018] },
    { center: [0.034, 1.088, -0.070], frontRef: [0, 0, 1], radii: [0.016, 0.019, 0.022, 0.020] },
    { center: [0.036, 1.246, -0.096], frontRef: [0, 0, 1], radii: [0.015, 0.017, 0.022, 0.019] },
    { center: [0.032, 1.396, -0.080], frontRef: [0, 0, 1], radii: [0.011, 0.013, 0.016, 0.014] },
  ], 'b_thorax', 'b_thorax');

  // 31. Iliocostalis Lumborum & Thoracis (lateral erector spinae column)
  addPair('iliocostalis', 'Iliocostalis', 'torso', 'back', 'b_lumbar', 'b_lumbar', [
    { center: [0.056, 0.954, -0.068], frontRef: [0, 0, 1], radii: [0.014, 0.016, 0.020, 0.018] },
    { center: [0.062, 1.096, -0.070], frontRef: [0, 0, 1], radii: [0.015, 0.017, 0.020, 0.018] },
    { center: [0.068, 1.258, -0.092], frontRef: [0, 0, 1], radii: [0.013, 0.015, 0.019, 0.017] },
    { center: [0.058, 1.402, -0.072], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.013, 0.012] },
  ], 'b_thorax', 'b_thorax');

  // 32. Spinalis & Semispinalis Thoracis (medial paraspinal column)
  addPair('spinalis', 'Spinalis & Semispinalis', 'torso', 'back', 'b_lumbar', 'b_lumbar', [
    { center: [0.014, 1.064, -0.062], frontRef: [0, 0, 1], radii: [0.010, 0.012, 0.011, 0.010] },
    { center: [0.014, 1.224, -0.084], frontRef: [0, 0, 1], radii: [0.011, 0.013, 0.012, 0.010] },
    { center: [0.015, 1.388, -0.072], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.011, 0.010] },
  ], 'b_thorax', 'b_thorax');

  // 33. Multifidus & Rotatores (deepest laminar groove beside spinous processes, sacrum -> C5)
  addPair('multifidus', 'Multifidus & Rotatores', 'torso', 'back', 'b_lumbar', 'b_lumbar', [
    { center: [0.018, 0.936, -0.066], frontRef: [0, 0, 1], radii: [0.012, 0.014, 0.014, 0.012] },
    { center: [0.018, 1.078, -0.056], frontRef: [0, 0, 1], radii: [0.011, 0.013, 0.013, 0.011] },
    { center: [0.016, 1.258, -0.076], frontRef: [0, 0, 1], radii: [0.009, 0.011, 0.011, 0.010] },
    { center: [0.014, 1.434, -0.048], frontRef: [0, 0, 1], radii: [0.008, 0.009, 0.010, 0.009] },
  ], 'b_thorax', 'b_thorax');

  // 34. Quadratus Lumborum (posterior abdominal wall: posterior iliac crest -> 12th rib)
  addPair('quadratusLumborum', 'Quadratus Lumborum', 'torso', 'back', 'b_pelvisL', 'b_pelvisR', [
    { center: [0.054, 0.972, -0.044], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.026, 0.022] },
    { center: [0.050, 1.050, -0.044], frontRef: [0, 0, 1], radii: [0.010, 0.010, 0.024, 0.020] },
    { center: [0.044, 1.128, -0.048], frontRef: [0, 0, 1], radii: [0.009, 0.009, 0.022, 0.018] },
  ], 'b_lumbar', 'b_lumbar');

  // ==================== SHOULDER & AXILLA (8 pairs) ====================
  // 35. Deltoid - Lateral / Acromial Head (existing ID `deltoid`: humerus [0] -> acromion [2])
  addPair('deltoid', 'Deltoid (Acromial)', 'arm', 'shoulder', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.224, 1.226, -0.031], frontRef: [0, 0, 1], radii: [0.013, 0.014, 0.016, 0.013] },
    { center: [0.216, 1.278, -0.034], frontRef: [0, 0, 1], radii: [0.020, 0.022, 0.024, 0.019] },
    { center: [0.196, 1.334, -0.032], frontRef: [0, 0, 1], radii: [0.022, 0.024, 0.024, 0.019] },
    { center: [0.170, 1.378, -0.028], frontRef: [0, 0, 1], radii: [0.018, 0.019, 0.020, 0.016] },
    { center: [0.150, 1.394, -0.024], frontRef: [0, 0, 1], radii: [0.015, 0.015, 0.016, 0.014] },
  ], 'b_scapL', 'b_scapR');

  // 36. Deltoid - Anterior / Clavicular Head (deltoid tuberosity [0] -> lateral clavicle [2])
  addPair('deltoidAnt', 'Deltoid (Clavicular)', 'arm', 'shoulder', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.220, 1.244, -0.016], frontRef: [0, 0, 1], radii: [0.013, 0.011, 0.016, 0.013] },
    { center: [0.204, 1.298, -0.006], frontRef: [0, 0, 1], radii: [0.018, 0.015, 0.021, 0.016] },
    { center: [0.182, 1.348, -0.006], frontRef: [0, 0, 1], radii: [0.018, 0.016, 0.020, 0.016] },
    { center: [0.148, 1.390, -0.016], frontRef: [0, 0, 1], radii: [0.015, 0.015, 0.018, 0.015] },
  ], 'b_clavL', 'b_clavR');

  // 37. Deltoid - Posterior / Spinal Head (deltoid tuberosity [0] -> scapular spine [2])
  addPair('deltoidPost', 'Deltoid (Spinal)', 'arm', 'shoulder', 'b_upperArmL', 'b_upperArmR', [
    { center: [0.220, 1.244, -0.048], frontRef: [0, 0, 1], radii: [0.013, 0.014, 0.016, 0.013] },
    { center: [0.202, 1.300, -0.058], frontRef: [0, 0, 1], radii: [0.018, 0.019, 0.021, 0.016] },
    { center: [0.180, 1.350, -0.064], frontRef: [0, 0, 1], radii: [0.018, 0.019, 0.020, 0.016] },
    { center: [0.144, 1.388, -0.060], frontRef: [0, 0, 1], radii: [0.015, 0.015, 0.018, 0.015] },
  ], 'b_scapL', 'b_scapR');

  // 38. Supraspinatus (superior rotator cuff: supraspinous fossa -> greater tubercle)
  addPair('supraspinatus', 'Supraspinatus', 'torso', 'shoulder', 'b_scapL', 'b_scapR', [
    { center: [0.088, 1.386, -0.070], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.013, 0.011] },
    { center: [0.130, 1.382, -0.050], frontRef: [0, 0, 1], radii: [0.012, 0.011, 0.014, 0.012] },
    { center: [0.168, 1.366, -0.024], frontRef: [0, 0, 1], radii: [0.008, 0.008, 0.010, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 39. Infraspinatus (posterior rotator cuff: infraspinous fossa -> greater tubercle)
  addPair('infraspinatus', 'Infraspinatus', 'torso', 'shoulder', 'b_scapL', 'b_scapR', [
    { center: [0.086, 1.334, -0.092], frontRef: [0, 0, 1], radii: [0.011, 0.013, 0.032, 0.028] },
    { center: [0.128, 1.352, -0.082], frontRef: [0, 0, 1], radii: [0.012, 0.015, 0.028, 0.024] },
    { center: [0.172, 1.356, -0.038], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.015, 0.014] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 40. Teres Minor (posterior rotator cuff between infraspinatus & teres major)
  addPair('teresMinor', 'Teres Minor', 'torso', 'shoulder', 'b_scapL', 'b_scapR', [
    { center: [0.118, 1.318, -0.082], frontRef: [0, 0, 1], radii: [0.008, 0.010, 0.012, 0.011] },
    { center: [0.148, 1.338, -0.058], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.012, 0.011] },
    { center: [0.176, 1.358, -0.034], frontRef: [0, 0, 1], radii: [0.007, 0.008, 0.010, 0.009] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 41. Teres Major (posterior axillary wall: inferior lateral scapula -> medial humerus)
  addPair('teresMajor', 'Teres Major', 'torso', 'shoulder', 'b_scapL', 'b_scapR', [
    { center: [0.104, 1.294, -0.080], frontRef: [0, 0, 1], radii: [0.010, 0.011, 0.016, 0.014] },
    { center: [0.144, 1.306, -0.052], frontRef: [0, 0, 1], radii: [0.011, 0.012, 0.016, 0.015] },
    { center: [0.176, 1.334, -0.024], frontRef: [0, 0, 1], radii: [0.009, 0.010, 0.012, 0.011] },
  ], 'b_upperArmL', 'b_upperArmR');

  // 42. Subscapularis (deep anterior rotator cuff / posterior axillary wall: costal scapula -> lesser tubercle)
  addPair('subscapularis', 'Subscapularis', 'torso', 'shoulder', 'b_scapL', 'b_scapR', [
    { center: [0.096, 1.336, -0.060], frontRef: [0, 0, 1], radii: [0.010, 0.009, 0.028, 0.026] },
    { center: [0.132, 1.350, -0.048], frontRef: [0, 0, 1], radii: [0.011, 0.010, 0.024, 0.022] },
    { center: [0.168, 1.362, -0.020], frontRef: [0, 0, 1], radii: [0.009, 0.008, 0.014, 0.013] },
  ], 'b_upperArmL', 'b_upperArmR');

  return out;
}
