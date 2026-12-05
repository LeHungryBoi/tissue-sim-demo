import type { SkeletonBone, SkeletonJoint, Vec3 } from './types';

/**
 * Anatomically proportioned stick-shaped armature with realistic S-curve spine,
 * pelvic tilt, shoulder breadth, and clean cutoffs at:
 * - Neck base (no head)
 * - Left/Right wrists (no palms/hands)
 * - Left/Right ankles (no soles/feet)
 */
export function createDefaultSkeleton(): {
  joints: SkeletonJoint[];
  bones: SkeletonBone[];
} {
  const joints: SkeletonJoint[] = [
    // Axial Spine & Torso Core (natural thoracic kyphosis & lumbar lordosis)
    { id: 'pelvis', label: 'Pelvis Core', position: [0, 0.91, -0.01], radius: 0.021 },
    { id: 'lumbar', label: 'Lumbar Spine', position: [0, 1.05, 0.005], radius: 0.016 },
    { id: 'thorax', label: 'Thoracic Core', position: [0, 1.24, -0.025], radius: 0.018 },
    { id: 'sternumTop', label: 'Manubrium', position: [0, 1.375, 0.032], radius: 0.015 },
    { id: 'neckBase', label: 'C7 Neck Base', position: [0, 1.42, -0.012], radius: 0.015 },
    { id: 'neckCut', label: 'Neck Cutoff', position: [0, 1.50, 0.0], radius: 0.016, isCutoff: true },

    // Left Arm (+X, clean anatomical A-pose)
    { id: 'clavicleL', label: 'Left Clavicle', position: [0.065, 1.385, 0.022], radius: 0.012 },
    { id: 'shoulderL', label: 'Left Shoulder', position: [0.205, 1.365, -0.012], radius: 0.02 },
    { id: 'elbowL', label: 'Left Elbow', position: [0.312, 1.12, -0.024], radius: 0.016 },
    { id: 'wristCutL', label: 'Left Wrist Cutoff', position: [0.408, 0.895, 0.028], radius: 0.014, isCutoff: true },

    // Right Arm (-X, clean anatomical A-pose)
    { id: 'clavicleR', label: 'Right Clavicle', position: [-0.065, 1.385, 0.022], radius: 0.012 },
    { id: 'shoulderR', label: 'Right Shoulder', position: [-0.205, 1.365, -0.012], radius: 0.02 },
    { id: 'elbowR', label: 'Right Elbow', position: [-0.312, 1.12, -0.024], radius: 0.016 },
    { id: 'wristCutR', label: 'Right Wrist Cutoff', position: [-0.408, 0.895, 0.028], radius: 0.014, isCutoff: true },

    // Left Leg (+X, clear inner-thigh stance)
    { id: 'hipL', label: 'Left Hip', position: [0.105, 0.875, 0.0], radius: 0.021 },
    { id: 'kneeL', label: 'Left Knee', position: [0.114, 0.485, 0.018], radius: 0.019 },
    { id: 'ankleCutL', label: 'Left Ankle Cutoff', position: [0.12, 0.10, -0.006], radius: 0.015, isCutoff: true },

    // Right Leg (-X, clear inner-thigh stance)
    { id: 'hipR', label: 'Right Hip', position: [-0.105, 0.875, 0.0], radius: 0.021 },
    { id: 'kneeR', label: 'Right Knee', position: [-0.114, 0.485, 0.018], radius: 0.019 },
    { id: 'ankleCutR', label: 'Right Ankle Cutoff', position: [-0.12, 0.10, -0.006], radius: 0.015, isCutoff: true },
  ];

  const bones: SkeletonBone[] = [
    // Spine & Neck
    { id: 'b_lumbar', from: 'pelvis', to: 'lumbar', radius: 0.013 },
    { id: 'b_thorax', from: 'lumbar', to: 'thorax', radius: 0.014 },
    { id: 'b_neckBase', from: 'thorax', to: 'neckBase', radius: 0.012 },
    { id: 'b_neckCut', from: 'neckBase', to: 'neckCut', radius: 0.011 },
    { id: 'b_sternum', from: 'thorax', to: 'sternumTop', radius: 0.012 },

    // Shoulder Girdle
    { id: 'b_clavL', from: 'sternumTop', to: 'shoulderL', radius: 0.01 },
    { id: 'b_clavR', from: 'sternumTop', to: 'shoulderR', radius: 0.01 },

    // Arms (cut off at wrist)
    { id: 'b_upperArmL', from: 'shoulderL', to: 'elbowL', radius: 0.012 },
    { id: 'b_forearmL', from: 'elbowL', to: 'wristCutL', radius: 0.01 },
    { id: 'b_upperArmR', from: 'shoulderR', to: 'elbowR', radius: 0.012 },
    { id: 'b_forearmR', from: 'elbowR', to: 'wristCutR', radius: 0.01 },

    // Pelvis Bar & Legs (cut off at ankle)
    { id: 'b_pelvisL', from: 'pelvis', to: 'hipL', radius: 0.014 },
    { id: 'b_pelvisR', from: 'pelvis', to: 'hipR', radius: 0.014 },
    { id: 'b_thighL', from: 'hipL', to: 'kneeL', radius: 0.015 },
    { id: 'b_shinL', from: 'kneeL', to: 'ankleCutL', radius: 0.012 },
    { id: 'b_thighR', from: 'hipR', to: 'kneeR', radius: 0.015 },
    { id: 'b_shinR', from: 'kneeR', to: 'ankleCutR', radius: 0.012 },
  ];

  return { joints, bones };
}

export function getJointMap(joints: SkeletonJoint[]): Map<string, SkeletonJoint> {
  const map = new Map<string, SkeletonJoint>();
  for (const j of joints) map.set(j.id, j);
  return map;
}

export function capsuleSDF(p: Vec3, a: Vec3, b: Vec3, r: number): number {
  const pax = p[0] - a[0];
  const pay = p[1] - a[1];
  const paz = p[2] - a[2];

  const bax = b[0] - a[0];
  const bay = b[1] - a[1];
  const baz = b[2] - a[2];

  const dotBA = bax * bax + bay * bay + baz * baz;
  let h = 0;
  if (dotBA > 1e-8) {
    h = Math.max(0, Math.min(1, (pax * bax + pay * bay + paz * baz) / dotBA));
  }

  const dx = pax - bax * h;
  const dy = pay - bay * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
}

export function closestPointOnSegment(
  p: Vec3,
  a: Vec3,
  b: Vec3,
): { distSq: number; t: number; point: Vec3 } {
  const bax = b[0] - a[0];
  const bay = b[1] - a[1];
  const baz = b[2] - a[2];
  const dotBA = bax * bax + bay * bay + baz * baz;
  let t = 0;
  if (dotBA > 1e-8) {
    t = Math.max(
      0,
      Math.min(
        1,
        ((p[0] - a[0]) * bax + (p[1] - a[1]) * bay + (p[2] - a[2]) * baz) / dotBA,
      ),
    );
  }
  const cx = a[0] + bax * t;
  const cy = a[1] + bay * t;
  const cz = a[2] + baz * t;
  const dx = p[0] - cx;
  const dy = p[1] - cy;
  const dz = p[2] - cz;
  return { distSq: dx * dx + dy * dy + dz * dz, t, point: [cx, cy, cz] };
}

export function evaluateSkeletonSDF(
  p: Vec3,
  bones: SkeletonBone[],
  jointMap: Map<string, SkeletonJoint>,
): number {
  let minD = Infinity;
  for (let i = 0; i < bones.length; i++) {
    const b = bones[i];
    const ja = jointMap.get(b.from);
    const jb = jointMap.get(b.to);
    if (!ja || !jb) continue;
    const d = capsuleSDF(p, ja.position, jb.position, b.radius + 0.008);
    if (d < minD) minD = d;
  }
  return minD;
}
