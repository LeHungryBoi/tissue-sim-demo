/*
 * Purpose: Projects a point onto a muscle's centerline and returns its axial parameter t in [0,1].
 * Inputs: MuscleDef station centers (same spline the muscle mesh uses), query point.
 * Outputs: axial t (matches buildMuscleMeshData uvs.y / 3), used for belly envelope sin(pi*t).
 * To change muscle mesh axial sampling, edit muscleGeometry.ts; not this file.
 */
import { evalCatmullRomVec3 } from './math';
import type { MuscleDef, Vec3 } from './types';

const COARSE_SAMPLES = 32;

/** Returns the spline parameter t in [0,1] whose centerline point is closest to p. */
export function projectAxialT(muscle: MuscleDef, p: Vec3): number {
  const centers = muscle.stations.map((s) => s.center);
  if (centers.length < 2) return 0.5;

  let bestT = 0;
  let bestD = Infinity;
  for (let i = 0; i <= COARSE_SAMPLES; i++) {
    const t = i / COARSE_SAMPLES;
    const c = evalCatmullRomVec3(centers, t);
    const d = distSq(c, p);
    if (d < bestD) {
      bestD = d;
      bestT = t;
    }
  }

  // Local refinement around the coarse winner.
  let lo = Math.max(0, bestT - 1 / COARSE_SAMPLES);
  let hi = Math.min(1, bestT + 1 / COARSE_SAMPLES);
  for (let iter = 0; iter < 12; iter++) {
    const m1 = lo + (hi - lo) / 3;
    const m2 = hi - (hi - lo) / 3;
    if (distSq(evalCatmullRomVec3(centers, m1), p) < distSq(evalCatmullRomVec3(centers, m2), p)) {
      hi = m2;
    } else {
      lo = m1;
    }
  }
  return (lo + hi) * 0.5;
}

function distSq(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}
