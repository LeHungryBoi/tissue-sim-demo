/*
 * Purpose: Small dependency-free vector, curve, and frame math helpers.
 * Inputs: Vec3 tuples, scalar factors, Catmull-Rom control points.
 * Outputs: New Vec3 values, scalars, and orthonormal frames.
 * To change anatomical constants, edit skeleton.ts; not this pure-math file.
 */
import type { Vec3 } from './types';

export function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function len3(a: Vec3): number {
  return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

export function dist3(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function normalize3(a: Vec3): Vec3 {
  const l = len3(a);
  if (l < 1e-8) return [0, 1, 0];
  return [a[0] / l, a[1] / l, a[2] / l];
}

export function lerp3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

export function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function smoothMin(a: number, b: number, k: number): number {
  if (k <= 0) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0.0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/**
 * Evaluates a C1-smooth piecewise blend across ordered `[progress, value]` control stops.
 * Preserves exact stop values at knots while smoothly transitioning slopes between body-size regimes.
 */
export function evalProgressBlend(
  progress: number,
  stops: readonly (readonly [number, number])[],
): number {
  const n = stops.length;
  if (n === 0) return 1;
  if (n === 1 || progress <= stops[0][0]) return stops[0][1];
  if (progress >= stops[n - 1][0]) return stops[n - 1][1];
  for (let i = 0; i < n - 1; i++) {
    const [p0, v0] = stops[i];
    const [p1, v1] = stops[i + 1];
    if (progress <= p1) {
      const span = p1 - p0;
      if (span <= 1e-8) return v1;
      const t = clamp((progress - p0) / span, 0, 1);
      const s = t * t * (3 - 2 * t);
      return v0 + (v1 - v0) * s;
    }
  }
  return stops[n - 1][1];
}

/**
 * Catmull-Rom spline evaluation for a scalar or Vec3 array at global parameter t in [0, 1].
 */
export function evalCatmullRomVec3(pts: Vec3[], t: number): Vec3 {
  const n = pts.length;
  if (n === 0) return [0, 0, 0];
  if (n === 1) return pts[0];
  const clamped = clamp(t, 0, 1);
  const scaled = clamped * (n - 1);
  const idx = Math.min(Math.floor(scaled), n - 2);
  const u = scaled - idx;

  const p0 = pts[Math.max(0, idx - 1)];
  const p1 = pts[idx];
  const p2 = pts[idx + 1];
  const p3 = pts[Math.min(n - 1, idx + 2)];

  const u2 = u * u;
  const u3 = u2 * u;

  return [
    0.5 *
      (2 * p1[0] +
        (-p0[0] + p2[0]) * u +
        (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * u2 +
        (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * u3),
    0.5 *
      (2 * p1[1] +
        (-p0[1] + p2[1]) * u +
        (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * u2 +
        (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * u3),
    0.5 *
      (2 * p1[2] +
        (-p0[2] + p2[2]) * u +
        (2 * p0[2] - 5 * p1[2] + 4 * p2[2] - p3[2]) * u2 +
        (-p0[2] + 3 * p1[2] - 3 * p2[2] + p3[2]) * u3),
  ];
}

export function evalCatmullRom4(
  arr: [number, number, number, number][],
  t: number,
): [number, number, number, number] {
  const n = arr.length;
  if (n === 0) return [0.02, 0.02, 0.02, 0.02];
  if (n === 1) return arr[0];
  const clamped = clamp(t, 0, 1);
  const scaled = clamped * (n - 1);
  const idx = Math.min(Math.floor(scaled), n - 2);
  const u = scaled - idx;

  const p0 = arr[Math.max(0, idx - 1)];
  const p1 = arr[idx];
  const p2 = arr[idx + 1];
  const p3 = arr[Math.min(n - 1, idx + 2)];

  const u2 = u * u;
  const u3 = u2 * u;

  const out: [number, number, number, number] = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const val =
      0.5 *
      (2 * p1[k] +
        (-p0[k] + p2[k]) * u +
        (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * u2 +
        (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * u3);
    out[k] = Math.max(0.004, val);
  }
  return out;
}

/**
 * Compute an orthonormal frame (tangent, front, side) from a tangent vector and frontRef hint.
 */
export function buildOrthonormalFrame(
  tangent: Vec3,
  frontRef: Vec3,
): { tangent: Vec3; front: Vec3; side: Vec3 } {
  const t = normalize3(tangent);
  let proj = sub3(frontRef, scale3(t, dot3(frontRef, t)));
  if (len3(proj) < 1e-4) {
    const fallback: Vec3 = Math.abs(t[2]) < 0.85 ? [0, 0, 1] : [1, 0, 0];
    proj = sub3(fallback, scale3(t, dot3(fallback, t)));
  }
  const f = normalize3(proj);
  const s = normalize3(cross3(t, f));
  return { tangent: t, front: f, side: s };
}

/**
 * Evaluate asymmetric 4-quadrant elliptical radius at angle theta:
 * theta = 0 -> +front (radii[0])
 * theta = PI/2 -> +side (radii[2])
 * theta = PI -> -front/back (radii[1])
 * theta = 3*PI/2 -> -side (radii[3])
 */
export function evalAsymmetricRadius(
  radii: [number, number, number, number],
  cosT: number,
  sinT: number,
): { rFront: number; rSide: number } {
  const rx = cosT >= 0 ? radii[0] : radii[1];
  const ry = sinT >= 0 ? radii[2] : radii[3];
  return { rFront: rx * cosT, rSide: ry * sinT };
}

/**
 * Computes baseline polar ellipse radii along the four 45-degree diagonal rays:
 * [Front+Side+, Front+Side-, Back+Side+, Back+Side-].
 */
export function computeDefaultDiagRadii(
  radii: [number, number, number, number],
): [number, number, number, number] {
  const diag = (a: number, b: number) =>
    (a * b * Math.SQRT2) / Math.max(0.004, Math.hypot(a, b));
  return [
    diag(radii[0], radii[2]),
    diag(radii[0], radii[3]),
    diag(radii[1], radii[2]),
    diag(radii[1], radii[3]),
  ];
}

/**
 * Evaluates 8-way asymmetric radius at unit direction `(cosT, sinT)`.
 * When `diagRadii` is supplied, blends C1-smoothly toward the 4 diagonal handles at ±45° / ±135°
 * without disturbing cardinal Front/Back/Side+/Side- radii or derivatives.
 */
export function evalAsymmetricRadius8(
  radii: [number, number, number, number],
  diagRadii: [number, number, number, number] | undefined,
  cosT: number,
  sinT: number,
): { rFront: number; rSide: number } {
  if (!diagRadii) {
    return evalAsymmetricRadius(radii, cosT, sinT);
  }
  const rx = cosT >= 0 ? radii[0] : radii[1];
  const ry = sinT >= 0 ? radii[2] : radii[3];
  const rEllipse = (rx * ry) / Math.max(0.004, Math.hypot(ry * cosT, rx * sinT));
  const rDiagBase = (rx * ry * Math.SQRT2) / Math.max(0.004, Math.hypot(rx, ry));
  const qIdx = cosT >= 0 ? (sinT >= 0 ? 0 : 1) : sinT >= 0 ? 2 : 3;
  const wDiag = 4 * cosT * cosT * sinT * sinT;
  const scale = 1 + (diagRadii[qIdx] / Math.max(0.004, rDiagBase) - 1) * wDiag;
  const r = rEllipse * scale;
  return { rFront: r * cosT, rSide: r * sinT };
}
