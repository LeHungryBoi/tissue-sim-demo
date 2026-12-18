/*
 * Purpose: Pure CPU bookkeeping for NeDO fat-cage snapshots: aligns raw GPU readback positions
 *          with the anchors/pose they were stepped for and transports displacement into the
 *          current bone frame (the readback lands a frame or more after submission).
 * Inputs: FatTetCage, per-frame cage anchors, bone skin matrices, raw readback positions.
 * Outputs: Cage-relative displacement field (clamped) and its max magnitude.
 * To change world/body/stream lifecycle, edit nedoFatBackend.ts; this module has no GPU types.
 */
import { computeNedoLocalDispCap } from '../anatomy/nedoPhysics';
import type { FatTetCage } from '../anatomy/fatTetCage';

/** Copy tets with positive winding for the supplied vertex positions (keeps rest/current consistent). */
export function orientTetrahedraForPose(cage: FatTetCage, positions: Float32Array): Uint32Array {
  const tets = new Uint32Array(cage.tetrahedra);
  for (let t = 0; t < cage.tetCount; t++) {
    const o = t * 4;
    const i0 = tets[o];
    const i1 = tets[o + 1];
    const i2 = tets[o + 2];
    const i3 = tets[o + 3];
    const x0 = positions[i0 * 3];
    const y0 = positions[i0 * 3 + 1];
    const z0 = positions[i0 * 3 + 2];
    const ax = positions[i1 * 3] - x0;
    const ay = positions[i1 * 3 + 1] - y0;
    const az = positions[i1 * 3 + 2] - z0;
    const bx = positions[i2 * 3] - x0;
    const by = positions[i2 * 3 + 1] - y0;
    const bz = positions[i2 * 3 + 2] - z0;
    const cx = positions[i3 * 3] - x0;
    const cy = positions[i3 * 3 + 1] - y0;
    const cz = positions[i3 * 3 + 2] - z0;
    const vol = (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6;
    if (vol < 0) {
      tets[o + 1] = i2;
      tets[o + 2] = i1;
    }
  }
  return tets;
}

export class NedoFatSnapshot {
  readonly cage: FatTetCage;
  /** Anchors used for the in-flight step; the readback positions are relative to these. */
  readonly anchors: Float32Array;
  /** Caller-provided buffer for the raw readback positions. */
  readonly readbackPositions: Float32Array;

  private readonly displacement: Float32Array;
  private submitBoneRot: Float32Array = new Float32Array(0);
  private submitBoneCount = 0;
  private deltaBoneRot: Float32Array = new Float32Array(0);
  private deltaBoneCount = 0;
  private maxMagnitudeM = 0;

  constructor(cage: FatTetCage) {
    const count = cage.vertexCount;
    this.cage = cage;
    this.anchors = new Float32Array(count * 3);
    this.readbackPositions = new Float32Array(count * 3);
    this.displacement = new Float32Array(count * 3);
  }

  /** Records the anchor/pose pair for a newly scheduled readback. */
  captureSubmission(anchors: Float32Array, boneSkinMatrices?: Float32Array | null): void {
    const count = this.cage.vertexCount;
    this.anchors.set(anchors.subarray(0, count * 3));
    this.captureSubmitBoneRot(boneSkinMatrices);
  }

  /**
   * Turns the latest readback positions into a displacement relative to the submission anchors,
   * rotated into the current bone frame (R_cur * R_submit^T) so rigid limb rotation between
   * submit and readback does not leave the displacement pointing in a stale world direction.
   * Returns false when a non-finite value is encountered.
   */
  applyReadback(
    maxDisplacementM: number,
    boneSkinMatrices?: Float32Array | null,
  ): boolean {
    const cage = this.cage;
    const count = cage.vertexCount;
    this.computeBoneDeltaRot(boneSkinMatrices);
    const pos = this.readbackPositions;
    const anchor = this.anchors;
    const out = this.displacement;
    const deltaRot = this.deltaBoneRot;
    const deltaBones = this.deltaBoneCount;
    const repBone = cage.cageRepBone;
    const depthT = cage.vertexDepthT;
    const perVertexCap = depthT.length === count;
    let maxDispSq = 0;
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      const cap = perVertexCap
        ? computeNedoLocalDispCap(maxDisplacementM, depthT[i])
        : maxDisplacementM;
      const maxSq = cap * cap;
      let dx = pos[o] - anchor[o];
      let dy = pos[o + 1] - anchor[o + 1];
      let dz = pos[o + 2] - anchor[o + 2];
      if (!Number.isFinite(dx + dy + dz)) return false;
      if (deltaBones > 0) {
        const b = Math.min(repBone[i], deltaBones - 1);
        const d = b * 9;
        const tx = deltaRot[d] * dx + deltaRot[d + 1] * dy + deltaRot[d + 2] * dz;
        const ty = deltaRot[d + 3] * dx + deltaRot[d + 4] * dy + deltaRot[d + 5] * dz;
        const tz = deltaRot[d + 6] * dx + deltaRot[d + 7] * dy + deltaRot[d + 8] * dz;
        dx = tx;
        dy = ty;
        dz = tz;
      }
      let d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > maxSq) {
        const s = cap / Math.sqrt(d2);
        dx *= s;
        dy *= s;
        dz *= s;
        d2 = maxSq;
      }
      if (d2 > maxDispSq) maxDispSq = d2;
      out[o] = dx;
      out[o + 1] = dy;
      out[o + 2] = dz;
    }
    this.maxMagnitudeM = Math.sqrt(maxDispSq);
    return true;
  }

  getDisplacement(): Float32Array {
    return this.displacement;
  }

  /** Max cage vertex displacement magnitude in meters (after clamping). */
  getMaxMagnitudeM(): number {
    return this.maxMagnitudeM;
  }

  /**
   * Snapshots the bone rotations of the pose the in-flight readback was stepped for.
   */
  private captureSubmitBoneRot(boneSkinMatrices?: Float32Array | null): void {
    const bones = boneSkinMatrices;
    const boneCount = bones ? Math.floor(bones.length / 16) : 0;
    this.submitBoneCount = boneCount;
    if (!bones || boneCount <= 0) return;
    if (this.submitBoneRot.length !== boneCount * 9) {
      this.submitBoneRot = new Float32Array(boneCount * 9);
    }
    const out = this.submitBoneRot;
    for (let b = 0; b < boneCount; b++) {
      const m = b * 16;
      const o = b * 9;
      // Row-major rotation part of the column-major skin matrix.
      out[o] = bones[m];
      out[o + 1] = bones[m + 4];
      out[o + 2] = bones[m + 8];
      out[o + 3] = bones[m + 1];
      out[o + 4] = bones[m + 5];
      out[o + 5] = bones[m + 9];
      out[o + 6] = bones[m + 2];
      out[o + 7] = bones[m + 6];
      out[o + 8] = bones[m + 10];
    }
  }

  /** Builds per-bone R_cur * R_submit^T into `deltaBoneRot` (no transport if unavailable). */
  private computeBoneDeltaRot(boneSkinMatrices?: Float32Array | null): void {
    this.deltaBoneCount = 0;
    if (!boneSkinMatrices || this.submitBoneCount <= 0) return;
    const currentCount = Math.floor(boneSkinMatrices.length / 16);
    const boneCount = Math.min(this.submitBoneCount, currentCount);
    if (boneCount <= 0) return;
    if (this.deltaBoneRot.length !== boneCount * 9) {
      this.deltaBoneRot = new Float32Array(boneCount * 9);
    }
    const cur = boneSkinMatrices;
    const sub = this.submitBoneRot;
    const out = this.deltaBoneRot;
    for (let b = 0; b < boneCount; b++) {
      const m = b * 16;
      const s = b * 9;
      const c00 = cur[m], c01 = cur[m + 4], c02 = cur[m + 8];
      const c10 = cur[m + 1], c11 = cur[m + 5], c12 = cur[m + 9];
      const c20 = cur[m + 2], c21 = cur[m + 6], c22 = cur[m + 10];
      const s00 = sub[s], s01 = sub[s + 1], s02 = sub[s + 2];
      const s10 = sub[s + 3], s11 = sub[s + 4], s12 = sub[s + 5];
      const s20 = sub[s + 6], s21 = sub[s + 7], s22 = sub[s + 8];
      out[s] = c00 * s00 + c01 * s01 + c02 * s02;
      out[s + 1] = c00 * s10 + c01 * s11 + c02 * s12;
      out[s + 2] = c00 * s20 + c01 * s21 + c02 * s22;
      out[s + 3] = c10 * s00 + c11 * s01 + c12 * s02;
      out[s + 4] = c10 * s10 + c11 * s11 + c12 * s12;
      out[s + 5] = c10 * s20 + c11 * s21 + c12 * s22;
      out[s + 6] = c20 * s00 + c21 * s01 + c22 * s02;
      out[s + 7] = c20 * s10 + c21 * s11 + c22 * s12;
      out[s + 8] = c20 * s20 + c21 * s21 + c22 * s22;
    }
    this.deltaBoneCount = boneCount;
  }
}
