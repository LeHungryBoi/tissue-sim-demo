/*
 * Purpose: Shared WebGPU device singleton plus dual-quat, self-collision, and CSR mesh helpers.
 * Inputs: Bone skin matrices, SelfCollisionContext, and triangle mesh topology.
 * Outputs: Cached GPUDevice (or null fallback) and packed typed arrays for GPU compute kernels.
 * To change the fat, muscle, or skin kernels, edit their dedicated shader/sim modules.
 */
import {
  SKIN_ZONE_HIP_CREASE_L,
  SKIN_ZONE_HIP_CREASE_R,
  SKIN_ZONE_SHOULDER_L,
  SKIN_ZONE_SHOULDER_R,
  SKIN_ZONE_TRAPS_NECK,
  SKIN_ZONE_UPPER_ARM_L,
  SKIN_ZONE_UPPER_ARM_R,
} from './skinZoneRules';
import type { SelfCollisionContext } from './selfCollision';

export const WEBGPU_MAX_BONES = 32;
export const WEBGPU_SELF_COLLISION_FLOATS = 68 * 4;

let _sharedDevicePromise: Promise<any | null> | null = null;
let _sharedDevice: any | null = null;
let _adapterUnavailable = false;

export function isSharedWebGpuUnavailable(): boolean {
  return _adapterUnavailable;
}

export function resetSharedWebGpuDevice(): void {
  _sharedDevice = null;
  _sharedDevicePromise = null;
}

export async function getSharedWebGpuDevice(): Promise<any | null> {
  if (_adapterUnavailable) return null;
  if (_sharedDevice) return _sharedDevice;
  if (_sharedDevicePromise) return _sharedDevicePromise;

  _sharedDevicePromise = (async () => {
    try {
      const gpu = (globalThis as { navigator?: Navigator & { gpu?: any } }).navigator?.gpu;
      if (!gpu) {
        _adapterUnavailable = true;
        return null;
      }
      const isWindows = /Windows/i.test(
        (globalThis as { navigator?: Navigator }).navigator?.userAgent ?? '',
      );
      const adapter = isWindows
        ? await gpu.requestAdapter()
        : await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        _adapterUnavailable = true;
        return null;
      }
      const device = await adapter.requestDevice();
      _sharedDevice = device;
      void device.lost?.then?.(() => {
        if (_sharedDevice === device) {
          _sharedDevice = null;
          _sharedDevicePromise = null;
        }
      });
      return device;
    } catch (error) {
      console.info('WebGPU device unavailable; using CPU fallback.', error);
      _sharedDevice = null;
      _sharedDevicePromise = null;
      return null;
    }
  })();

  return _sharedDevicePromise;
}

/**
 * Converts up to 32 column-major 4x4 bone skin matrices into unit dual quaternions (8 floats each).
 */
export function buildBoneDualQuats(
  boneSkinMatrices: Float32Array,
  out = new Float32Array(WEBGPU_MAX_BONES * 8),
): Float32Array {
  const boneCount = Math.min(WEBGPU_MAX_BONES, (boneSkinMatrices.length / 16) | 0);
  for (let b = 0; b < boneCount; b++) {
    const mOff = b * 16;
    const dOff = b * 8;
    const m0 = boneSkinMatrices[mOff + 0],
      m1 = boneSkinMatrices[mOff + 1],
      m2 = boneSkinMatrices[mOff + 2];
    const m4 = boneSkinMatrices[mOff + 4],
      m5 = boneSkinMatrices[mOff + 5],
      m6 = boneSkinMatrices[mOff + 6];
    const m8 = boneSkinMatrices[mOff + 8],
      m9 = boneSkinMatrices[mOff + 9],
      m10 = boneSkinMatrices[mOff + 10];
    const tx = boneSkinMatrices[mOff + 12],
      ty = boneSkinMatrices[mOff + 13],
      tz = boneSkinMatrices[mOff + 14];

    const trace = m0 + m5 + m10;
    let qx = 0,
      qy = 0,
      qz = 0,
      qw = 1;
    if (trace > 0) {
      const s = 0.5 / Math.sqrt(trace + 1.0);
      qw = 0.25 / s;
      qx = (m6 - m9) * s;
      qy = (m8 - m2) * s;
      qz = (m1 - m4) * s;
    } else if (m0 > m5 && m0 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m0 - m5 - m10));
      qw = (m6 - m9) / s;
      qx = 0.25 * s;
      qy = (m4 + m1) / s;
      qz = (m8 + m2) / s;
    } else if (m5 > m10) {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m5 - m0 - m10));
      qw = (m8 - m2) / s;
      qx = (m4 + m1) / s;
      qy = 0.25 * s;
      qz = (m9 + m6) / s;
    } else {
      const s = 2.0 * Math.sqrt(Math.max(1e-8, 1.0 + m10 - m0 - m5));
      qw = (m1 - m4) / s;
      qx = (m8 + m2) / s;
      qy = (m9 + m6) / s;
      qz = 0.25 * s;
    }

    const qInvLen = 1.0 / (Math.hypot(qx, qy, qz, qw) || 1);
    qx *= qInvLen;
    qy *= qInvLen;
    qz *= qInvLen;
    qw *= qInvLen;

    out[dOff + 0] = qx;
    out[dOff + 1] = qy;
    out[dOff + 2] = qz;
    out[dOff + 3] = qw;
    out[dOff + 4] = 0.5 * (tx * qw + ty * qz - tz * qy);
    out[dOff + 5] = 0.5 * (-tx * qz + ty * qw + tz * qx);
    out[dOff + 6] = 0.5 * (tx * qy - ty * qx + tz * qw);
    out[dOff + 7] = -0.5 * (tx * qx + ty * qy + tz * qz);
  }
  return out;
}

/**
 * Packs SelfCollisionContext into 68 vec4<f32> (1,088 bytes) for GPU uniform binding:
 * - [0..7]: header + 7 anatomical landmark points (pelvis, thorax, neckBase, shoulderL, shoulderR, hipL, hipR)
 * - [8..67]: 12 capsules * 5 vec4s each
 */
export function packSelfCollisionUniform(
  ctx: SelfCollisionContext | null | undefined,
  out = new Float32Array(WEBGPU_SELF_COLLISION_FLOATS),
): Float32Array {
  if (!ctx || ctx.activeCount === 0) {
    out.fill(0);
    return out;
  }
  out[0] = ctx.activeCount;
  out[1] = ctx.gluteOpenL;
  out[2] = ctx.gluteOpenR;
  out[3] = ctx.medialReach;

  const landmarks = [
    ctx.pelvis,
    ctx.thorax,
    ctx.neckBase,
    ctx.shoulderL,
    ctx.shoulderR,
    ctx.hipL,
    ctx.hipR,
  ];
  for (let i = 0; i < landmarks.length; i++) {
    const o = (1 + i) * 4;
    out[o] = landmarks[i][0];
    out[o + 1] = landmarks[i][1];
    out[o + 2] = landmarks[i][2];
    out[o + 3] = 0;
  }

  const count = Math.min(12, ctx.activeCount);
  for (let i = 0; i < count; i++) {
    const c = ctx.capsules[i];
    const o = (8 + i * 5) * 4;
    out[o + 0] = c.ax;
    out[o + 1] = c.ay;
    out[o + 2] = c.az;
    out[o + 3] = c.partId;

    out[o + 4] = c.bx;
    out[o + 5] = c.by;
    out[o + 6] = c.bz;
    out[o + 7] = c.radius;

    out[o + 8] = c.abx;
    out[o + 9] = c.aby;
    out[o + 10] = c.abz;
    out[o + 11] = c.invAbSq;

    out[o + 12] = c.minX;
    out[o + 13] = c.minY;
    out[o + 14] = c.minZ;
    out[o + 15] = c.maxX;

    out[o + 16] = c.maxY;
    out[o + 17] = c.maxZ;
    out[o + 18] = 0;
    out[o + 19] = 0;
  }
  return out;
}

export interface VertexTriCsr {
  triOffsets: Uint32Array;
  triPartners: Uint32Array; // 2 * totalIncidences: (b, c) in winding order so cross(p[b]-p[v], p[c]-p[v]) is outward normal
}

export function buildVertexTriCsr(
  vertexCount: number,
  indices: Uint32Array | Uint16Array,
): VertexTriCsr {
  const counts = new Uint32Array(vertexCount);
  for (let i = 0; i < indices.length; i++) {
    const v = indices[i];
    if (v < vertexCount) counts[v]++;
  }
  const triOffsets = new Uint32Array(vertexCount + 1);
  for (let v = 0; v < vertexCount; v++) {
    triOffsets[v + 1] = triOffsets[v] + counts[v];
  }
  const cursor = new Uint32Array(triOffsets);
  const triPartners = new Uint32Array(indices.length * 2);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];

    const oa = cursor[a]++ * 2;
    triPartners[oa] = b;
    triPartners[oa + 1] = c;

    const ob = cursor[b]++ * 2;
    triPartners[ob] = c;
    triPartners[ob + 1] = a;

    const oc = cursor[c]++ * 2;
    triPartners[oc] = a;
    triPartners[oc + 1] = b;
  }
  return { triOffsets, triPartners };
}

export interface VertexEdgeCsr {
  edgeOffsets: Uint32Array;
  /** Per half-edge: [partnerVertex, restLenBits, faBits, flags] */
  edgeEntries: Uint32Array;
}

function isFoldZone(z: number): boolean {
  return (
    z === SKIN_ZONE_SHOULDER_L ||
    z === SKIN_ZONE_SHOULDER_R ||
    z === SKIN_ZONE_HIP_CREASE_L ||
    z === SKIN_ZONE_HIP_CREASE_R ||
    z === SKIN_ZONE_TRAPS_NECK ||
    z === SKIN_ZONE_UPPER_ARM_L ||
    z === SKIN_ZONE_UPPER_ARM_R
  );
}

/**
 * Builds deterministic vertex->edge CSR adjacency for stretch-coupling Jacobi PBD and crease fold detection.
 */
export function buildVertexEdgeCsr(
  vertexCount: number,
  restPositions: Float32Array,
  indices: Uint32Array,
  fatMobility?: Float32Array,
  skinZones?: Uint8Array,
): VertexEdgeCsr {
  const seen = new Set<number>();
  const edgesA: number[] = [];
  const edgesB: number[] = [];
  const counts = new Uint32Array(vertexCount);

  const addEdge = (u: number, v: number) => {
    const lo = u < v ? u : v;
    const hi = u < v ? v : u;
    const key = lo * 1048576 + hi;
    if (seen.has(key)) return;
    seen.add(key);
    edgesA.push(lo);
    edgesB.push(hi);
    counts[lo]++;
    counts[hi]++;
  };

  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t];
    const b = indices[t + 1];
    const c = indices[t + 2];
    addEdge(a, b);
    addEdge(b, c);
    addEdge(c, a);
  }

  const edgeOffsets = new Uint32Array(vertexCount + 1);
  for (let v = 0; v < vertexCount; v++) {
    edgeOffsets[v + 1] = edgeOffsets[v] + counts[v];
  }

  const totalHalfEdges = edgeOffsets[vertexCount];
  const edgeEntries = new Uint32Array(totalHalfEdges * 4);
  const floatView = new Float32Array(edgeEntries.buffer);
  const cursor = new Uint32Array(edgeOffsets);

  for (let e = 0; e < edgesA.length; e++) {
    const a = edgesA[e];
    const b = edgesB[e];
    const a3 = a * 3;
    const b3 = b * 3;
    const dx = restPositions[b3] - restPositions[a3];
    const dy = restPositions[b3 + 1] - restPositions[a3 + 1];
    const dz = restPositions[b3 + 2] - restPositions[a3 + 2];
    const restLen = Math.max(1e-4, Math.hypot(dx, dy, dz));

    const mobA = fatMobility ? fatMobility[a] : 1.0;
    const mobB = fatMobility ? fatMobility[b] : 1.0;
    const wa = 0.12 + 0.88 * mobA;
    const wb = 0.12 + 0.88 * mobB;
    const invSum = 1.0 / (wa + wb || 1.0);
    const fa = wa * invSum;
    const fb = wb * invSum;

    const foldFlag =
      skinZones && (isFoldZone(skinZones[a]) || isFoldZone(skinZones[b])) ? 1 : 0;

    const idxA = cursor[a]++ * 4;
    edgeEntries[idxA] = b;
    floatView[idxA + 1] = restLen;
    floatView[idxA + 2] = fa;
    edgeEntries[idxA + 3] = foldFlag;

    const idxB = cursor[b]++ * 4;
    edgeEntries[idxB] = a;
    floatView[idxB + 1] = restLen;
    floatView[idxB + 2] = fb;
    edgeEntries[idxB + 3] = foldFlag;
  }

  return { edgeOffsets, edgeEntries };
}
