/*
 * Purpose: Detect whether this runtime can host the optional NeDO WebGPU solver.
 * Inputs: navigator.gpu (adapter request only; no GPUDevice is created).
 * Outputs: NedoCapability snapshot consumed by the solver switch UI and the test bridges.
 * This module never imports nedo-web-sim so the first paint stays free of the 8.6 MB payload.
 */

export type NedoUnsupportedReason = 'no-navigator-gpu' | 'no-adapter' | 'probe-failed';

export interface NedoAdapterInfo {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  isFallback: boolean;
}

export interface NedoCapability {
  supported: boolean;
  reason?: NedoUnsupportedReason;
  adapter?: NedoAdapterInfo;
  features: string[];
  f16: boolean;
  limits: {
    maxStorageBuffersPerShaderStage: number;
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
  };
  probedAtMs: number;
}

const EMPTY_LIMITS: NedoCapability['limits'] = {
  maxStorageBuffersPerShaderStage: 0,
  maxStorageBufferBindingSize: 0,
  maxBufferSize: 0,
};

let cached: NedoCapability | null = null;
let inflight: Promise<NedoCapability> | null = null;

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function unsupported(reason: NedoUnsupportedReason): NedoCapability {
  return { supported: false, reason, features: [], f16: false, limits: EMPTY_LIMITS, probedAtMs: nowMs() };
}

function readAdapterInfo(adapter: GPUAdapter): NedoAdapterInfo {
  const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
  return {
    vendor: info?.vendor ?? '',
    architecture: info?.architecture ?? '',
    device: info?.device ?? '',
    description: info?.description ?? '',
    isFallback: (adapter as GPUAdapter & { isFallback?: boolean }).isFallback === true,
  };
}

async function runProbe(): Promise<NedoCapability> {
  if (typeof navigator === 'undefined' || !navigator.gpu) return unsupported('no-navigator-gpu');
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return unsupported('no-adapter');
    const features = Array.from(adapter.features ?? []);
    return {
      supported: true,
      adapter: readAdapterInfo(adapter),
      features,
      f16: features.includes('shader-f16'),
      limits: {
        maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
      probedAtMs: nowMs(),
    };
  } catch {
    return unsupported('probe-failed');
  }
}

/** Probe once per page load; concurrent callers share the same in-flight request. */
export async function probeNedoCapability(): Promise<NedoCapability> {
  if (cached) return cached;
  if (!inflight) {
    inflight = runProbe().then((result) => {
      cached = result;
      inflight = null;
      return result;
    });
  }
  return inflight;
}

export function getCachedNedoCapability(): NedoCapability | null {
  return cached;
}

/** Drop the cache so a user-initiated retry can re-probe a previously failed device. */
export function clearNedoCapabilityCache(): void {
  cached = null;
  inflight = null;
}
