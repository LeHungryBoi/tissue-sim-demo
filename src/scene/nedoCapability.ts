/*
 * Purpose: Probes whether this browser/runtime can host the optional NeDO WebGPU fat-cage solver.
 * Inputs: None (navigator.gpu + a single GPUAdapter request; never creates a GPUDevice).
 * Outputs: Cached NedoCapability with hardware adapter identity, feature flags and gating reason.
 * To change NeDO loading, edit nedoLoader.ts; this module never imports nedo-web-sim.
 */

export type NedoUnsupportedReason =
  | 'no-navigator-gpu'
  | 'no-adapter'
  | 'software-adapter'
  | 'probe-failed';

export interface NedoCapability {
  supported: boolean;
  reason?: NedoUnsupportedReason;
  /** Short human-readable hardware identity, e.g. "amd gcn-4". */
  adapterLabel?: string;
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  isSoftwareAdapter: boolean;
  shaderF16: boolean;
  maxStorageBuffersPerShaderStage: number;
  maxComputeWorkgroupStorageSize: number;
  maxBufferSize: number;
  probedAtMs: number;
}

let cached: NedoCapability | null = null;
let inflight: Promise<NedoCapability> | null = null;

function emptyReport(overrides: Partial<NedoCapability>): NedoCapability {
  return {
    supported: false,
    vendor: '',
    architecture: '',
    device: '',
    description: '',
    isSoftwareAdapter: false,
    shaderF16: false,
    maxStorageBuffersPerShaderStage: 0,
    maxComputeWorkgroupStorageSize: 0,
    maxBufferSize: 0,
    probedAtMs: typeof performance !== 'undefined' ? performance.now() : Date.now(),
    ...overrides,
  };
}

function looksLikeSoftwareAdapter(info: {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}): boolean {
  const text = `${info.vendor} ${info.architecture} ${info.device} ${info.description}`.toLowerCase();
  return /swiftshader|llvmpipe|lavapipe|softpipe|software|basic render|microsoft basic/.test(text);
}

async function runProbe(): Promise<NedoCapability> {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const gpu = nav?.gpu;
  if (!gpu) {
    return emptyReport({ reason: 'no-navigator-gpu' });
  }
  let adapter: GPUAdapter | null = null;
  try {
    adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch {
    return emptyReport({ reason: 'probe-failed' });
  }
  if (!adapter) {
    return emptyReport({ reason: 'no-adapter' });
  }
  const rawInfo = (adapter as unknown as { info?: GPUAdapterInfo }).info;
  const vendor = rawInfo?.vendor ?? '';
  const architecture = rawInfo?.architecture ?? '';
  const device = rawInfo?.device ?? '';
  const description = rawInfo?.description ?? '';
  const fallbackFlag = Boolean((adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter);
  const isSoftwareAdapter =
    fallbackFlag || looksLikeSoftwareAdapter({ vendor, architecture, device, description });
  const limits = adapter.limits;
  const labelParts = [vendor, architecture || device || description].filter(Boolean);
  const adapterLabel = labelParts.length > 0 ? labelParts.join(' ') : 'unknown WebGPU adapter';
  const base: Partial<NedoCapability> = {
    adapterLabel,
    vendor,
    architecture,
    device,
    description,
    isSoftwareAdapter,
    shaderF16: adapter.features.has('shader-f16'),
    maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
    maxBufferSize: limits.maxBufferSize,
  };
  if (isSoftwareAdapter) {
    return emptyReport({ ...base, reason: 'software-adapter' });
  }
  if (limits.maxStorageBuffersPerShaderStage < 8) {
    return emptyReport({ ...base, reason: 'probe-failed' });
  }
  return emptyReport({ ...base, supported: true });
}

export function probeNedoCapability(): Promise<NedoCapability> {
  if (cached) return Promise.resolve(cached);
  if (!inflight) {
    inflight = runProbe()
      .then((cap) => {
        cached = cap;
        inflight = null;
        return cap;
      })
      .catch(() => {
        const cap = emptyReport({ reason: 'probe-failed' });
        cached = cap;
        inflight = null;
        return cap;
      });
  }
  return inflight;
}

export function getCachedNedoCapability(): NedoCapability | null {
  return cached;
}

export function clearNedoCapabilityCache(): void {
  cached = null;
  inflight = null;
}

export function describeNedoUnsupportedReason(reason: string | undefined): string {
  switch (reason) {
    case 'no-navigator-gpu':
      return 'WebGPU is not available in this browser';
    case 'no-adapter':
      return 'No WebGPU adapter was found';
    case 'software-adapter':
      return 'WebGPU is using a software adapter (NeDO requires a hardware GPU)';
    case 'probe-failed':
      return 'WebGPU adapter probing failed or the adapter lacks required limits';
    default:
      return reason ? `WebGPU unavailable (${reason})` : 'WebGPU unavailable';
  }
}
