/*
 * Purpose: Lazy entry points for the NeDO WebGPU runtime (core + pretrained weights).
 * Inputs: dynamic import() calls only.
 * Outputs: memoized module handles plus first-call timing for diagnostics.
 * Kept separate from nedoCapability.ts so probing never downloads the 8.6 MB bundle.
 */

export type NedoCoreModule = typeof import('nedo-web-sim');
export type NedoWeightsModule = typeof import('nedo-web-sim/weights');

export interface NedoLoadTimings {
  coreMs: number | null;
  weightsMs: number | null;
}

let corePromise: Promise<NedoCoreModule> | null = null;
let weightsPromise: Promise<NedoWeightsModule> | null = null;
let coreMs: number | null = null;
let weightsMs: number | null = null;

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/** Load the NeDO core module (world, descriptors, validation). Cached after first call. */
export function loadNedoCore(): Promise<NedoCoreModule> {
  if (!corePromise) {
    const started = nowMs();
    corePromise = import('nedo-web-sim')
      .then((mod) => {
        coreMs = nowMs() - started;
        return mod;
      })
      .catch((err: unknown) => {
        corePromise = null;
        throw err;
      });
  }
  return corePromise;
}

/** Load the weights module. Cached after first call. */
export function loadNedoWeightsModule(): Promise<NedoWeightsModule> {
  if (!weightsPromise) {
    const started = nowMs();
    weightsPromise = import('nedo-web-sim/weights')
      .then((mod) => {
        weightsMs = nowMs() - started;
        return mod;
      })
      .catch((err: unknown) => {
        weightsPromise = null;
        throw err;
      });
  }
  return weightsPromise;
}

/** Load and validate the default deformable checkpoint (fp32 unless the device supports f16). */
export async function loadNedoWeights(kind: 'fp32' | 'fp16' = 'fp32'): Promise<unknown> {
  const mod = await loadNedoWeightsModule();
  return mod.loadDefaultWeights(kind);
}

export function getNedoLoadTimings(): NedoLoadTimings {
  return { coreMs, weightsMs };
}
