/*
 * Purpose: Lazy entry point for the NeDO WebGPU runtime (dynamic import keeps `nedo-web-sim`
 *          and its bundled weights out of the first-load bundle).
 * Inputs: None.
 * Outputs: Cached core module namespace and first-load timing.
 * To change capability gating, edit nedoCapability.ts; this module only loads code.
 */

export type NedoCoreModule = typeof import('nedo-web-sim');

export interface NedoLoadTimings {
  coreMs?: number;
}

let corePromise: Promise<NedoCoreModule> | null = null;
const timings: NedoLoadTimings = {};

export function loadNedoCore(): Promise<NedoCoreModule> {
  if (!corePromise) {
    const t0 = performance.now();
    corePromise = import('nedo-web-sim').then(
      (mod) => {
        timings.coreMs = performance.now() - t0;
        return mod;
      },
      (err) => {
        corePromise = null;
        throw err;
      },
    );
  }
  return corePromise;
}

export function getNedoLoadTimings(): NedoLoadTimings {
  return { ...timings };
}
