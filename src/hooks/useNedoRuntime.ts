/*
 * Purpose: Own the NeDO world lifecycle behind the optional `nedo` fat-solver mode.
 * Inputs: the user's persisted FatSolverMode selection.
 * Outputs: NedoUiStatus for the dock/bridge plus a retry callback.
 * P0 scope: create/dispose the world and report status; it never writes back to the skin.
 */
import { useCallback, useEffect, useMemo, useState } from 'react';
import type { FatSolverMode, NedoUiStatus } from '../anatomy';
import {
  clearNedoCapabilityCache,
  getCachedNedoCapability,
  loadNedoCore,
  probeNedoCapability,
  type NedoCapability,
} from '../scene';

/** Fixed step matching the XPBD solver cadence; 2 substeps caps the frame budget. */
const NEDO_WORLD_OPTIONS = {
  fixedDt: 1 / 120,
  maxSubsteps: 2,
  solverIterations: 3,
  preloadPipelines: ['tet' as const],
};

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function describeError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export interface NedoRuntimeHandle {
  status: NedoUiStatus;
  retry: () => void;
}

export function useNedoRuntime(solver: FatSolverMode): NedoRuntimeHandle {
  const [capability, setCapability] = useState<NedoCapability | null>(() => getCachedNedoCapability());
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ createMs?: number; error?: string }>({});

  useEffect(() => {
    let cancelled = false;
    probeNedoCapability().then((next) => {
      if (!cancelled) setCapability(next);
    });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  useEffect(() => {
    if (solver !== 'nedo' || !capability?.supported) return;
    let cancelled = false;
    let world: { dispose: () => void } | null = null;
    setResult({});
    void (async () => {
      try {
        const core = await loadNedoCore();
        if (cancelled) return;
        const started = nowMs();
        const created = await core.createWorld(NEDO_WORLD_OPTIONS);
        if (cancelled) {
          created.dispose();
          return;
        }
        world = created;
        setResult({ createMs: nowMs() - started });
      } catch (err) {
        if (!cancelled) setResult({ error: describeError(err) });
      }
    })();
    return () => {
      cancelled = true;
      world?.dispose();
    };
  }, [solver, capability?.supported, attempt]);

  // Retry clears a failed probe; a successful probe stays cached so retry only rebuilds the world.
  const retry = useCallback(() => {
    if (getCachedNedoCapability()?.supported === false) clearNedoCapabilityCache();
    setResult({});
    setAttempt((n) => n + 1);
  }, []);

  const status = useMemo<NedoUiStatus>(() => {
    const supported = capability?.supported ?? false;
    const reason = capability?.reason;
    if (solver !== 'nedo') return { mode: 'off', supported, reason };
    if (!supported) return { mode: 'off', supported, reason };
    if (result.error) return { mode: 'off', supported, reason, lastError: result.error };
    return { mode: 'shadow', supported, reason, createMs: result.createMs };
  }, [solver, capability, result]);

  return { status, retry };
}
