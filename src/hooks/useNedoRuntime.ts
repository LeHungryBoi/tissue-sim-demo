/*
 * Purpose: Own the NeDO bridge lifecycle behind the optional `nedo` fat-solver mode.
 * Inputs: the user's persisted FatSolverMode selection.
 * Outputs: NedoUiStatus + retry + the bridge/guard handles the viewport step consumes (P1-5).
 * P1-5: once the viewport reports NeDO frames, status flips to `active`; a guard trip
 * drops it back to `shadow` and the XPBD branch resumes on the next frame.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { NEDO_SOLVER_ENABLED, type FatSolverMode, type NedoUiStatus } from '../anatomy';
import {
  clearNedoCapabilityCache,
  createNedoViewportBridge,
  getCachedNedoCapability,
  NedoBudgetGuard,
  probeNedoCapability,
  type NedoCapability,
  type NedoViewportBridge,
} from '../scene';

/** Fixed step matching the XPBD solver cadence; 2 substeps covers a clamped 1/60s frame. */
const NEDO_WORLD_OPTIONS = {
  fixedDt: 1 / 120,
  maxSubsteps: 2,
  solverIterations: 2,
  preload: ['tet' as const],
};

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function describeError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

interface NedoRuntimeResult {
  createMs?: number;
  /** World creation failed → NeDO is off (the user's selection is untouched). */
  error?: string;
  /** Protection tripped → NeDO drops to shadow, banner shown. */
  trip?: string;
}

export interface NedoRuntimeHandle {
  status: NedoUiStatus;
  retry: () => void;
  /** Bridge for the viewport step (P1-5); null while NeDO is off/creating/failed. */
  backend: NedoViewportBridge | null;
  /** Budget/trip state machine; the viewport step reports frame cost here. */
  guard: NedoBudgetGuard;
  /** Report one rendered NeDO frame cost (ms), optionally with the latest async diagnostics. */
  reportFrame: (
    frameMs: number,
    diagnostics?: {
      nanDetected?: boolean;
      maxSpeed?: number;
      invertedTetCount?: number;
      readbackReady?: boolean;
      maxDispM?: number;
    },
  ) => void;
  /** Report async diagnostics (NaN / max speed). */
  reportDiagnostics: (diagnostics: { nanDetected?: boolean; maxSpeed?: number }) => void;
}

interface NedoMetrics {
  lastStepMs?: number;
  readbackReady?: boolean;
  maxDispM?: number;
  nanDetected?: boolean;
  invertedTetCount?: number;
  maxSpeed?: number;
}

export function useNedoRuntime(solver: FatSolverMode): NedoRuntimeHandle {
  const [capability, setCapability] = useState<NedoCapability | null>(() => getCachedNedoCapability());
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<NedoRuntimeResult>({});
  const [backend, setBackend] = useState<NedoViewportBridge | null>(null);
  const [active, setActive] = useState(false);
  const [metrics, setMetrics] = useState<NedoMetrics>({});
  const metricsRef = useRef<NedoMetrics>({});
  const lastPublishRef = useRef(0);
  const guardRef = useRef<NedoBudgetGuard | null>(null);
  if (guardRef.current === null) {
    // Absolute vertex speed includes the running gait itself (root + limb swing can reach
    // ~8–12 m/s); numerical instability shows up in the hundreds. Keep the guard above
    // legitimate gait speed so it only trips on real blow-ups / NaN.
    guardRef.current = new NedoBudgetGuard({ maxSpeedLimit: 25 });
  }
  const guard = guardRef.current;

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
    if (!NEDO_SOLVER_ENABLED || solver !== 'nedo' || !capability?.supported) {
      setBackend(null);
      setActive(false);
      metricsRef.current = {};
      setMetrics({});
      return;
    }
    let cancelled = false;
    let bridge: NedoViewportBridge | null = null;
    let unsubscribe: (() => void) | null = null;
    setResult({});
    setActive(false);
    metricsRef.current = {};
    setMetrics({});
    lastPublishRef.current = 0;
    void (async () => {
      try {
        const created = await createNedoViewportBridge(NEDO_WORLD_OPTIONS);
        if (cancelled) {
          created.dispose();
          return;
        }
        bridge = created;
        setBackend(created);
        setResult({ createMs: created.createMs });
        unsubscribe = created.onTrip((trip) => {
          guard.reportTrip(trip.kind, describeTrip(trip));
          setActive(false);
          setResult((prev) => ({ ...prev, trip: describeTrip(trip) }));
        });
      } catch (err) {
        if (!cancelled) setResult({ error: describeError(err) });
      }
    })();
    return () => {
      cancelled = true;
      if (unsubscribe) unsubscribe();
      if (bridge) {
        // The viewport may still be inside advance()/scheduleReadback() for the
        // current frame. Let that frame retire before tearing down the Dawn
        // instance; disposing inline raises "external Instance reference" errors.
        const retiring = bridge;
        setTimeout(() => retiring.dispose(), 250);
      }
    };
  }, [solver, capability?.supported, attempt]);

  // Retry clears a failed probe; a successful probe stays cached so retry only rebuilds the world.
  const retry = useCallback(() => {
    if (getCachedNedoCapability()?.supported === false) clearNedoCapabilityCache();
    guard.reset();
    setActive(false);
    metricsRef.current = {};
    setMetrics({});
    lastPublishRef.current = 0;
    setResult({});
    setAttempt((n) => n + 1);
  }, [guard]);

  const consumeGuardTrip = useCallback(() => {
    const trip = guard.consumeTrip();
    if (trip) {
      setActive(false);
      setResult((prev) => ({ ...prev, trip: trip.detail }));
    }
  }, [guard]);

  const publishMetrics = useCallback((force: boolean) => {
    const now = nowMs();
    if (!force && now - lastPublishRef.current < 250) return;
    lastPublishRef.current = now;
    setMetrics({ ...metricsRef.current });
  }, []);

  const reportFrame = useCallback(
    (
      frameMs: number,
      diagnostics?: {
        nanDetected?: boolean;
        maxSpeed?: number;
        invertedTetCount?: number;
        readbackReady?: boolean;
        maxDispM?: number;
      },
    ) => {
      guard.reportFrame(frameMs);
      if (diagnostics) guard.reportDiagnostics(diagnostics);
      metricsRef.current.lastStepMs = frameMs;
      if (diagnostics) {
        metricsRef.current.readbackReady = diagnostics.readbackReady;
        metricsRef.current.maxDispM = diagnostics.maxDispM;
        metricsRef.current.nanDetected = diagnostics.nanDetected;
        metricsRef.current.invertedTetCount = diagnostics.invertedTetCount;
        metricsRef.current.maxSpeed = diagnostics.maxSpeed;
      }
      // Idempotent after the first frame; avoids a React render per frame.
      setActive(true);
      publishMetrics(false);
      // A trip on this frame must win over the activation above.
      consumeGuardTrip();
    },
    [guard, consumeGuardTrip, publishMetrics],
  );

  const reportDiagnostics = useCallback(
    (diagnostics: { nanDetected?: boolean; maxSpeed?: number }) => {
      guard.reportDiagnostics(diagnostics);
      metricsRef.current.nanDetected = diagnostics.nanDetected;
      metricsRef.current.maxSpeed = diagnostics.maxSpeed;
      consumeGuardTrip();
    },
    [guard, consumeGuardTrip],
  );

  const status = useMemo<NedoUiStatus>(() => {
    const supported = capability?.supported ?? false;
    const reason = capability?.reason;
    const avgFrameMs = guard.snapshot().avgFrameMs ?? undefined;
    const diag: NedoMetrics = metrics;
    if (solver !== 'nedo') return { mode: 'off', supported, reason };
    if (!NEDO_SOLVER_ENABLED) return { mode: 'off', supported, reason: 'disabled-unstable' };
    if (!supported) return { mode: 'off', supported, reason };
    if (result.error) return { mode: 'off', supported, reason, lastError: result.error };
    // 保护触发只降为 shadow（世界仍在，皮肤仍由 XPBD 驱动），不改用户选择。
    if (result.trip) {
      return {
        mode: 'shadow',
        supported,
        reason,
        lastError: result.trip,
        createMs: result.createMs,
        avgFrameMs,
        ...diag,
      };
    }
    if (active) {
      return { mode: 'active', supported, reason, createMs: result.createMs, avgFrameMs, ...diag };
    }
    return { mode: 'shadow', supported, reason, createMs: result.createMs, avgFrameMs, ...diag };
  }, [solver, capability, result, active, guard, metrics]);

  return { status, retry, backend, guard, reportFrame, reportDiagnostics };
}

function describeTrip(trip: { kind: string; reason?: string; message?: string }): string {
  if (trip.kind === 'device-lost') return `WebGPU 设备丢失：${trip.message ?? trip.reason ?? ''}`.trim();
  if (trip.kind === 'nan') return 'NeDO 求解出现 NaN';
  if (trip.kind === 'contact-overflow') return 'NeDO 接触缓冲溢出';
  return 'NeDO 已降级为 shadow';
}
