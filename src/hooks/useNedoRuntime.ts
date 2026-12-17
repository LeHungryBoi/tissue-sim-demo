/*
 * Purpose: Owns the optional NeDO WebGPU fat-cage backend lifecycle behind the `nedo` solver mode.
 * Inputs: The user's persisted FatSolverMode selection.
 * Outputs: NedoUiStatus for UI/telemetry, the live backend for the viewport, and retry().
 * To change the GPU world/readback mechanics, edit scene/nedoFatBackend.ts; this hook only orchestrates.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { type FatSolverMode, type NedoUiStatus } from '../anatomy';
import {
  createNedoFatBackend,
  describeNedoUnsupportedReason,
  loadNedoCore,
  probeNedoCapability,
  type NedoCapability,
  type NedoFatBackend,
  type NedoFatDiagnostics,
  type NedoFatTrip,
} from '../scene';
import type { NedoFrameTelemetry } from '../components/viewportTypes';

interface LifecycleState {
  mode: 'idle' | 'starting' | 'active' | 'fallback';
  lastError?: string;
  createMs?: number;
  precision?: 'fp32' | 'f16';
}

interface TelemetryState {
  avgFrameMs?: number;
  lastStepMs?: number;
  substeps?: number;
  readbackReady?: boolean;
  maxDispM?: number;
  cageVertices?: number;
  cageTets?: number;
  pinnedVertices?: number;
}

interface DiagnosticsState {
  nanDetected?: boolean;
  invertedTetCount?: number;
  maxSpeed?: number;
}

export interface NedoRuntimeHandle {
  status: NedoUiStatus;
  backend: NedoFatBackend | null;
  reportFrame: (metrics: NedoFrameTelemetry) => void;
  retry: () => void;
}

function errorText(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

export function useNedoRuntime(solver: FatSolverMode): NedoRuntimeHandle {
  const [capability, setCapability] = useState<NedoCapability | null>(null);
  const [backend, setBackend] = useState<NedoFatBackend | null>(null);
  const [lifecycle, setLifecycle] = useState<LifecycleState>({ mode: 'idle' });
  const [telemetry, setTelemetry] = useState<TelemetryState>({});
  const [diagnostics, setDiagnostics] = useState<DiagnosticsState>({});
  const [attempt, setAttempt] = useState(0);

  const backendRef = useRef<NedoFatBackend | null>(null);
  const framesRef = useRef({ count: 0, sumMs: 0, lastMs: 0, substeps: 0, readback: false, maxDisp: 0 });

  useEffect(() => {
    let cancelled = false;
    probeNedoCapability().then((cap) => {
      if (!cancelled) setCapability(cap);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    if (backendRef.current) {
      backendRef.current.dispose();
      backendRef.current = null;
    }
    setBackend(null);
    framesRef.current = { count: 0, sumMs: 0, lastMs: 0, substeps: 0, readback: false, maxDisp: 0 };
    setTelemetry({});
    setDiagnostics({});

    if (solver !== 'nedo' || !capability?.supported) {
      setLifecycle({ mode: 'idle' });
      return;
    }

    setLifecycle({ mode: 'starting' });
    let local: NedoFatBackend | null = null;

    const fail = (trip: NedoFatTrip) => {
      if (cancelled) return;
      setLifecycle((prev) => ({ ...prev, mode: 'fallback', lastError: trip.message }));
      setDiagnostics((prev) => ({
        ...prev,
        nanDetected: trip.kind === 'nan' ? true : prev.nanDetected,
      }));
      const dead = local;
      queueMicrotask(() => {
        if (!dead || backendRef.current !== dead) return;
        backendRef.current = null;
        setBackend(null);
        dead.dispose();
      });
    };

    (async () => {
      try {
        const core = await loadNedoCore();
        if (cancelled) return;
        const devOverrides =
          import.meta.env.DEV && typeof window !== 'undefined'
            ? ((window as unknown as { __nedoOverrides?: Record<string, unknown> }).__nedoOverrides ?? {})
            : {};
        const created = await createNedoFatBackend(core, {
          ...devOverrides,
          onTrip: fail,
          onDiagnostics: (diag: NedoFatDiagnostics) => {
            if (cancelled) return;
            setDiagnostics({
              nanDetected: diag.nanDetected,
              invertedTetCount: diag.invertedTetCount,
              maxSpeed: diag.maxSpeed,
            });
          },
        });
        if (cancelled) {
          created.dispose();
          return;
        }
        local = created;
        backendRef.current = created;
        setBackend(created);
        setLifecycle({
          mode: 'active',
          createMs: created.createMs,
          precision: created.precision,
        });
      } catch (err) {
        if (!cancelled) {
          setLifecycle({ mode: 'fallback', lastError: errorText(err) });
        }
      }
    })();

    return () => {
      cancelled = true;
      const dead = local;
      if (dead) {
        if (backendRef.current === dead) backendRef.current = null;
        dead.dispose();
      }
    };
  }, [solver, capability, attempt]);

  // Throttle UI telemetry updates (per-frame reportFrame only touches refs).
  useEffect(() => {
    if (solver !== 'nedo' || !backend) return;
    const id = window.setInterval(() => {
      const acc = framesRef.current;
      const b = backendRef.current;
      if (acc.count > 0) {
        const avg = acc.sumMs / acc.count;
        acc.count = 0;
        acc.sumMs = 0;
        const info = b?.getInfo();
        setTelemetry((prev) => ({
          avgFrameMs: prev.avgFrameMs !== undefined ? prev.avgFrameMs * 0.6 + avg * 0.4 : avg,
          lastStepMs: acc.lastMs,
          substeps: acc.substeps,
          readbackReady: acc.readback,
          maxDispM: acc.maxDisp,
          cageVertices: info?.vertexCount,
          cageTets: info?.tetCount,
          pinnedVertices: info?.pinCount,
        }));
      }
    }, 250);
    return () => window.clearInterval(id);
  }, [solver, backend]);

  const reportFrame = useCallback((metrics: NedoFrameTelemetry) => {
    const acc = framesRef.current;
    acc.count++;
    acc.sumMs += metrics.cpuMs;
    acc.lastMs = metrics.cpuMs;
    acc.substeps = metrics.substeps;
    acc.readback = metrics.readbackReady;
    acc.maxDisp = metrics.maxDispM;
  }, []);

  const retry = useCallback(() => {
    setLifecycle({ mode: 'starting', lastError: undefined });
    setAttempt((a) => a + 1);
  }, []);

  const status = useMemo<NedoUiStatus>(() => {
    const supported = capability?.supported ?? false;
    const base: NedoUiStatus = {
      mode: 'off',
      supported,
      reason: capability?.reason,
      adapterLabel: capability?.adapterLabel,
    };
    if (solver !== 'nedo') return base;
    if (!capability) {
      return { ...base, mode: 'starting' };
    }
    if (!capability.supported) {
      return {
        ...base,
        mode: 'fallback',
        lastError: describeNedoUnsupportedReason(capability.reason),
      };
    }
    if (lifecycle.mode === 'fallback') {
      return {
        ...base,
        mode: 'fallback',
        lastError: lifecycle.lastError ?? 'NeDO runtime failed',
        createMs: lifecycle.createMs,
        precision: lifecycle.precision,
        ...telemetry,
        ...diagnostics,
      };
    }
    return {
      ...base,
      mode: backend && lifecycle.mode === 'active' ? 'active' : 'starting',
      createMs: lifecycle.createMs,
      precision: lifecycle.precision ?? backend?.precision,
      ...telemetry,
      ...diagnostics,
    };
  }, [solver, capability, lifecycle, backend, telemetry, diagnostics]);

  return { status, backend, reportFrame, retry };
}
