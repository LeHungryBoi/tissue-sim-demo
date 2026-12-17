/*
 * Purpose: Watches a NeDO World/GPUDevice for fatal conditions (NaN, device loss, contact
 *          overflow, runaway speed/inverted tets) and polls throttled diagnostics.
 * Inputs: World, GPUDevice, thresholds, trip/diagnostics callbacks.
 * Outputs: NedoFatTrip callbacks and latest NedoFatDiagnostics snapshot.
 * To change fat-cage stepping/readback, edit nedoFatBackend.ts; this module only monitors.
 */
import type { World } from 'nedo-web-sim';

export type NedoFatTripKind =
  | 'nan'
  | 'device-lost'
  | 'max-speed'
  | 'inverted-tets'
  | 'contact-overflow';

export interface NedoFatTrip {
  kind: NedoFatTripKind;
  message: string;
  value?: number;
}

export interface NedoFatDiagnostics {
  nanDetected: boolean;
  invertedTetCount: number;
  maxSpeed: number;
  activeVtPairs: number;
  activeEePairs: number;
}

export interface NedoFatMonitorOptions {
  diagnosticsIntervalMs: number;
  maxSpeedLimit: number;
  invertedTetLimit?: number;
  getTetCount: () => number;
  isDisposed: () => boolean;
  onTrip: (trip: NedoFatTrip) => void;
  onDiagnostics?: (diag: NedoFatDiagnostics) => void;
}

export class NedoFatMonitor {
  private readonly world: World;
  private readonly options: NedoFatMonitorOptions;
  private lastPollMs = 0;
  private inFlight = false;
  private monitorDisposed = false;
  private diagnostics: NedoFatDiagnostics = {
    nanDetected: false,
    invertedTetCount: 0,
    maxSpeed: 0,
    activeVtPairs: 0,
    activeEePairs: 0,
  };

  constructor(world: World, device: GPUDevice, options: NedoFatMonitorOptions) {
    this.world = world;
    this.options = options;
    world.on('nanDetected', (ev) => {
      this.trip('nan', `NeDO reported non-finite values at step ${ev.stepCount}`);
    });
    world.on('deviceLost', (ev) => {
      this.trip('device-lost', `WebGPU device lost (${ev.reason}): ${ev.message}`);
    });
    world.on('contactOverflow', (ev) => {
      this.trip('contact-overflow', `Contact buffer overflow (vt=${ev.vtOverflow}, ee=${ev.eeOverflow})`);
    });
    void device.lost.then((info) => {
      if (!this.monitorDisposed && !this.options.isDisposed()) {
        this.trip('device-lost', `WebGPU device lost (${info.reason}): ${info.message}`);
      }
    });
  }

  getLatest(): NedoFatDiagnostics {
    return { ...this.diagnostics };
  }

  poll(): void {
    if (this.monitorDisposed || this.options.isDisposed() || this.inFlight) return;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (now - this.lastPollMs < this.options.diagnosticsIntervalMs) return;
    this.lastPollMs = now;
    this.inFlight = true;
    this.world
      .readDiagnostics()
      .then((d) => {
        this.inFlight = false;
        if (this.monitorDisposed || this.options.isDisposed()) return;
        this.diagnostics = {
          nanDetected: d.nanDetected,
          invertedTetCount: d.invertedTetCount,
          maxSpeed: d.maxSpeed,
          activeVtPairs: d.activeVtPairs,
          activeEePairs: d.activeEePairs,
        };
        this.options.onDiagnostics?.({ ...this.diagnostics });
        if (d.nanDetected) {
          this.trip('nan', 'NeDO diagnostics reported NaN');
        } else if (d.maxSpeed > this.options.maxSpeedLimit) {
          this.trip('max-speed', `NeDO max vertex speed ${d.maxSpeed.toFixed(1)} m/s exceeded limit`, d.maxSpeed);
        } else {
          const limit =
            this.options.invertedTetLimit ?? Math.max(16, Math.round(this.options.getTetCount() * 0.015));
          if (d.invertedTetCount > limit) {
            this.trip(
              'inverted-tets',
              `NeDO inverted tet count ${d.invertedTetCount} exceeded limit ${limit}`,
              d.invertedTetCount,
            );
          }
        }
      })
      .catch(() => {
        this.inFlight = false;
      });
  }

  dispose(): void {
    this.monitorDisposed = true;
  }

  private trip(kind: NedoFatTripKind, message: string, value?: number): void {
    if (this.monitorDisposed || this.options.isDisposed()) return;
    this.options.onTrip({ kind, message, value });
  }
}
