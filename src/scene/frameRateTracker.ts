/*
 * Purpose: Zero-GC FPS tracking over fixed windows with throttled callbacks.
 * Inputs: Frame timestamps (ms) and FrameRateTrackerOptions.
 * Outputs: Smoothed FPS value and change notifications for the HUD.
 * To change the render loop that reports frames, edit viewportFrameStep.ts; not this file.
 */
export interface FrameRateTrackerOptions {
  /** Sampling window duration in milliseconds. Defaults to 500ms. */
  windowMs?: number;
  /** Inactivity threshold in milliseconds after which FPS drops to 0. Defaults to 800ms. */
  idleTimeoutMs?: number;
}

/**
 * Lightweight, zero-GC framerate tracking utility that smooths instantaneous
 * render deltas across fixed time windows and throttles notification callbacks
 * to avoid triggering high-frequency React rerenders.
 */
export class FrameRateTracker {
  private lastFrameTime = 0;
  private intervalStartTime = 0;
  private framesInInterval = 0;
  private currentFps: number | null = null;
  private lastReportedFps: number | null = null;
  private lastReportTime = 0;
  private readonly windowMs: number;
  private readonly idleTimeoutMs: number;

  constructor(options?: FrameRateTrackerOptions) {
    this.windowMs = options?.windowMs ?? 500;
    this.idleTimeoutMs = options?.idleTimeoutMs ?? 800;
  }

  /**
   * Records a rendered frame timestamp and updates the smoothed FPS if the
   * window interval has elapsed.
   */
  public recordFrame(now = performance.now()): number | null {
    if (this.lastFrameTime === 0) {
      this.lastFrameTime = now;
      this.intervalStartTime = now;
      this.framesInInterval = 0;
      return this.currentFps;
    }

    this.lastFrameTime = now;
    this.framesInInterval++;

    const elapsed = now - this.intervalStartTime;
    if (elapsed >= this.windowMs - 0.001) {
      this.currentFps = Math.max(0, Math.round((this.framesInInterval * 1000) / Math.max(1, elapsed)));
      this.intervalStartTime = now;
      this.framesInInterval = 0;
    }

    return this.currentFps;
  }

  /**
   * Checks whether the animation/render loop has been idle beyond the idle timeout.
   * If idle, forces FPS to 0.
   */
  public checkIdle(now = performance.now()): boolean {
    if (this.lastFrameTime === 0) return true;
    if (now - this.lastFrameTime >= this.idleTimeoutMs) {
      if (this.currentFps !== 0) {
        this.currentFps = 0;
        this.framesInInterval = 0;
        this.intervalStartTime = now;
      }
      return true;
    }
    return false;
  }

  /**
   * Returns current measured FPS, factoring in idle detection.
   */
  public getFps(now = performance.now()): number | null {
    this.checkIdle(now);
    return this.currentFps;
  }

  /**
   * Determines whether an external listener should be notified based on a minimum
   * notification interval (to throttle React rerenders) and change detection.
   */
  public shouldNotify(now = performance.now(), minIntervalMs = 400): boolean {
    this.checkIdle(now);
    if (now - this.lastReportTime >= minIntervalMs) {
      if (this.currentFps !== this.lastReportedFps) {
        return true;
      }
    }
    return false;
  }

  /**
   * Acknowledges that the latest FPS has been reported.
   */
  public markNotified(now = performance.now()): void {
    this.lastReportedFps = this.currentFps;
    this.lastReportTime = now;
  }

  /**
   * Resets all internal counters.
   */
  public reset(): void {
    this.lastFrameTime = 0;
    this.intervalStartTime = 0;
    this.framesInInterval = 0;
    this.currentFps = null;
    this.lastReportedFps = null;
    this.lastReportTime = 0;
  }
}
