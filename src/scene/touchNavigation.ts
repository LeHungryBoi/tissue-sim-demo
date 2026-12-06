/*
 * Purpose: Converts touch events into orbit/pan/pinch gestures with a dead zone.
 * Inputs: Pointer/touch points, TouchNavigationOptions.
 * Outputs: TouchNavUpdate deltas (orbit, pan, pinch) plus tap detection.
 * To change how camera deltas are applied, edit blenderControls.ts; not this file.
 */
export interface TouchPoint {
  x: number;
  y: number;
}

export interface TouchNavUpdate {
  orbitDeltaX: number;
  orbitDeltaY: number;
  panDeltaX: number;
  panDeltaY: number;
  /** Positive = fingers spread apart (zoom in); Negative = fingers pinched together (zoom out). */
  pinchZoomDeltaPx: number;
  pinchActive: boolean;
  gesture: 'none' | 'orbit' | 'two-finger';
  tap?: TouchPoint;
}

export interface TouchNavigationOptions {
  /** Minimum absolute finger-distance change (px) before pinch zoom unlocks. */
  minPinchDeadZonePx?: number;
  /** Proportional dead zone relative to initial 2-finger span (e.g., 0.08 = 8%). */
  relativePinchDeadZone?: number;
  /** Maximum cumulative movement (px) for a 1-finger touch to count as a tap. */
  tapSlopPx?: number;
}

const EMPTY_UPDATE: TouchNavUpdate = {
  orbitDeltaX: 0,
  orbitDeltaY: 0,
  panDeltaX: 0,
  panDeltaY: 0,
  pinchZoomDeltaPx: 0,
  pinchActive: false,
  gesture: 'none',
};

/**
 * Pure multi-touch camera navigation state machine:
 * - 1-finger drag: orbit (rotate)
 * - 2-finger drag: pan
 * - 2-finger pinch in/out: zoom with hysteresis dead zone to prevent misfires while panning
 * - 2->1 finger release guard: ignores remaining 1-finger movement until all fingers lift
 */
export class TouchNavigationTracker {
  private readonly minDeadZonePx: number;
  private readonly relativeDeadZone: number;
  private readonly tapSlopPx: number;

  private touches = new Map<number, TouchPoint>();
  private lastSingle: TouchPoint | null = null;
  private singleTotalMoved = 0;
  private wasMultiTouch = false;
  private waitForAllTouchesUp = false;

  private lastMid: TouchPoint | null = null;
  private lastDist = 0;
  private anchorDist = 0;
  private pinchUnlocked = false;

  constructor(options: TouchNavigationOptions = {}) {
    this.minDeadZonePx = options.minPinchDeadZonePx ?? 18;
    this.relativeDeadZone = options.relativePinchDeadZone ?? 0.08;
    this.tapSlopPx = options.tapSlopPx ?? 8;
  }

  public get activeTouchCount(): number {
    return this.touches.size;
  }

  public isNavigating(): boolean {
    if (this.touches.size >= 2) return true;
    if (this.touches.size === 1) {
      return this.wasMultiTouch || this.singleTotalMoved > this.tapSlopPx;
    }
    return false;
  }

  public isPinchUnlocked(): boolean {
    return this.pinchUnlocked;
  }

  public reset(): void {
    this.touches.clear();
    this.lastSingle = null;
    this.singleTotalMoved = 0;
    this.wasMultiTouch = false;
    this.waitForAllTouchesUp = false;
    this.lastMid = null;
    this.lastDist = 0;
    this.anchorDist = 0;
    this.pinchUnlocked = false;
  }

  public pointerDown(pointerId: number, x: number, y: number): TouchNavUpdate {
    this.touches.set(pointerId, { x, y });

    if (this.touches.size === 1) {
      this.lastSingle = { x, y };
      this.singleTotalMoved = 0;
      this.wasMultiTouch = false;
      this.waitForAllTouchesUp = false;
      this.lastMid = null;
      this.pinchUnlocked = false;
      return { ...EMPTY_UPDATE, gesture: 'orbit' };
    }

    if (this.touches.size >= 2) {
      this.wasMultiTouch = true;
      this.waitForAllTouchesUp = true;
      this.lastSingle = null;
      const { mid, dist } = this.computeTwoFingerMetrics();
      this.lastMid = mid;
      this.lastDist = dist;
      this.anchorDist = dist;
      this.pinchUnlocked = false;
      return { ...EMPTY_UPDATE, gesture: 'two-finger' };
    }

    return EMPTY_UPDATE;
  }

  public pointerMove(pointerId: number, x: number, y: number): TouchNavUpdate {
    const prev = this.touches.get(pointerId);
    if (!prev) return EMPTY_UPDATE;
    this.touches.set(pointerId, { x, y });

    if (this.touches.size >= 2) {
      const { mid, dist } = this.computeTwoFingerMetrics();
      const prevMid = this.lastMid ?? mid;
      const panDeltaX = mid.x - prevMid.x;
      const panDeltaY = mid.y - prevMid.y;

      let pinchZoomDeltaPx = 0;
      const deadZonePx = Math.max(this.minDeadZonePx, this.anchorDist * this.relativeDeadZone);

      if (!this.pinchUnlocked) {
        const diffFromAnchor = dist - this.anchorDist;
        if (Math.abs(diffFromAnchor) >= deadZonePx) {
          this.pinchUnlocked = true;
          const thresholdDist = this.anchorDist + Math.sign(diffFromAnchor) * deadZonePx;
          pinchZoomDeltaPx = dist - thresholdDist;
        }
      } else {
        pinchZoomDeltaPx = dist - this.lastDist;
      }

      this.lastMid = mid;
      this.lastDist = dist;

      return {
        orbitDeltaX: 0,
        orbitDeltaY: 0,
        panDeltaX,
        panDeltaY,
        pinchZoomDeltaPx,
        pinchActive: this.pinchUnlocked,
        gesture: 'two-finger',
      };
    }

    if (this.touches.size === 1) {
      if (this.waitForAllTouchesUp) {
        this.lastSingle = { x, y };
        return EMPTY_UPDATE;
      }
      const ref = this.lastSingle ?? prev;
      const dx = x - ref.x;
      const dy = y - ref.y;
      this.singleTotalMoved += Math.hypot(dx, dy);
      this.lastSingle = { x, y };
      return {
        orbitDeltaX: dx,
        orbitDeltaY: dy,
        panDeltaX: 0,
        panDeltaY: 0,
        pinchZoomDeltaPx: 0,
        pinchActive: false,
        gesture: 'orbit',
      };
    }

    return EMPTY_UPDATE;
  }

  public pointerUp(pointerId: number, x: number, y: number): TouchNavUpdate {
    const hadTouch = this.touches.has(pointerId);
    if (!hadTouch) return EMPTY_UPDATE;

    const wasSingleTap =
      this.touches.size === 1 &&
      !this.wasMultiTouch &&
      !this.waitForAllTouchesUp &&
      this.singleTotalMoved <= this.tapSlopPx;

    this.touches.delete(pointerId);

    if (this.touches.size === 0) {
      const tap = wasSingleTap ? { x, y } : undefined;
      this.reset();
      return tap ? { ...EMPTY_UPDATE, tap } : EMPTY_UPDATE;
    }

    if (this.touches.size === 1) {
      // Keep remaining single touch suppressed until all fingers lift after a 2-finger gesture
      const remaining = this.touches.values().next().value as TouchPoint;
      this.lastSingle = { ...remaining };
      this.lastMid = null;
      this.pinchUnlocked = false;
      return EMPTY_UPDATE;
    }

    // >= 2 fingers still down: re-anchor cleanly on first two remaining pointers
    const { mid, dist } = this.computeTwoFingerMetrics();
    this.lastMid = mid;
    this.lastDist = dist;
    this.anchorDist = dist;
    this.pinchUnlocked = false;
    return { ...EMPTY_UPDATE, gesture: 'two-finger' };
  }

  public pointerCancel(pointerId: number): TouchNavUpdate {
    if (!this.touches.has(pointerId)) return EMPTY_UPDATE;
    this.touches.delete(pointerId);
    if (this.touches.size === 0) {
      this.reset();
      return EMPTY_UPDATE;
    }
    if (this.touches.size === 1) {
      const remaining = this.touches.values().next().value as TouchPoint;
      this.lastSingle = { ...remaining };
      this.lastMid = null;
      this.pinchUnlocked = false;
      return EMPTY_UPDATE;
    }
    const { mid, dist } = this.computeTwoFingerMetrics();
    this.lastMid = mid;
    this.lastDist = dist;
    this.anchorDist = dist;
    this.pinchUnlocked = false;
    return { ...EMPTY_UPDATE, gesture: 'two-finger' };
  }

  private computeTwoFingerMetrics(): { mid: TouchPoint; dist: number } {
    const it = this.touches.values();
    const p0 = it.next().value as TouchPoint;
    const p1 = it.next().value as TouchPoint;
    return {
      mid: { x: (p0.x + p1.x) * 0.5, y: (p0.y + p1.y) * 0.5 },
      dist: Math.hypot(p1.x - p0.x, p1.y - p0.y),
    };
  }
}
