/*
 * Purpose: Blender-style viewport camera controls (pan, orbit, zoom, touch nav).
 * Inputs: PerspectiveCamera, DOM element, camera presets, edit mode.
 * Outputs: Updated camera transform and control event wiring; no scene meshes.
 * To change the runner camera behaviour, edit RunnerViewportControls.ts; not this file.
 */
import * as THREE from 'three';
import type { CameraPreset } from '../anatomy/types';
import type { OrbitPivotResolver } from './orbitPivot';
import { TouchNavigationTracker } from './touchNavigation';

const PIVOT_CLICK_MAX_DISTANCE_PX = 5;
const PIVOT_CLICK_MAX_DURATION_MS = 500;

/**
 * 3D Viewport Navigation Controller:
 * - Middle Mouse Drag: Pan
 * - Right Mouse Drag / Shift + Middle Mouse / Space + Left Drag: Orbit
 * - Shift + Right Mouse Click: Set orbit pivot to the model point under cursor (body center on empty space)
 * - Ctrl + Middle Mouse Drag / Scroll Wheel: Zoom (disabled in Paint mode so wheel adjusts brush depth)
 * - Emergency Touchscreen Nav: 1-finger drag = Orbit, 2-finger drag = Pan, Pinch (with dead zone) = Zoom
 */
export class BlenderViewportControls {
  public camera: THREE.PerspectiveCamera;
  public domElement: HTMLElement;
  public target = new THREE.Vector3(0, 0.64, 0);
  public minDistance = 0.25;
  public maxDistance = 5.5;
  public wheelZoomEnabled = true;
  public orbitPivotResolver: OrbitPivotResolver | null = null;
  public onOrbitPivotSet?: (point: THREE.Vector3) => void;
  public onTouchTap?: (clientX: number, clientY: number) => void;

  private spherical = new THREE.Spherical(3.02, Math.PI * 0.45, 0.42);
  private targetGoal: THREE.Vector3 | null = null;
  private sphericalGoal: THREE.Spherical | null = null;

  private navMode: 'none' | 'orbit' | 'pan' | 'dolly' | 'pivotClick' = 'none';
  private lastX = 0;
  private lastY = 0;
  private spaceHeld = false;
  private pivotClick: { pointerId: number; startX: number; startY: number; startTime: number } | null =
    null;
  private onChange: () => void;
  private touchNav = new TouchNavigationTracker();

  // Pre-allocated scratch vectors (zero GC in loop)
  private readonly _offset = new THREE.Vector3();
  private readonly _panRight = new THREE.Vector3();
  private readonly _panUp = new THREE.Vector3();
  private readonly _panDelta = new THREE.Vector3();

  constructor(
    camera: THREE.PerspectiveCamera,
    domElement: HTMLElement,
    onChange: () => void,
  ) {
    this.camera = camera;
    this.domElement = domElement;
    this.onChange = onChange;

    this.applyCameraImmediate();
    this.bind();
  }

  public isNavigating(): boolean {
    return this.navMode !== 'none' || this.touchNav.activeTouchCount > 0;
  }

  public hasActiveTransition(): boolean {
    return this.targetGoal !== null || this.sphericalGoal !== null;
  }

  public shiftTargetGoal(deltaX: number, deltaZ: number): void {
    if (!this.targetGoal) return;
    this.targetGoal.x += deltaX;
    this.targetGoal.z += deltaZ;
  }

  public setPreset(preset: CameraPreset): void {
    const goalTarget = new THREE.Vector3(0, 0.64, 0);
    let goalSpherical: THREE.Spherical;
    switch (preset) {
      case 'front':
        goalSpherical = new THREE.Spherical(2.92, Math.PI * 0.47, 0.0);
        break;
      case 'right':
        goalSpherical = new THREE.Spherical(2.92, Math.PI * 0.47, Math.PI * 0.5);
        break;
      case 'top':
        goalSpherical = new THREE.Spherical(2.65, 0.14, 0.0);
        break;
      case 'threeQuarter':
      default:
        goalSpherical = new THREE.Spherical(3.02, Math.PI * 0.45, 0.42);
        break;
    }
    this.targetGoal = goalTarget;
    this.sphericalGoal = goalSpherical;
    this.onChange();
  }

  public setAzimuth(thetaRadians: number): void {
    this.cancelGoals();
    this.spherical.theta = THREE.MathUtils.euclideanModulo(thetaRadians, Math.PI * 2);
    this.applyCameraImmediate();
    this.onChange();
  }

  public setView(
    target: [number, number, number],
    radius: number,
    phiRadians: number,
    thetaRadians: number,
  ): void {
    this.cancelGoals();
    this.target.set(target[0], target[1], target[2]);
    this.spherical.set(radius, phiRadians, thetaRadians);
    this.applyCameraImmediate();
    this.onChange();
  }

  public stepZoom(direction: -1 | 1): void {
    this.cancelGoals();
    const factor = direction < 0 ? 0.88 : 1.13;
    this.spherical.radius = THREE.MathUtils.clamp(
      this.spherical.radius * factor,
      this.minDistance,
      this.maxDistance,
    );
    this.applyCameraImmediate();
    this.onChange();
  }

  public update(deltaSec: number): boolean {
    if (!this.targetGoal && !this.sphericalGoal) return false;
    const dt = Math.min(deltaSec, 0.1);
    let moving = false;

    if (this.targetGoal) {
      this.target.x = THREE.MathUtils.damp(this.target.x, this.targetGoal.x, 10, dt);
      this.target.y = THREE.MathUtils.damp(this.target.y, this.targetGoal.y, 10, dt);
      this.target.z = THREE.MathUtils.damp(this.target.z, this.targetGoal.z, 10, dt);
      if (this.target.distanceToSquared(this.targetGoal) < 1e-5) {
        this.target.copy(this.targetGoal);
        this.targetGoal = null;
      } else {
        moving = true;
      }
    }

    if (this.sphericalGoal) {
      this.spherical.radius = THREE.MathUtils.damp(
        this.spherical.radius,
        this.sphericalGoal.radius,
        10,
        dt,
      );
      this.spherical.phi = THREE.MathUtils.damp(
        this.spherical.phi,
        this.sphericalGoal.phi,
        10,
        dt,
      );
      let diff = this.sphericalGoal.theta - this.spherical.theta;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      this.spherical.theta = this.spherical.theta + diff * (1 - Math.exp(-10 * dt));

      if (
        Math.abs(this.spherical.radius - this.sphericalGoal.radius) < 0.002 &&
        Math.abs(this.spherical.phi - this.sphericalGoal.phi) < 0.002 &&
        Math.abs(diff) < 0.002
      ) {
        this.spherical.copy(this.sphericalGoal);
        this.sphericalGoal = null;
      } else {
        moving = true;
      }
    }

    this.applyCameraImmediate();
    return moving;
  }

  private cancelGoals(): void {
    this.targetGoal = null;
    this.sphericalGoal = null;
  }

  private applyCameraImmediate(): void {
    this.spherical.phi = THREE.MathUtils.clamp(this.spherical.phi, 0.08, Math.PI - 0.08);
    this.spherical.radius = THREE.MathUtils.clamp(
      this.spherical.radius,
      this.minDistance,
      this.maxDistance,
    );
    this._offset.setFromSpherical(this.spherical);
    this.camera.position.copy(this.target).add(this._offset);
    this.camera.lookAt(this.target);
  }

  private applyOrbitDelta(dx: number, dy: number): void {
    const h = Math.max(300, this.domElement.clientHeight);
    const rotateSpeed = (Math.PI * 2) / h;
    this.spherical.theta -= dx * rotateSpeed * 0.9;
    this.spherical.phi -= dy * rotateSpeed * 0.9;
    this.applyCameraImmediate();
    this.onChange();
  }

  private applyPanDelta(dx: number, dy: number): void {
    const h = Math.max(300, this.domElement.clientHeight);
    const dist = this.spherical.radius;
    const panScale = (2 * dist * Math.tan((this.camera.fov * Math.PI) / 360)) / h;
    this.camera.updateMatrix();
    this._panRight.setFromMatrixColumn(this.camera.matrix, 0);
    this._panUp.setFromMatrixColumn(this.camera.matrix, 1);
    this._panDelta
      .copy(this._panRight)
      .multiplyScalar(-dx * panScale)
      .addScaledVector(this._panUp, dy * panScale);
    this.target.add(this._panDelta);
    this.applyCameraImmediate();
    this.onChange();
  }

  private applyPinchZoomDelta(pinchDeltaPx: number): void {
    if (pinchDeltaPx === 0) return;
    const h = Math.max(300, this.domElement.clientHeight);
    const zoomFactor = Math.exp((-pinchDeltaPx / h) * 3.2);
    this.spherical.radius = THREE.MathUtils.clamp(
      this.spherical.radius * zoomFactor,
      this.minDistance,
      this.maxDistance,
    );
    this.applyCameraImmediate();
    this.onChange();
  }

  private setOrbitPivotAt(clientX: number, clientY: number): void {
    const pivot = this.orbitPivotResolver?.(clientX, clientY);
    if (!pivot) return;

    this.cancelGoals();
    // Re-center the orbit around the new pivot without moving or rotating the camera.
    this.target.copy(pivot.point);
    this._offset.copy(this.camera.position).sub(this.target);
    if (this._offset.lengthSq() > 1e-10) {
      this.spherical.setFromVector3(this._offset);
    }
    this.onOrbitPivotSet?.(pivot.point.clone());
    this.onChange();
  }

  private onPointerDown = (e: PointerEvent): void => {
    if (e.pointerType === 'touch') {
      e.preventDefault();
      this.cancelGoals();
      this.touchNav.pointerDown(e.pointerId, e.clientX, e.clientY);
      try {
        this.domElement.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture unsupported
      }
      return;
    }

    const isMiddle = e.button === 1;
    const isRight = e.button === 2;
    const isSpaceLeft = e.button === 0 && this.spaceHeld;

    if (!isMiddle && !isRight && !isSpaceLeft) return;

    e.preventDefault();
    this.cancelGoals();
    this.lastX = e.clientX;
    this.lastY = e.clientY;
    this.pivotClick = null;

    if (isRight && e.shiftKey) {
      this.navMode = 'pivotClick';
      this.pivotClick = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        startTime: performance.now(),
      };
    } else if (isMiddle && e.ctrlKey) {
      this.navMode = 'dolly';
    } else if (isMiddle && !e.shiftKey) {
      this.navMode = 'pan';
    } else if ((isSpaceLeft || isRight) && e.shiftKey) {
      this.navMode = 'pan';
    } else {
      this.navMode = 'orbit';
    }

    try {
      this.domElement.setPointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture unsupported
    }
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (e.pointerType === 'touch') {
      const update = this.touchNav.pointerMove(e.pointerId, e.clientX, e.clientY);
      if (update.orbitDeltaX !== 0 || update.orbitDeltaY !== 0) {
        this.applyOrbitDelta(update.orbitDeltaX, update.orbitDeltaY);
      }
      if (update.panDeltaX !== 0 || update.panDeltaY !== 0) {
        this.applyPanDelta(update.panDeltaX, update.panDeltaY);
      }
      if (update.pinchActive && update.pinchZoomDeltaPx !== 0) {
        this.applyPinchZoomDelta(update.pinchZoomDeltaPx);
      }
      return;
    }

    if (this.navMode === 'none') return;
    if (this.navMode === 'pivotClick' && this.pivotClick) {
      const moved = Math.hypot(
        e.clientX - this.pivotClick.startX,
        e.clientY - this.pivotClick.startY,
      );
      if (moved < PIVOT_CLICK_MAX_DISTANCE_PX) return;
      // Too far for a click: treat as the existing Shift+Right pan drag and never set a pivot.
      this.pivotClick = null;
      this.navMode = 'pan';
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      return;
    }
    const dx = e.clientX - this.lastX;
    const dy = e.clientY - this.lastY;
    this.lastX = e.clientX;
    this.lastY = e.clientY;

    if (this.navMode === 'orbit') {
      this.applyOrbitDelta(dx, dy);
    } else if (this.navMode === 'pan') {
      this.applyPanDelta(dx, dy);
    } else if (this.navMode === 'dolly') {
      const zoomFactor = Math.exp(dy * 0.008);
      this.spherical.radius = THREE.MathUtils.clamp(
        this.spherical.radius * zoomFactor,
        this.minDistance,
        this.maxDistance,
      );
      this.applyCameraImmediate();
      this.onChange();
    }
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (e.pointerType === 'touch') {
      const update = this.touchNav.pointerUp(e.pointerId, e.clientX, e.clientY);
      try {
        this.domElement.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore
      }
      if (update.tap && this.onTouchTap) {
        this.onTouchTap(update.tap.x, update.tap.y);
      }
      return;
    }

    if (this.navMode === 'none') return;
    if (this.navMode === 'pivotClick' && this.pivotClick) {
      const pending = this.pivotClick;
      const moved = Math.hypot(e.clientX - pending.startX, e.clientY - pending.startY);
      const elapsed = performance.now() - pending.startTime;
      if (
        e.pointerId === pending.pointerId &&
        moved < PIVOT_CLICK_MAX_DISTANCE_PX &&
        elapsed <= PIVOT_CLICK_MAX_DURATION_MS &&
        e.shiftKey
      ) {
        this.setOrbitPivotAt(e.clientX, e.clientY);
      }
    }
    this.pivotClick = null;
    this.navMode = 'none';
    try {
      this.domElement.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  };

  private onPointerCancel = (e: PointerEvent): void => {
    if (e.pointerType === 'touch') {
      this.touchNav.pointerCancel(e.pointerId);
      try {
        this.domElement.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore
      }
      return;
    }
    this.pivotClick = null;
    this.navMode = 'none';
  };

  private onWheel = (e: WheelEvent): void => {
    if (!this.wheelZoomEnabled) return;
    e.preventDefault();
    this.cancelGoals();
    const step = Math.sign(e.deltaY);
    if (step !== 0) {
      const factor = step > 0 ? 1.09 : 0.917;
      this.spherical.radius = THREE.MathUtils.clamp(
        this.spherical.radius * factor,
        this.minDistance,
        this.maxDistance,
      );
      this.applyCameraImmediate();
      this.onChange();
    }
  };

  private onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.code === 'Space') this.spaceHeld = true;
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    if (e.code === 'Space') this.spaceHeld = false;
  };

  private bind(): void {
    this.domElement.style.touchAction = 'none';
    this.domElement.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    window.addEventListener('pointercancel', this.onPointerCancel);
    this.domElement.addEventListener('wheel', this.onWheel, { passive: false });
    this.domElement.addEventListener('contextmenu', this.onContextMenu);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
  }

  public dispose(): void {
    this.touchNav.reset();
    this.domElement.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    window.removeEventListener('pointercancel', this.onPointerCancel);
    this.domElement.removeEventListener('wheel', this.onWheel);
    this.domElement.removeEventListener('contextmenu', this.onContextMenu);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
  }
}
