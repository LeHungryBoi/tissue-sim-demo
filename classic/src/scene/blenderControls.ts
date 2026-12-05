import * as THREE from 'three';
import type { CameraPreset } from '../anatomy/types';

/**
 * 3D Viewport Navigation Controller:
 * - Middle Mouse Drag: Pan
 * - Right Mouse Drag / Shift + Middle Mouse / Space + Left Drag: Orbit
 * - Ctrl + Middle Mouse Drag / Scroll Wheel: Zoom (disabled in Paint mode so wheel adjusts brush depth)
 */
export class BlenderViewportControls {
  public camera: THREE.PerspectiveCamera;
  public domElement: HTMLElement;
  public target = new THREE.Vector3(0, 0.7, 0);
  public minDistance = 0.45;
  public maxDistance = 5.5;
  public wheelZoomEnabled = true;

  private spherical = new THREE.Spherical(2.85, Math.PI * 0.45, 0.42);
  private targetGoal: THREE.Vector3 | null = null;
  private sphericalGoal: THREE.Spherical | null = null;

  private navMode: 'none' | 'orbit' | 'pan' | 'dolly' = 'none';
  private lastX = 0;
  private lastY = 0;
  private spaceHeld = false;
  private onChange: () => void;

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
    return this.navMode !== 'none';
  }

  public hasActiveTransition(): boolean {
    return this.targetGoal !== null || this.sphericalGoal !== null;
  }

  public setPreset(preset: CameraPreset): void {
    const goalTarget = new THREE.Vector3(0, 0.7, 0);
    let goalSpherical: THREE.Spherical;
    switch (preset) {
      case 'front':
        goalSpherical = new THREE.Spherical(2.75, Math.PI * 0.47, 0.0);
        break;
      case 'right':
        goalSpherical = new THREE.Spherical(2.75, Math.PI * 0.47, Math.PI * 0.5);
        break;
      case 'top':
        goalSpherical = new THREE.Spherical(2.55, 0.14, 0.0);
        break;
      case 'threeQuarter':
      default:
        goalSpherical = new THREE.Spherical(2.85, Math.PI * 0.45, 0.42);
        break;
    }
    this.targetGoal = goalTarget;
    this.sphericalGoal = goalSpherical;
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
      // Shortest angular path for theta
      let diff = this.sphericalGoal.theta - this.spherical.theta;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      const nextTheta = this.spherical.theta + diff * (1 - Math.exp(-10 * dt));
      this.spherical.theta = nextTheta;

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

  private onPointerDown = (e: PointerEvent): void => {
    const isMiddle = e.button === 1;
    const isRight = e.button === 2;
    const isSpaceLeft = e.button === 0 && this.spaceHeld;

    if (!isMiddle && !isRight && !isSpaceLeft) return;

    e.preventDefault();
    this.cancelGoals();
    this.lastX = e.clientX;
    this.lastY = e.clientY;

    if (isMiddle && e.ctrlKey) {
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
    if (this.navMode === 'none') return;
    const dx = e.clientX - this.lastX;
    const dy = e.clientY - this.lastY;
    this.lastX = e.clientX;
    this.lastY = e.clientY;

    const h = Math.max(300, this.domElement.clientHeight);

    if (this.navMode === 'orbit') {
      const rotateSpeed = (Math.PI * 2) / h;
      this.spherical.theta -= dx * rotateSpeed * 0.9;
      this.spherical.phi -= dy * rotateSpeed * 0.9;
      this.applyCameraImmediate();
      this.onChange();
    } else if (this.navMode === 'pan') {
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
    if (this.navMode === 'none') return;
    this.navMode = 'none';
    try {
      this.domElement.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  };

  private onWheel = (e: WheelEvent): void => {
    // Allow Ctrl+Wheel to zoom camera even when wheelZoomEnabled is false (Paint mode)
    if (!this.wheelZoomEnabled && !e.ctrlKey) return;
    // Wait: if wheelZoomEnabled is false, Paint mode handles Ctrl+Wheel or other modifiers!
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
    this.domElement.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    this.domElement.addEventListener('wheel', this.onWheel, { passive: false });
    this.domElement.addEventListener('contextmenu', this.onContextMenu);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
  }

  public dispose(): void {
    this.domElement.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    this.domElement.removeEventListener('wheel', this.onWheel);
    this.domElement.removeEventListener('contextmenu', this.onContextMenu);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
  }
}
