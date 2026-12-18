/*
 * Purpose: Owns the offscreen NeDO WebGPU World for the fat tet cage: body setup, pins/springs,
 *          stepping, non-blocking position readback, diagnostics and stability trips.
 * Inputs: Loaded nedo-web-sim core module, FatTetCage, per-frame cage anchor targets and frame dt.
 * Outputs: Cage-relative displacements (for CPU skin/fat write-back), timing and diagnostics callbacks.
 * To change cage topology or mapping, edit anatomy/fatTetCage.ts; this module only talks to NeDO.
 */
import type { BodyReadbackStream, SoftBody, SpringHandle, World } from 'nedo-web-sim';
import type { FatTetCage } from '../anatomy/fatTetCage';
import {
  computeNedoTetherOmega,
  DEFAULT_NEDO_PHYSICS,
  normalizeNedoPhysics,
  type NedoPhysicsField,
} from '../anatomy/nedoPhysics';
import type { NedoPhysicsSettings } from '../anatomy/types';
import type { NedoCoreModule } from './nedoLoader';
import {
  NedoFatMonitor,
  type NedoFatDiagnostics,
  type NedoFatTrip,
  type NedoFatTripKind,
} from './nedoFatMonitor';
import { NedoFatSnapshot, orientTetrahedraForPose } from './nedoFatSnapshot';

export type { NedoFatDiagnostics, NedoFatTrip, NedoFatTripKind } from './nedoFatMonitor';

export interface NedoFatBackendOptions {
  precision?: 'fp32' | 'f16' | 'auto';
  fixedDt?: number;
  maxSubsteps?: number;
  solverIterations?: number;
  density?: number;
  youngModulus?: number;
  poissonRatio?: number;
  dampingRate?: number;
  strainDamping?: number;
  /** Anchor spring angular frequency (rad/s) for unpinned cage vertices. */
  springOmega?: number;
  /** Anchor spring damping ratio (dimensionless). */
  springZeta?: number;
  /** Accel-equivalent force cap on anchor springs (m/s^2). */
  springAccelLimit?: number;
  /** Per-vertex clamp on cage displacement relative to its anchor snapshot (m). */
  maxDisplacementM?: number;
  maxSpeedLimit?: number;
  invertedTetLimit?: number;
  diagnosticsIntervalMs?: number;
  onTrip?: (trip: NedoFatTrip) => void;
  onDiagnostics?: (diag: NedoFatDiagnostics) => void;
}

export interface NedoFatFrameResult {
  substeps: number;
  appliedReadback: boolean;
  maxCageDispM: number;
  cpuMs: number;
  reinitialized: boolean;
}

export interface NedoFatBackendInfo {
  precision: 'fp32' | 'f16';
  vertexCount: number;
  tetCount: number;
  pinCount: number;
  springCount: number;
  fixedDt: number;
  solverIterations: number;
  createMs: number;
  rebuildCount: number;
  /** Effective live-tunable material/spring parameters currently applied to the body. */
  physics: NedoPhysicsSettings;
  /** Effective per-vertex anchor-spring frequency range (rad/s) of the current cage. */
  tetherOmegaRange: { min: number; max: number; mean: number };
}

const EMPTY_DISPLACEMENT = new Float32Array(0);

const DEFAULTS = {
  precision: 'auto' as const,
  fixedDt: 1 / 180,
  maxSubsteps: 3,
  solverIterations: 4,
  density: 1000,
  strainDamping: 0.002,
  springAccelLimit: 1200,
  maxSpeedLimit: 60,
  diagnosticsIntervalMs: 1000,
};

const PHYSICS_FIELDS: NedoPhysicsField[] = [
  'stiffnessKPa',
  'dampingRate',
  'poissonRatio',
  'tetherOmega',
  'tetherZeta',
  'maxDisplacementM',
];

function samePhysics(a: NedoPhysicsSettings, b: NedoPhysicsSettings): boolean {
  for (const field of PHYSICS_FIELDS) {
    if (a[field] !== b[field]) return false;
  }
  return true;
}

/** Seeds live physics from constructor options; explicit dev overrides stay locked against UI updates. */
function seedPhysics(options: NedoFatBackendOptions): {
  physics: NedoPhysicsSettings;
  locked: Record<NedoPhysicsField, boolean>;
} {
  const locked = {
    stiffnessKPa: options.youngModulus !== undefined,
    dampingRate: options.dampingRate !== undefined,
    poissonRatio: options.poissonRatio !== undefined,
    tetherOmega: options.springOmega !== undefined,
    tetherZeta: options.springZeta !== undefined,
    maxDisplacementM: options.maxDisplacementM !== undefined,
  };
  const raw: NedoPhysicsSettings = {
    stiffnessKPa:
      options.youngModulus !== undefined
        ? options.youngModulus / 1000
        : DEFAULT_NEDO_PHYSICS.stiffnessKPa,
    dampingRate: options.dampingRate ?? DEFAULT_NEDO_PHYSICS.dampingRate,
    poissonRatio: options.poissonRatio ?? DEFAULT_NEDO_PHYSICS.poissonRatio,
    tetherOmega: options.springOmega ?? DEFAULT_NEDO_PHYSICS.tetherOmega,
    tetherZeta: options.springZeta ?? DEFAULT_NEDO_PHYSICS.tetherZeta,
    maxDisplacementM: options.maxDisplacementM ?? DEFAULT_NEDO_PHYSICS.maxDisplacementM,
  };
  // Clamp UI-derived defaults, but keep explicit dev overrides verbatim for verification.
  const clamped = normalizeNedoPhysics(raw);
  for (const field of PHYSICS_FIELDS) {
    if (locked[field]) clamped[field] = raw[field];
  }
  return { physics: clamped, locked };
}

export class NedoFatBackend {
  readonly device: GPUDevice;
  readonly precision: 'fp32' | 'f16';
  readonly fixedDt: number;
  readonly solverIterations: number;
  readonly createMs: number;

  private readonly options: NedoFatBackendOptions;
  private readonly world: World;
  private readonly monitor: NedoFatMonitor;

  private physics: NedoPhysicsSettings;
  private readonly lockedPhysics: Record<NedoPhysicsField, boolean>;
  /** Per-cage-vertex effective anchor-spring frequency (rad/s, depth-adaptive). */
  private vertexOmega = new Float32Array(0);
  private omegaRange = { min: 0, max: 0, mean: 0 };

  private cage: FatTetCage | null = null;
  private body: SoftBody | null = null;
  private stream: BodyReadbackStream | null = null;
  private springHandles: SpringHandle[] = [];
  private springVertices: Uint32Array = new Uint32Array(0);
  private springTargets: Float32Array = new Float32Array(0);
  private pinTargets: Float32Array = new Float32Array(0);

  private snapshot: NedoFatSnapshot | null = null;
  private awaitingSnapshot = false;

  private disposed = false;
  private tripped = false;
  private rebuildCount = 0;
  private lastStepMs = 0;

  private constructor(
    world: World,
    device: GPUDevice,
    options: NedoFatBackendOptions,
    createMs: number,
  ) {
    this.world = world;
    this.device = device;
    this.options = options;
    this.precision = world.precision;
    this.fixedDt = world.fixedDt;
    this.solverIterations = options.solverIterations ?? DEFAULTS.solverIterations;
    this.createMs = createMs;
    const seeded = seedPhysics(options);
    this.physics = seeded.physics;
    this.lockedPhysics = seeded.locked;
    this.monitor = new NedoFatMonitor(world, device, {
      diagnosticsIntervalMs: options.diagnosticsIntervalMs ?? DEFAULTS.diagnosticsIntervalMs,
      maxSpeedLimit: options.maxSpeedLimit ?? DEFAULTS.maxSpeedLimit,
      invertedTetLimit: options.invertedTetLimit,
      getTetCount: () => this.cage?.tetCount ?? 0,
      isDisposed: () => this.disposed,
      onTrip: (trip) => this.reportTrip(trip.kind, trip.message, trip.value),
      onDiagnostics: options.onDiagnostics,
    });
  }

  static async create(
    core: NedoCoreModule,
    options: NedoFatBackendOptions = {},
  ): Promise<NedoFatBackend> {
    const t0 = performance.now();
    const nav = typeof navigator !== 'undefined' ? navigator : undefined;
    const gpu = nav?.gpu;
    if (!gpu) throw new Error('navigator.gpu is unavailable');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU GPUAdapter could be acquired');
    const wantF16 = (options.precision ?? DEFAULTS.precision) !== 'fp32';
    const requiredFeatures: GPUFeatureName[] = [];
    if (wantF16 && adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
    const device = await adapter.requestDevice({ requiredFeatures });

    try {
      const world = await core.createWorld({
        device,
        precision: options.precision ?? DEFAULTS.precision,
        gravity: [0, 0, 0],
        fixedDt: options.fixedDt ?? DEFAULTS.fixedDt,
        maxSubsteps: options.maxSubsteps ?? DEFAULTS.maxSubsteps,
        overloadPolicy: 'drop',
        solverIterations: options.solverIterations ?? DEFAULTS.solverIterations,
        initialization: 'adaptive',
        kinematicInterpolation: true,
        contact: {
          dat: true,
          datGamma: 0.85,
          selfContact: false,
          refreshMode: 'substep',
          tetInversionGuard: true,
          tetMinJacobian: 0.05,
        },
        sleeping: { enabled: false },
        preloadPipelines: ['tet'],
      });
      return new NedoFatBackend(world, device, options, performance.now() - t0);
    } catch (err) {
      device.destroy();
      throw err;
    }
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  get isTripped(): boolean {
    return this.tripped;
  }

  get currentCage(): FatTetCage | null {
    return this.cage;
  }

  get hasPendingReadback(): boolean {
    return this.awaitingSnapshot;
  }

  getCageDisplacement(): Float32Array {
    return this.snapshot?.getDisplacement() ?? EMPTY_DISPLACEMENT;
  }

  getDiagnostics(): NedoFatDiagnostics {
    return this.monitor.getLatest();
  }

  getInfo(): NedoFatBackendInfo {
    return {
      precision: this.precision,
      vertexCount: this.cage?.vertexCount ?? 0,
      tetCount: this.cage?.tetCount ?? 0,
      pinCount: this.cage?.pinVertices.length ?? 0,
      springCount: this.springHandles.length,
      fixedDt: this.fixedDt,
      solverIterations: this.solverIterations,
      createMs: this.createMs,
      rebuildCount: this.rebuildCount,
      physics: { ...this.physics },
      tetherOmegaRange: { ...this.omegaRange },
    };
  }

  getPhysics(): NedoPhysicsSettings {
    return { ...this.physics };
  }

  /**
   * Applies user tuning live: material fields go straight to `SoftBody.setMaterial` (NeDO
   * re-uploads tet material buffers on the next step) and spring fields are re-scaled per
   * vertex via `SpringHandle` setters. Never rebuilds the World or the tet body.
   */
  setPhysics(next: NedoPhysicsSettings): void {
    if (this.disposed) return;
    const normalized = normalizeNedoPhysics(next);
    for (const field of PHYSICS_FIELDS) {
      if (this.lockedPhysics[field]) normalized[field] = this.physics[field];
    }
    if (samePhysics(normalized, this.physics)) return;
    const prev = this.physics;
    this.physics = normalized;
    if (this.body) {
      const patch: {
        youngModulus?: number;
        poissonRatio?: number;
        dampingRate?: number;
      } = {};
      if (normalized.stiffnessKPa !== prev.stiffnessKPa) {
        patch.youngModulus = normalized.stiffnessKPa * 1000;
      }
      if (normalized.poissonRatio !== prev.poissonRatio) {
        patch.poissonRatio = normalized.poissonRatio;
      }
      if (normalized.dampingRate !== prev.dampingRate) {
        patch.dampingRate = normalized.dampingRate;
      }
      if (Object.keys(patch).length > 0) this.body.setMaterial(patch);
    }
    if (
      this.cage &&
      normalized.tetherOmega !== prev.tetherOmega
    ) {
      this.recomputeVertexOmega(this.cage);
    }
    if (
      this.springHandles.length > 0 &&
      (normalized.tetherOmega !== prev.tetherOmega || normalized.tetherZeta !== prev.tetherZeta)
    ) {
      this.applySpringTuning(this.springHandles, this.springVertices);
    }
  }

  /** Recomputes per-vertex tether frequencies from the current base tetherOmega and cage depth fields. */
  private recomputeVertexOmega(cage: FatTetCage): void {
    const n = cage.vertexCount;
    if (this.vertexOmega.length !== n) this.vertexOmega = new Float32Array(n);
    const base = this.physics.tetherOmega;
    const meanDepthT = cage.meanDepthT;
    const depth = cage.vertexDepthT;
    let min = Infinity;
    let max = 0;
    let sum = 0;
    for (let c = 0; c < n; c++) {
      const w = computeNedoTetherOmega(base, meanDepthT, depth.length === n ? depth[c] : meanDepthT);
      this.vertexOmega[c] = w;
      if (w < min) min = w;
      if (w > max) max = w;
      sum += w;
    }
    this.omegaRange = n > 0 ? { min, max, mean: sum / n } : { min: 0, max: 0, mean: 0 };
  }

  private applySpringTuning(handles: SpringHandle[], vertices: Uint32Array | number[]): void {
    const cage = this.cage;
    if (!cage || handles.length === 0) return;
    const density = this.options.density ?? DEFAULTS.density;
    const zeta = this.physics.tetherZeta;
    const accelLimit = this.options.springAccelLimit ?? DEFAULTS.springAccelLimit;
    for (let i = 0; i < handles.length; i++) {
      const c = vertices[i];
      const omega = this.vertexOmega[c] ?? this.physics.tetherOmega;
      const mass = Math.max(1e-5, cage.vertexVolumes[c] * density);
      const handle = handles[i];
      handle.setStiffness(mass * omega * omega);
      handle.setDamping(2 * zeta * mass * omega);
      handle.setMaxForce(mass * accelLimit);
    }
  }

  /** Builds or rebuilds the soft body for `cage`, resting it at the supplied current anchors. */
  configureBody(cage: FatTetCage, initialAnchors: Float32Array): void {
    if (this.disposed) throw new Error('NeDO fat backend is disposed');
    if (cage.vertexCount === 0 || cage.tetCount === 0) {
      throw new Error('Fat tet cage has no tetrahedra to simulate');
    }
    this.rebuildCount++;
    this.releaseBody();
    const M = cage.vertexCount;
    this.cage = cage;
    this.snapshot = new NedoFatSnapshot(cage);
    this.awaitingSnapshot = false;
    this.recomputeVertexOmega(cage);

    const density = this.options.density ?? DEFAULTS.density;
    const physics = this.physics;
    const material = {
      density,
      youngModulus: physics.stiffnessKPa * 1000,
      poissonRatio: physics.poissonRatio,
      friction: 0.5,
      clothFriction: 0.5,
      lameShift: true,
      dampingRate: physics.dampingRate,
      strainDamping: this.options.strainDamping ?? DEFAULTS.strainDamping,
    };

    const restFromPose = new Float32Array(initialAnchors.subarray(0, M * 3));
    const poseTets = orientTetrahedraForPose(cage, restFromPose);
    let body: SoftBody;
    try {
      body = this.world.addSoftBody({
        positions: restFromPose,
        tetrahedra: poseTets,
        initialPositions: restFromPose,
        material,
        pinnedVertices: cage.pinVertices,
        selfContact: false,
        solverGroup: 0,
        renderExport: false,
        label: 'fat-tet-cage',
      });
    } catch {
      // Extreme poses can fold a tet in the current pose; fall back to the bind cage rest shape.
      body = this.world.addSoftBody({
        positions: cage.positions,
        tetrahedra: cage.tetrahedra,
        initialPositions: restFromPose,
        material,
        pinnedVertices: cage.pinVertices,
        selfContact: false,
        solverGroup: 0,
        renderExport: false,
        label: 'fat-tet-cage',
      });
    }
    this.body = body;
    this.pinTargets = new Float32Array(cage.pinVertices.length * 3);

    // Soft anchor springs tether unpinned vertices to the moving skeleton-muscle-fat frame.
    // Each vertex uses its depth-adaptive frequency (thin limb fat tight, thick chest fat loose).
    const zeta = physics.tetherZeta;
    const accelLimit = this.options.springAccelLimit ?? DEFAULTS.springAccelLimit;
    const pinned = new Uint8Array(M);
    for (let i = 0; i < cage.pinVertices.length; i++) pinned[cage.pinVertices[i]] = 1;
    const springVerts: number[] = [];
    const springHandles: SpringHandle[] = [];
    for (let c = 0; c < M; c++) {
      const omega = this.vertexOmega[c] ?? physics.tetherOmega;
      if (pinned[c] || omega <= 0) continue;
      const mass = Math.max(1e-5, cage.vertexVolumes[c] * density);
      const stiffness = mass * omega * omega;
      const damping = 2 * zeta * mass * omega;
      const maxForce = mass * accelLimit;
      const o = c * 3;
      springHandles.push(
        this.world.addSpring({
          body,
          vertexIndex: c,
          target: [initialAnchors[o], initialAnchors[o + 1], initialAnchors[o + 2]],
          stiffness,
          damping,
          maxForce,
        }),
      );
      springVerts.push(c);
    }
    this.springVertices = new Uint32Array(springVerts);
    this.springHandles = springHandles;
    this.springTargets = new Float32Array(springVerts.length * 3);

    this.stream = body.createReadbackStream({ ringSize: 3 });
  }

  private releaseBody(): void {
    if (this.stream) {
      this.stream.dispose();
      this.stream = null;
    }
    if (this.body) {
      this.world.removeBody(this.body);
      this.body = null;
    }
    this.springHandles = [];
    this.springVertices = new Uint32Array(0);
    this.springTargets = new Float32Array(0);
    this.snapshot = null;
    this.awaitingSnapshot = false;
  }

  private reportTrip(kind: NedoFatTripKind, message: string, value?: number): void {
    if (this.disposed || this.tripped) return;
    this.tripped = true;
    this.options.onTrip?.({ kind, message, value });
  }

  step(
    cageAnchors: Float32Array,
    frameDt: number,
    boneSkinMatrices?: Float32Array | null,
  ): NedoFatFrameResult {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (
      this.disposed ||
      this.tripped ||
      !this.body ||
      !this.stream ||
      !this.cage ||
      !this.snapshot ||
      this.cage.vertexCount === 0
    ) {
      return {
        substeps: 0,
        appliedReadback: false,
        maxCageDispM: this.maxCageDisp(),
        cpuMs: this.lastStepMs,
        reinitialized: false,
      };
    }
    const snapshot = this.snapshot;
    const M = this.cage.vertexCount;
    if (cageAnchors.length < M * 3) return { substeps: 0, appliedReadback: false, maxCageDispM: this.maxCageDisp(), cpuMs: 0, reinitialized: false };

    let appliedReadback = false;
    if (this.awaitingSnapshot) {
      if (this.stream.consumeLatest(snapshot.readbackPositions)) {
        appliedReadback = snapshot.applyReadback(
          this.physics.maxDisplacementM,
          boneSkinMatrices,
        );
        if (!appliedReadback) {
          this.reportTrip('nan', 'NeDO position readback contained non-finite values');
        }
        this.awaitingSnapshot = false;
      } else if (!this.stream.inFlight) {
        this.awaitingSnapshot = false;
      }
    }
    if (this.tripped) {
      return { substeps: 0, appliedReadback: false, maxCageDispM: this.maxCageDisp(), cpuMs: 0, reinitialized: false };
    }

    if (!this.body || !this.stream || !this.cage) {
      return { substeps: 0, appliedReadback: false, maxCageDispM: 0, cpuMs: this.lastStepMs, reinitialized: false };
    }

    // Push current anchor targets into pins and springs.
    const pins = this.cage.pinVertices;
    for (let i = 0; i < pins.length; i++) {
      const c = pins[i] * 3;
      this.pinTargets[i * 3] = cageAnchors[c];
      this.pinTargets[i * 3 + 1] = cageAnchors[c + 1];
      this.pinTargets[i * 3 + 2] = cageAnchors[c + 2];
    }
    if (pins.length > 0) this.body.setPinTargets(pins, this.pinTargets);
    if (this.springHandles.length > 0) {
      const sv = this.springVertices;
      for (let i = 0; i < sv.length; i++) {
        const c = sv[i] * 3;
        this.springTargets[i * 3] = cageAnchors[c];
        this.springTargets[i * 3 + 1] = cageAnchors[c + 1];
        this.springTargets[i * 3 + 2] = cageAnchors[c + 2];
      }
      this.world.setSpringTargets(this.springHandles, this.springTargets);
    }

    const substeps = this.world.advance(frameDt);
    if (substeps > 0 && !this.awaitingSnapshot) {
      if (this.stream.scheduleReadback()) {
        snapshot.captureSubmission(cageAnchors, boneSkinMatrices);
        this.awaitingSnapshot = true;
      }
    }
    this.monitor.poll();
    const cpuMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    this.lastStepMs = cpuMs;
    return {
      substeps,
      appliedReadback,
      maxCageDispM: this.maxCageDisp(),
      cpuMs,
      reinitialized: false,
    };
  }

  private maxCageDisp(): number {
    return this.snapshot?.getMaxMagnitudeM() ?? 0;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.monitor.dispose();
    this.releaseBody();
    this.world.dispose();
    this.device.destroy();
  }
}

export async function createNedoFatBackend(
  core: NedoCoreModule,
  options: NedoFatBackendOptions = {},
): Promise<NedoFatBackend> {
  return NedoFatBackend.create(core, options);
}
