/*
 * Purpose: P1-4 NeDO 平台桥——离屏 WebGPU 世界、软体句柄、1 帧延迟回读与诊断/事件上报。
 * Inputs: WorldOptions 子集（固定步长、子步上限、迭代数、预热管线），由 useNedoRuntime 懒创建。
 * Outputs: 实现领域层 NedoBackend 的 NedoViewportBridge；不触碰 Three.js。
 * 帧循环由渲染侧接入（P1-5）；本文件只负责设备/世界/回读/销毁。
 */
import type {
  NedoBackend,
  NedoBodyDiagnostics,
  NedoSoftBodyDescriptor,
  NedoSoftBodyHandle,
} from '../anatomy';
import { loadNedoCore, type NedoCoreModule } from './nedoLoader';

type NedoWorld = Awaited<ReturnType<NedoCoreModule['createWorld']>>;
type NedoSoftBody = ReturnType<NedoWorld['addSoftBody']>;
type NedoReadbackStream = ReturnType<NedoSoftBody['createReadbackStream']>;
type NedoSpringHandle = ReturnType<NedoWorld['addSpring']>;

export type NedoBridgeTrip =
  | { kind: 'nan'; stepCount: number }
  | { kind: 'device-lost'; reason: string; message: string }
  | { kind: 'contact-overflow'; vtOverflow: number; eeOverflow: number };

export interface NedoViewportBridgeOptions {
  fixedDt: number;
  maxSubsteps: number;
  solverIterations: number;
  preload?: ('tet')[];
}

export interface NedoViewportBridge extends NedoBackend {
  /** createWorld() 冷启动耗时（ms） */
  readonly createMs: number;
  readonly backend: 'webgpu' | 'cpu-ref';
  readonly precision: 'fp32' | 'f16';
  readonly bodyCount: number;
  readonly lastEncodeMs: number;
  readonly isDisposed: boolean;
  /** NaN / 设备丢失 / 接触溢出；返回取消订阅函数 */
  onTrip(listener: (trip: NedoBridgeTrip) => void): () => void;
  dispose(): void;
}

class BridgeSoftBody implements NedoSoftBodyHandle {
  private readonly stream: NedoReadbackStream;
  private readonly springs: NedoSpringHandle[] = [];

  constructor(
    private readonly world: NedoWorld,
    private readonly body: NedoSoftBody,
  ) {
    // ringSize=2：本帧 schedule，下帧 consume，形成稳定的 1 帧延迟
    this.stream = body.createReadbackStream({ ringSize: 2, includeVelocities: true });
  }

  get vertexCount(): number {
    return this.body.vertexCount;
  }

  get tetCount(): number {
    return this.body.tetCount;
  }

  scheduleReadback(): boolean {
    if (this.stream.inFlight) return false;
    return this.stream.scheduleReadback();
  }

  consumePositions(out: Float32Array, outVelocities?: Float32Array): boolean {
    return this.stream.consumeLatest(out, outVelocities);
  }

  setPinTargets(indices: Uint32Array, targets: Float32Array): void {
    this.body.setPinTargets(indices, targets);
  }

  setVertexForces(indices: Uint32Array, forces: Float32Array): void {
    this.body.setVertexForces(indices, forces);
  }

  addVertexSprings(
    indices: Uint32Array,
    targets: Float32Array,
    stiffness: Float32Array,
    maxForce: Float32Array,
    damping: Float32Array,
    radius: number,
  ): void {
    const count = indices.length;
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      this.springs.push(
        this.world.addSpring({
          body: this.body,
          vertexIndex: indices[i],
          radius,
          target: [targets[i3], targets[i3 + 1], targets[i3 + 2]],
          stiffness: stiffness[i],
          maxForce: maxForce[i],
          damping: damping[i],
        }),
      );
    }
  }

  setVertexSpringTargets(targets: Float32Array): void {
    if (this.springs.length === 0) return;
    // Interpolate spring targets across substeps like pin targets; teleporting them
    // makes springs reach the new anchor on substep 0 while pins are still halfway.
    this.world.setSpringTargets(this.springs, targets);
  }

  async readDiagnostics(): Promise<NedoBodyDiagnostics> {
    const d = await this.world.readDiagnostics();
    return {
      nanDetected: d.nanDetected,
      invertedTetCount: d.invertedTetCount,
      maxSpeed: d.maxSpeed,
      lastEncodeMs: this.world.getStats().lastEncodeMs,
    };
  }

  dispose(): void {
    for (const spring of this.springs) {
      try {
        spring.dispose();
      } catch {
        // World teardown may already have removed it.
      }
    }
    this.springs.length = 0;
    try {
      this.stream.dispose();
    } catch {
      // A readback may already be retired by world.dispose().
    }
    try {
      this.world.removeBody(this.body);
    } catch {
      // World teardown already removed it.
    }
  }
}

export async function createNedoViewportBridge(
  options: NedoViewportBridgeOptions,
): Promise<NedoViewportBridge> {
  const core = await loadNedoCore();
  const started = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const world = await core.createWorld({
    fixedDt: options.fixedDt,
    maxSubsteps: options.maxSubsteps,
    solverIterations: options.solverIterations,
    preloadPipelines: options.preload ?? ['tet'],
    // TissueSim 的脂肪锚点由骨骼 DQS 驱动，世界本身不能带重力，否则自由节点会整体下落。
    gravity: [0, 0, 0],
    // 动画骨骼每帧更新 pins；在子步间插值以避免 120Hz/60Hz 混叠造成的速度尖峰。
    kinematicInterpolation: true,
    contact: {
      dat: true,
      tetInversionGuard: true,
      selfContact: false,
    },
  });
  const createMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - started;

  const bodies = new Set<BridgeSoftBody>();
  const listeners = new Set<(trip: NedoBridgeTrip) => void>();
  let latestDiagnostics: NedoBodyDiagnostics | null = null;
  let disposed = false;

  const emit = (trip: NedoBridgeTrip) => {
    for (const listener of listeners) listener(trip);
  };

  const unsubs = [
    world.on('nanDetected', ({ stepCount }) => emit({ kind: 'nan', stepCount })),
    world.on('deviceLost', ({ reason, message }) => emit({ kind: 'device-lost', reason, message })),
    world.on('contactOverflow', ({ vtOverflow, eeOverflow }) =>
      emit({ kind: 'contact-overflow', vtOverflow, eeOverflow }),
    ),
  ];
  let diagnosticsTimer: ReturnType<typeof setInterval> | null = null;

  const bridge: NedoViewportBridge = {
    createMs,
    get backend() {
      return world.backend;
    },
    get precision() {
      return world.precision;
    },
    get bodyCount() {
      return world.getStats().bodyCount;
    },
    get lastEncodeMs() {
      return world.getStats().lastEncodeMs;
    },
    get isDisposed() {
      return disposed || world.isDisposed;
    },
    addSoftBody(desc: NedoSoftBodyDescriptor): NedoSoftBodyHandle {
      if (disposed) throw new Error('NeDO bridge disposed');
      const handle = new BridgeSoftBody(
        world,
        world.addSoftBody({
          positions: desc.positions,
          initialPositions: desc.initialPositions,
          tetrahedra: desc.tetrahedra,
          pinnedVertices: desc.pinnedVertices,
          material: desc.material,
          selfContact: desc.selfContact ?? false,
          renderExport: desc.renderExport ?? false,
          fixInvertedRestTets: desc.fixInvertedRestTets ?? true,
        }),
      );
      bodies.add(handle);
      return handle;
    },
    advance(dt: number): number {
      if (disposed) return 0;
      return world.advance(dt);
    },
    diagnostics(): NedoBodyDiagnostics | null {
      latestDiagnostics = {
        nanDetected: latestDiagnostics?.nanDetected ?? false,
        invertedTetCount: latestDiagnostics?.invertedTetCount ?? 0,
        maxSpeed: latestDiagnostics?.maxSpeed ?? 0,
        lastEncodeMs: world.getStats().lastEncodeMs,
      };
      return latestDiagnostics;
    },
    onTrip(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (diagnosticsTimer !== null) {
        clearInterval(diagnosticsTimer);
        diagnosticsTimer = null;
      }
      for (const unsub of unsubs) unsub();
      for (const body of bodies) body.dispose();
      bodies.clear();
      listeners.clear();
      try {
        world.dispose();
      } catch {
        // Device may already be lost; the trip path has already reported it.
      }
    },
  };

  // 后台刷新诊断缓存（不阻塞帧），供预算守卫同步读取。
  const refreshDiagnostics = () => {
    if (disposed) return;
    void world
      .readDiagnostics()
      .then((d) => {
        if (disposed) return;
        latestDiagnostics = {
          nanDetected: d.nanDetected,
          invertedTetCount: d.invertedTetCount,
          maxSpeed: d.maxSpeed,
          lastEncodeMs: world.getStats().lastEncodeMs,
        };
      })
      .catch(() => {
        // 设备丢失后 readDiagnostics 会 reject；由事件通道上报
      });
  };
  refreshDiagnostics();
  diagnosticsTimer = setInterval(refreshDiagnostics, 1000);

  return bridge;
}
