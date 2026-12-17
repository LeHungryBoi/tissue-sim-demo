/*
 * Purpose: 领域层对 NeDO 平台的窄接口（不出现 GPU/three 类型，可被无 GPU 的替身实现）。
 * Inputs: 由 scene 层的 nedoWebGpuBridge 实现并注入。
 * Outputs: 软体描述符、身体句柄、后端接口、诊断快照类型。
 * To change GPU wiring, edit src/scene/nedoWebGpuBridge.ts; this file stays interface-only.
 */

export interface NedoSoftMaterial {
  /** kg/m³，脂肪默认 916 */
  density?: number;
  /** 杨氏模量 Pa */
  youngModulus?: number;
  /** 泊松比 (-1, 0.499) */
  poissonRatio?: number;
  friction?: number;
  /** 应变率阻尼（秒），抑制抖动 */
  strainDamping?: number;
  /** 空气阻尼 1/s */
  dampingRate?: number;
}

export interface NedoSoftBodyDescriptor {
  /** 静止顶点位置 3 * vertexCount（米） */
  positions: Float32Array;
  /** 可选初始位置（默认 = positions）；用于从当前骨骼姿态零应力启动 */
  initialPositions?: Float32Array;
  /** 四面体顶点索引 4 * tetCount */
  tetrahedra: Uint32Array;
  /** 钉扎顶点（必须是被四面体引用的真实顶点，不能是 ghost） */
  pinnedVertices?: Uint32Array;
  material?: NedoSoftMaterial;
  /** 关闭单体内自接触（体素笼内部无需 self-contact，可省一半开销）。 */
  selfContact?: boolean;
  /** 跳过 Three/GPU 导出通道（只需要 readback 流时设为 false）。 */
  renderExport?: boolean;
  /** 修正静止时反面的四面体。 */
  fixInvertedRestTets?: boolean;
}

export interface NedoBodyDiagnostics {
  nanDetected: boolean;
  invertedTetCount: number;
  maxSpeed: number;
  lastEncodeMs: number;
}

export interface NedoSoftBodyHandle {
  readonly vertexCount: number;
  readonly tetCount: number;
  /** 每帧最多接受一次；已有 in-flight 时返回 false */
  scheduleReadback(): boolean;
  /** 消费**上一帧**完成的快照；可选同时写入速度；返回 false 表示本帧没有新数据（1 帧延迟设计） */
  consumePositions(out: Float32Array, outVelocities?: Float32Array): boolean;
  setPinTargets(indices: Uint32Array, targets: Float32Array): void;
  setVertexForces(indices: Uint32Array, forces: Float32Array): void;
  /** 为指定真实顶点创建锚点弹簧（隐式积分；targets 3*N，参数按顶点顺序） */
  addVertexSprings(
    indices: Uint32Array,
    targets: Float32Array,
    stiffness: Float32Array,
    maxForce: Float32Array,
    damping: Float32Array,
    radius: number,
  ): void;
  /** 批量更新锚点弹簧目标（3*N 打包，参与 kinematicInterpolation） */
  setVertexSpringTargets(targets: Float32Array): void;
  /** 异步诊断（NaN / 翻面 / 最大速度 / 编码耗时） */
  readDiagnostics(): Promise<NedoBodyDiagnostics>;
  dispose(): void;
}

export interface NedoBackend {
  addSoftBody(desc: NedoSoftBodyDescriptor): NedoSoftBodyHandle;
  /** 推进固定步；返回实际执行的子步数 */
  advance(dt: number): number;
  /** 最近一次异步诊断快照；从未读取过时返回 null */
  diagnostics(): NedoBodyDiagnostics | null;
}
