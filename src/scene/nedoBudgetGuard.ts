/*
 * Purpose: P1-7 预算守卫——把「慢 / NaN / 失速 / 设备丢失 / 接触溢出」转换成一次性的降级决定。
 * Inputs: 渲染步每帧上报的耗时、桥诊断快照、桥事件。
 * Outputs: 只读快照与 consumeTrip()；守卫不改用户选择，由上层把 status 降为 shadow 并显示横幅。
 * 纯状态机，无 GPU/React 依赖，可在 Node 中单测。
 */

export type NedoGuardTripKind = 'slow' | 'speed' | 'nan' | 'device-lost' | 'contact-overflow';

export interface NedoGuardTrip {
  kind: NedoGuardTripKind;
  /** 供横幅展示的简短原因 */
  detail: string;
  atMs: number;
}

export interface NedoBudgetGuardOptions {
  /** 单帧预算上限（ms），默认 6（契约 3–6 ms） */
  frameBudgetMs?: number;
  /** 连续超预算多少帧才判定变慢，默认 8，避免偶发抖动 */
  slowFrameStreak?: number;
  /** 平均值窗口，默认 60 帧 */
  windowSize?: number;
  /** 顶点最大速度上限（m/s），默认 8 */
  maxSpeedLimit?: number;
}

export interface NedoBudgetSnapshot {
  avgFrameMs: number | null;
  maxFrameMs: number;
  frameCount: number;
  slowStreak: number;
  trip: NedoGuardTrip | null;
}

export class NedoBudgetGuard {
  private readonly frameBudgetMs: number;
  private readonly slowStreakLimit: number;
  private readonly window: Float32Array;
  private windowCount = 0;
  private windowCursor = 0;
  private frameCount = 0;
  private slowStreak = 0;
  private maxFrameMs = 0;
  private trip: NedoGuardTrip | null = null;

  constructor(private readonly options: NedoBudgetGuardOptions = {}) {
    this.frameBudgetMs = options.frameBudgetMs ?? 6;
    this.slowStreakLimit = Math.max(1, options.slowFrameStreak ?? 8);
    this.window = new Float32Array(Math.max(4, options.windowSize ?? 60));
  }

  /** 渲染步每帧调用；仅接受有限非负值。 */
  reportFrame(ms: number): void {
    if (!Number.isFinite(ms) || ms < 0) return;
    this.frameCount++;
    this.maxFrameMs = Math.max(this.maxFrameMs, ms);
    this.window[this.windowCursor] = ms;
    this.windowCursor = (this.windowCursor + 1) % this.window.length;
    if (this.windowCount < this.window.length) this.windowCount++;
    if (ms > this.frameBudgetMs) {
      this.slowStreak++;
      if (this.slowStreak >= this.slowStreakLimit && !this.trip) {
        this.trip = {
          kind: 'slow',
          detail: `${this.slowStreak} 帧连续超过 ${this.frameBudgetMs} ms`,
          atMs: this.now(),
        };
      }
    } else {
      this.slowStreak = 0;
    }
  }

  /** 读取桥的异步诊断快照（NaN / 最大速度）。 */
  reportDiagnostics(diagnostics: { nanDetected?: boolean; maxSpeed?: number }): void {
    if (this.trip) return;
    if (diagnostics.nanDetected) {
      this.trip = { kind: 'nan', detail: '求解器检测到 NaN', atMs: this.now() };
      return;
    }
    const limit = this.options.maxSpeedLimit ?? 8;
    if (Number.isFinite(diagnostics.maxSpeed) && (diagnostics.maxSpeed as number) > limit) {
      this.trip = {
        kind: 'speed',
        detail: `顶点速度 ${(diagnostics.maxSpeed as number).toFixed(2)} m/s 超过 ${limit} m/s`,
        atMs: this.now(),
      };
    }
  }

  /** 桥事件直通（NaN / 设备丢失 / 接触溢出）。 */
  reportTrip(kind: NedoGuardTripKind, detail: string): void {
    if (this.trip) return;
    this.trip = { kind, detail, atMs: this.now() };
  }

  /** 取出并清空当前降级原因；上层据此显示横幅，不修改 solver 选择。 */
  consumeTrip(): NedoGuardTrip | null {
    const trip = this.trip;
    this.trip = null;
    return trip;
  }

  snapshot(): NedoBudgetSnapshot {
    let sum = 0;
    for (let i = 0; i < this.windowCount; i++) sum += this.window[i];
    return {
      avgFrameMs: this.windowCount > 0 ? sum / this.windowCount : null,
      maxFrameMs: this.maxFrameMs,
      frameCount: this.frameCount,
      slowStreak: this.slowStreak,
      trip: this.trip,
    };
  }

  reset(): void {
    this.window.fill(0);
    this.windowCount = 0;
    this.windowCursor = 0;
    this.frameCount = 0;
    this.slowStreak = 0;
    this.maxFrameMs = 0;
    this.trip = null;
  }

  private now(): number {
    return typeof performance !== 'undefined' ? performance.now() : Date.now();
  }
}
