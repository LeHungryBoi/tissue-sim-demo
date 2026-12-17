# NeDO 软体接入：P0 探测结果与 P0/P1 任务清单

> 范围（用户 2026-12-17 修订）：**只做 NeDO 软体作为可选求解器**；XPBD 保持默认与回退；用户可在应用内显式选择 XPBD ↔ NeDO。
> **布料与切割整体搁置**（参考实现无可用的切割 API，等用户找到实际 demo 后再启动），本文件不包含相关任务。
> 本文件是 [nedo-integration-plan.md](file:///workspace/tissue-sim-demo-wjkhflap/docs/nedo-integration-plan.md) 的范围修订与执行细化；能力拆解与算法细节仍以该文档 §2 为准。

---

## 1. 探测环境与方法

| 项 | 值 |
|---|---|
| 浏览器 | Chrome for Testing **145.0.7632.6**（Playwright `chromium-1208`，`--headless=new`） |
| GPU | **SwiftShader**（`--use-webgpu-adapter=swiftshader` + `VK_ICD_FILENAMES=vk_swiftshader_icd.json`），无真实 GPU |
| 驱动方式 | Node 22 内置 WebSocket 直连 CDP，`Page.navigate` + `Runtime.evaluate` 读回结果 |
| 包 | `npm pack nedo-web-sim@0.6.1`（8.6 MB，含 `dist/` 与 `assets/weights/*.nedw`） |
| 页面 | `/tmp/nedo-probe/app/`（临时目录，**未进入仓库、未改产品代码**） |
| 测试网格 | 本仓库真实脂肪晶格（lean 预设、pitch 0.02、3,671 体素），由 `buildFatConstraintTopology(voxels, bones)` 导出 |

复现：

```bash
npm pack nedo-web-sim@0.6.1 && tar -xzf nedo-web-sim-0.6.1.tgz
VK_ICD_FILENAMES=<chrome>/vk_swiftshader_icd.json <chrome>/chrome --headless=new \
  --no-sandbox --ozone-platform=headless --enable-unsafe-webgpu \
  --use-webgpu-adapter=swiftshader --remote-debugging-port=9333 about:blank
node cdp.mjs 9333 http://127.0.0.1:8899/     # 结果 JSON: /tmp/nedo-probe/result.json
```

## 2. 探测结果

### 2.1 运行时能力

| 检查 | 结果 | 判定 |
|---|---|---|
| `navigator.gpu` | 存在；`requestAdapter()` 返回 adapter | ✅ |
| adapter | `vendor: google`, `architecture: swiftshader`, `isFallback` | ⚠️ 软适配器（本机无 GPU） |
| `maxStorageBuffersPerShaderStage` | **10** | ✅ 满足库的 `<= 8` 契约 |
| `maxStorageBufferBindingSize` / `maxBufferSize` | 1 GiB / 1 GiB | ✅ |
| `maxComputeWorkgroupStorageSize` | 32 KiB | ✅ |
| `shader-f16` | **不在 features 中** | ⚠️ `precision: 'auto'` 落到 **fp32**，不能依赖 f16 加速 |

### 2.2 包与权重

| 检查 | 结果 |
|---|---|
| `import 'nedo-web-sim'` | ✅ 导出 `createWorld / NedoWorld / SoftBodyPresets / buildClothTopology / NEDO_PARAM_COUNT …` |
| `import 'nedo-web-sim/weights'` | ✅ `loadDefaultWeights / loadRigidWeights / loadLocalDeformableWeights` + 内置 URL 常量 |
| `loadDefaultWeights('fp32')` | ✅ 9.18 ms，`paramCount = 113574`，含 `payloadCrc32`、`fp32`、`offsets` 字段 |
| `loadDefaultWeights('fp16')` | ✅ 6.89 ms |
| 权重获取方式 | 默认以 **base64 data URL** 内联在 dist 中，**不依赖静态资源路径/CORS** |

### 2.3 世界与软体

| 检查 | 结果 | 判定 |
|---|---|---|
| `createWorld({ fixedDt:1/120, maxSubsteps:2, solverIterations:3, preloadPipelines:['tet'] })` | ✅ 成功，**4,106 ms**（SwiftShader 上编译 core+tet 管线） | ⚠️ 冷启动必须异步 + 加载态，不能放首屏 |
| 直接 `addSoftBody` 真实晶格（3,671 顶点 / 390 四面体） | ❌ `MeshValidationError`：`unreferenced_vertex`（报 64 条即截断），**仅 809/3,671 顶点被四面体引用** | ❗关键阻塞 |
| `addSoftBody` 裁剪到被引用子集（809 顶点 / 390 四面体） | ✅ 8.88 ms | ✅ |
| `addSoftBody(createTetSphere({resolution:12}))`（2,197 顶点 / 10,368 四面体） | ✅ 60.27 ms | ✅ |
| 10 帧 × 20 子步推进 | ✅ 无异常、无 NaN，`maxDisp 0.175 m`（自由落体量级，符合预期） | ✅ |
| `readPositions()`（809 顶点） | ⚠️ 20 子步共 **55,164 ms**（SwiftShader 软件执行） | 仅证明链路连通，**不可用于预算** |
| `world.advance()` 编码耗时 | 0.21 ms/帧（纯编码，GPU 异步） | 与设计一致 |
| `diagnostics` | `backend:'webgpu'`, `precision:'fp32'`, `nanDetected:false`, `groupLogScale ≈ [−7.8, −6.6, −7.6]`, **`invertedTetCount: 11`** | ⚠️ 薄壳四面体在自由落体中出现翻面 |
| `AsyncReadbackBridge` | ❌ 未完成：headless 无 `requestAnimationFrame` 调度，120 帧内未消费到快照 | 需在真实页面复测（非阻塞） |

### 2.4 关键结论（对方案的影响）

1. **必须重新做四面体化**。现有脂肪晶格是「边为主」的壳层结构：7,240 条约束边 vs 仅 390 个四面体，78% 顶点没有任何体积约束。NeDO 软体要求每个顶点至少属于一个四面体（校验硬失败）。→ P1 增加 T1.2「双层壳 tet 化」。
2. **冷启动 ~4 s（软适配器）**：`createWorld` 只能延迟到用户首次切换 NeDO 时执行，配加载态与失败回退；不能进首屏。
3. **`shader-f16` 不一定可用**：配置里 `precision: 'auto'`，但状态与预算按 fp32 记录；不要在设计上依赖 f16。
4. **薄壳 tet 会翻面**：`invertedTetCount 11` 说明 `fixInvertedRestTets` + `tetInversionGuard` 需要在壳层 tet 上重新标定（内层偏移量与最小体积阈值）。
5. **回读链路可用**：`readPositions()` 在 GPU 队列完成后返回有限值；`AsyncReadbackBridge` 需真实 `requestAnimationFrame` 才能验证（P0 不计入阻塞项）。
6. **所有时间数字来自 SwiftShader，不能作为性能验收**。真实 per-frame 成本必须在目标设备（有 GPU 的 Chrome/Edge）上重测；P0 只证明"链路可用 + 数学量级与 FLOPs 估算一致"。

## 3. 修订后的产品契约

- `FatSolverMode` 扩展为 `'xpbd' | 'legacy' | 'nedo'`；**默认 `'xpbd'`**。
- 用户可在 UI 显式选择 XPBD / NeDO；选择结果持久化（localStorage），刷新后保持。
- 不支持 WebGPU（或探测失败）时：NeDO 选项**禁用并显示原因**，不静默隐藏。
- 运行中触发保护（慢 / NaN / 设备丢失 / 接触溢出）时：**只暂停 NeDO（切到 shadow）并显示横幅**，提供「重试 NeDO」与「切回 XPBD」；**不擅自改动用户的选择**。
- 切换求解器必须重置物理历史：复用 `resetFatSimBuffers` + `rebuildSimulationsForRuntime`，避免惯性污染。
- 布料 / 切割：不在本次范围内，UI 不出现相关入口。

## 4. P0 任务清单（能力探测与开关，不改物理）

| ID | 任务 | 文件与改动点 | 函数签名 / 关键实现 | 验收 |
|---|---|---|---|---|
| **P0-1** | 依赖与类型接入 | `package.json`（`dependencies: nedo-web-sim@0.6.1`）、`tsconfig.json`（`compilerOptions.types` 加 `@webgpu/types`，devDeps 加 `@webgpu/types`） | — | `bun run lint` 通过；`bun run build` 产物多出独立 chunk（动态 import） |
| **P0-2** | 能力探测 | 新建 `src/scene/nedoCapability.ts` | `export interface NedoCapability { supported: boolean; reason?: 'no-navigator-gpu' \| 'no-adapter' \| 'probe-failed'; adapter?: { vendor: string; architecture: string; device: string; description: string; isFallback: boolean }; features: string[]; f16: boolean; limits: { maxStorageBuffersPerShaderStage: number; maxStorageBufferBindingSize: number; maxBufferSize: number }; probedAtMs: number }`<br>`export async function probeNedoCapability(): Promise<NedoCapability>`<br>`export function getCachedNedoCapability(): NedoCapability \| null` | 无 WebGPU 环境返回 `{supported:false, reason:'no-navigator-gpu'}`；有环境时 limits 与 §2.1 一致 |
| **P0-3** | 动态加载器（避免首屏 +8.6 MB） | 新建 `src/scene/nedoLoader.ts` | `export async function loadNedoCore(): Promise<typeof import('nedo-web-sim')>`<br>`export async function loadNedoWeights(kind?: 'fp32' \| 'fp16'): Promise<unknown>` | 首屏网络面板不出现 nedo chunk；首次调用耗时被记录 |
| **P0-4** | 求解器枚举与状态 | `src/anatomy/types.ts`（`FatSolverMode` 扩展）、`src/components/viewportTypes.ts`（`nedoStatus` 透传） | `export type FatSolverMode = 'xpbd' \| 'legacy' \| 'nedo'`<br>`export interface NedoUiStatus { mode: 'off' \| 'shadow' \| 'active'; supported: boolean; reason?: string; lastError?: string; createMs?: number; avgFrameMs?: number }` | 类型检查通过；`legacy`/`xpbd` 行为不变 |
| **P0-5** | 测试桥暴露 | `src/hooks/useEditorTestBridge.ts`、`src/hooks/useVisualTestBridge.ts` | `getState()` 增 `nedo: NedoUiStatus` 与 `solver: FatSolverMode` | `tools/inspect-sim.mjs` 单命令可读 `nedo` 与 `solver` 字段 |
| **P0-6** | UI 显式选择 + 禁用原因 + 降级横幅 | 新建 `src/components/ControlDockNedo.tsx`；`ControlDock.tsx` 挂载（放在 Preview 分区） | `export function ControlDockNedo(props: { solver: FatSolverMode; status: NedoUiStatus; onChange(solver: FatSolverMode): void; onRetry(): void })` | 不支持时选项置灰且展示 `reason`；切换立即生效并写 localStorage |
| **P0-7** | CLI 诊断 | `tools/inspect-sim.mjs`（新增 `--solver`、`--nedo-status`） | 与 `docs/simulation-api.md` 的 URL 参数一致 | `node tools/inspect-sim.mjs --solver nedo --nedo-status` 输出状态 JSON |

**P0 完成后仍不改变任何物理行为**：`nedo` 分支只创建/销毁世界并显示状态，不写回皮肤。

## 5. P1 任务清单（软体真正接入）

| ID | 任务 | 文件与改动点 | 函数签名 / 关键实现 | 验收 |
|---|---|---|---|---|
| **P1-1** | 抽出锚点阶段（XPBD 与 NeDO 共用，行为不变） | `src/anatomy/softBody.ts`：把 `stepFatSimulation` 内 [L482-L630](file:///workspace/tissue-sim-demo-wjkhflap/src/anatomy/softBody.ts#L482-L630) 的 Stage 1 抽成独立导出函数，原路径改为调用 | `export function computeFatAnchorStage(sim: FatSimBuffers, voxels: FatVoxel[], boneSkinMatrices: Float32Array, muscleSim: MuscleSimBuffers \| null, dt: number, resetMotion: boolean, tuning: FatSwingTuning): void` | `bun tools/perf-benchmark.ts --presets lean_10_10,avg_100_100` 与基线偏差 ≤3%（3.53 / 5.66 ms） |
| **P1-2** | **双层壳四面体化**（P0 发现的阻塞项） | 新建 `src/anatomy/nedo/tetCage.ts` | `export interface TetCage { positions: Float32Array; tetrahedra: Uint32Array; voxelOfVertex: Int32Array; vertexOfVoxel: Int32Array; innerCount: number }`<br>`export function buildShellTetCage(voxels: FatVoxel[], normals: Float32Array, opts?: { innerOffset?: number; minTetVolume?: number }): TetCage`<br>`export function validateCage(cage: TetCage): { ok: boolean; unreferenced: number; inverted: number; minVolume: number; issues: string[] }` | `unreferenced === 0`、`inverted === 0`、`minVolume >= 1e-9`；顶点数 ≤ 1.4×体素数（内外双层） |
| **P1-3** | 软体层（描述符 + 钉扎 + 位移回写） | 新建 `src/anatomy/nedo/nedoSoftLayer.ts` | `export interface NedoSoftLayer { cage: TetCage; pins: Uint32Array; body: unknown }`<br>`export function createNedoSoftLayer(o: { backend: NedoBackend; sim: FatSimBuffers; voxels: FatVoxel[]; bones: SkeletonBone[]; material?: Partial<{ density: number; youngModulus: number; poissonRatio: number; strainDamping: number }>; pinMode?: 'stiffness' \| 'none'; pinStiffnessThreshold?: number }): NedoSoftLayer`<br>`export function syncNedoPins(layer: NedoSoftLayer, sim: FatSimBuffers): void`<br>`export function writeNedoVoxelDisp(layer: NedoSoftLayer, sim: FatSimBuffers): void`<br>`export function disposeNedoSoftLayer(layer: NedoSoftLayer): void` | 静止站立 300 帧：`voxelDisp` 与 XPBD 解法 RMS ≤ 1 mm；无 NaN |
| **P1-4** | 平台桥（离屏 WebGPU + 回读） | 新建 `src/scene/nedoWebGpuBridge.ts`；`src/scene/index.ts` 导出 | `export interface NedoBackend { addSoftBody(d: SoftBodyInput): unknown; advance(dt: number): number; readPositions(out: Float32Array): Promise<void>; diagnostics(): { nanDetected: boolean; invertedTetCount: number; maxSpeed: number; lastEncodeMs: number } \| null }`<br>`export async function createNedoViewportBridge(o: { fixedDt: number; maxSubsteps: number; solverIterations: number; preload: ('tet')[] }): Promise<NedoBackend & { createMs: number; dispose(): void }>` | 创建失败抛可识别错误；`dispose()` 后 GPU 资源归零；连续切换 10 次无泄漏 |
| **P1-5** | 帧内接线（替换脂肪步进分支） | `src/scene/viewportFrameStep.ts`（在 `p.fatSolver === 'nedo'` 分支调用）、新建 `src/scene/viewportNedoStep.ts` | `export function stepNedoSoftStage(ctx: { sr: AnatomyViewportSceneRuntime; pose: { boneSkinMatrices: Float32Array }; dt: number; simActive: boolean }): number` | 分支内不调用 `stepFatSimulation`；`deformSkinMesh` / 筋膜 / 热力图链路零改动 |
| **P1-6** | 耦合与限幅 | `src/scene/viewportNedoStep.ts` + `src/anatomy/nedo/nedoSoftLayer.ts` | `export function applySkinPullForces(layer: NedoSoftLayer, sim: FatSimBuffers, limitN: number): void`（`skinPullForce` → `setVertexForces`，逐顶点限幅） | 奔跑 600 帧 `maxSpeed < 8 m/s`、无 NaN |
| **P1-7** | 预算守卫（暂停而非篡改选择） | 新建 `src/scene/nedoBudgetGuard.ts` | `export interface NedoFallbackEvent { reason: 'slow' \| 'nan' \| 'device-lost' \| 'contact-overflow'; message: string; avgFrameMs: number; at: number }`<br>`export function createNedoBudgetGuard(o: { p95LimitMs: number; window: number; onFallback(e: NedoFallbackEvent): void }): { sample(frameMs: number): void; reset(): void }` | 连续 30 帧 p95 > 8 ms → `onFallback('slow')`；`nanDetected` → 立即 `onFallback('nan')`；UI 进入 `shadow` 但 `fatSolver` 仍为用户选择 |
| **P1-8** | A/B 与回归 | `src/ComparisonTestApp.tsx`（求解器下拉加 `nedo`）、`tools/compare-skin-run.ts`（`--solver a=nedo,b=xpbd`） | — | 静止 RMS ≤1 mm；奔跑 RMS ≤10%（现有门限）；输出 JSON 含 `invertedTetCount`、`maxSpeed`、`avgFrameMs` |
| **P1-9** | 依赖治理与许可 | `NOTICE`（Apache-2.0 归属）、`package.json`（锁定版本） | — | 构建产物含许可声明；权重不重复打包（base64 已内联） |

**P1 之外（暂缓，等切割 demo）**：布料层、预裂缝缝合、切口重建、`surgery` 模式、`nedoCut.ts`——旧文档 §3.3 / §3.5 保留为备查，不排期。

## 6. 仍需在目标设备复测的项

1. 真实 GPU 的 `createWorld` 冷启动与 `preloadPipelines(['tet'])` 耗时。
2. 4 K 节点笼的 per-frame 成本（本机 SwiftShader 数据不可用）。
3. `AsyncReadbackBridge` 在真实 `requestAnimationFrame` 环中的延迟与 CPU 开销。
4. 设备丢失 / 多 GPU 上下文（WebGL 渲染 + WebGPU 计算）在 Windows 与 Apple Silicon 的表现。
5. Safari / Firefox 的 WebGPU 可用性与 limits。
6. `shader-f16` 在目标设备是否存在，以及 fp16 路径的数值差异。
