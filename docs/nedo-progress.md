# NeDO 接入进度与验证记录（可选 WebGPU 脂肪笼求解器）

> 状态（2026-12-17）：**NeDO 已重新接入并可用**，作为可选求解器（XPBD / Legacy / NeDO，默认仍为 XPBD）。旧版 `src/anatomy/nedo/**`、`tetCage*.ts`、`anchorSpawn.ts`、`nedoWebGpuBridge.ts`、`nedoBudgetGuard.ts`、`ControlDockNedo.tsx` 与对应旧文档已删除，当前实现为新的「粗格四面体笼 + 锚点弹簧 + 离屏 WebGPU 软体 + 骨骼坐标系位移输运」方案。

## 1. 当前实现结构

- `src/anatomy/fatTetCage.ts`（578 行）：脂肪体素 → 粗格四面体笼。格点按主导骨骼分组，**tet 只连接同一主导骨骼的格点**，因此任何姿势下每个 tet 都是刚体运动，不会折叠/翻转；自动剔除未引用格点（NeDO 拒绝零质量顶点）。默认 `stride = voxels > 4200 ? 2 : 1`、`pinFraction = 0`。体素通过 8 角三线性归一化权重映射到笼位移；无笼角可用的体素回退到「优先同主导骨骼」的最近笼顶点。
- `src/anatomy/fatCageCoupling.ts`：`computeFatCageAnchors` 按主导骨骼矩阵计算笼锚点；`applyFatCageDisplacement` 将笼位移写回 `FatSimBuffers.voxelDisp/skinDisp/voxelWorldPos`。
- `src/scene/nedoFatBackend.ts`（440 行）：离屏 WebGPU `World`/`SoftBody`/锚点弹簧/`ringSize=3` 回读流；`src/scene/nedoFatSnapshot.ts`（195 行）：快照、trip 数据与骨骼坐标系位移输运；`src/scene/nedoFatMonitor.ts`（126 行）：NaN / deviceLost / contactOverflow / maxSpeed / invertedTets 监控与节流诊断。原 580+ 行后端已拆分，三文件均在 500 行以内。
- `src/scene/viewportNedoStep.ts`：共享锚点阶段 → 笼/体按需构建 → `backend.step` → 位移写回；仅当 `solver='nedo'`、硬件能力 `supported`、backend 存活且未 trip 时接管脂肪分支，否则帧循环自动走 XPBD。
- `src/hooks/useNedoRuntime.ts`：`off / starting / active / fallback` 生命周期、能力门控、trip 自动降级与释放、250ms 节流遥测、Retry。
- `src/scene/nedoCapability.ts` / `nedoLoader.ts`：只探测 `GPUAdapter`（不创建设备）并拒绝软件适配器；`import('nedo-web-sim')` 按需加载，主包与内嵌权重不进入首屏 chunk。
- 共享改动：`viewportFrameStep.ts`（NeDO 分支、静止/暂停/scrub 的 settle 逻辑、DEV `__fatDebugLog`）、`useViewportSyncEffects.ts`（暂停时保留 NeDO 首帧回读/settle）、`types.ts`（`NedoUiStatus`）、`AppCore.tsx` / `ControlDockSolver.tsx`（求解器切换与状态 UI）、`useEditorTestBridge.ts`（`setParams({ solver })`、URL `solver` 支持 `nedo`）、`tools/inspect-sim.mjs`（恢复 `--solver nedo` 与 `--nedo-status`）。

## 2. 本次复查发现并修复的问题

1. **回读延迟期间的骨骼旋转未输运（位移方向过期）**：原 `applySnapshot` 用 `pos - submitAnchors` 得到世界系位移后直接加到当前锚点；在 run/walk 摆动时提交与回读之间骨骼可旋转几十度，位移方向会落在旧骨架上。现在提交时快照骨骼旋转，回读时按 `d_cur = R_cur · R_submitᵀ · d_submit` 输运后再叠加到当前锚点（`nedoFatSnapshot.ts`）。纯函数校验：`R_submit = Rz(30°)`, `R_cur = Rz(90°)`, `d = (0.01, 0, 0)` 输出 `(0.005, 0.00866, 0)` 与解析值一致。
2. **静止/暂停姿势永不空闲**：每帧末尾都会调度下一次回读，`hasPendingReadback` 几乎恒为真，原 `tissueSettling = !readbackReady || hasPendingReadback || maxDisp > 0.5mm` 让静态场景持续渲染/模拟。现改为只等待首次回读与大于 0.5mm 的位移收敛；实测静态窗口内日志帧数 8 → 8（增量 0）。
3. **暂停动画 / 手动 scrub 后首帧回读未消费**：`manualScrubStep` 与 `useViewportSyncEffects` 的暂停分支会把 `tissueSettling` 强制置 false，导致 NeDO 在 `pose-reset` 后只跑一帧便停止，`readbackReady` 留在 false、位移未消费。两处均保留 NeDO 的「首帧回读 + 位移收敛」条件；实测 paused run 1.2 / 3.5 rad 后 `readbackReady=true`、`maxDisp` 0.13 / 0.24 mm。
4. **无笼角体素回退到跨骨骼最近顶点**：0%/0% 体型（stride=1，薄脂肪层）有 613/2527 个体素落到回退路径，原回退可能取到相邻骨骼的笼顶点。现优先同主导骨骼的最近笼顶点（`fatTetCage.ts`），0/0 笼仍为 1914 顶点 / 1962 tets。
5. **UI 降级操作**：能力不支持时（例如纯软件适配器）fallback 横幅原先不显示“Switch to XPBD”；现在该按钮始终显示，`Retry NeDO` 仅在能力支持时显示。
6. **清理 dead export**：移除无人引用的 `loadNedoWeightsModule` / `NedoWeightsModule`（`nedo-web-sim` 核心自带权重 chunk）；`FAT_CAGE_LARGE_BODY_VOXELS` 改为模块内部常量。

已确认有效并保留的原实现要点：硬件适配器门控（SwiftShader 被拒绝）、`gravity: [0,0,0]`、`kinematicInterpolation: true`、`contact.selfContact: false`、弹簧质量缩放（`m·ω²` / `2ζmω` / `m·accelLimit`）、单在途回读（`awaitingSnapshot` 保证不重复应用/丢帧）、trip 后自动释放并让 XPBD 接管、下一次 `configureBody` 重建体而不重建 World/Device。

## 3. 真实硬件 WebGPU 验证证据

**环境与适配器**：Windows + Chrome（headed），`navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })` 返回 `vendor: "amd"`, `architecture: "gcn-4"`, `shader-f16: false`, `maxStorageBuffersPerShaderStage: 16`；应用状态 `adapterLabel: "amd gcn-4"`、`precision: "fp32"`。所有数据来自当前工作树在 `http://127.0.0.1:3210`（Vite dev）上的实测。

**软件适配器门控**（headless Chrome + `--use-webgpu-adapter=swiftshader` 等 4 组参数）：适配器为 `google / swiftshader`，应用状态 `solver: "nedo"`, `nedo.mode: "fallback"`, `supported: false`, `reason: "software-adapter"`, `adapterLabel: "google swiftshader"`，UI 显示 “WebGPU is using a software adapter (NeDO requires a hardware GPU)”，XPBD 继续驱动，console error 为 0。

**笼拓扑**：
| 体型 | 体素 | stride | 格距 | 笼顶点 | tets | 移除未引用格点 | 回退体素 |
|---|---|---|---|---|---|---|---|
| 0% / 0% | 2527 | 1 | 20.0 mm | 1914 | 1962 | 613 | 613 |
| 100% / 100% | 5876 | 2 | 48.95 mm | 1357 | 1827 | 47 | 54 |
| 200% / 200% | 8482 | 2 | 57.90 mm | 1712 | 2378 | 70 | 75 |

100/100 笼：`buildMs` 约 35–51 ms，`minTetVolumeM3 = 1.95e-5`，`totalVolumeM3 = 0.0439`，`maxTetsPerCell = 2`，`pinCount = 0`，NeDO `addSoftBody` 校验通过（无 unreferenced/inverted/degenerate）。

**运动与连续性**（`?fat=F&muscle=M&solver=nedo`，每场景预热后采样窗口；位移为笼顶点/体素最大位移）：

| 场景 | 笼 | 日志帧 | 应用回读 | 平均应用间隔 | 子步分布 | 锚点步长 p50/p95/max | 位移 p50/p95/max | 回读间位移差 p50/p95/max | CPU 均值 | maxSpeed | inverted | trip / NaN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100/100 static | 1357v/1827t | 0（已空闲） | 0 | — | — | 0 | ≤0.15 mm | — | — | 0.0 m/s | 0 | 否 / 否 |
| 100/100 run | 1357v/1827t | 226 | 78 | 2.90 帧 | 3×111, 2×93, 1×22 | 61.6 / 105.2 / 112.7 mm | 8.4 / 17.8 / 24.0 mm | 12.4 / 23.8 / 29.2 mm | 1.71 ms | 4.20 m/s | 0 | 否 / 否 |
| 100/100 walk | 1357v/1827t | 211 | 68 | 3.10 帧 | 3×100, 2×77, 1×34 | 30.3 / 53.4 / 54.5 mm | 2.8 / 7.9 / 15.7 mm | 4.6 / 14.0 / 18.5 mm | 1.09 ms | 3.63 m/s | 0 | 否 / 否 |
| 0/0 run | 1914v/1962t | 151 | 56 | 2.70 帧 | 2×53, 1×33, 3×65 | 49.8 / 95.0 / 104.0 mm | 19.8 / 40.0 / 44.5 mm | 27.7 / 56.5 / 74.3 mm | 2.19 ms | 5.05 m/s | 0 | 否 / 否 |
| 0/0 static | 1914v/1962t | 4（收敛停止） | 1 | 4 帧 | 3×2, 2×2 | 0 | ≤0.3 mm | 0.26 mm | — | 0.02 m/s | 0 | 否 / 否 |
| 2/2 run | 1712v/2378t | 132 | 49 | 2.69 帧 | 3×92, 2×38, 1×2 | 72.7 / 104.3 / 111.9 mm | 7.3 / 18.7 / 20.8 mm | 10.4 / 25.2 / 30.0 mm | 1.34 ms | 4.07 m/s | 0 | 否 / 否 |
| 2/2 static | 1712v/2378t | 5（收敛停止） | 1 | 5 帧 | 3×4, 1×1 | 0 | ≤0.1 mm | 0.10 mm | — | 0.01 m/s | 0 | 否 / 否 |

- 所有场景 `nonFiniteDisp = false`、`voxGtCage = 0`（体素最大位移始终不超过笼最大位移，权重和最小/最大 1.0 / 1.00000004）、无 `tripped`、无 console error。
- 回读节奏约 2.7–3.1 帧一次（约 20–35 Hz），单在途回读；位移只在 `applied` 帧变化，非应用帧 `maxDispDelta = 0`，未见 ping-pong / 重复应用 / 跳变。上表“回读间位移差”与骨骼驱动的锚点步长（run 峰值 112.7 mm/帧）同量级且平滑衰减，最大位移远低于 0.1 m 安全限幅。
- 静止/暂停收敛：`tissueSettling` 修复后静态窗口 3.5s→5.5s 日志帧数 8→8；paused run 相位 1.2/3.5 均 `readbackReady=true`；poseCheck 手臂 120°→30° `rebuildCount` 3→4 且保持 active（`pose-reset` 重建体）。

**A/B 对照 XPBD（同机、同体型、run 4s 窗口）**：
| 体型 | XPBD 最大位移 p50 / p95 / max | NeDO 最大位移 p50 / p95 / max | 静止收敛（XPBD / NeDO） |
|---|---|---|---|
| 100% / 100% | 44.1 / 65.3 / 67.0 mm | 8.7 / 17.9 / 27.8 mm | 0.2 / 0.1 mm |
| 0% / 0% | 13.3 / 16.7 / 17.3 mm | 20.8 / 40.1 / 56.3 mm | 0.3 / 0.3 mm |
| 200% / 200% | 71.1 / 73.0 / 73.5 mm | 7.4 / 13.6 / 16.6 mm | 4.8 / 0.1 mm |

静止姿势（含 2/2）A/B 截图与位移收敛值一致；动态阶段两者形态均无飞点/撕裂，但幅度尚未对齐标定：NeDO 在 100/100 与 2/2 明显比 XPBD 更克制，在 0/0（stride=1 稀疏笼）反而更大。这是当前材料/弹簧标定的已知差异，不是数值不稳定。

**生命周期 / 求解器切换 / 降级**：
- 连续切换 `XPBD → NeDO → Legacy → NeDO → XPBD → NeDO → Legacy → XPBD → NeDO`：状态全部正确（`nedo.mode` 在 `active/off` 间切换），无 console error；首次 `createMs ≈ 1170 ms`，同页后续重建 backend `createMs ≈ 57–124 ms`；`unmount→remount`（主页面 ↔ `visual.html` 往返两次）后重新 active。
- 刷新持久化：不带 `solver` 参数重载 `/?fat=1&muscle=1`，`localStorage['soma.fatSolver'] = 'nedo'`，重载后自动 active。
- 体型变化（simGeneration/voxels 改变）收敛验证：`1/1 → 0.4/0.4 → 1.6/1.6 → 1/1 → 0/0 → 2/2 → 1/1`，`rebuildCount` 1→7，每次 `cage.stats.voxelCount === state.voxelCount` 且 `readbackReady=true`，最终回到 1/1 时笼恢复为 1357v/1827t（确定性），无错误。
- trip → XPBD 降级：DEV 下设置 `window.__nedoOverrides = { maxSpeedLimit: 0.05, diagnosticsIntervalMs: 300 }` 并启动 NeDO，约 1s 内 `mode → fallback`，`lastError = "NeDO max vertex speed 7.1 m/s exceeded limit"`，用户选择仍为 `nedo`，UI 显示 “XPBD is driving the skin (NeDO fallback)” 与 `Retry NeDO` / `Switch to XPBD`；清除覆盖后点击 `Retry NeDO` 恢复 active（`createMs ≈ 103 ms`），全程无 console error。
- `bun run lint`（`tsc --noEmit`）通过；`GITHUB_PAGES=true bun run build` 通过；首屏 `dist/index.html` 的 modulepreload 不含 NeDO chunk，`AppCore-*.js` 仅通过动态 `import('./dist-<hash>.js')` 引用 6.37 MB（gzip 4.26 MB）的 NeDO 核心+权重 chunk；默认 XPBD 页加载期间 0 个 `nedo-web-sim`/weights 请求。

**截图与报告（本地验证产物，`.playwright-cli/` 已 gitignore）**：
- 最终截图：`.playwright-cli/nedo-verify/final/`
  - `nedo-100-100-static.png`、`nedo-100-100-run.png`、`nedo-100-100-walk.png`
  - `nedo-0-0-run.png`、`nedo-0-0-static.png`、`nedo-2-2-run.png`、`nedo-2-2-static.png`
  - `nedo-100-100-run-fat.png`（隐藏皮肤、仅脂肪体素）
  - `ui-active-100-100-run.png`（Tissue solver 面板：`NeDO active · readback live · 1.70 ms/frame CPU`，`fp32 · amd gcn-4 · cage 1357v / 1827 tets · 0 pins · world 1448 ms`）
  - `ui-fallback.png`（trip 降级横幅）
  - A/B：`xpbd-100-100-run.png`、`xpbd-100-100-static.png`、`xpbd-0-0-run.png`、`xpbd-2-2-run.png`、`nedo-*-run-ab.png`、`nedo-100-100-static-ab.png`、`nedo-2-2-static-ab.png`
- 报告：同目录 `motion-report.json`、`ab-report.json`、`lifecycle-report.json`、`finalui.json`。

## 4. 已知限制与后续可做项

- **冷启动与调节成本**：首次创建世界约 1.15–1.45 s（加载/编译 NeDO 包与权重）；同页再次创建约 57–124 ms。每次体型/骨架/动画/姿势重置会在主线程重建笼并调用 `configureBody`（笼构建约 16–51 ms，另加 GPU 体重建），在高频拖动体型滑杆时可能造成卡顿。
- **回读延迟与更新频率**：GPU→CPU 回读约 2.7–3.1 帧一次，皮肤脂肪位移以约 20–35 Hz 阶梯更新（骨骼 DQS 仍逐帧平滑）。已用骨骼旋转输运消除方向过期，但跨多帧平移/相位滞后仍是近似；若需更细腻的 60 Hz 手感，可考虑位移插值/外推或 NeDO 侧的更低延迟回读方案。
- **NeDO 模式暂不支持的功能**：`activePoke`、`fatPhysics`（softness/damping/coupling/fasciaStiffness）、`jiggleScale`、皮肤→脂肪应变牵引（`computeSkinToFatCoupling`）以及脂肪体素的自碰撞/肌肉壁接触仅适用于 XPBD/Legacy；皮肤折痕、臀沟贴合与胶囊体自碰撞仍由 CPU `deformSkinMesh` 执行。`fatPhysics` 面板在 NeDO 下显示说明文案，不参与计算。
- **幅度标定**：NeDO 与 XPBD 的动态幅度尚未统一（见上表）；0/0 体型因 stride=1 且薄脂肪层有 613/2527 个回退体素，笼较稀疏、位移偏大，可在后续调整 stride/笼构造或弹簧/材料参数。
- **精度与验证范围**：本机 Radeon RX 570 不支持 `shader-f16`，仅验证了 `fp32`；f16 路径未在本机验证。浏览器实测在 Vite dev 完成；生产构建仅验证了类型/构建通过与懒加载 chunk 划分，未对 `dist` 预览页重复跑硬件 WebGPU 全套。
- **临时验证脚本**：本次验证脚本位于 `.playwright-cli/nedo-verify/`（gitignored，未提交）；`tools/inspect-sim.mjs` 已改为进程内直接驱动 Playwright 并新增 `--real-gpu`，实测 `node tools/inspect-sim.mjs --url http://127.0.0.1:3210 --real-gpu --fat 1 --muscle 1 --solver nedo --nedo-status` 在硬件适配器 `amd gcn-4` 上返回 `mode: active / readbackReady: true / invertedTetCount: 0 / cage 1357v 1827 tets`；无头模式（SwiftShader）下同一命令返回 `supported: false / reason: no-adapter` 并走 XPBD。
- `lib/NeDO-Web-Sim`（`574f9d9`）与 `lib/nedo`（`7fdfb8c`）保持只读参考，未改动。

## 5. 参考

- 本地 NeDO-Web-Sim：`lib/NeDO-Web-Sim/`（README、GUIDE、llms.txt、`src/core/World.ts` 回读/弹簧实现、`src/core/mesh/validate.ts`）
- 原始 NeDO：`lib/nedo/`
- 验证基线：`docs/verification-baseline.md`
- 切割/布料调研存档（暂缓）：`docs/nedo-cut-research.md`、`docs/cut-solver-design.md`、`docs/nedo-cloth-integration.md`
