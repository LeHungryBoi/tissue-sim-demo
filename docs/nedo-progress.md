# NeDO 接入进度与验证记录（可选 WebGPU 脂肪笼求解器）

> 状态（2026-12-17）：**NeDO 已重新接入并可用**，作为可选求解器（XPBD / Legacy / NeDO，默认仍为 XPBD）。旧版 `src/anatomy/nedo/**`、`tetCage*.ts`、`anchorSpawn.ts`、`nedoWebGpuBridge.ts`、`nedoBudgetGuard.ts`、`ControlDockNedo.tsx` 与对应旧文档已删除，当前实现为新的「粗格四面体笼 + 锚点弹簧 + 离屏 WebGPU 软体 + 骨骼坐标系位移输运」方案。

## 1. 当前实现结构

- `src/anatomy/fatTetCage.ts`（578 行）：脂肪体素 → 粗格四面体笼。格点按主导骨骼分组，**tet 只连接同一主导骨骼的格点**，因此任何姿势下每个 tet 都是刚体运动，不会折叠/翻转；自动剔除未引用格点（NeDO 拒绝零质量顶点）。默认 `stride = voxels > 4200 ? 2 : 1`、`pinFraction = 0`。体素通过 8 角三线性归一化权重映射到笼位移；无笼角可用的体素回退到「优先同主导骨骼」的最近笼顶点。
- `src/anatomy/fatCageCoupling.ts`：`computeFatCageAnchors` 按主导骨骼矩阵计算笼锚点；`applyFatCageDisplacement` 将笼位移写回 `FatSimBuffers.voxelDisp/skinDisp/voxelWorldPos`。
- `src/scene/nedoFatBackend.ts`（557 行）：离屏 WebGPU `World`/`SoftBody`/锚点弹簧/`ringSize=3` 回读流，以及 `setPhysics/getPhysics/getInfo().physics` 实时参数接口（材料经 `SoftBody.setMaterial`、弹簧经 `SpringHandle.setStiffness/setDamping/setMaxForce` 原地更新，不重建 World/体）；`src/scene/nedoFatSnapshot.ts`（195 行）：快照、trip 数据与骨骼坐标系位移输运；`src/scene/nedoFatMonitor.ts`（126 行）：NaN / deviceLost / contactOverflow / maxSpeed / invertedTets 监控与节流诊断。
- `src/anatomy/nedoPhysics.ts`（64 行）：NeDO 可调参数的唯一来源——`DEFAULT_NEDO_PHYSICS`、`NEDO_PHYSICS_RANGES`（经真机标定的安全范围）与 `normalizeNedoPhysics/resolveNedoPhysics`。字段与后端映射：`stiffnessKPa`→`youngModulus = kPa×1000`、`dampingRate`→`dampingRate`、`poissonRatio`→`poissonRatio`、`tetherOmega`→弹簧 `ω`（`stiffness = m·ω²`）、`tetherZeta`→弹簧 `ζ`（`damping = 2ζmω`）、`maxDisplacementM`→回读逐顶点截断。
- `src/scene/viewportNedoStep.ts`：共享锚点阶段 → 每帧 `backend.setPhysics(resolveNedoPhysics(props.nedoPhysics))`（值未变时为 no-op，绝不触发重建）→ 笼/体按需构建 → `backend.step` → 位移写回；仅当 `solver='nedo'`、硬件能力 `supported`、backend 存活且未 trip 时接管脂肪分支，否则帧循环自动走 XPBD。
- `src/components/ControlDockPreview.tsx`：`solver='nedo'` 时显示 6 项 NeDO 实时调参滑杆（Stiffness / Damping / Poisson ν / Tether Strength / Tether Damping / Max Disp）+ `Reset NeDO`，带 tooltip 与修改高亮；`xpbd` 时仍显示原 4 项 `fatPhysics` 滑杆。状态在 `useAnatomyEditorState` 中持久化到 `localStorage['soma.nedoPhysics']`（读取/更新均经 `normalizeNedoPhysics` 截断），`window.__somaEditor.setParams({ nedoPhysics })` 与 `getState().nedoPhysics` 同步暴露，用于自动化验证。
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
7. **NeDO 路径原先无可调参数**：旧实现只显示固定说明文案，材料/弹簧值全部硬编码，`fatPhysics` 滑杆在 NeDO 下隐藏。现新增 `nedoPhysics` 状态、持久化、测试桥字段与 6 项实时滑杆；后端通过 `SoftBody.setMaterial`（材质缓冲在下一步重新上传）与 `SpringHandle` setter（`constraintsDirty` 重建约束缓冲）原地生效，`configureBody` 始终读取当前 `this.physics`（姿势重置/动画/体型重建不会回到旧默认值），静止姿势下调参也会通过 `useViewportSyncEffects` 唤醒一帧结算。显式 `window.__nedoOverrides` 物理字段保持锁定，UI 调参不会覆盖验证用覆盖值。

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

**NeDO 实时调参验证（2026-12-17，真实硬件 WebGPU `amd gcn-4` / fp32，复用常驻会话 `tools/live-page.mjs`，URL `?fat=1&muscle=1&solver=nedo&animation=run`）**：
- 范围校准：在 0/0、100/100、2/2 三种体型上对每个参数做单独扫描，最终确定安全范围 `stiffnessKPa 5–30`、`dampingRate 0–4`、`poissonRatio 0.20–0.46`、`tetherOmega 90–240 rad/s`、`tetherZeta 0–0.40`、`maxDisplacementM 0.02–0.15 m`。更宽的旧候选范围在 0/0（stride=1 稀疏笼）上会漂移并长期顶到 0.1 m 位移限幅（例如 `stiffness 60 kPa` 59% 帧饱和、`poisson 0.48` 57% 帧饱和、`tetherOmega 40–80` 8–100% 帧饱和），`tetherZeta ≥ 0.75` 则因锚点粘滞滞后导致 100/100 顶到限幅；收窄后所有体型/极值组合均不饱和、无 NaN/trip/inverted。
- 100/100 实时滑动（每次改动后采样 1.8 s，`rebuildDelta` 恒为 0，`invertedTetCount = 0`、`nonFinite = 0`、`mode = active`、console error 0）：
  | 配置 | 笼位移 p50 / p95 / max (mm) | 饱和帧比 | 备注 |
  |---|---|---|---|
  | default (20 kPa, 1.1, 0.44, 120, 0, 100 mm) | 8.6 / 18.1 / 20.1 | 0 | 基线 |
  | Stiffness 5 kPa | 9.1 / 21.5 / 25.4 | 0 | 更软，峰值/变化增大 |
  | Stiffness 30 kPa | 8.6 / 15.6 / 20.8 | 0 | 更硬，p95 下降 |
  | Damping 0 / 4 | 10.0 / 19.5 / 23.5 vs 8.3 / 22.0 / 23.8 | 0 | 阻尼影响高频/峰值 |
  | Poisson 0.20 / 0.46 | 9.3 / 18.5 / 21.8 vs 9.3 / 15.6 / 21.2 | 0 | 低泊松更易变形 |
  | Tether 90 rad/s | 15.4 / 21.8 / 31.8 | 0 | 明显更松、滞后增大 |
  | Tether 240 rad/s | 3.4 / 7.8 / 11.2 | 0 | 更紧跟随，幅度约降 4.5× |
  | Zeta 0.40 | 35.0 / 54.5 / 56.1 | 0 | 粘滞阻尼产生更大滞后 |
  | Max Disp 20 mm | 8.5 / 16.7 / 20.0 | 3% | 限幅生效，最大位移被钳到 20 mm |
  | combo-soft（5kPa, damp0, ν0.2, ω90, ζ0.4） | 45.9 / 72.5 / 77.7 | 0 | 极端组合仍稳定 |
  | combo-firm（30kPa, damp4, ν0.46, ω240, ζ0.4） | 16.8 / 31.6 / 37.8 | 0 | 极端组合仍稳定 |
- 其他体型（同样 13 组极值/组合，全部 `rebuildDelta = 0`、`invertedTetCount = 0`、`nonFinite = 0`、`mode = active`、无饱和（除主动设置 20 mm clamp 时限幅生效），0/0 笼 1914v/1962t、2/2 笼 1712v/2378t）：0/0 默认 p50/p95/max = 22.5/41.1/45.4 mm，`tether 90` 47.7/61.6/76.7 mm、`tether 240` 5.4/12.1/14.5 mm、`combo-soft` 40.1/67.6/78.0 mm、`combo-firm` 15.5/34.5/37.1 mm；2/2 默认 6.0/11.4/13.5 mm，`tether 90` 13.0/27.3/30.4 mm、`tether 240` 2.3/6.2/8.2 mm、`combo-soft` 48.3/68.0/71.6 mm、`combo-firm` 17.1/23.8/28.3 mm。
- 实时生效证据：`getInfo().physics` 与 `body.material`（`youngModulus = stiffnessKPa×1000`、`poissonRatio`、`dampingRate`）随滑杆即时变化且 `rebuildCount` 不变；DOM 原生 range input 输入（27 kPa、ζ 0.24）同步到 state/localStorage/material；XPBD↔NeDO 切换后 NeDO 面板隐藏/恢复、数值与材质保持；`Reset NeDO` 重置 state、localStorage、slider 与 `body.material` 回默认且不重建；静态姿势收敛后日志帧数为 0，改滑杆唤醒 1 帧更新材质并重新收敛（无重建）；刷新 `/?fat=1&muscle=1` 后从 `soma.nedoPhysics` 恢复全部参数且初始体直接使用恢复后的材质；DEV 下 `window.__nedoOverrides = { springOmega: 90 }` 将 `tetherOmega` 锁定为 90，UI 改为 200 时后端仍保持 90，而 `stiffnessKPa` 仍可实时改为 27（材质 27000）。
- 视觉对照（同相位 `phase ≈ 1.0`，`.playwright-cli/nedo-tuning/`）：`100-100-run-default.png`、`100-100-run-soft-5kPa.png`、`100-100-run-firm-30kPa.png`、`100-100-run-zeta-0.40.png` 可见胸/上臂轮廓在软硬度与锚点阻尼间的差异（ζ0.40 下垂/滞后最明显）；`ui-nedo-controls.png` 为右侧面板 NeDO 控件截图；`body-0-0-run-default.png`、`body-2-2-run-default.png` 为 0/0 与 2/2 默认截图；完整数据见 `live-verify.json`（以及前期扫描 `live-matrix.json`、`live-bounds.json`）。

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
- **NeDO 模式暂不支持的功能**：`activePoke`、XPBD `fatPhysics`（softness/damping/coupling/fasciaStiffness）、`jiggleScale`、皮肤→脂肪应变牵引（`computeSkinToFatCoupling`）以及脂肪体素的自碰撞/肌肉壁接触仅适用于 XPBD/Legacy；皮肤折痕、臀沟贴合与胶囊体自碰撞仍由 CPU `deformSkinMesh` 执行。NeDO 下 XPBD `fatPhysics` 滑杆隐藏，改用独立的 6 项 `nedoPhysics` 实时调参（Stiffness/Damping/Poisson/Tether Strength/Tether Damping/Max Disp，持久化于 `soma.nedoPhysics`）。
- **调参语义与标定范围**：`Tether Damping` 直接驱动 NeDO 弹簧的 `damping = 2ζmω`（局部速度阻尼），在大幅快速骨架运动下会表现为粘滞滞后而非单纯减少回弹，因此上限限制在 0.40；`stiffnessKPa` 上限 30 kPa、`poissonRatio` 上限 0.46、`tetherOmega` 下限 90 rad/s 是为避免 0/0 稀疏笼在 4 次迭代下顶到位移限幅而标定的；`maxDisplacementM` 仍是读回端的硬钳制，若用户调到 20 mm 会主动削平较大幅度。密度、`strainDamping`、`springAccelLimit`、`fixedDt` 固定为内部标定值，暂不暴露。
- **幅度标定**：NeDO 与 XPBD 的动态幅度尚未统一（见上表）；0/0 体型因 stride=1 且薄脂肪层有 613/2527 个回退体素，笼较稀疏、位移偏大。现在可通过 NeDO 面板实时调节材料/锚点弹簧参数；stride/笼构造与默认标定仍可在后续调整。
- **精度与验证范围**：本机 Radeon RX 570 不支持 `shader-f16`，仅验证了 `fp32`；f16 路径未在本机验证。浏览器实测在 Vite dev 完成；生产构建仅验证了类型/构建通过与懒加载 chunk 划分，未对 `dist` 预览页重复跑硬件 WebGPU 全套。
- **临时验证脚本**：早期验证脚本位于 `.playwright-cli/nedo-verify/`，调参验证脚本与产物位于 `.playwright-cli/nedo-tuning/`（均 gitignored，未提交）。调参验证复用常驻会话 `tools/live-page.mjs`（`127.0.0.1:9333`，硬件 GPU），未反复启动/关闭 Chrome；`tools/inspect-sim.mjs` 仍保留作为单命令回退工具。
- `lib/NeDO-Web-Sim`（`574f9d9`）与 `lib/nedo`（`7fdfb8c`）保持只读参考，未改动。

## 5. 参考

- 本地 NeDO-Web-Sim：`lib/NeDO-Web-Sim/`（README、GUIDE、llms.txt、`src/core/World.ts` 回读/弹簧实现、`src/core/mesh/validate.ts`）
- 原始 NeDO：`lib/nedo/`
- 验证基线：`docs/verification-baseline.md`
- 切割/布料调研存档（暂缓）：`docs/nedo-cut-research.md`、`docs/cut-solver-design.md`、`docs/nedo-cloth-integration.md`


## 6. 2026-12-18 手感标定：NeDO 脂肪的幅度、深度分布与回弹（并行分支 `nedo-feel`）

> 分支 `nedo-feel`（worktree `D:/Project/tissue-sim-demo-nedo`）。现场反馈：① 选 NeDO 后身体几乎不动、没有 XPBD 的弹跳；② 加载后前几秒胸在晃，随后胸变僵、四肢反而更晃（swing 热力图可见）；③ 把参数拉到最软也到不了热力图的红色段。

### 6.1 根因

1. **系绳过紧**：旧默认 `tetherOmega 120 rad/s`（19 Hz）+ `ζ 0`。隐式欧拉幅值因子 `1/sqrt(1+ω²dt²)=0.83`，且 NeDO 每子步从 `log_scale=ln(1e-4)` 起步、每次迭代最多 +1（`nnFinish.wgsl` / `network.py`），4 次迭代单子步修正上限约 8.5 mm；笼被钉死在骨骼上（100/100 run p50 10 mm，XPBD 62 mm）。
2. **“前几秒正常、之后突变”= XPBD→NeDO 交接**：`solver=nedo` 时 `useNedoRuntime` 先异步加载 `nedo-web-sim` 权重并 `createWorld`（实测 createMs≈1.25 s，加模块加载约 1–3 s），期间 `isNedoSoftStepActive` 为 false，帧循环照常跑 XPBD（胸厚脂晃、四肢薄脂紧，符合直觉）；backend 就绪后切到 NeDO。不是运行几秒后 NeDO 内部发生重建（`rebuildCount` 始终为 1）。
3. **NeDO 之前对所有笼顶点用同一 ω**：肢体锚点线速度远高于躯干，统一下四肢滞后反而最大（ω52 实测速度 1：torso 均 14.1 mm，arms 28.2 mm，legs 24.7 mm；速度 0.4：torso 3.8 / arms 8.7 / legs 7.7 mm），交接后热力图从“胸热”翻成“四肢热”。XPBD 不是这样：它有 ① 随深度增大的顺应性 `complianceGain=(1−0.88s)(0.18+1.25·tNorm)·jScale` 与 `ω_xpbd=(28+48s)(1−0.34·tNorm)`；② 逐体素局部摆动上限 `rawCap = 6mm + 0.78·muscleDist ≈ 9 + 86·tNorm mm`（薄脂 1–2 cm、厚脂 6–8 cm）——实测 XPBD 100/100 速度 1 体素均位移 torso 8.1 / arms 9.4 / legs 9.7 mm、峰值 torso 67 / arms 27 / legs 71 mm，速度 0.4 峰值仍 52/18/51 mm。
4. **慢放（speed 0.4）下 NeDO 衰减更狠**：统一下速度 0.4 的 lag 只剩 0.27×（3.8 vs 14.1 mm），所以热力图几乎全蓝；此时即便把 `tetherOmega` 拉到下限 25 也只有 max 67 mm（< 红色阈值约 75 mm，图例 80 mm 满量程 × 0.94）。
5. **弹簧阻尼是“绝对速度”拖拽**：`energyConstraints.wgsl` 的 `f = k·(p−target) + damping·(p−pPrev)/dt` 不含目标速度项，主运动下 ζ 越大会线性增加滞后（ω70：ζ0→28.8 mm，ζ0.5→87 mm 顶限幅），因此 ζ 只作小幅回弹控制（默认 0.18），主杠杆是 ω 与局部限幅。
6. **上游资料**：NeDO = Neural Deformable Optimizer（Jingyu Zhou / Chenyang Zhou / Junjie Cao，大连理工；Miles Macklin / Anka He Chen，NVIDIA），经 `newton-physics/newton-neural` PR #8 以 `SolverNeDO` 接入 Newton（未合并）；软体推荐 `fixedDt 1/300`、`solverIterations 5–8`、E 10–500 kPa、`dampingRate 0.1–1.0`；权重只用 15 件单层衣物 + 56 段人体动作自监督训练（训练阻尼率 0），体四面体软体为零样本泛化。本机 RX 570 上 2/2 笼（2363v/3412t）4 次迭代/1/180 已吃满 GPU 队列（回读约 10 Hz），6 次迭代会把回读卡死，维持 `1/180 + 3 子步 + 4 迭代`。

### 6.2 改动（全部在 `nedo-feel` 分支）

- `fatTetCage.ts`：新增 `FatTetCage.meanDepthT`（全体素均值）与 `FatTetCage.vertexDepthT`（逐笼顶点按体素→笼权重加权的 tNorm，tNorm = clamp((muscleDist − 4mm)/110mm, 0, 1)）。实测 100/100 区域中位数：torso 0.169、arms 0.182、legs 0.164（p90 0.41/0.25/0.36）。
- `nedoPhysics.ts`：新默认 `{ stiffnessKPa: 20, dampingRate: 0.45, poissonRatio: 0.44, tetherOmega: 36, tetherZeta: 0.18, maxDisplacementM: 0.10 }`；范围 `tetherOmega 10–90`、`tetherZeta 0–0.40`、`dampingRate 0–2`（其余不变）。新增：
  - `computeNedoBodyTetherScale(meanT)`：meanT≤0.2 时 `clamp(1+16(0.2−meanT),1,3.3)`，否则 `1+2.8(meanT−0.2)`（0/0→3.2，100/100→1.03，200/200→1.56）。
  - `computeNedoTetherOmega(base, meanT, localT)`：`min(190, base × body × local)`，`local = clamp(max(sqrt(0.495 / xpbdWeight(t)), 1+16(0.24−t)), 0.35, 3.2)`，`xpbdWeight=(0.18+1.25t)/(1−0.34t)²`：浅层（<0.24）收紧至 3.2×，深层按 XPBD 顺应性反平方根放松（0.24→1×，0.6→0.58×，1→0.39×）。
  - `computeNedoLocalDispCap(maxDisp, localT) = maxDisp × clamp(0.11+0.85·t, 0.12, 1)`：复现 XPBD `rawCap` 的逐顶点回读限幅（`maxDisplacementM` 现在是最厚脂肪的限幅）。
- `nedoFatBackend.ts`：`configureBody` / `setPhysics` 逐顶点重算有效 ω（`recomputeVertexOmega`），弹簧 `k=m·ω_c²`、`c=2ζm·ω_c` 实时生效；`getInfo().tetherOmegaRange` 暴露 min/max/mean。
- `nedoFatSnapshot.ts`：`applyReadback` 的逐顶点截断改用 `computeNedoLocalDispCap(maxDisplacementM, cage.vertexDepthT[i])`。
- `index.ts`、`types.ts`、`ControlDockPreview.tsx` tooltip 同步。XPBD/Legacy 路径零改动。

### 6.3 实测（硬件 WebGPU `amd gcn-4` fp32，100/100 run，位移 mm；XPBD 为同机对照）

| 场景 | XPBD（体素均/峰值） | NeDO 新默认（笼顶点均/峰值） | 总体 maxDisp p50/p95/max |
|---|---|---|---|
| 100/100 speed1 | 均 8.1/9.4/9.7，峰 67/27/71 | torso 8.8 / arms 16.1 / legs 14.6，峰 56/39/79（ω 15–127） | 45 / 79 / 79（XPBD 均 61.6、峰 71.7） |
| 100/100 speed0.4 | 均 4.6/3.5/3.7，峰 52/18/51 | 2.5 / 5.5 / 4.8，峰 25/23/24 | 15 / 23 / 25 |
| 100/100 最软 speed0.4（ω10、ζ0、E5、damping0，MaxDisp 150） | — | 26.7 / 28.2 / 28.8，峰 126/58/118（ω 4–33） | 98 / 118 / 126 → 胸/腿触发红色段（≥75 mm） |
| 同上但 MaxDisp 默认 100 | — | 22.3 / 22.5 / 23.8，峰 96/39/79 | 79 / 96 / 96 → 胸口等厚脂点变红 |
| 0/0 speed1 | mean 13.9 / p50 14.5 / p95 17.9 / max 18.3 | 峰 14/17/23（ω 104–190） | p50 12 / p95 18 / max 23 |
| 200/200 speed1 | mean 70.4 / p50 70.6 / p95 72.7 / max 73.2 | 峰 56/73/96（ω 23–190） | p50 72 / p95 96 / max 96 |

- 区域行为与 XPBD 同向：胸/臀（深层 tNorm 大）峰值 56–79 mm 明显高于手臂（39 mm 且受局部限幅 ~14–24 mm 压制），不再出现“四肢比胸还晃”的反转。
- 极端设置：新增 `tetherOmega` 下限 10 后，speed 0.4 慢放也能顶到 96–126 mm，热力图红色段（75–80 mm）会出现；`maxDisplacementM=150` 时覆盖更广。
- 回弹：100/100 run 暂停瞬间位移方向余弦 53.4mm(0.61)→56.9(−0.93, ≈50ms 反号过冲)→22.0(−0.13)→19.5(0.32)→25.4(0.36)→6.6→…约 0.3 s 衰减。
- 稳定性：全场景 `nonFiniteDisp=0`、无 trip、`invertedTetCount=0`、console error 0；`tsc --noEmit` 与 `vite build` 通过。
- 已知限制：① 交接窗口（首次加载约 1–3 s 的 XPBD 预热）仍在，之后物理特性已与 XPBD 同向，但幅度/相位仍不完全相同；② 2/2 回读受本机 GPU 限制约 10 Hz，画面呈台阶更新；③ `Max Disp` 现在语义是“最厚脂肪的限幅”，薄脂自动取更小局部限幅。
