# NeDO 接入进度与现状（P1-5 接手记录）

> **当前状态（2026-12-17）：NeDO 标记为不可用 / 未工作。** 软体路径仍会让皮肤顶点抖动/拉飞，产品上通过 `src/anatomy/nedo/nedoStatus.ts` 的 `NEDO_SOLVER_ENABLED = false` 统一关闭：UI 入口禁用并显示 “NeDO (not working)”，视口与 runtime 强制回退 XPBD。修复后只需翻转该开关（并重新验证 P1-5/P1-6/P1-8）。

> 更新时间：2026-12-17
> 依据：`docs/nedo-integration-plan.md`、`docs/nedo-p0-probe-and-tasks.md`、`docs/tet-cage-p1-2.md`、`docs/verification-baseline.md`，以及真实 GPU 浏览器实测。

## 0. 分支与仓库清理

- 从已删除的 fork 分支 `origin/trae/agent-7b2cf254f607cfe6` 恢复了 `nedo-p1-5.patch`（基于 `eda76f4`，5 commits / 40 files / +3719 -107），已在干净 `main` 上 `git am` 应用。
- 从其他 fork 分支恢复并保留以下文档，随后删除全部分支：
  - `docs/verification-baseline.md`（来自 `trae/agent-86e1d1a467de44a1`）
  - `docs/nedo-cut-research.md`、`docs/cut-solver-design.md`（来自 `trae/agent-2b29e768be77c56a`，仅存档研究；当前任务明确切割不在范围内）
  - `docs/nedo-cloth-integration.md`（来自 `trae/agent-ea901173f20a1c6a`，仅存档研究）
- 已删除远端分支：`experiment/nedo-softbody-solver`、`trae/agent-1ad2bf012f656cba`、`trae/agent-2b29e768be77c56a`、`trae/agent-7b2cf254f607cfe6`、`trae/agent-86e1d1a467de44a1`、`trae/agent-ea901173f20a1c6a`。当前仅保留 `main`。
- 按 `lib/voxel_ray_traversal` 同样的嵌套普通 git clone 方式，把调研仓库克隆在 `lib/`（非 submodule，作为嵌套 gitlink 记录）：
  - `lib/NeDO-Web-Sim` → `https://github.com/scottstts/NeDO-Web-Sim.git` @ `574f9d9`
  - `lib/nedo` → `https://github.com/zhojyu/nedo.git` @ `7fdfb8c`

## 1. 当前已完成与验证

- `bun install --frozen-lockfile`、`bun run lint`、`bun run test`（0 active assertions）、`GITHUB_PAGES=true bun run build` 均通过。
- `bun tools/validate-tet-cage.ts --presets lean_10_10`：`unreferenced=0 / inverted=0 / degenerate=0`，ghost=90，tet 4315，pinFallback 362（默认体型阈值 0.8 全不命中，按最深层 10% 兜底）。
- XPBD 基准已重跑（本机 Radeon RX 570 / Chrome，headless 环境下测量，供相对回归参考）：
  - `lean_10_10`：avg 10.77 ms（baseline 3.65 ms）
  - `avg_100_100`：avg 14.79 ms（baseline 5.26 ms）
  - 差值主要来自本机/headless 环境；P1-8 需要用同机同条件 A/B 比较相对偏差。
- P1-5 真机链路已验证部分：
  - 默认 XPBD；未点击 NeDO 前不加载 `nedo-web-sim` chunk（按需动态 import）。
  - WebGPU capability probe 成功（Chrome 149 / ANGLE D3D11 / Radeon RX 570，`navigator.gpu.requestAdapter()` 可用）。
  - 切到 NeDO 后按需创建 World：实测 `createMs` 约 1.1–1.8 s（本机明显快于 P0 的 SwiftShader 4–5 s），无 console error。
  - 切回 XPBD：solver 恢复 `xpbd`，NeDO 状态回到 `off`，旧行为恢复；localStorage `soma.fatSolver` 持久化生效。
  - 慢/NaN 守卫已实测可触发：速度异常时自动进入 `shadow`，`lastError` 上报，用户选择仍保持 `nedo`，皮肤回退 XPBD 驱动。

## 2. 本次发现并修复的 P1-5 问题

1. **默认重力导致软体下落/爆炸**：`nedoWebGpuBridge` 创建 World 时未设置 `gravity`，NeDO 默认 `[0, -9.81, 0]`。已改为 `gravity: [0, 0, 0]`、`kinematicInterpolation: true`、`contact.selfContact: false`；并用 `renderExport: false`、`fixInvertedRestTets: true` 减少无效管线且修正反面 tet。
2. **静止姿态与绑定姿态不一致**：体素笼静止位置来自绑定 A-pose，而 NeDO 启动/切换时锚点处在当前动画姿态，导致首帧巨大拉伸与速度尖峰。已让 `createNedoSoftLayer` 使用当前锚点（含 shard ghost 偏移）作为初始位置与静止形状；旋转不变弹性使同骨 tet 在动画中保持零应力。
3. **静态停格只跑一帧导致首帧回读未消费**：`holdAnimFrame` 下 `tissueSettling` 在首帧后清零，渲染循环停止，NeDO 的 1 帧延迟回读没有机会消费。待继续处理（需要在等待首次回读/守卫状态时保持 requestRender 或明确静态首帧预热策略）。
4. **状态遥测不刷新**：`useNedoRuntime` 的 `avgFrameMs` 只在首帧渲染时计算一次；已补充节流（250 ms）的 `lastStepMs`、`readbackReady`、`maxDispM`、`invertedTetCount`、`maxSpeed`、`nanDetected` 到 `NedoUiStatus`，并同步刷新 `avgFrameMs`；异步诊断刷新从 2 s 改为立即 + 1 s。
5. **奔跑失稳 / 网格炸裂（已解决主因，仍有 80 mm 限幅）**：修复重力与初始姿态并加入真实带入 Chrome 验证后，定位到多帧 GPU 回读延迟导致 snapshot 与 anchor 错位，以及显式外力驱动/稀疏弹簧/翻转守卫导致的滞后与失稳。当前方案：
   - 改用 NeDO 原生 `world.addSpring` + `setSpringTargets(..., { teleport: true })` 的隐式锚点弹簧（`addVertexSprings` / `setVertexSpringTargets`），每个真实笼顶点一个弹簧；弱耦合/零体积顶点与 shard ghost 改为固定 pin 到锚点（含 ghost 相对父顶点静止偏移）。
   - 回读对齐：`scheduleNedoReadback` 在成功入队时记录该帧锚点快照 `pendingAnchors`，`writeNedoVoxelDisp` 用 pending snapshot 的相对位移再 rebase 到当前锚点，解决 GPU 回读延迟 >1 帧时的错位（这是网格拉飞的直接原因）。
   - 弹簧频率受限于 NeDO 将弹簧作为显式梯度力（非 Hessian），经真实 GPU 调参取 w = 100–260 rad/s、ζ ≤ 0.55、maxForce = m·2500；`tetInversionGuard` 保持开启；`solverIterations` 2、`fixedDt` 1/120、`maxSubsteps` 2；`simDt` 上限 1/60。
   - 守卫阈值：绝对顶点速度包含奔跑步态本身（实测 4–12 m/s），`NedoBudgetGuard` 的 `maxSpeedLimit` 改为 25 m/s（仍能捕获数百 m/s 的数值爆炸）；慢守卫 6 ms × 8 帧保留。
   - 真实 headed Chrome（Radeon RX 570，~80 FPS）实测：切到 NeDO 保持 `active` >12 秒（600+ 帧），`avgFrameMs ≈ 4.1–5.4 ms`，`invertedTetCount ≈ 0–6 / 4343`，无 NaN、无 console error；静态切 NeDO 后启动奔跑 8 秒保持 active，切回 XPBD 正常、持久化正常。
   - 遗留：奔跑峰值下弹簧跟踪滞后约 10–15 cm，`maxDispM` 仍顶到 80 mm 安全限幅（视觉上已稳定平滑，不再炸裂）；需在 P1-6/P1-8 用 A/B 决定放宽限幅或改为相对位移输出。
6. **UI 降级提示误报（已修复）**：此前 `ControlDockNedo` 用 `lastError` 同时判断创建失败与守卫降级，导致守卫降级时误显示红色 “NeDO world failed”。现仅 `mode === 'off' && lastError` 显示创建失败；守卫降级显示琥珀色横幅并附带原因（慢/速度/NaN），明确说明“皮肤已由 XPBD 驱动，但 solver 选择仍保留 NeDO”，提供 Rebuild NeDO / Switch to XPBD。
7. **工作流修复**：`tools/visual-inspector/render.mjs` 新增 `SOMA_REAL_GPU=1` 开关，使用 headed Chrome + 真实 GPU（WebGPU）而非默认 SwiftShader ~7 FPS，避免物理/回读时序判断被软件渲染帧率扭曲。

## 3. 后续计划（按任务顺序）

1. **P1-5 收尾**：真实 60 FPS 奔跑已稳定（active >600 帧，无 NaN / 无穷降级）；静态单帧停格的首次回读预热仍待优化；`maxDispM` 的 80 mm 限幅在奔跑峰值饱和，需在 P1-6/P1-8 决策。
2. **P1-6**：`applySkinPullForces` + 逐顶点力限幅（`DEFAULT_SKIN_PULL_LIMIT_N = 1.5 N`）已接入；待用 A/B 决定 80 mm 皮肤位移 clamp 是否放宽/改为相对位移输出。
3. **P1-8**：同机 A/B（NeDO vs XPBD）：静态 RMS ≤ 1 mm、奔跑偏差 ≤ 10%、p95 帧时间 ≤ 6 ms；输出 `invertedTetCount`、`maxSpeed`、`avgFrameMs`。
4. **P1-9**：更新 `NOTICE`（Apache-2.0 归属），核对 `nedo-web-sim` 版本锁定与构建产物许可声明，权重不重复打包。
5. **P2**：将 tet cage 接入 `stepFatSimulation`（或 NeDO 路径共享拓扑），追加 `FAT_STATE_STRIDE` / 预留 1.25× arena，加入 per-family `stiffFactor`，用 A/B 决定 4× 体积上限。
6. **真机守卫/资源**：真实 GPU 每帧计时（含 GPU 同步口径）、连续切换 dispose/leak 测试、慢/NaN 守卫在真实步进下的回归。
7. **不改范围**：布料切割/撕裂暂缓，等待参考实现；NeDO 无 cut/tear API。

## 4. 参考文档索引

- 方案与调研：`docs/nedo-integration-plan.md`
- P0 探测与任务清单：`docs/nedo-p0-probe-and-tasks.md`
- 四面体笼：`docs/tet-cage-p1-2.md`
- 验证基线：`docs/verification-baseline.md`
- 切割研究存档（暂缓）：`docs/nedo-cut-research.md`、`docs/cut-solver-design.md`
- 布料接入研究存档（暂缓）：`docs/nedo-cloth-integration.md`
- 本地调研源码：`lib/NeDO-Web-Sim`、`lib/nedo`、`lib/voxel_ray_traversal`
