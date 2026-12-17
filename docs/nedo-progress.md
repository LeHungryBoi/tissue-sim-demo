# NeDO 接入进度与现状（P1-5 接手记录）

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
5. **奔跑/骨骼运动仍会失稳（未解决）**：修复重力与初始姿态后，静态画面 `invertedTetCount=0`，但开启 `run` 动画后：
   - `maxDispM` 持续顶到 80 mm 限幅；
   - `maxSpeed` 达到 14.9–41.7 m/s（后续加入显式外力后可达数百 m/s），触发守卫 `顶点速度 ... 超过 8 m/s` 降级 `shadow`，用户选择仍保持 `nedo`、皮肤回退 XPBD；
   - 已尝试：
     - pin-only（深层 10%）：快速骨骼/低速渲染帧下 pin 目标逐帧位移过大（实测 0.1–0.3 m/帧），软体被拉扯失稳；
     - 全顶点锚点弹簧-阻尼外力（force-driven，已落地 `computeNedoAnchorForces` + `applySkinPullForces`，读取 `includeVelocities: true` 回读速度）：在 headless 7 FPS（`simDt` 被钳制到 1/60）下回读延迟多帧，显式弹簧存在相位滞后与超调，仍会触发慢/NaN 守卫；
     - 每帧 `body.reset()` 做移动坐标系 rebase：可稳定跟随时钟，但单次 reset 开销 4–14 ms（超过 6 ms 预算），已放弃；
   - 当前决定：保留 force-driven 实现与 80 mm 安全限幅，慢/NaN 守卫继续降级到 XPBD shadow；`simDt` 上限从 0.05 收紧为 1/60，保证 NeDO 120 Hz × 2 子步覆盖一帧。
   - 下一步：需要在真实 60 FPS 下重测（排除 headless 7 FPS 的多帧回读延迟），并继续校准牵引力/阻尼或引入更低开销的锚点相对坐标系方案；之后再重新评估 80 mm 位移上限是否保留/收紧。

## 3. 后续计划（按任务顺序）

1. **P1-5 收尾**：解决奔跑失稳（重点排查真实 60 FPS 下的回读延迟/牵引力标定，或低开销锚点相对坐标系）；验证皮肤确实由 NeDO 位移驱动（`readbackReady=true`、`maxDispM > 0` 且受控）、切回 XPBD 正常、无 console error；静态/动态都稳定。
2. **P1-6**：`applySkinPullForces` + 逐顶点力限幅（`DEFAULT_SKIN_PULL_LIMIT_N = 1.5 N`）已接入；待稳定后决定 80 mm 皮肤位移 clamp 是否保留/收紧（当前实测会饱和，需在稳定后用 A/B 决定）。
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
