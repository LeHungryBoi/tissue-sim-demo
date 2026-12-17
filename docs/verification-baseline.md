# 验证基线与 NeDO 布料/软体验收方案

本文件记录 2026-12-17 在 `tissue-sim-demo` 上实测的构建、性能与视觉基线，并为即将引入的实时切割布料 / 软体功能给出可执行验收方案。
所有"实测"数据均来自本仓库当前提交与本机沙箱；"建议/提案"部分已明确标注，不代表已实现。

## 0. 结论摘要

- 构建链全部通过：`bun install --frozen-lockfile`、`bun run lint`、`bun run test`、`bun run build`。
- 唯一测试 `anatomy.invariants.test.ts` 处于 `test.skip` 状态：`npm test` 实际是空网，**0 个有效断言**。
- CPU 单帧全层仿真（XPBD 含筋膜）实测 **2.95 ms（zero）～8.09 ms（highfat）**；`avg_100_100` 为 5.26 ms。
- 浏览器端 1440×960 下 `100/100` 奔跑动画稳定 **60.2 FPS**（rAF 均值 16.6 ms，p95 16.7 ms），渲染后端为 SwiftShader 软光栅。
- 截图确定性：主编辑器静态帧跨进程像素差异 **1.01%**（均值通道差 0.016）；同进程两次截屏 **1.54%**（均值 0.104）。`visual.html` 4 秒静置后仍差 **33.1%**，不可直接用作像素基线。
- 因此新增布料/软体的验收必须采用「状态等价 + 容差像素对比」，不能假设像素级完全一致；且 **3–6 ms 的新增预算在 avg/highfat 体型上已无空间**，需要按体型分档或 LOD。

---

## 1. 环境与运行时

| 项 | 值 |
|---|---|
| 平台 | linux x86_64，5 vCPU（Intel Xeon Platinum 8582C），10 GB 内存 |
| 权威运行时 | Bun 1.4.5（本机原未安装，经 `npm i -g bun` 获得） |
| 回退运行时 | Node v22.23.4 / npm 10.9.9 |
| 依赖安装 | `bun install --frozen-lockfile` 成功，187 包，214 s，阻止 2 个 postinstall |
| WebGL | Chromium Headless Shell 143.0.7499.4（playwright 1.57.0 自带），ANGLE + Vulkan SwiftShader，`WebGL 2.0` |
| 物理路径 | CPU/WASM（`WebAssembly.Module` 可用，13 个 f32 内核走 SIMD 路径） |

npm 回退注意：全新环境中直接 `npm install` 报 `ERESOLVE`——`package.json` 固定 `esbuild@^0.25.0`，而 vite 8 的 peer 要求 `esbuild@^0.27||^0.28`。Bun 忽略该 peer 冲突；Node 回退需 `npm install --legacy-peer-deps`。

---

## 2. 基线结果

### 2.1 构建链

| 命令 | 结果 | 耗时 |
|---|---|---|
| `bun run lint`（`tsc --noEmit`） | 通过，无输出 | 1.37 s |
| `bun run test`（`tsx --test anatomy.invariants.test.ts`） | `ok 1 # SKIP`，0 pass / 0 fail | 0.69 s |
| `bun run build`（vite 8.4.1） | 通过；`dist` 4.7 MB | 1.45 s |

构建产物要点：`assets/src-DzqJYGO2.js` 1,234.02 kB（gzip 342.30 kB），`AppCore` 100.19 kB（gzip 21.82 kB），>500 kB 告警属既有状态。

### 2.2 CPU 性能基线（`tools/perf-benchmark.ts`）

命令：`bun run bench -- --presets all --solver both --frames 50 --out docs/baselines/perf-baseline.json`（warmup=10，basePitch=0.02）。
机器可读结果见 [perf-baseline.json](computer:///workspace/tissue-sim-demo-ucidw6ro/docs/baselines/perf-baseline.json)。

| 预设 | 体素 | 外皮顶点 | 三角形 | 构建总耗时 | XPBD 全层 mean | XPBD p95 | XPBD 无筋膜 | Legacy 全层 |
|---|---|---|---|---|---|---|---|---|
| zero_0_0 | 2,687 | 10,108 | 20,224 | 1,889 ms | **2.95 ms** | 3.70 ms | 2.38 ms | 5.07 ms |
| lean_10_10 | 3,671 | 11,040 | 22,076 | 2,332 ms | **3.65 ms** | 4.64 ms | 2.96 ms | 5.78 ms |
| avg_100_100 | 6,473 | 14,852 | 29,700 | 2,373 ms | **5.26 ms** | 8.24 ms | 4.24 ms | 8.70 ms |
| heavy_150_180 | 8,107 | 20,540 | 41,084 | 3,536 ms | **7.02 ms** | 7.72 ms | 5.56 ms | 11.06 ms |
| highfat_190_80 | 11,077 | 19,608 | 39,232 | 3,411 ms | **8.09 ms** | 9.31 ms | 6.68 ms | 13.23 ms |

XPBD 阶段热点（`avg_100_100`）：deformSkin 1.82 ms（35%）> fatSolver 1.12 ms > fascia 1.02 ms > 其他合计约 1.3 ms。RSS 154–258 MB。

该结果与 `ARCHITECTURE.md` 记录的"纯仿真单帧 ≤3~6 ms"基本吻合（本机 `lean` 3.65 ms、`avg` 5.26 ms），说明基线处于文档预期区间内。

### 2.3 视觉基线（`tools/visual-inspector/render.mjs`）

- 结果：`status: success`，浏览器错误 0、警告 0，22 张 PNG + `report.json`。
- 覆盖：主编辑器 100/100 手臂 0°/90°/180° 全身与肩部特写、`visual.html` 皮肤/线框/肌肉/骨架/组合视图、8 档体型矩阵。
- 输出目录：[artifacts/visual-inspector](computer:///workspace/tissue-sim-demo-ucidw6ro/artifacts/visual-inspector)。

### 2.4 `tools/inspect-sim.mjs` 颗粒化检视基线

命令（单次调用同时设定体型、半透明、隐藏图层、区域镜头）：

```bash
node tools/inspect-sim.mjs --boot --boot-port 4174 \
  --mode poseCheck --fat 1.5 --muscle 1.8 --skin-opacity 0.9 \
  --hide fat,muscles --region chestFront --hide-ui --name baseline-chest
```

返回状态断言正确：`bodyFat=1.5`、`muscleMass=1.8`、`skinOpacity=0.9`、`layers.fat=false`、`layers.muscles=false`、`mode=poseCheck`、`voxelCount=8107`、`vertexCount=20540`、总重 329.96 kg；截图非空且为胸部特写。

产物：[baseline-chest.png](computer:///workspace/tissue-sim-demo-ucidw6ro/artifacts/inspect-sim/baseline-chest.png)、[baseline-chest-report.json](computer:///workspace/tissue-sim-demo-ucidw6ro/artifacts/inspect-sim/baseline-chest-report.json)。

已知缺陷：脚本写盘后不退出（实测 5 min 03 s，其中抓图约 35 s），`errors` 字段把 console 日志路径误报为错误，`--hide-ui` 的选择器与真实 HUD 不匹配（截图里 UI 仍可见）。

### 2.5 帧节奏基线（Chromium 实测）

| 场景 | 帧数 | mean | p50 | p95 | max | FPS |
|---|---|---|---|---|---|---|
| `avg 100/100` + run 动画，1440×960，vsync | 362 | 16.6 ms | 16.7 ms | 16.7 ms | 16.8 ms | 60.2 |
| 同上，`--disable-gpu-vsync --disable-frame-rate-limit` | 356 | 16.89 ms | 17.2 ms | 17.5 ms | 21.9 ms | 59.2 |

headless 下解帧率上限无效，只能证明"当前不丢帧"，无法反推 GPU 余量。

### 2.6 截图确定性实测

固定 `?fat=1&muscle=1&mode=poseCheck&pose=armSweep&armDeg=45&running=0&grey=1&region=fullFront`，1440×960，DPR=1，1440×960 截图：

| 对比 | 差异像素 | 占比 | 均值通道差 | 最大通道差 |
|---|---|---|---|---|
| 同进程相隔 1.5 s | 21,331 | 1.54% | 0.104 | 192 |
| 跨进程重开页面 | 14,018 | 1.01% | 0.016 | 192 |
| `visual.html` 同进程相隔 1.5 s | 457,531 | 33.10% | 17.10 | 193 |

结论：主编辑器静态姿势已接近确定（差异集中在轮廓抗锯齿，均值差接近 0）；`visual.html` 在 4 s 静置后仍在收敛，必须等重建完成并冻结帧后才能作为基线。数据见 [determinism-report.json](computer:///workspace/tissue-sim-demo-ucidw6ro/artifacts/determinism/determinism-report.json)。

---

## 3. NeDO 布料/软体验收方案

### 3.1 帧预算模型

两层约束，缺一不可：

1. **模块独立预算**：新增布料/软体每帧 CPU 时间——稳态 ≤ **3 ms**，切割/拖拽事件帧 ≤ **6 ms**。
2. **全链路预算**：`stepAnatomyViewportFrame` 的总 CPU 时间 ≤ **10 ms**（60 FPS 下给渲染留 ≥6.7 ms）。

用实测基线换算剩余空间（XPBD 全层 + 新增预算）：

| 预设 | 现有 | +3 ms | +6 ms | 判定 |
|---|---|---|---|---|
| zero_0_0 | 2.95 | 5.95（36%） | 8.95（54%） | 可全量启用 |
| lean_10_10 | 3.65 | 6.65（40%） | 9.65（58%） | 可全量启用 |
| avg_100_100 | 5.26 | 8.26（50%） | 11.26（68%） | 仅 3 ms 稳态，峰值需降迭代 |
| heavy_150_180 | 7.02 | 10.02（60%） | 13.02（78%） | 必须局部激活 / 降低布料分辨率 |
| highfat_190_80 | 8.09 | 11.09（67%） | 14.09（85%） | 同上，禁止全量布料 |

**判定规则**：`bun run bench` 新增 `clothStep` 阶段，`mean ≤ 3 ms` 且 `p95 ≤ 6 ms` 为通过；同时该预设全层总耗时超过「基线的 1.15 倍」即失败。超标时只能通过 LOD（仅切割邻域活跃、远端刚性蒙皮）解决，不允许放宽阈值。

### 3.2 确定性截图协议

1. 用 URL/桥接固定全部状态：`fat`、`muscle`、`mode=poseCheck`、`pose`、`armDeg`、`running=0`、`speed=0`、`phase/frame` 定值、`region`、`grey=1`。
2. 固定视口 1440×960、`deviceScaleFactor=1`、`animations: 'disabled'`。
3. 隐藏 HUD（当前应改用真实容器，或在测试桥增加 `hideUi`；不要依赖现有 `--hide-ui` 选择器）。
4. 等待条件：canvas 就绪 + `getState()` 关键字段等于目标值 + 连续两次截屏差异 ≤ 阈值（等价于"物理已停"）。
5. 采集两次（同进程 + 跨进程），两次都要过阈值，防止偶发。

对比阈值（提案，基于 2.6 实测噪声）：

| 指标 | 主编辑器静态 | 布料新增后 | 说明 |
|---|---|---|---|
| 差异像素占比 | ≤ 2% | ≤ 3% | 实测噪声上限 1.54% |
| 均值通道差 | ≤ 0.5 | ≤ 1.0 | 实测 0.016–0.104 |
| 人体区域轮廓 IoU | ≥ 0.995 | ≥ 0.99 | 需按掩膜统计，排除 HUD |

`visual.html` 必须先把重建与平滑跑完（观察 `getStats()` 稳定 + 连续两帧一致），否则当前 33% 的差异会让阈值失效。

### 3.3 验收用例矩阵（提案）

| 编号 | 场景 | 固定参数 | 期望 |
|---|---|---|---|
| C1 | 布料静止稳态 | `avg 100/100`，无切割，6 s | 无抖动，顶点位移 ≤ 0.1 mm/帧，单帧 CPU ≤ 3 ms |
| C2 | 单次直线切割 | `lean`，胸部区域一刀 | 切缝两侧顶点分离，无 NaN，切缝外顶点位移 ≤ 0.5 mm |
| C3 | 连续多点切割 | `avg`，3 刀/秒，持续 3 s | 无穿模、无爆炸（最大位移 < 50 mm/帧），峰值帧 CPU ≤ 6 ms |
| C4 | 大体重 LOD | `highfat` | 自动降级（局部激活），总 CPU ≤ 10 ms，帧率 ≥ 60 FPS |
| C5 | 与既有软体耦合 | `avg`，切割 + run 动画 | 外皮/筋膜/肌肉层级顺序不反转，肩部区域无撕裂跳变 |
| C6 | 图层/分区隔离 | 左右臂交替切割 | 对侧无位移（≤ 0.01 mm），5 个解剖区隔不串权 |

### 3.4 回归项清单

| 编号 | 回归项 | 判据 | 工具 |
|---|---|---|---|
| R1 | 既有软体性能 | 各预设 XPBD 全层 mean ≤ 基线 ×1.15 | `perf-benchmark.ts` + `docs/baselines/perf-baseline.json` |
| R2 | 布料预算 | 稳态 mean ≤3 ms，p95 ≤6 ms | benchmark 新增 `clothStep` 阶段 |
| R3 | 帧节奏 | 6 s 采样 p95 ≤16.8 ms；切割期间无 >33 ms 连续两帧 | Chromium rAF 采样脚本 |
| R4 | 视觉回归 | 8 张固定机位截图过 3.2 阈值 | `visual-inspector` + 像素对比 |
| R5 | 运行时错误 | console error 0，WebGL 上下文存活 | `render.mjs` 的 `browserErrors` |
| R6 | 拓扑不变量 | 切割后无 NaN、无零面积三角形、边界边数等于预期切缝长度 | 纯 CPU 断言（新工具，非测试文件） |
| R7 | 层级/分区 | 肌肉 < 筋膜 < 外皮顺序保持；左右区隔互不影响 | 数值 + 截图 |
| R8 | 内存与零分配 | RSS 增量 ≤50 MB；600 帧 heap 增长 <5 MB | benchmark 的 `memoryMb` + heap 采样 |
| R9 | 构建门禁 | lint/test/build 全绿；主 chunk gzip ≤375 kB（现 342.3 kB，+10%） | CI |

体重漂移网目前是 `test.skip`，R6/R7 不能依赖 `npm test` 提供保护；在布料合并前应以工具方式（`tools/snapshot-body-weight.ts` 或 bench 几何字段）人工复核质量守恒。

### 3.5 CI 工作流接入点

现有 4 条相关流水线：`deploy-pages.yml`（lint/test/build）、`visual-inspector.yml`（截屏）、`export-*.yml`、`cleanup-exports.yml`。

1. **`deploy-pages.yml`**：在 `Run anatomy simulation tests` 之后插入 CPU 门禁，复用同一份 `bun install` 缓存：

```yaml
      - name: CPU performance gate
        run: |
          bun run bench -- --presets lean_10_10,avg_100_100,highfat_190_80 \
            --solver xpbd --frames 50 --json --out artifacts/perf-ci.json
```

   门禁比较逻辑建议内联在 `node -e`（不新增测试文件），以 `docs/baselines/perf-baseline.json` 为参照，按 1.15 倍判定。注意 GH Runner 比本机慢：首次接入先记录一次 runner 基线，之后按"同 runner 相对基线 ×1.15"判定，避免绝对毫秒误杀。

2. **`visual-inspector.yml`**：`paths` 增加 `src/anatomy/cloth/**`、`src/scene/**cloth*`、`src/components/Viewport3D.tsx`；在渲染步骤后追加 C1–C6 场景，并把"两次采集 + 像素对比"作为独立 step（阈值 3.2）。该工作流已有 `ubuntu-24.04` + 20 min 上限，可直接复用。

3. **可选新增 `cloth-acceptance.yml`**：`workflow_dispatch` + 触碰布料路径时触发，matrix 分 `cpu-gate`（bun，无 Chromium）与 `visual-gate`（playwright 1.57，SwiftShader）；`concurrency` 复用 `tissue-sim-visual-inspector` 组，产物保留 7 天。

4. **不接入项**：`export-*/cleanup-exports` 与仿真无关，保持不动；`vendor-anatomy-assets` 只在资源路径变化时触发。

---

## 4. 可执行验证清单

### 4.1 纯 CPU（无 WebGL 也可跑）

```bash
bun install --frozen-lockfile
bun run lint          # 期望：exit 0，无输出
bun run test          # 期望：1 skipped（当前无有效断言）
bun run build         # 期望：dist 4.7 MB，主 chunk gzip ≈342 kB
bun run bench -- --presets all --solver both --frames 50 \
  --out docs/baselines/perf-baseline.json   # 期望：数值落在第 2.2 节 ±15%
bun run compare-skin -- --compare tests/baselines/highfat_190_80.sksn  # 未在本回合执行，待补
```

### 4.2 需要 Chromium（playwright 1.57 + SwiftShader）

```bash
cd tools/visual-inspector && npm install && npx playwright install chromium
npm run render        # 期望：22 张 PNG，report.json status=success，browserErrors=[]
```

颗粒化检视（现已改为进程内驱动 Playwright，无需全局 `playwright-cli`；`--real-gpu` 启动本机 Chrome/Edge headed 以使用硬件 WebGPU）：

```bash
node tools/inspect-sim.mjs --boot --boot-port 4174 --mode poseCheck \
  --fat 1 --muscle 1 --skin-opacity 0.9 --hide fat,muscles \
  --region chestFront --name baseline-chest
```

注意：早期 `playwright-cli` 版本的挂起/共享配置冲突问题已随重写消除。

### 4.3 布料功能合并前的必跑项

- R1/R2/R9（CPU，CI 必跑）
- R3/R4/R5（Chromium，CI 必跑）
- R6/R7（纯 CPU 工具，合并前人工执行一次并归档 JSON）
- R8（bench 1 次 + 600 帧 heap 采样）

---

## 5. 本回合工具与工作流效率问题

1. Bun 未预装，需 `npm i -g bun`（8 s）；CI 通过 `oven-sh/setup-bun@v2` 规避，本地/Agent 环境应预置。
2. `package.json` 的 `esbuild@^0.25.0` 与 vite 8 的 peer 冲突，导致文档承诺的 npm 回退路径开箱即挂，建议升级该 devDependency 或写入 README（本次未改）。
3. `inspect-sim.mjs` 写盘后挂起 5 min，需外层 timeout；其依赖的 `playwright-cli` 未在任何 package.json 中声明，全新环境无法直接运行。（已修复：改为进程内 Playwright，复用 `tools/visual-inspector` 依赖。）
4. `inspect-sim.mjs --hide-ui` 选择器与真实 HUD 不匹配，截图仍带 UI，直接影响确定性对比；`errors` 字段会把 console 日志路径误判为错误。
5. `visual-inspector/render.mjs` 硬编码 `bun run dev`，npm 回退环境无法执行。
6. `playwright-cli` 使用单一浏览器配置目录，并发会话直接失败；调试期间出现过 daemon 5000 ms 连接超时，需重试或清理 `/tmp/playwright-cli/<hash>`。（已修复：`inspect-sim.mjs` 不再依赖 `playwright-cli`。）
7. `visual.html` 4 s 静置后仍有 33% 像素差，现有截屏流程缺少"重建完成/帧冻结"等待条件，视觉基线不可重复。
