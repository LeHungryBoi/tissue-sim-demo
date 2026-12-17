# NeDO 仿真整合调研与架构方案

> 范围：只做调研与方案，不改产品代码。基线事实来自本仓库实测（Bun 1.4 + `tools/perf-benchmark.ts`）与两套 NeDO Web 实现、论文与上游参考实现源码。
> 结论以实际读到的源码/页面产物为准，未验证处显式标注。

---

## 0. 结论先行

1. **NeDO 的核心不是"布料的某个新算法"，而是"把求解器迭代本身换成 GNN"**：网络只读增量势梯度与其历史，输出一步顶点位移；因此它和现有 XPBD 是**替代关系**，不是可叠加的模块。
2. **两套 Web 实现都是 WebGPU compute 实现**，没有 WASM/WebGL2 compute 路径。本仓库 `src/scene` 固定使用 `THREE.WebGLRenderer`（[viewportSceneSetup.ts](file:///workspace/tissue-sim-demo-wjkhflap/src/scene/viewportSceneSetup.ts#L66)），因此 NeDO 只能以「离屏 WebGPU 设备 + 异步回读」的形态接入，属于**可选增强能力**，必须有 XPBD 回退。
3. **"实时可切割布料"在两套 Web 实现里都不存在**：`nedo-web-sim` 的 `World`/`DeformableBody` API 没有切割或拓扑修改接口；`zhoujingyu.com/nedo` 的交互 demo 只有 Manipulation / Cloth / Sphere / Squishy Ball 四种模式，其求解 bundle 内 `cut / tear / fracture / remesh` 整词 0 命中，`stitch` 只出现在布料着色器的下摆缝线纹理，`topology` 全部是渲染管线的 `triangle-list`；论文与项目页里的撕裂、穿刺、玻璃破碎只是**离线视频结果**；上游 `zhojyu/nedo` 仓库也没有 remesh/撕裂实现。切割必须由本仓库在应用层自行工程化（见 §3.5）。
4. **性能上不能"加一段"，必须"换一段"**：实测本仓库 XPBD 全链路已占 3.53 ms（lean）/ 5.66 ms（avg），p95 4.01 / 6.17 ms。NeDO 单次迭代约 206 K FLOPs/顶点，11 K 皮肤顶点 × 多迭代会直接超预算；可行形态是**粗 tet 笼（3–6 K 节点）+ 现有 CPU 蒙皮**。
5. **推荐路线**：P0 能力探测 → P1 独立布料层（含预裂缝切割）→ P2 脂肪软体 NeDO 模式（A/B、可回退）→ P3 软组织切口重建 → P4 收敛。全部通过 `fatSolver`/`nedoMode` 特性开关隔离，任何阶段失败都可零代码回退到 XPBD。

---

## 1. 调研对象与取证清单

| 对象 | 实际读到的东西 | 许可 | 对本方案的用处 |
|---|---|---|---|
| `github.com/scottstts/NeDO-Web-Sim` @0.6.1 | 已克隆：`src/core/{World.ts,types.ts,gpu/*.wgsl}`, `docs/design.md`, `GUIDE.md`, `llms.txt`, `src/three/ThreeBinding.ts`, `src/webgl/index.ts`, `src/core/mesh/*` | Apache-2.0 | 唯一可复用的 Web 实现；给出 API 契约、缓冲区布局、每帧管线、预算参数 |
| `zhoujingyu.com/nedo/` | 页面 HTML + `_astro/SimulationExamples...js` + 动态加载的 `solver.Cfgt_1tK.js`（minified，无许可声明） | 无（不可复用） | 仅用于确认：交互 demo 为 WebGPU GNN、支持 iterations 5/10/20/30 与 mesh 2K/3K/4K、**无切割** |
| NeDO 论文 PDF（大连理工 + NVIDIA） | 增量势公式、9 通道特征、`k_his=3`、无监督训练、5/20 迭代对比、110 K 参数 | 论文 | 算法语义与网络结构依据 |
| `github.com/zhojyu/nedo`（上游简化实现） | `README.md`、`nedo/model.py`、`nedo/solver/*`、`nedo/energy/*` | Apache-2.0 | 确认无 remesh/撕裂代码；能量项与 DAT 出处 |
| 本仓库 | 实测 + 源码阅读（见 §3.1） | — | 预算、集成点、边界 |

工程实现要点（来自 `docs/design.md`，已核对源码结构）：

- 每个 compute stage **≤ 8 storage buffer**（WebGPU baseline），权重打平成 1 个 buffer（113,574 参数，FP32 443.65 KiB）；
- 一整帧 `substeps × iterations` 编进 **1 个 `GPUCommandEncoder` + 1 次 `queue.submit()`**，内层零 CPU 同步，条件刷新用 `dispatchWorkgroupsIndirect`；
- 静止弹性梯度走「单元角点梯度 + 静态 CSR 顶点 gather」保证确定性，只有动态接触用 CAS 浮点原子加；
- 顶点标志位（pinned / solverGroup / bodyId / selfContact / sleeping）位压缩进 `w` 通道，零额外 buffer。

---

## 2. 能力拆解

### 2.1 统一求解骨架（布料与软体共用）

隐式欧拉的增量势最小化：

```
X^{t+1} = argmin_X  G(X) = 1/(2h²)·‖X − Y‖²_M + E(X)
Y = X^t + h·V^t + h²·a_g          （惯性预测）
X^{t,(k+1)} = X^{t,(k)} + ΔX^{t,(k)}   （k = 0..K−1，K 运行时指定）
```

- 初值：VBD 自适应重力初始化（按顶点上一步沿重力方向的加速度缩放重力项），可选 `inertial` / `gravity`；
- **网络只吃梯度**：节点特征 `f_i = [g_i, g_i^{(k-1)}, …, g_i^{(k-3)}, Δx_i^{(k-1)}…]`（9 通道，`k_his=3`），整窗用当前梯度的 RMS 归一化，历史位移除以 `scale`；
- 每步结束后**立即做 DAT 截断**，再进入下一次迭代（这是"不锁死且无穿插"的关键）；
- 历史（last_gradient / last_update / log_scale）跨时间步保留，仅在 `reset()` 或拓扑变化时清空。

网络结构（`docs/design.md` §3.2 与 `src/core/cpu/nnRef.ts` 对应）：

| 段 | 形状 | 备注 |
|---|---|---|
| 输入 | 9 | 当前梯度、上一步梯度、上一步位移/scale，`10·tanh(z/10)` 软截断 |
| 编码器 | 9→96→96 + SiLU | `LayerNorm(ε=1e-5)` |
| 图块（1 跳） | 邻域均值 + 自环 → 96→96 投影 + `96→384→96` GELU | 只做 **1 次** message passing，无 attention |
| 方向头 | 96→96→3 + tanh | 输出单位化方向 |
| 尺度头 | 组内 96 维均值 → 96→96→3，`2tanh(·/2)−1` | 更新 `log_scale`，clamp 到 `[−20, 2.0]`，并受 DAT 位移球预算约束 |
| 参数 | 113,574 | FP32/FP16 权重，FP16 只用于 GNN，物理/DAT/归一化保持 FP32 |

### 2.2 布料

数据结构：

| 量 | 形状/内容 | 用途 |
|---|---|---|
| 顶点 `pos` | `vec4<f32>`：xyz + 质量 | 惯性项、pin 掩码 |
| 顶点标志 `candPin.w` | bit0 pinned / bit1..14 solverGroup / bit15 inactive / bit16..27 bodyId / bit28..31 selfContact、isSurf、disabled | 单遍内区分 body/组/睡眠 |
| 面 `triangles` | `u32×3F` | 膜能量、法线、接触 |
| 每面静态量 | `Dm⁻¹`(2×2)、`A0` | 膜梯度（一次计算，CSR gather） |
| 每条内边（hinge） | `(i,j,k,l)`、`L0`、`θ0` | 二面角弯曲 |
| 接触对 | VT / EE 两套 pair 列表 + 计数溢出 | DAT 与 barrier |
| 渲染映射 | `renderToSim`（UV 缝焊接） | 高模渲染 / 低模仿真 |

能量：膜（Neo-Hookean 去掉 log 项，`triKe`/`triKa`）、hinge 弯曲（`edgeKe` + 可选静息角）、旋转不变的 Rayleigh 应变率阻尼（`strainDamping`，极端应变饱和）、接触 barrier + C¹ 平滑库仑摩擦、缝合（`addStitch`）、抓取/弹簧（`grab`，支持半径 patch 与重心权重、`maxForce`）。

### 2.3 软体（四面体）

| 量 | 内容 |
|---|---|
| `tetrahedra` | `u32×4T`，附 `fixInvertedRestTets` |
| 每 tet 静息量 | `Dm⁻¹`(3×3)、`V0` |
| 每 tet 材质 | `tetDensity`、`tetStiffnessScale`（逐 tet 密度/刚度场） |
| 包络 | `computeBarycentricEmbedding`：渲染顶点 → (tet, 4 重心权重) |

能量：Stable Neo-Hookean（Smith 2018，含 `lameShift`）、`P = μF + λ(J−α)C` 的解析梯度、Rayleigh 阻尼、`tetInversionGuard`（C¹ 软 barrier + 三次 Bézier **Tet-DAT** 截断）、接触与摩擦同上。

### 2.4 切割：真实状态（重要纠正）

| 检查点 | 结果 |
|---|---|
| `World` 公开方法（`src/core/World.ts`） | `addCloth / addSoftBody / removeBody / addStitch / grab / setPinTargets / setEnabled / reset / setMaterial`，**无 cut / split / remesh / setTopology** |
| `types.ts` 检索 `topology` | 只出现在"无需重建拓扑"的注释里（`setEnabled`、PD 驱动目标） |
| 交互 demo bundle 检索（`solver.*.js` / 主 bundle） | `cut / tear / fracture / remesh` 整词 0 命中；`stitch` 仅出现在布料着色器的下摆缝线纹理（`stitchCoord`/`stitchDash`）；`topology` 均为渲染管线 `triangle-list`；模式仅 Manipulation / Cloth / Sphere / Squishy Ball |
| 上游 `zhojyu/nedo` 检索 `tear|puncture|fracture|remesh` | 0 命中；`nedo/model.py` 只在构建时算一次拓扑 |
| 论文/项目页 | 撕裂、钉刺、球击穿、玻璃碎裂仅作为**离线泛化演示视频** |

**可用结论**：NeDO 网络本身与拓扑无关（只吃梯度），所以"切开之后继续用同一权重求解"在算法上成立；但**引擎侧的拓扑重建（空间哈希、CSR、pair 列表、DAT 缓冲）没有任何现成实现**，必须自己做，而且这是本仓库集成里最贵的一步。

### 2.5 与本仓库现状的结构性冲突

| NeDO 的前提 | 本仓库现状 | 影响 |
|---|---|---|
| WebGPU compute | 固定 `WebGLRenderer`，物理全在 CPU/WASM | 需要离屏 WebGPU 设备 + 回读桥 |
| 布料是三角网格 | 没有布料层；外皮是 Surface Nets 水密三角网格 | 布料要新建；外皮不能直接当 cloth |
| 软体是 SNH 四面体 | 脂肪是 CUBE2 体素晶格 + 自研 XPBD 约束（软膝、胶原牵拉、筋膜偏置、肌肉耦合） | 本构模型不等价，只能替代或标定，不能"接上就算" |
| 求解器吃梯度 | XPBD 用约束投影，无全局能量 | 无法把 XPBD 约束原样喂给 NeDO（除非在 WGSL 里重写能量） |
| 拓扑不可变（单 body） | 关节姿态每帧变化，但拓扑不变 | 姿态驱动可行；切割不可行，需重建 |

---

## 3. 模块级整合方案

### 3.1 现状基线与实测数字

`bun tools/perf-benchmark.ts --solver xpbd`（本机，Node 26.3）：

| 预设 | 体素 | 皮肤顶点 | 总耗时 | p95 | Fat | Skin | Fascia | 肌肉形变 | 皮肤→脂肪 | 肌肉求解 | Pose |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lean_10_10 | 3,671 | 11,040 | 3.53 ms | 4.01 ms | 0.43 | 1.04 | 0.74 | 0.52 | 0.38 | 0.27 | 0.14 |
| avg_100_100 | 6,473 | 14,852 | 5.66 ms | 6.17 ms | 1.14 | 1.77 | 1.15 | 0.61 | 0.54 | 0.30 | 0.16 |

拓扑规模与**重建代价**（`/tmp` 临时脚本，pitch=0.017，仅供量级参考）：

| 体型 | 体素 | 约束边 | 四面体 | `buildFatConstraintTopology` | `createFatSimBuffers` |
|---|---|---|---|---|---|
| lean | 6,103 | 14,282 | 1,126 | **9.88 ms** | 14.96 ms |
| avg(高脂) | 19,987 | 91,167 | 17,272 | **41.48 ms** | 54.16 ms |

→ **"切一刀就重建整个脂肪拓扑"是 10–50 ms 级卡顿**，这直接决定了 §3.5 的切割策略。

### 3.2 边界与门面设计

```text
UI (React)  ──────────────►  src/anatomy/index.ts  (类型 + 求解器入口)
                                   │
                                   ▼
                        src/anatomy/nedo/*        纯领域：描述符、锚点、切割拓扑、回退决策
                                   │  只依赖抽象接口 NedoBackend
                                   ▼
src/scene/index.ts  ────►  src/scene/nedoWebGpuBridge.ts  平台层：WebGPU 设备、世界、回读、管线预热
                                   │
                                   ▼
                        nedo-web-sim (WebGPU)  ⇄  GPU
```

新增文件（全部 < 500 行，职责单一）：

| 文件 | 层 | 职责 |
|---|---|---|
| `src/anatomy/nedo/nedoTypes.ts` | 领域 | `NedoCapabilities`、`NedoSoftLayerDesc`、`NedoClothLayerDesc`、`NedoCutEvent`、`NedoDiagnostics`、`NedoMode`（`off` / `shadow` / `active`） |
| `src/anatomy/nedo/nedoBackend.ts` | 领域 | 抽象接口（不出现 `three`/`GPU*` 类型），供 scene 注入实现、供无 GPU 的调试替身实现 |
| `src/anatomy/nedo/nedoSoftLayer.ts` | 领域 | 脂肪体素 → tet 描述符；复用现有锚点阶段；`nedoPos → voxelDisp` 写回 |
| `src/anatomy/nedo/nedoClothLayer.ts` | 领域 | 布料面板网格生成、pin 集、缝合表、自碰撞组 |
| `src/anatomy/nedo/nedoCut.ts` | 领域 | 预裂缝切分、缝合释放、重建计划（含代价估算与节流） |
| `src/scene/nedoWebGpuBridge.ts` | 平台 | `createWorld()`（内部离屏设备）、`warmPipelines`、`AsyncReadbackBridge` 环、设备丢失/`nanDetected` 事件、诊断快照 |
| `src/scene/viewportNedoStep.ts` | 平台 | 帧内单段调用 + 预算守卫 + 自动降级 |
| `src/components/ControlDockNedo.tsx` | UI | 模式开关、迭代/网格档位、切割工具、诊断读数 |

门面增量（保持"UI 只经门面"）：

```ts
// src/anatomy/index.ts 追加
export type { NedoMode, NedoCapabilities, NedoDiagnostics } from './nedo/nedoTypes';
export { createNedoSoftLayer, stepNedoSoftLayer, readNedoVoxelDisp } from './nedo/nedoSoftLayer';
export { createNedoClothLayer, applyNedoCut } from './nedo/nedoClothLayer';
export { planNedoCut } from './nedo/nedoCut';

// src/scene/index.ts 追加
export { createNedoViewportBridge, type NedoViewportBridge } from './nedoWebGpuBridge';
export { stepNedoViewportStage } from './viewportNedoStep';
```

> 现状说明：`src/scene/*` 已经大量直接 `import '../anatomy/softBody'` 等内部模块（`viewportFrameStep.ts` 有 8 处）。本方案**不发起大规模重构**，新代码沿用既有风格：scene 可直接 import `anatomy/nedo/*` 的实现，但 UI/hooks 只从门面取类型与入口。

### 3.3 线 A：布料层（最低风险，先落地）

- 载体：手术铺巾 / 弹力绷带 / 皮肤瓣。**不把外皮网格当布料**（外皮是水密闭合流形 + 6 体素绑定，语义冲突）。
- 网格：`createClothGrid` 或从面板参数生成，2–3 K 顶点；`weldSurfaceMesh` 后 `renderToSim` 回映到渲染网格。
- 驱动：把现有 `SelfCollisionContext` 的胶囊代理逐帧转成 NeDO 胶囊 collider（同一份骨段数据，保证视觉/物理一致），遵守契约：`position = 0.5(a+b)`，`rotation = qNow · qBind⁻¹`（**不是**骨骼世界四元数）。
- 钉扎：领口/腰部一圈 `pinnedVertices` + 每帧 `setPinTargets`（世界坐标由 DQS 计算），配合 `kinematicInterpolation: true` 在 60 Hz 驱动、内部 1/240 子步插值。
- 帧序列（`stepAnatomyViewportFrame` 内新增一段，位于肌肉求解之后、皮肤形变之前）：

```
evaluateAnimationPose → boneSkinMatrices
  → updateSelfCollisionContext（复用，产出胶囊）
  → nedoBridge.syncColliders(capsules, teleport?)
  → cloth.setPinTargets(pinIdx, worldPins)          // 0 分配
  → nedoBridge.advance(dt)                          // 1 encoder / 1 submit
  → readback（上一帧快照）→ cloth geometry.position/normal.needsUpdate
```

- 视觉：直接写 Three.js `BufferAttribute`（WebGL 路径本就是异步环回读，1 帧延迟），布料在强运动下延迟 16 ms 不可感知；**不要**给布料做 CPU 后处理（会破坏 NeDO 的无穿插保证）。

### 3.4 线 B：脂肪软体 NeDO 模式（A/B，可回退）

关键洞察：本仓库的皮肤**已经**通过 `UnifiedSkinMeshData.voxelIndices/voxelWeights`（6 体素权重）与脂肪体素绑定，`deformSkinMesh` 只消费 `voxelDisp`。因此 NeDO 只需要把体素位置算出来，**皮肤/筋膜/热力图链路一行不用改**。

实现拆解：

1. **抽锚点阶段**：把 [softBody.ts#L482-L630](file:///workspace/tissue-sim-demo-wjkhflap/src/anatomy/softBody.ts#L482-L630) 的 "Stage 1: Bone → Muscle → Fat anchor"（DQS + 肌肉膨起 + 锚点加速度限幅）抽成导出函数 `computeFatAnchorStage(sim, voxels, boneSkinMatrices, muscleSim, dt, resetMotion, tuning)`；XPBD 与 NeDO 两条路径共用，行为零变化。
2. **构造软体**：体素晶格 → `SoftBodyDescriptor`
   - `positions` = `soa.restPos`
   - `tetrahedra` = 现有 `tetrahedra`（CUBE2 对角剖分），先用 `fixInvertedRestTets: true`
   - `material` = `{ density: 916, youngModulus: 8_000…20_000, poissonRatio: 0.45, strainDamping: 0.002 }`（脂肪极软，需标定）
   - `tetStiffnessScale` = 由 `soa.stiffness`/`fasciaBias` 映射（刚度笔刷与筋膜偏置得以保留，是该方案唯一能继承现有"手感"的通道）
   - `selfContact: false`（体素晶格内部无自交需求，省一半开销），跨体/跨肢用 `collisionGroup/Mask` 隔离
3. **驱动方式二选一**（需 P2 实测决定）：
   - (a) **pin 驱动**：刚度 > 阈值的体素（贴骨/深筋膜）作为 pin，目标 = 锚点世界坐标。稳定、跟随骨骼精确；缺点是 pinned 集合被冻结，晃动只发生在自由体素上。
   - (b) **弹簧/外力驱动**：`setVertexForces` 注入 `k·(anchor−x) + c·(v_anchor−v)`。全自由，手感接近现状；缺点是 1/120 大步长下显式弹簧易抖。
   - 建议默认 (a)，把 (b) 作为"更软"档位。
4. **回写**：读回 `nedoPos` → `voxelDisp = nedoPos − anchorWorldPos` → `skinDisp = voxelDisp + muscleOffset` → 继续调用现有 `deformSkinMesh`（[skinDeformation.ts](file:///workspace/tissue-sim-demo-wjkhflap/src/anatomy/skinDeformation.ts#L27)）。皮肤 6 体素插值、真皮膜 GS、折痕松弛、自碰撞全部保留。
5. **耦合**：`skinPullForce`（真皮膜牵引）→ `setVertexForces`（限幅后），肌肉膨起已在锚点阶段进入 `muscleOffset`。**闭合耦合必须限幅**，否则 1/120 下正反馈。
6. **开关**：`FatSolverMode = 'xpbd' | 'legacy' | 'nedo'`，`compare.html` 已经是双视口 A/B 台，直接作为验收载体；切换时复用现有 `resetFatSimBuffers` + `rebuildSimulationsForRuntime` 路径，避免历史混用。

### 3.5 线 C：可切割（分三级，按代价递增）

| 级别 | 做法 | 单次代价 | 适用 |
|---|---|---|---|
| **C1 预裂缝 + 缝合释放**（推荐先做） | 沿预定切口把布料/皮肤瓣预切成两片，缝线用 `addStitch` 连接；切割 = 按刀路顺序 `setStiffness(0)` + `dispose()` | O(释放的缝数)，微秒级，**无重建** | 布料、铺巾、绷带、可撕皮肤瓣 |
| **C2 重建式切开** | 指针射线 → 收集被切三角/体素 → 局部重算 tet → `removeBody` + `addSoftBody/addCloth`（`reset(positions, velocities)` 交接受影响区域速度） | 实测 10–41 ms（拓扑）+ 15–54 ms（缓冲），含 GPU 上传 | 脂肪/软组织切口（"手术模式"） |
| **C3 引擎内重网格** | 在 WGSL 侧实现边分裂/翻转 + 空间哈希重建 | 未知，工作量最大 | 暂不建议 |

C1 的数据结构（`src/anatomy/nedo/nedoCut.ts`）：

```ts
interface NedoSeam {
  panelA: number; panelB: number;      // 两个 cloth body 句柄
  vertsA: Uint32Array; vertsB: Uint32Array;
  ratio: Float32Array;                 // 顶点→边插值比例
  stitches: StitchHandle[];            // 释放即切割
}
interface NedoCutEvent { path: Array<[number, number, number]>; radius: number; now: number; }
```

切割准则：刀路胶囊（半径 `r`）与缝线中点距离 < `r` 即释放在该半径内的缝；释放顺序沿刀路推进，避免一次性全释放造成"整片弹开"。

C2 的节流与体验约束：
- 只在 `mode === 'surgery'`（新工作模式）允许，且进入该模式时**预建**两套 GPU 世界（原体 + 碎片池），切割时只做数据搬移；
- 切割后 1–2 帧冻结步进（`tissueSettling` 已有类似语义），避免卡顿被感知为"物理跳变"；
- 必须在 UI 上明确"切口重建 ≤ 50 ms"的预算，超预算拒绝执行并提示。

### 3.6 明确不做

| 不做 | 理由 |
|---|---|
| 把 NeDO GNN 移植到 WASM | 206 K FLOPs/顶点/迭代；2 K 顶点 × 25 迭代/帧 ≈ 618 GFLOP/s，超单线程 WASM 两个数量级 |
| 用 NeDO 的 GPU 蒙皮替换现有皮肤形变 | 会丢掉 6 体素权重、真皮膜 GS、折痕松弛、热力图与顶点检视，收益为负 |
| 引入第二个渲染器（`WebGPURenderer`） | 4 个入口页的材质/阴影/截图链路都基于 WebGL，改造成本远超收益；NeDO 只做物理 |
| 把外皮 Surface Nets 网格直接当 cloth | 闭合流形 + 静态绑定语义，布料求解器需要开放边界与 pin 环 |
| 修改 `research/`、新增测试、改 `AGENTS.md` | 仓库约定 |

---

## 4. 性能预算（每帧 3–6 ms）

单次 NeDO 迭代的算力估算（206 K FLOPs/顶点）：

| 目标体 | 顶点 | 迭代/帧 | GFLOP/帧 | @2 TFLOPS | @5 TFLOPS |
|---|---|---|---|---|---|
| 布料 1.5 K | 1,500 | 4（2 子步×2） | 1.24 | 0.62 ms | 0.25 ms |
| 布料 2.5 K | 2,500 | 4 | 2.06 | 1.03 ms | 0.41 ms |
| 脂肪笼 4 K | 4,000 | 6（2×3） | 4.94 | 2.47 ms | 0.99 ms |
| 脂肪笼 6.5 K | 6,500 | 6 | 8.04 | 4.02 ms | 1.61 ms |
| 皮肤 11 K（不可行） | 11,040 | 6 | 13.65 | 6.83 ms | 2.73 ms |
| 皮肤 15 K（不可行） | 14,852 | 6 | 18.36 | 9.18 ms | 3.67 ms |

结论：**皮肤级全网格 NeDO 不可行**；4–6.5 K 节点笼在独显上可行、在集显上临界（这也是为什么保留 CPU 蒙皮）。

预算分配（目标 p95 ≤ 6 ms，参考设备需在 P0 固定并写入诊断；下表按 lean 档 + 4 K 节点笼、参考设备 ~4 TFLOPS 级 GPU 计）：

| 阶段 | 预算（p95） | 备注 |
|---|---|---|
| Pose / DQS / 胶囊 | 0.25 ms | 现状 0.14–0.16 |
| 肌肉求解 + 形变 | 0.90 ms | 现状 0.79–0.91 |
| **NeDO 软体（4 K 节点）** | **1.90 ms** | 新增；含 2 子步 × 3 迭代 + 接触 |
| 皮肤形变（CPU） | 1.55 ms | 现状 1.04（lean） |
| 筋膜形变 | 0.95 ms | 现状 0.74（lean） |
| 回读 + 上传 + 同步 | 0.30 ms | 4 K×24 B ≈ 96 KB/帧；1 帧延迟 |
| 余量 | 0.15 ms | 触发降级的判据 |
| **合计** | **6.00 ms** | |

> avg / 高脂档（14,852 皮肤顶点）现状已达 5.66 ms，**没有余量**。该档启用 NeDO 时必须同时：体素笼抽稀到 ≤ 4.5 K、或关闭筋膜层、或按 UI 的"性能档"降低皮肤细分——这三项都属产品取舍，需在 P2 用 `compare.html` 实测后再定，不能默认"两档都能跑"。

降级策略（`viewportNedoStep.ts`）：

1. 滚动 30 帧 p95 > 8 ms → 迭代 3→2，再 →`shadow`；
2. `nanDetected` / `deviceLost` / `contactOverflow` 任一 → 立即 `active → shadow` 并 `resetFatSimBuffers`；
3. `navigator.gpu` 不存在 / `requestAdapter()` 失败 → `off`（4 个页面行为与今天完全一致）。

---

## 5. 分阶段路线与验收

| 阶段 | 目标 | 主要改动文件 | 验收标准 | 回退 |
|---|---|---|---|---|
| **P0 能力探测 + 影子模式** | 不改行为，只探测 WebGPU 并暴露诊断 | `src/scene/nedoWebGpuBridge.ts`、`viewportSceneSetup.ts`、`useEditorTestBridge.ts` | 4 个入口页在无 WebGPU 浏览器完全不变；`window.__somaEditor.getState()` 增 `nedo: { supported, adapter, limits }`；`inspect-sim.mjs` 可读该字段 | 删除桥接即恢复 |
| **P1 布料层 + C1 切割** | 在 `compare.html` 右视口挂布料 | `nedoClothLayer.ts`、`nedoCut.ts`、`viewportNedoStep.ts`、`ControlDockNedo.tsx` | 1.5 K 顶点布料 60 fps；布料帧 p95 ≤ 1.5 ms；预裂缝 20 次切割无卡顿（单次 < 0.5 ms）；无 VT/EE 相交（用 `nedo-web-sim/testing` 的 `countTriangleIntersections` 在 CLI 工具内核验） | 关闭 `nedoMode` |
| **P2 软体脂肪 NeDO 模式** | `fatSolver: 'nedo'` | `softBody.ts`（抽锚点阶段）、`nedoSoftLayer.ts`、`viewportFrameStep.ts`、`useAnatomyEditorState.ts` | 静止站立/奔跑逐帧与 XPBD 基线比对：静止 RMS ≤ 1 mm，奔跑 RMS ≤ 10%（沿用 `compare-skin-run.ts` 门限）；p95 ≤ 6 ms；连续 10 min 无 NaN、无 `invertedTetCount` 增长 | `fatSolver: 'xpbd'`，缓冲重置路径已存在 |
| **P3 软组织切口（C2）** | 新 `surgery` 模式 | `nedoCut.ts`、`viewportPointerController.ts`、`ControlDockNedo.tsx` | 单次切口冻结 ≤ 2 帧、重建 ≤ 50 ms；切口边缘无穿插；`getState()` 报告重建耗时 | 退出 `surgery` 模式（不做切割） |
| **P4 收敛与文档** | 工具、索引、回归 | `tools/inspect-sim.mjs`（`--solver nedo --cut path`）、`docs/simulation-api.md`、`ARCHITECTURE.md`、`INDEX.md` | 单命令可输出「NeDO 模式 + 指定切割路径 + 指定区域特写」截图与 JSON；文档只描述当前状态 | 文档可回滚 |

验收工具原则（延续 AGENTS 的调试工具要求）：所有 NeDO 能力必须能**一条命令**指定 `mode / 网格档位 / 迭代数 / 切割路径 / 相机区域 / 图层透明度` 并返回截图 + 状态 JSON，不允许"只能手点 UI"。

---

## 6. 风险与回退

| 风险 | 触发信号 | 缓解 | 回退 |
|---|---|---|---|
| 目标浏览器无 WebGPU | `navigator.gpu === undefined`、`requestAdapter()` 返回 null | 特性开关默认 `off`；UI 显示"该设备不支持" | 完整 XPBD 路径 |
| 双 GPU 上下文（WebGL 渲染 + WebGPU 计算） | 设备丢失、显存告警、移动端崩溃 | 单例世界、`enabled:false` 池化、`dispose()` 严格配对；只在需要时创建 | 释放桥接，回 XPBD |
| 本构不等价（XPBD 软膝/胶原 vs SNH） | 手感变化、过冲、塌陷 | 只用 `tetStiffnessScale` 继承刚度笔刷；提供 3 档 `youngModulus` 预设 | `fatSolver: 'xpbd'` |
| 薄脂肪层产生畸形 tet | `invertedTetCount > 0`、`nanDetected` | `fixInvertedRestTets`、tet 质量过滤、薄层体素并回骨骼锚点 | 该区域退化为纯 DQS |
| 皮肤/筋膜耦合正反馈 | 局部速度尖峰、`maxSpeed` 超阈 | 外力限幅 + 阻尼注入 | 关闭耦合，仅保留被动晃动 |
| 回读 1 帧延迟 | 快速摆头/劈叉时穿帮 | 布料不做 CPU 后处理；软体延迟由皮肤形变吸收 | 降低 `fixedDt`、提高子步 |
| 切割重建卡顿 | 单帧 > 50 ms | 仅 `surgery` 模式、碎片池预热、冻结 1–2 帧 | 只保留 C1 预裂缝 |
| 数值不确定性 | 与基线偏差超门限 | 接受"统计等价"而非逐位等价；记录 adapter 与精度路径 | 保守档位只用 FP32 |
| 依赖与许可证 | 打包含 `nedo-web-sim` 权重 | 锁定 0.6.1、保留 Apache-2.0 NOTICE；**不得**拷贝 demo 站点代码 | 移除依赖即回退 |
| 类型/构建 | `tsc --noEmit` 报 GPU 类型缺失 | 增加 `@webgpu/types` 并写入 `tsconfig.json` 的 `compilerOptions.types`（现仅 `vite/client`） | — |
| CI 无 WebGPU | Playwright 无 GPU / SwiftShader 限制 | NeDO 在 CI 强制 `off`，只跑类型检查与 CPU 基线 | — |

---

## 7. 待决策（需要产品/技术负责人拍板）

1. **是否接受"WebGPU 可选增强"**：这意味着部分用户永远拿不到 NeDO 效果，且维护两条物理路径。若不接受，NeDO 只能停留在"算法参考"层面（借鉴增量势 + DAT，不引入 GNN）。
2. **是否允许替换脂肪本构**：P2 会改变现有晃动手感，需要产品侧确认"可接受通过预设重新调参"。
3. **切割的产品范围**：只做布料 C1（低风险、可立即交付），还是必须做软组织切口 C2（10–50 ms 卡顿 + 新模式 UI）。
4. **依赖形态**：`nedo-web-sim@0.6.1` 作为 npm 依赖，还是把 `src/core` 关键子集 vendor 到仓库内独立目录以规避版本漂移。
5. **参考设备与预算口径**：P0 必须在固定设备上记录 `adapterInfo`，否则 3–6 ms 的验收无法复现。

---

## 8. 附录：复现与取证命令

```bash
# 1) 克隆可复用实现（Apache-2.0）
git clone --depth 1 https://github.com/scottstts/NeDO-Web-Sim.git
# 关键阅读：src/core/types.ts、docs/design.md（§3 数学、§4 管线）、GUIDE.md、llms.txt

# 2) 上游论文实现（确认无切割/重网格代码）
git clone --depth 1 --filter=blob:none --sparse https://github.com/zhojyu/nedo.git
cd nedo && git sparse-checkout add nedo && grep -rn "tear\|puncture\|remesh\|fracture" .

# 3) 交互 demo 取证（minified，不可复用）
curl -s https://zhoujingyu.com/nedo/ | grep -o '/_astro/[^"]*\.js'
# 在 bundle 中检索整词 cut|tear|fracture|remesh → 0 命中；
# stitch 仅命中着色器下摆缝线（stitchCoord/stitchDash），topology 仅命中 triangle-list

# 4) 本仓库基线（无需安装依赖）
bun tools/perf-benchmark.ts --presets lean_10_10 --solver xpbd --frames 20
bun tools/perf-benchmark.ts --presets avg_100_100 --solver xpbd --frames 15

# 5) 拓扑重建代价（临时脚本，不落库）
#    buildProportionalAnatomy → generateFatVoxels(pitch=0.017) →
#    buildFatConstraintTopology / createFatSimBuffers 计时
```

实测汇总：lean 3.53 ms（p95 4.01）、avg 5.66 ms（p95 6.17）；重建 9.88 ms / 41.48 ms（lean / 高脂）。
