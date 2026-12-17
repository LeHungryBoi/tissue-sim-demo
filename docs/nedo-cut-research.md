# NeDO 实时切割布料 / 软体：源码与论文调研报告

> 调研对象
> - 论文：*Neural Deformable Optimizer*（Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen；DUT + NVIDIA），`https://zhoujingyu.com/nedo.pdf`（正文 16 页 + 附录，含 Algorithm 1 / Table 3 / Table 4）
> - 仓库：`https://github.com/scottstts/NeDO-Web-Sim`（Apache-2.0，TypeScript + 手写 WGSL，约 41.5k 行，`src/core` 与渲染器解耦）
> - 在线 demo：`https://zhoujingyu.com/nedo/`（minified，未授权，仅作架构旁证，未取用任何代码）
> - 对照基线：本仓库 `main` 的 CPU/WASM 物理（实测数字见第 9 节）

本文只写**能落地的事实**，并区分证据等级：`[源码]` = 仓库可验证，`[论文]` = PDF 可验证，`[demo]` = 在线演示的可见行为，`[推断]` = 由前两者推导。

---

## 0. 十条结论（先给答案）

1. **NeDO 不是"布料求解器"，是一个学到的迭代优化器**：它把隐式欧拉写成增量势（incremental potential）最小化，网络只吃 **梯度 + 历史**，输出逐步位移。能量换了、网格换了、拓扑变了都能继续跑，因为网络与能量完全解耦 `[论文 §3.1.1]`。
2. **它和 XPBD 是两条路线**：NeDO 属于隐式欧拉 + 全局能量下降（每步 1 次梯度评估、无 Hessian、有单调残差可监控）；本项目是 XPBD（约束投影、按约束逐条修正、无全局残差）。二者共享的只有"碰撞必须在迭代内处理"这一条。
3. **切割在论文里是"判据 + 重连网格"，不是求解器特技**：布片"跨边拉伸超过阈值就切边"，tet 体"跨面拉应力超过强度就破面"；求解器本身不做任何改动，只是拿到新拓扑 `M` 继续迭代 `[论文 §4.2 Fracture, Fig.11/12]`。
4. **Web 库完全没有实现切割**：全仓库 `cut|tear|fracture|remesh|topology change` 无命中；`rebuildTopology()` 只是换 body 集合时重建 GPU buffer（并保留存活 body 状态），不是网格手术 `[源码 src/core/gpu/GpuSolverBackend.ts:731]`。**所以切割层必须我们自己写**，NeDO 能提供的是"切完之后求解器仍然收敛"的证据与判据形式。
5. **NeDO 的碰撞花掉了最多时间**：GPU profiling 中 collision detection 占 **53.5%**，梯度 15.8%，网络前向 11.4%，DAT 10.7% `[论文附录 C]`。这直接支持我们把预算投在"局部化碰撞"，而不是把求解器换得更"高级"。
6. **DAT（Divide and Truncate）是性价比最高的可迁移件**：把每次迭代的位移截断到"分离平面"内，O(1)/顶点、无 CCD、无时间子步，保证穿透自由；触发条件是"任一顶点相对锚点位移 ≥ ½·γ·queryRadius" `[论文 Algorithm 1 L8; 源码 datInit/datCommit]`。
7. **内存布局是 vec4 对齐 + 每顶点一行的 SoA**：`posMass / velCurr / velPrev / candPin / grad / rawGrad / histGrad / histUpd / direction / proposed` 全是 `vec4<f32>`/顶点；静态弹性梯度用"单元算梯度 + 顶点 CSR gather"，**零原子、可复现**；只有动态接触用 float 原子 `[源码 GpuSolverBackend.ts:780-800; docs/design.md §4.2]`。
8. **Web 端实际是 9 维输入**（当前梯度 3 + 上次梯度 3 + 上次位移 3），不是论文默认 `k_his=3` 的 21 维：权重清单 `input_encoder.0.weight` 形状是 `[96, 9]` `[源码 assets/weights/nedo-2026-12-05.manifest.json]`，`nnEncode.wgsl:2` 注释也写明 9D。**引用论文通道数时不能直接照抄**。
9. **我们的预算只有 3–6 ms/帧、且已经没有余量**：`avg_100_100` 实测 6.30 ms（skin 1.92 / fascia 1.54 / fat 1.20）。因此 NeDO 的 GNN（~206K FLOPs/顶点/迭代）在本项目**不可迁移**；可迁移的是它的**拓扑无关性设计、DAT 截断、局部空间哈希、单元+CSR 确定性求梯度**。
10. **正确做法是"约束图手术"而不是"重新生成网格"**：本项目脂肪是 `CUBE2` 晶格（3.6k–11k 体素、7.2k–54k 边、0.4k–11k 四面体，实测），把切割实现为"约束失效 + 体素复制 + 绑定重映射 + 塑性重基准"，索引稳定、零重排，才可能压在预算内。

---

## 1. NeDO 的数学形式（论文）

### 1.1 增量势

```
X^{t+1} = argmin_X G(X) = argmin_X  (1/2h²)·‖X − Y‖²_M + E(X)          (1)
Y = X^t + h·V^t + h²·a_g          （g 用 VBD[9] 的自适应按顶点缩放）
```
`E(X)` = 三角膜拉伸（stable Neo-Hookean，去掉对数项）+ 铰链二面角弯曲 + 接触 + 摩擦 `[论文 §3.2]`。

参数（Table 4）：`h = 1/300 s`，`μ∈[10,60]`、`λ∈[20,143]`，cloth `kc=1e3`、`μf=0.5–1.0`、`rc=2 mm`，`rq`（query radius）`2–12 mm`，`γ`（DAT 松弛比）由运行时给出，迭代预算 `K=5…30`。

### 1.2 网络：只吃梯度

```
f_i = [ g_i^k , g_i^{k−1} … g_i^{k−k_his} , Δx_i^{k−1} … Δx_i^{k−k_his} ]     (3)
v_i = MLP_{f→v}(f_i)                                                          (4)
v_i ← v_i + MLP_{N→v}( mean_{j∈N(i)} v_j )                                    (5)
Δx_i = s^k · d_i ,  d_i = MLP_{v→d}(LayerNorm(v_i))                           (6)(7)
l^k = MLP_{v→l}( mean_i v_i ) ,  s^k = s^{k−1}·exp(l^k)                        (8)(9)
```
- 结构：`width=96, depth=1`，9→96→96 SiLU → 1 个 MeanGraphBlock（LayerNorm + 邻域均值 + 96→384→96 GELU）→ 方向头（tanh）+ 池化尺度头；**113,574 参数**，训练 98 分钟单卡 4090，无监督（损失就是迭代后的增量势）。
- 关键工程点：**逐顶点隐式尺度 `s` 是"学出来的线搜索"**；论文实测其等价于"Jacobi 预条件 + CG 动量 + 线搜索"，单次更新消掉剩余能量的 0.34，PCG 0.32 `[论文 §5]`。
- **多物体时必须按 solver group 归一化**：上游是全局 `gradient_rms` 与全局 `log_scale`；Web 库改为 per-group（否则 100 kPa 果冻与 0.2 kg/m² 丝绸混在一起会被压 5000×）`[docs/design.md §1.2]`。这条对本项目直接适用：脂肪（软）与筋膜/皮肤（膜）量级差几个数量级。

### 1.3 DAT（Divide and Truncate）

`X^{k+1} = X^k + T(ΔX^k)`，`T` 把每个顶点沿"到锚点的分离平面"截断，使任意两个不共享拓扑的图元距离 ≥ 0 `[论文 Eq.(11)]`。迭代中若 `max_i‖x_i^k − x_anchor,i‖ ≥ ½ γ r_q`，就重新做碰撞检测并重设锚点 `[Algorithm 1 L8-11]`。tet 体额外做 **Tet-DAT**：沿线性步长检查体积多项式 `J(t)`，`J(t)<J_min` 就截断 `[源码 datTruncateTet.wgsl]`。

---

## 2. Web 实现的逐阶段管线（源码事实）

固定步长累加器：`World.advance(frameDt)` → 消费 `fixedDt` 得到 `substeps`（上限 `maxSubsteps`，默认按 16 分批）→ `World.step(n)` `[src/core/World.ts:6440, 937]`。所有 substep × iteration 编进 **1 个 `GPUCommandEncoder` / 1 次 submit**，中途 CPU 不参与 `[docs/design.md §4.3]`。

单个 substep 的执行顺序 `[src/core/gpu/GpuSolverBackend.ts:2434-2520]`：

```
0. reduce_body_aabbs → cull_body_broadphase (→ apply_broadphase_wake)
1. predict                       : 惯性目标 + 自适应重力缩放 + 初始 DAT 投影
2. analytic_surface_cull         : 一次性生成 (face, collider) 候选对
3. cond_detect_contacts          : 首次 / 非 dat-exact 模式下做空间哈希快照
4. dat_project (predict, 最多 6 次 sweep)
5. for iter in 0..K-1:
     a. vertex_base              : 惯性 + 重力 + 外力 + 解析碰撞体梯度
     b. gather_corner_grad_pair  : 布料 stretch+bend / tet SNH 的单元梯度 → CSR 顶点 gather
     c. springs + VT/EE contact  : 动态接触（float 原子累加）
     d. nn_reduce                : per-group mask 掉 pinned/inactive，peak+RMS
     e. nn_encode                : 9D 特征 → 9→96→96 + norm1 → h0
     f. nn_graph_update          : 邻域均值 + 96→384→96 + GELU + direction head
     g. nn_finish                : 池化 → scale head → log_scale 更新 → proposal
     h. dat_init → dat_vt/dat_ee → dat_analytic → dat_apply_commit
        （commit 写回"实际被接受的位移"到 history，置 refreshFlag）
6. finalize_step                 : prevVel ← vel, vel ← (x^{K} − x^t)/h
7. render_export + 法线
```

两个值得抄的细节：

- **history 存的是"接受后的位移"**，不是网络预测的位移（被 DAT 截断过就存截断后的），否则 `histUpd / exp(log_scale)` 会正反馈发散 `[论文附录; docs/design.md §3.2 step 7]`。
- **刷新是 GPU 条件派发**：`dispatchWorkgroupsIndirect` 传 `(0,1,1)` 即 no-op，于是"要不要重建哈希"不需要回读 `[docs/design.md §1.2]`。

---

## 3. 能量与数值实现

| 项 | 公式 | 实现位置 |
|---|---|---|
| 膜拉伸（三角） | `F=[x_j−x_i, x_k−x_i]·D_m⁻¹`，`J=√max(det,1e−20)`；`Ψ=½μ(‖f₀‖²+‖f₁‖²−2J)+½B(J−1)²`，`μ=k_e, B=k_a+k_e` | `energyCloth.wgsl` |
| 二面角弯曲 | `E=½·k_edge·L₀·(θ−θ₀)²`，`θ=atan2(ê·(n₁×n₂), n₁·n₂)` | `energyClothBend.wgsl` |
| tet（Stable NH） | `P=μF+λ(J−α)C`，`α=1+μ/λ`，`H=V₀·P·D_m⁻ᵀ`，`g_i=−g_j−g_k−g_l` | `energyTet.wgsl` |
| 接触（三次） | `E_p=k_c·max(r_c−d_p,0)³` | `energyContact{Vt,Ee}.wgsl` |
| 摩擦 | `E_f,p=μ_f·N_p·ψ(‖u_p‖)`，`N_p=|∂E_p/∂d_p|`，`ψ` 近零二次光滑 | 同上 |
| 应变率阻尼 | Rayleigh：`P_damp=(β/Δt)·F·(2μΔE+λ tr(ΔE)I)`，`ΔE=½(FᵀF−F_prevᵀF_prev)`（刚体平移/旋转零贡献） | `energyTet/Cloth.wgsl` |
| 反演保护 | `J<J_soft` 加 C¹ 软屏障；Tet-DAT 用三次 Bézier 单调求根 | `datTruncateTet.wgsl` |

工程约束：**每 stage 最多 8 个 storage buffer**（WebGPU baseline）。因此权重压成 1 个扁平 buffer、梯度用 `elemCornerGrad` + `gather_corner_grad_pair` 融合、`nn_scale_head` 就地清零 `groupStats/poolBuckets` `[docs/design.md §4.2]`。

---

## 4. 碰撞：可复用的部分

- **自适应 2 层 AABB 光栅化空间哈希**：小场景 2,048 格（16×16×6 细 + 8×8×4 粗 + oversized），大场景 32,768 格（32×32×29 + 16×16×8）；格子尺寸由 **64-bin 半八度 IEEE-754 指数直方图**选（细 = ~60 分位、粗 = ~99 分位），保证 `fineCell ≥ 2·queryRadius`，于是每图元只光栅化 ≤8 格、查询只碰 ≤8 格 `[docs/design.md §4.4]`。
- **精确去重**：用"格坐标最小值拥有该对"的一行判断（`gx == max(qLo.x, fLo.x) && …`）保证每对只测一次，不漏不重。
- **拓扑排除**：`k`-ring 邻接预计算成 CSR，先过拓扑再算精确距离，减少随机访存。
- **溢出显式化**：`atomicAdd(&overflowCounts[kind])`，绝不静默丢对；NaN 有独立 flag。
- **sleep + per-body AABB broadphase**：明显分离/睡眠的 body 不进哈希；本项目的等价诉求是"切口远离的体素不参与切口碰撞"。

---

## 5. 切割 / 拓扑变化：论文怎么做的，Web 为什么没有

### 5.1 论文做法（唯一可考的文字）

> "In a fracture simulation, the mesh topology changes during the run. … The network is not trained again, and its training set has no fracture. In Fig. 11, a sheet with 23,987 vertices **tears along its mesh edges. We cut an edge when the stretch across it is larger than a threshold**. In Fig. 12, a cup with 10,109 vertices and 39,070 tetrahedra **breaks along the faces between its tetrahedra. A face breaks when the tensile stress across it is larger than its strength**. NeDO uses 30 iterations for each time step. The glass example uses a Young's modulus of 400 MPa and a time step of 25 µs." `[论文 §4.2]`

要点：

1. **判据是局部应变量**（边长拉伸率 / 面上的拉应力），不是几何接触，也不需要 CCD。
2. **求解器零改动**：`M` 换成新拓扑，`N(i)` 邻域随之变，其余照跑；因为网络输入只有梯度，而梯度由 `M` 现算。
3. **代价是"每步迭代数上涨"**：玻璃用 30 次迭代 + 25 µs 步长（比 1/300 s 小 13×）。**这与我们 3–6 ms 的预算直接冲突**——他们用"更多迭代 + 更小步长"换断裂稳定性。
4. demo 展示了四类拓扑变化：布撕裂、尖刺穿布并扩大孔洞、球击穿布、玻璃碎裂 `[demo]`。

### 5.2 Web 库的实际情况

- `grep -riE "cut|tear|fracture|remesh|split vertex|topology change"` 在 `src/`、`GUIDE.md`、`llms.txt` 中**无任何实现命中**（只有一条"布料沿直线撕裂 → 你忘了 weld UV seam"的排障条目）。
- `rebuildTopology()` 的语义是：新建全部 GPU buffer、把存活 body 的 `posMass/velCurr/histGrad/histUpd` 逐字节拷过去 `[GpuSolverBackend.ts:728-800]`。**它全量重建，不能用来做每帧切割**（23k 顶点全量重建 = 分配 + 重编译绑定，毫秒级）。
- 结论：**"实时可切割"这件事，NeDO 给了判据和"切完还能收敛"的实证，没给实现**。我们必须在自己的求解器里实现拓扑手术。

### 5.3 从 NeDO 拿到的三条设计约束

1. 拓扑变化后**历史/尺度状态必须可迁移**：新顶点没有历史 → 从父顶点复制（梯度历史清零、`s` 继承父级），否则尺度头一步跳变；NeDO 在 `body.reset()`/拓扑变化时清 history 正是这个原因。
2. **切割判据必须与求解器解耦**：只读"当前边长/面积/体积"，不读内部 lambda，这样 JS/WASM 两条路径可以用同一份 TS 判据（见设计文档 §2 规则 1）。
3. **切完要重基准（塑性）**：NeDO 的 elastoplastic 弯曲用 `Φ = min_{Δp} …` 把塑性旋转当状态量 `[论文 Eq.(16)]`；我们不需要完整塑性，但切割瞬间必须把受影响约束的 rest 长度/面积/体积**重设到当前值**，否则伤口会被弹回闭合。

---

## 6. 性能画像（用于我们的预算推理）

| 场景 | 顶点 | 三角/tet | K | 每步均/峰 (ms) | 有效 FPS |
|---|---|---|---|---|---|
| Two layers | 23.1K | 45.4K | 5 | 3.08 / 4.74 | 64.98 |
| Two layers | 23.1K | 45.4K | 20 | 7.04 / 10.81 | 28.40 |
| Breakdancing | 14.0K | 27.4K | 20 | 9.28 / 17.22 | 21.55 |
| Squishy ball (tet) | 76.3K | 181.0K | 15–30 | 28.00 / 137.67 | 7.14 |

RTX 级独显；`1/300 s` 步长 → 每渲染帧 5 个 substep。

- 单次 NeDO 迭代 0.37 ms（同场景 VBD 2.43 ms，6.6×）`[论文 §5]`。
- profiling：**碰撞检测 53.5%**、梯度 15.8%、网络前向 11.4%、DAT 10.7%、其他 ~8.6% `[论文附录 C]`。
- 设计文档给出的容量口径：一次 NeDO 迭代 ≈ `206K FLOPs/顶点`；2K 顶点 × 25 迭代 × 60 FPS ≈ `618 GFLOPs/s`，**单线程 WASM 差 100×** `[docs/design.md §1.2]`。

→ 直接推论：**任何"每顶点一个小网络"的方案在本项目（CPU/WASM、3–6 ms）都不可行**；但"每顶点一个解析表达式 + 局部邻居"的方案可行（这正是 XPBD 现在的形态）。

---

## 7. 可迁移 / 不可迁移清单

### 可迁移（与本项目 CPU/WASM 架构兼容）

| NeDO 件 | 迁移方式 | 收益 |
|---|---|---|
| 增量势 + 残差监控 | 不替换 XPBD，只加"每帧记录 `‖Δx‖`、约束残差最大值"遥测 | 有可观测的收敛指标，便于回归 |
| DAT 位移截断 | 用"分离平面截断"替代全量 CCD 做切口防穿透 | O(1)/顶点，无子步 |
| 2 层空间哈希 + 64-bin 直方图定格子 | 只对"切口附近活跃集"建网格（几百顶点） | 把 53.5% 的碰撞开销局部化 |
| 单元梯度 + CSR 顶点 gather | 用于切后的三角膜/四面体能量 | 确定性、零原子、易与 JS 对齐 |
| per-group 归一化思想 | 脂肪（软）/皮肤（膜）/筋膜（膜）分级求解参数 | 避免刚度差把弱项吃掉 |
| 拓扑无关的能量形式（面/体单元） | 切口处重建只碰 1-ring | 切割 O(局部) |
| 疲劳/断裂判据（stretch、拉应力） | 作为切割触发阈值 | 与求解器解耦 |

### 不可迁移

| NeDO 件 | 原因 |
|---|---|
| 113K 参数 GNN 迭代器 | CPU 上每顶点 ~206K FLOPs/迭代，预算差 2 个数量级 |
| 隐式欧拉 + 全局能量最小化 | 需要全局线性化/预条件；我们已有 XPBD 且预算已满 |
| f16 快路径 / 间接派发 / 单 encoder | WebGPU 专属 |
| Tet-DAT 三次 Bézier 求根 | 单 tet 也要 ~40 FLOP + 分支；可只对"切口附近 tet"启用 |

---

## 8. 差距分析

| 能力 | 本项目现状（实测/代码） | NeDO | 差距与结论 |
|---|---|---|---|
| 软体求解 | XPBD，3 轮 Jacobi（边 + CUBE2 tet 体积），`FAT_XPBD_SOLVER_ITERS=3` `xpbdFatSolver.ts:25` | 隐式欧拉 + SNH + 神经优化器 | 保持 XPBD；补"切口处自由边界"处理即可 |
| 表面膜 | 边长 PBD（活跃边压缩 Gauss-Seidel，≤32 色）+ 2 环邻域 `skinStretchCoupling.ts` | 三角膜（rest 逆矩阵）+ 二面角弯曲 | 切割需要**面单元**（边列表一断就丢拓扑），建议切区改成三角膜 |
| 自碰撞 | 胶囊代理 + 折痕区/臀沟专用列表 `selfCollision.ts`（非通用 VT/EE） | 通用 VT/EE + 空间哈希 + DAT | 切口翻片必然自碰，需要**局部** VT/EE |
| 拓扑变化 | 无（`restPositions` 恒定） | 判据 + 重连 | 全新增 |
| 数值可复现 | WASM 与 JS 双实现，RMS <0.65 mm | CPU-ref 与 GPU 位级对齐（静态部分） | 切割后必须保持等价，规则见设计文档 §9 |
| 预算 | 4.52 / 6.30 / 8.03 ms（lean/avg/highfat） | GPU 3–9 ms/步 | **无余量**，切割必须按工作单元切片 |

---

## 9. 本项目基线实测（本次复跑，用于预算推导）

`bun tools/perf-benchmark.ts --presets default --frames 10 --warmup 3`：

| preset | fat/mus | 体素 | 边 | 四面体 | 皮肤顶点 | 皮肤三角 | 每帧总计 | fat | skin | fascia | musDef | skin>fat | musSim | pose | p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lean_10_10 | 10/10% | 3,671 | 7,240 | 390 | 11,040 | 22,076 | 4.52 ms | 0.55 | 1.16 | 0.87 | 0.92 | 0.45 | 0.32 | 0.24 | 4.91 |
| avg_100_100 | 100/100% | 6,473 | 22,239 | 3,068 | 14,852 | 29,700 | 6.30 ms | 1.20 | 1.92 | 1.54 | 0.67 | 0.49 | 0.34 | 0.14 | 9.57 |
| highfat_190_80 | 190/80% | 11,077 | 53,976 | 11,276 | 19,608 | 39,232 | 8.03 ms | 2.34 | 2.62 | 1.52 | 0.55 | 0.67 | 0.19 | 0.14 | 8.90 |

（顶点/边/四面体计数由直接调用 `buildProportionalAnatomy` + `generateFatVoxels` + `createFatSimBuffers` 得到；皮肤顶点/三角为 `buildUnifiedHumanSkinMesh` 的 Catmull-Clark 2 级细分结果。）

结论：

- `avg` 已占 6.30/16.7 ms ≈ 38%，`highfat` 已 8.03 ms 且 **skin 阶段是最大项**（不是 fat）。
- 切割预算只能给 **≤0.6 ms/帧摊销**，且必须在"发生切割的帧"之外为 **0 成本**。
- 边约束数（7k–54k）远多于四面体（0.4k–11k）：**边是切割后必须逐个处理的瓶颈**，这决定了设计里"优先面单元、边只做 1-ring 补丁"的选择。

---

## 10. 引用

- 论文：J. Zhou, C. Zhou, J. Cao, M. Macklin, A. He Chen. *Neural Deformable Optimizer.* 2026. `https://zhoujingyu.com/nedo.pdf`
- 代码：`https://github.com/scottstts/NeDO-Web-Sim`（Apache-2.0；`src/core/*`，`docs/design.md`，`GUIDE.md`）
- 演示：`https://zhoujingyu.com/nedo/`（minified，仅旁证）
- 上游：`https://github.com/zhojyu/nedo`、Newton `newton-physics/newton-neural#8`
- 关联方法：VBD [9]（自适应惯性初始化）、Stable Neo-Hookean [50]（Smith et al. 2018）、DAT [11]、IPC barrier [30,31]
