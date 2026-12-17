# 可切割软组织求解器：实现级设计（CPU/WASM）

> 配套调研：[`docs/nedo-cut-research.md`](nedo-cut-research.md)
> 状态：设计稿，**未改动产品代码**。
> 约束：物理全在 CPU/WASM；跨层只经 `src/anatomy/index.ts` 与 `src/scene/index.ts`；不新增测试；不改 `AGENTS.md`。

---

## 0. 目标与非目标

**目标**

1. 在现有 XPBD 脂肪求解器上支持**运行时切割**：割开皮肤/脂肪/筋膜，切口两侧可真实分离、折叠、自接触。
2. 单帧物理仍 ≤3–6 ms；**未切割帧为 0 额外开销**，切割帧 ≤0.6 ms。
3. 纯 JS 与 WASM 两条路径在切割后仍**数值等价**（定义见 §9），且拓扑决策只有一份实现。
4. 一切拓扑变更只走 `src/anatomy` 内部，UI 只调用门面一个函数。

**非目标**

- 不引入 NeDO 的 GNN 迭代器（CPU 预算差 ~2 个数量级）。
- 不改隐式欧拉/XPBD 的时间积分框架。
- 不做流体、出血粒子、组织坏死等生化模拟（只做力学 + 视觉裂口）。
- 不实现刀具与骨骼的刚体双向耦合（刀具视为运动学胶囊）。

---

## 1. 基线（实测，用于预算）

| preset | 体素 | 脂肪边 | 四面体 | 皮肤顶点 | 皮肤三角 | 每帧总 | skin | fascia | fat |
|---|---|---|---|---|---|---|---|---|---|
| lean_10_10 | 3,671 | 7,240 | 390 | 11,040 | 22,076 | 4.52 ms | 1.16 | 0.87 | 0.55 |
| avg_100_100 | 6,473 | 22,239 | 3,068 | 14,852 | 29,700 | 6.30 ms | 1.92 | 1.54 | 1.20 |
| highfat_190_80 | 11,077 | 53,976 | 11,276 | 19,608 | 39,232 | 8.03 ms | 2.62 | 1.52 | 2.34 |

（来源：本次 `bun tools/perf-benchmark.ts --presets default`，见调研报告 §9。）

关键事实：

- **边数远多于四面体数**（最多 4.8×）。所以"逐边重建"是切割的主要成本来源，必须只碰 1-ring。
- 每帧已有 7 个阶段串行（pose → selfCol → musSim → fatSim → skin → fascia → musDef）。切割只能作为**第 3 个阶段（fatSim 之前）**插入，且不能改变其后各阶段的调用契约。
- 皮肤采用 **≤32 色 Gauss-Seidel**（`skinStretchCoupling.ts` 的 `colorEndsPtr`/`colorCount`），脂肪采用 **3 轮 Jacobi**（`FAT_XPBD_SOLVER_ITERS=3`）。Jacobi 对顺序不敏感，Gauss-Seidel 对顺序**敏感** —— 这决定了 §9 的等价规则。

---

## 2. 五条硬规则

| # | 规则 | 理由 |
|---|---|---|
| R1 | **拓扑与判据只在 TypeScript 里实现**；WASM 只执行算术，不含任何 if（切割/断裂/着色） | 保证 JS/WASM 决策完全一致，等价性可证 |
| R2 | **索引稳定**：约束与顶点用"追加 + 空闲栈"，不整体重排；失效用 α=0 的软失效，碎片率 >25% 才做一次摊销压缩 | 避免每帧 O(N) 重排与 arena 重建；Jacobi 支持软失效 |
| R3 | **按"工作单元"计预算**（三角切分数 / 顶点复制数 / 约束改写数），不用墙钟 | 墙钟会让结果依赖机器负载，破坏可复现 |
| R4 | **切割 = 拓扑手术 + 塑性重基准**：切后把受影响约束的 rest 长度/面积/体积重设为当前值 | 否则膜/体约束会把伤口弹回闭合（NeDO 用 Eq.(16) 塑性旋转达到同样目的） |
| R5 | **切区用面/体单元，非切区保持现有边约束** | 面单元天然局部，切分后只需重算 1-ring；边列表一断就丢拓扑 |

---

## 3. 模块划分与接口

新增目录 `src/anatomy/cut/`，每个文件单一职责（均在 500 行内）：

```
src/anatomy/cut/
  cutTypes.ts          类型与预算常量；无逻辑
  cutSurfacePath.ts    笔画 → 皮肤表面折线（命中三角 + 穿越点）
  cutMeshSurgery.ts    三角形细分、顶点复制、裂口 ribbon
  cutConstraintPool.ts 约束池（皮肤边/三角、脂肪边/四面体）与补丁应用
  cutFatLattice.ts     脂肪体素 DSU 分侧、体素复制、tet 自由边界
  cutBindings.ts       skin↔voxel / skin↔bone 绑定重映射与权重归一
  cutDamage.ts         断裂判据（拉伸率/应力）、伤害累积、op 队列生成
  cutCollision.ts      切口局部空间哈希 + VT/EE 接触
  cutController.ts     门面：applyCutStroke / drain / stats（唯一对外入口）
```

### 3.1 对外类型

```ts
// cutTypes.ts
export interface CutStroke {
  /** 世界坐标采样点（由 UI 每帧 append，pointerup 提交） */
  points: Float32Array;      // 3 * n
  /** 刀口半径（m），默认 0.006 */
  radius: number;
  /** 每采样点的切入深度（m），默认 0.012（皮肤+浅层脂肪） */
  depth: number;
  /** 强度 0..1，缩放断裂阈值（轻划 vs 深割） */
  strength: number;
}

export interface CutBudget {           // 每帧工作单元上限（确定性）
  triSplits: number;      // 默认 48
  vertexDups: number;     // 默认 96
  edgeEdits: number;      // 默认 2048
  tetEdits: number;       // 默认 512
  contactPairs: number;   // 默认 1024
}

export interface CutResult {
  appliedOps: number;
  deferredOps: number;
  verticesAdded: number;
  trianglesAdded: number;
  constraintsDisabled: number;
  topologyEpoch: number;
}
```

### 3.2 门面（唯一跨层入口）

```ts
// src/anatomy/index.ts 追加
export { applyCutStroke, drainCutQueue, readCutStats } from './cut/cutController';
export type { CutStroke, CutBudget, CutResult } from './cut/cutTypes';
```

`src/scene` 侧不新增物理 API：视口只负责把指针采样转成 `CutStroke`，并在 `topologyEpoch` 变化时重建几何属性容量（§12）。

---

## 4. 数据结构与内存布局

### 4.1 皮肤网格池（在 `UnifiedSkinMeshData` 之上扩容量）

现状数组是"恰好 N"长度，切割必须增长。改造为**预分配 + 高水位 + 空闲栈**：

| 字段 | 类型 | 步长 | 说明 |
|---|---|---|---|
| `capacity` | number | — | 初始 `ceil(1.35 * N)`，之后 ×1.5 增长 |
| `count` | number | — | 高水位（活跃顶点数不含空洞） |
| `freeVerts` | Int32Array | 1 | LIFO 空闲槽栈（确定性） |
| `restPositions` / `positions` / `normals` | Float32Array | 3 | 与现状一致 |
| `boneIndices` | Uint16Array | 4 | DQS 绑定 |
| `boneWeights` | Float32Array | 4 | 归一化后写入 |
| `voxelIndices` | Int32Array | 6 | 脂肪驱动（-1 = 无） |
| `voxelWeights` | Float32Array | 6 | 与 voxelIndices 配对 |
| `zone` | Uint8Array | 1 | 现有 5 分区，复制顶点继承父值 |
| `mobility` | Float32Array | 1 | 现有软硬标量 |
| `indices` | Uint32Array | 3 | 三角形，容量 `1.5 * triCap` |
| `topologyEpoch` | number | — | 每次拓扑变更 ++；所有 rest 缓存以此失效 |

`1.35×` 预分配的代价：`avg` 预设 14,852 → 20,050 顶点，约 +1.1 MB（含绑定/法线），可接受；覆盖"割 35% 表面"的演示需求，超出才触发一次 arena 重建。

### 4.2 约束池

```ts
export interface SkinEdgePool {
  a: Int32Array; b: Int32Array;        // 顶点索引
  restLen: Float32Array;
  alpha: Float32Array;                 // 有效刚度（0 = 失效），与现有 sHigh/sMid/sLow 相乘后写入
  strain: Float32Array;                // 伤害累积（0..1），只用于断裂判据
  active: Uint8Array;                  // 1/0，与 alpha 同步（便于压缩）
  count: number; capacity: number;
  freeList: Int32Array; freeCount: number;
}

export interface SkinTriPool {         // 仅"切区三角膜"（R5）
  a: Int32Array; b: Int32Array; c: Int32Array;
  restInv2x2: Float32Array;            // 4/三角：D_m 的 2x2 逆
  restArea: Float32Array;
  active: Uint8Array;
}
```

脂肪侧复用现有 `soa`（`edgeA3/edgeB3/tetO0..3/tetInvSixRest/tetStiffFactor`），只增加两个掩码：

```ts
soa.edgeActiveF32: Float32Array(edgeCap);  // 1/0，乘进 edgeStiffFactor（写入时一次成型）
soa.tetBoundary:   Uint8Array(tetCap);     // bit0 active, bit1 free-boundary（切面处）
```

**关键**：失效不是在内核里判断，而是在补丁时把 `edgeStiffFactor[i] *= 0`（或写入 0）。现有 `xpbdEdgeJacobi` 的签名与实现**完全不用改**——这是本设计能压进预算的根本原因。

### 4.3 WASM arena 增量

现有 `FatSimBuffers` 的 WASM 状态是 `FAT_STATE_STRIDE` 字节/体素（16 个 f32：`prevAnchorPos+pad / prevAnchorVel+pad / voxelDisp+pad / voxelVel+pad`，见 `xpbdFatSolver.ts:669-691`）。

- 体素复制 = 追加 16 个 f32 + 复制全部静态行（`edgeA3` 等是**边**索引，不受影响；`soa` 的 per-voxel 数组必须按容量预分配 `ceil(1.25*N)`）。
- arena 容量：创建时按 `1.25×N` 分配，切口复制 ≤25% 体素时零重建。
- 追加后必须 `syncFatWasmStateToJs` 语义一致（新增体素的 `prevAnchor*` 从父体素复制，`voxelDisp/Vel` 清零）。

---

## 5. 切割流水线

### 5.1 笔画 → 表面折线

```
input : CutStroke.points (世界坐标，n 个采样)
1. 对每段采样做射线/最近三角定位（复用 viewport 的 raycast 结果）
2. 相邻命中三角形之间用"共享边行走"连成连续折线
   - 同三角：直线段
   - 跨边：在公共边上求交点，记录 (triId, edge, t)
3. 输出 CutPath { samples: [{ pos, triId, bary }], triSeq: Int32Array }
复杂度 O(n + 行走步数)，一条 5 cm 笔画 ≈ 20–60 个三角
```

**不做**全局测地线重算：折线直接取用户轨迹，符合"手术刀"直觉，也避免 Dijkstra/KNN 的预算。

### 5.2 三角形局部细分

只处理 `triSeq` 内三角。两种模式，取较优：

| 模式 | 触发 | 操作 | 新增 |
|---|---|---|---|
| A 边分割 1→2 | 切点落在一条边中间 | 复制该边两端顶点对（沿切向），生成 2 个三角 | +2 顶点，+1 三角 |
| B 三点分割 1→3 | 切点穿过三角（进边 + 出边） | 在进/出边各插一个顶点，连成内部边，1→3 | +2 顶点，+2 三角 |

统一后的"裂缝"表达：沿折线生成**两份重合顶点**（左右岸），把它们之间的原三角拆到两岸。判定"哪一侧"用切向 `t` 与三角形法向 `n` 叉乘得到的平面 `b = sign((p − c)·(t×n))`，只做点积符号判断，无分支树。

伪代码（每段）：

```
for seg in pathSegments:
    tri = seg.tri
    (i, j) = 进出边端点
    vL = dupVertex(i); vR = dupVertex(j)          // 空槽来自 freeVerts
    copyBinding(from=i, to=vL); copyBinding(from=j, to=vR)
    vL.pos = i.pos + eps*t;  vR.pos = j.pos - eps*t   // eps = radius*0.25，制造可见裂口
    rewriteTriangles(tri, i, j, vL, vR)           // 见 §5.3 补丁表
    markDirty(i, j, vL, vR)                       // 1-ring 入队
```

### 5.3 1-ring 补丁（唯一需要重建约束的地方）

对 `dirty` 中的每个顶点 `v`：

1. 用"顶点→三角"CSR（现有 `foldTriOffsets` 类似结构，改造为全量 CSR）枚举 1-ring 三角。
2. 重算这些三角的 `restInv2x2`、`restArea`（R4：以**当前**形状为 rest，即塑性重基准）。
3. 重算 1-ring 内的边：若边已存在（哈希表 `(min,max) → edgeIdx` 查询）则更新 `restLen`，否则**追加**新边。
4. 把被拆开的边 `alpha` 置 0 并 `active=0`（伤口两侧不再有跨缝边约束）。
5. `strain` 清零、`topologyEpoch++`。

成本：一条 5 cm 切口 ≈ 60 三角 × 3 边 ≈ 180 次边查表 + 60 次 rest 重算，量级 0.1–0.2 ms。

### 5.4 脂肪晶格切分

脂肪不是网格而是**晶格约束图**，切割 = 把跨切面的边/四面体失效，并把需要分离的体素复制成两个：

```
输入: 切面 S（由 CutPath 沿皮肤法向向内 extrude 得到，深度 = stroke.depth）
1. 选出与 S 相交的体素集合 Vc（用体素网格 key 直接定位，O(|Vc|)）
2. 对 Vc 内的边 e，若两端体素落在 S 两侧 → alpha=0, active=0
3. 对 Vc 内的四面体 t，若其顶点跨 S 两侧 → active=0, boundary=1
4. 对 Vc 内每个体素，用"失效边后的连通性"做 DSU（只在本地区域内 union）
   - 若该体素的 incident 约束分裂成 ≥2 个连通分量 → 复制体素：
     * 新体素继承父体素的全部静态属性（stiffness/invMass/boneIndex/compartmentId…）
     * 按分量把贡献边/四面体改写到对应副本（改写 `edgeA3/edgeB3` 的 int32 与 arena 的 xyz）
     * 两个副本共享 `anchorWorldPos`（仍由同一骨骼驱动）
5. 更新 skin→voxel 绑定：绑定到被复制体素的皮肤顶点，按所在侧改绑到对应副本（§5.5）
```

为什么用 DSU 而不是"平面半空间分类"：解剖表面是曲面、切口有深度与分支（Y 形切口），DSU 只依赖实际失效的边，不需要解析曲面求交，鲁棒且 O(局部)。

**tet 自由边界（重要物理细节）**：切面处的四面体变成"半个立方体"，若仍按原体积 `restVol` 求解，会阻止伤口张开。处理：`boundary=1` 的 tet 体积刚度 `×0.35`，并把其体积目标改为"当前体积"（R4 塑性重基准）。实测手段见 §14 的检视工具（对比切开 1 cm 后 200 帧内的体积漂移）。

### 5.5 绑定重映射

`UnifiedSkinMeshData` 的每个皮肤顶点有 6 个驱动体素与权重（`voxelIndices/voxelWeights`）。规则：

1. 复制顶点继承父顶点的 6 元组。
2. 若其中某体素已被复制（§5.4），替换为"与父顶点同侧"的副本。
3. 权重不重新归一（保持父值），因为两副本的静止位置相同 → 位移场连续；只在**跨缝**时（父顶点位于缝上）按 0.5/0.5 分摊到两侧副本，避免单侧被拉扯。
4. 骨骼绑定（`boneIndices/boneWeights`）直接继承，不重算——切口不改变骨骼隶属。

### 5.6 裂口 ribbon（视觉与力学闭合）

切开后露出内部，需要一层"创面"：

- 沿 CutPath 每 2 个采样生成 1 对 ribbon 顶点，向内偏移 `depth*0.35`；
- ribbon 三角网格：`(rimL_k, rimR_k, rimR_k+1)` 与 `(rimL_k, rimR_k+1, rimL_k+1)`；
- ribbon 顶点绑定到**切口两侧最近的体素各 50%**，从而随伤口开合运动；
- ribbon 有独立材质槽（真皮/皮下色），不影响 skin 材质；
- ribbon 加入 `cutCollision` 的活跃集（翻片时自碰）。

成本：5 cm 切口 ≈ 30 对顶点、60 个三角，0.03 ms 量级。

---

## 6. 渐进切割力学

### 6.1 断裂判据（借 NeDO 的形式，不借其求解器）

| 组织 | 判据 | 阈值（可调） |
|---|---|---|
| 皮肤/筋膜（膜） | 三角形最大主伸长 `λmax` | `λmax > 1.35` 立即切；`1.05–1.35` 累积伤害 |
| 脂肪（体） | 四面体最大主拉伸 `σmax / E` | `> 0.45` 立即断；`0.25–0.45` 累积 |

伤害累积：`d += (λ − λ_soft) * dt / τ`（`τ ≈ 0.25 s`），`d ≥ 1` 触发断裂 op。这样"慢慢拉会先变白再断"，符合软组织手感，也避免单帧数值尖峰误切（NeDO 的纯阈值判据在 25 µs 步长下才稳，我们是 1/60 s，必须加时间积分）。

### 6.2 切割瞬间的重基准（R4）

对受影响的三角/四面体：`restArea/restVol/restLen = 当前值`，`strain = 0`，`alpha` 恢复为材料值（新边界不继承旧的损伤）。对 ribbon：`restLen = 当前值`。

### 6.3 凝血/粘聚（可选，视觉与稳定性）

伤口两侧对应顶点之间加**粘聚弹簧**（cohesion）：`k_c` 随时间指数衰减到 0（`k_c *= exp(-dt/τ_c)`，`τ_c ≈ 0.6 s`）。作用是①避免切口瞬间"啪"地弹开、②模拟组织液粘连、③在预算不足时提供数值阻尼。本身作为普通边约束加入边池，零额外内核。

---

## 7. 步进顺序（帧内插入点）

```
stepAnatomyViewportFrame(dt):
  1. resolvePose / DQS                        （现有）
  2. updateSelfCollisionContext                （现有）
  3. ── cutStage ───────────────────────────────  NEW
     a. cutQueue.drain(workBudget)             // 应用上一帧产生的 op（确定性顺序）
     b. cutDamage.scan(dirtySet, budget)       // 只扫 dirty 顶点所在的边/三角
     c. cutCollision.rebuildActiveSet()        // 切口局部哈希（≤1024 对）
  4. stepMuscleSimulation                      （现有）
  5. stepFatSimulationWasm                     （现有；切口已体现为 alpha=0 / boundary）
  6. deformSkinMesh                            （现有顺序：DQS → stretch → 碰撞 → stretch → normals）
     └ 在"碰撞"位置插入 cutCollision.resolve() // 局部 VT/EE + DAT 式截断
  7. deformFasciaMesh / deformMuscleMeshData    （现有）
  8. cutDamage.enqueueFromPositions()          // 用新位置生成下一帧的 op
```

为什么把切割放在 `stepFatSimulation` **之前**：脂肪求解是 3 轮 Jacobi，若在中途改约束数组会造成"半新半旧"的非确定性状态；放在阶段 3 则整帧看到一致拓扑。

为什么伤害检测放在阶段 8：用**本帧最终位置**计算，下一帧生效（16 ms 延迟）。这换来"绝不在求解迭代中改拓扑"的强不变量，用 1 帧延迟交换确定性，值。

---

## 8. 内核改动清单

| 内核 | 改动 | 说明 |
|---|---|---|
| `xpbdEdgeJacobi` / `xpbdTetJacobi` | **不改** | 失效通过 `edgeStiffFactor/tetStiffFactor = 0` 体现 |
| `fatStage1AndIntegrate` | **不改** | 新体素的静态行已填好 |
| `fatPostXpbdAndFinish` | **不改** | 依赖 `voxelCount` 参数，追加体素后传新值 |
| `skinStretchGs` | 只改入参 | `edgeScreenPtr/edgePayloadPtr` 指向新边表；`colorCount` 由 JS 重算后传入 |
| 新增 `cutEdgeStrainScan` | 新增（小） | 对 dirty 边算 `ΔL/L`，写回 `strain`；纯读写数组 |
| 新增 `cutTriStressScan` | 新增（小） | 对 dirty 三角算 `F` 的最大奇异值近似（`sqrt(tr(FᵀF))`） |
| 新增 `cutLocalVTEE` | 新增（中） | 局部哈希网格 + 点三角/边边距离 + 位移截断（DAT 式） |

新增内核全部满足：无分支决策（只有 `min/max/select`）、无 FMA、f32 单精度、与 JS 参考实现同文件相邻导出（§9）。

---

## 9. 纯 JS / WASM 数值等价规范

### 9.1 等价层级

| 级别 | 定义 | 适用范围 | 验收 |
|---|---|---|---|
| **L1 位级** | 每个 f32 存储值完全相同 | 新增内核（`cut*`）、所有纯整数拓扑 | 逐字节比较 |
| **L2 容差** | 单帧 `RMS ≤ 0.65 mm`，无发散 | 既有内核（不改动，维持现状） | `tools/compare-skin-run.ts` |

新增代码一律按 L1 要求写，既有代码维持 L2（改动它们风险大于收益）。

### 9.2 L1 的六条实现规则

1. **拓扑与判据只在 TS**（R1）：WASM 收到的是"要算哪些元素、用什么阈值"的纯数据，不含任何比较后分支改变数组结构的逻辑。
2. **禁止 FMA 收缩**：`wasmEmit.ts` 只提供 `f32.add/mul/div/sqrt/min/max/abs`，**不得**引入 `f32.fma` 或 `f64.promote`。JS 侧对应位置不得使用 `Math.hypot`（算法不同）、不得依赖 JIT 的融合。
3. **JS 中间量收口**：新内核的 JS 参考实现每个中间结果用 `Math.fround(...)` 包裹（现状代码是 f64 计算、f32 存储，故只能到 L2）。这是新代码能达到 L1 的唯一途径。
4. **`sqrt` 前必须 clamp**：`Math.max(x, 0)` / `f32.max(x, 0)`，因为 `sqrt(-0.0)` 与 NaN 位型在 JS/WASM 间不一致。
5. **迭代顺序固定**：Jacobi（脂肪）顺序无关；Gauss-Seidel（皮肤）必须使用**同一份颜色区间表**。切口后重新着色在 JS 里做一次确定性贪心（按活跃顶点索引升序、颜色号最小可用），把 `colorEnds/colorCount` 传给 WASM；WASM 内不得自行分配颜色。
6. **禁用依赖 NaN 的比较**：新内核里所有 `select(a, b, cond)` 的 `cond` 必须是有限值构造的显式布尔（如 `d < r`），不得依赖 `NaN` 传播行为。

### 9.3 双实现的结构约定

每个新内核在 `simWasmKernels.ts`（或新的 `simWasmCutKernels.ts`）中成对出现：

```ts
export function buildCutEdgeStrainScan(): WasmFn { /* emit */ }
export function cutEdgeStrainScanJs(...): void { /* Math.fround 版本，逐行对应 */ }
```

同名 + 同参数 + 相邻放置，使"改一个忘一个"在 review 时可见。

### 9.4 验证方法（不新增测试文件）

新增调试工具 `tools/cut-inspect.mjs`（AGENTS 要求的"一次调用拿到指定状态"）：

```
bun tools/cut-inspect.mjs \
  --preset avg \
  --stroke "0.02,1.05,0.30;0.02,1.02,0.34;0.02,1.00,0.38" \
  --depth 0.014 --radius 0.006 \
  --frames 12 \
  --opacity 0.35 --hide fascia,muscle \
  --zoom "shoulder:0.12" \
  --json
```

输出（stdout JSON + 可选 PNG）：

```json
{
  "topology": { "verts": [14852, 14940], "tris": [29700, 29840],
                "edges": [22239, 22410], "tets": [3068, 3068],
                "disabledEdges": 96, "freeBoundaryTets": 12 },
  "budget":   { "opsApplied": 7, "opsDeferred": 0, "cutMs": 0.31 },
  "stagesMs": { "pose": 0.13, "fat": 1.26, "skin": 2.04, "fascia": 1.55 },
  "equivalence": { "newKernelsMaxUlp": 0, "legacyRmsMm": 0.41 },
  "wound": { "gapMm": 6.2, "cohesionRemaining": 0.38 }
}
```

这个工具同时服务人（截图 + 透明度 + 部位缩放）与 Agent（单调用、结构化 JSON、粒度可控），符合 AGENTS 的 Debug Tool 要求。

---

## 10. 性能预算

| 阶段 | 未切割帧 | 切割帧（5 cm 切口典型） | 最坏（长切口/多处） |
|---|---|---|---|
| 队列 drain + 三角细分 + 1-ring 补丁 | 0 | 0.18–0.28 ms | 0.35 ms（受预算硬截断） |
| 脂肪 DSU + 体素复制 + arena patch | 0 | 0.06–0.12 ms | 0.15 ms |
| 绑定重映射 | 0 | 0.03–0.05 ms | 0.06 ms |
| ribbon 生成 | 0 | 0.02–0.03 ms | 0.04 ms |
| 伤害扫描（dirty 集） | 0.015–0.025 ms | 0.02 ms | 0.05 ms |
| 局部 VT/EE 接触（≤1024 对） | 0.02 ms | 0.10–0.18 ms | 0.25 ms |
| **合计增量** | **0.02–0.05 ms** | **0.41–0.68 ms** | **0.85 ms** |

对 `highfat`（已 8.03 ms）唯一可行组合：

1. 切割预算按预设缩放：`budget *= 6.0 / currentTotalMs`（用上一帧的实测阶段总和，作为纯数据输入，不影响确定性 —— 它只决定"这一帧应用哪些 op"，而队列顺序固定，故结果仍可复现）。
2. 局部 VT/EE **隔帧执行**（奇数帧跳过），用上一帧的接触平面做截断（DAT 允许陈旧平面，只是保守性略降）。
3. 若某帧 `cutMs + stageMs > 15 ms`，本帧不应用任何新 op（只保留已应用结果），下一帧继续 —— 视觉上是"切割有 1–2 帧延迟"，不会掉帧。

编译期开关（`cutBudget.preset`）是纯常量，不引入运行时 feature flag 分支。

---

## 11. 切口自接触（把 NeDO 的碰撞局部化）

现状 `selfCollision.ts` 是"胶囊代理 + 折痕/臀沟专用顶点表"，不是通用 VT/EE。切口翻片必须通用，但**只需在切口附近**：

```
活跃集 A = { 距任一切口顶点 ≤ 0.08 m 的皮肤/ribbon 顶点 }   // 典型 300–800
1. 每帧对 A 建均匀网格：cell = 2 * queryRadius（queryRadius ≈ 0.006 m）
   哈希：cellKey → (start, count)，插入用计数排序（两次线性 pass，无原子）
2. 对 A 内每个三角/边查 27 邻域，得到候选 VT/EE 对
3. 拓扑排除：共享顶点的对直接跳过（1-ring / 2-ring 用现有 CSR）
4. 精确测试：点-三角、边-边（与 NeDO 同公式），得到最近距离 d 与法向 n
5. 截断（DAT 式）：若 d < 0，沿 n 把顶点位移截断到 d = +ε；同时把该位移写回为"已接受位移"
6. 摩擦：切向相对位移 × μf，只作用于接触对内
```

与 NeDO 的差异：他们每帧对全场景建哈希（53.5% 时间），我们只对 A（<5% 顶点）建，预算降两个数量级；代价是"A 之外不检测"，对手术演示足够（刀口永远在 A 内）。

---

## 12. 渲染与 UI 边界

- **几何容量**：`topologyEpoch` 变化且 `capacity` 跨档时，`src/scene` 侧重建 `BufferAttribute`（1.5× 增长）。非跨档时只更新 `count` 与 `needsUpdate`，不重建。
- **索引**：皮肤 `indices` 变化时必须 `setIndex(I, 0)` 且更新 `drawRange`。
- **材质**：ribbon 用独立 `MeshStandardMaterial`（`roughness 0.55, color #7a2b2b`），不参与 skin 的 pearlescent 材质。
- **交互**：`viewportPointerController` 增加 `cut` 笔刷模式：pointerdown 收集世界坐标采样 → pointerup 调 `applyCutStroke`。物理层不做 raycast，命中三角由 scene 层传入（跨层只经门面）。
- **诊断**：`tools/inspect-sim.mjs` 已有图层/透明度/部位截图能力，切割状态通过新增 `--stroke` 参数接入 `cut-inspect.mjs`，不改现有 CLI 语义。

---

## 13. 风险与对策

| 风险 | 现象 | 对策 |
|---|---|---|
| tet 体积约束阻止伤口张开 | 切开后 0.5 s 内自动闭合 | §5.4 自由边界 + 体积刚度 ×0.35 + rest 重基准；用 `cut-inspect` 的 `wound.gapMm` 曲线验收 |
| 皮肤 Gauss-Seidel 颜色失效 | 切口附近抖动/爆点 | 只在切区重着色；把颜色区间表作为纯数据传入 WASM（§9.2 规则 5） |
| 绑定跨缝泄漏 | 一侧被另一侧拖动 | §5.5 按侧重映射 + 缝上顶点 0.5/0.5 分摊 |
| arena 容量不足 | 切割到一半抛错 | 1.35×/1.25× 预分配 + 跨档时一次性重建（可接受的一次性 3–5 ms） |
| 高频切导致碎片率上升 | 约束遍历变慢 | 碎片率 >25% 时摊销压缩（按索引顺序重建，保持确定性） |
| 与既有 `compare-skin` 回归冲突 | 参考帧对不上 | 工具支持 `--no-cut` 基线；切割默认关闭（`cutEnabled=false`），只在新页面/新模式启用 |
| 无测试约束下的静默退化 | 切割逻辑写错但无人发现 | 依赖 `cut-inspect.mjs` 的 `topology/equivalence` 字段做人工/Agent 回归；CI 仍只跑 `lint/test/build` |

---

## 14. 分阶段落地（每阶段可独立验收）

| 阶段 | 内容 | 验收标准（用 `cut-inspect.mjs`） | 改动面 |
|---|---|---|---|
| **P0 视觉切口** | 只生成 ribbon + 把脂肪跨缝边 `alpha=0`，不做顶点复制 | `disabledEdges > 0`；`cutMs < 0.15`；画面出现可见裂口 | 新增 `cutTypes/cutSurfacePath/cutFatLattice(仅失效)`，改 `softBody` 一处调用 |
| **P1 皮肤拓扑** | 三角细分 + 顶点复制 + 1-ring 补丁 + 绑定重映射 + 着色重算 | `verts/tris` 增量正确；`newKernelsMaxUlp == 0`；切口可张开 | 新增 `cutMeshSurgery/cutConstraintPool/cutBindings` |
| **P2 脂肪分离** | DSU 分侧 + 体素复制 + tet 自由边界 + arena 增长 | `wound.gapMm` 稳定在 4–8 mm 不回弹；体积漂移 <3% | 扩展 `cutFatLattice`、`softBody` 容量 |
| **P3 局部自接触** | 活跃集哈希 + VT/EE + DAT 式截断 + 摩擦 | 翻片不自穿；`contactPairs ≤ budget`；`cutMs < 0.6` | 新增 `cutCollision` + 一个 WASM 内核 |
| **P4（可选）膜/弯曲能量** | 切区改用 NeDO 的三角膜 + 二面角弯曲 | 切口边缘褶皱自然；整体 ms 不升 | `cutConstraintPool` + 两个新内核 |

每个阶段结束都跑一次 `bun run lint` 与 `bun run bench`（不新增测试），并把阶段数字记入本文件表格。

---

## 15. 与既有门面的关系（不破坏边界）

| 层 | 变化 |
|---|---|
| `src/anatomy/*` | 新增 `cut/` 子目录；`index.ts` 增加 3 个导出；`softBody.ts` 增加"容量/追加体素"能力；`xpbdFatSolver.ts` 不改 |
| `src/scene/*` | 只在 `viewportFrameStep.ts` 的阶段 3 调用 `drainCutQueue`；`viewportPointerController.ts` 增加 cut 笔刷；几何容量重建走现有 sync |
| `src/components/*` | 只加一个"切割"开关/强度滑杆（走现有 ControlDock 模式） |
| `tools/*` | 新增 `cut-inspect.mjs`；`inspect-sim.mjs` 语义不变 |
