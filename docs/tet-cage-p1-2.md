# P1-2：脂肪晶格双层壳四面体化（tetCage）

> 上游问题：P0 探测显示现有 `CUBE2` 拓扑只对"8 角齐全的完整立方体"生成四面体，导致薄壳体型下 78% 体素不被任何四面体引用；NeDO `validateTetMesh` 会以 `unreferenced_vertex` 直接拒收。
> 本轮范围：新增独立模块 + 离线校验脚本，**不改 `softBody.ts` 锚点抽取**，不改任何既有内核。

---

## 1. 构造

`src/anatomy/tetCage.ts`：输入原始 `FatVoxel[]`（位置恒为 `pitch` 的整数倍，因此所有构造是精确的），输出一个笼：

| 层 | 来源 | 作用 |
|---|---|---|
| `interior`（family 0） | 完整立方体的 2 个 stella-octangula 四面体，与原 `CUBE2` **同构** | 保留既有 `FAT_XPBD_TET_ALPHA_SCALE = 0.25` 标定 |
| `shell`（family 1） | 对未被引用的体素，在 1-ring→2-ring 邻居里选"最胖"的三点组成四面体（两轮择优：先 `h/L ≥ 0.12`，无解再退回 `0.02`） | 覆盖薄壳，体积目标 `pitch³/6` |
| `shard`（family 2） | 孤立体素 + 3 个 ghost 顶点（沿局部正交基，半径 `0.35·pitch`） | 保证 `unreferenced = 0` 的兜底；物理上不作为体积约束 |

不变量：

1. `cage.positions[0 .. voxelCount-1]` 与体素一一对应 → **锚点索引不变**，P1-1 可以照旧按体素索引取锚点；ghost 顶点追加在尾部（`vertexVoxel = -1`）。
2. 每个四面体写入前统一为**正有符号体积**（负则交换 1/2 号顶点），并剔除 `h/L < 0.02` 的薄片。
3. 不分配 WASM arena，不注册任何全局状态。

`src/anatomy/tetCageValidate.ts`：逐条复刻 NeDO `validateTetMesh`（阈值同为 `±1e-14`、排序去重键、unreferenced 扫描），另加体积/形状/梯度范数诊断与 `calibrateCage()` 标定。

---

## 2. 验证命令与结果

```bash
bun tools/validate-tet-cage.ts                 # 三个体型，表格 + PASS/FAIL（退出码 0/1）
bun tools/validate-tet-cage.ts --json --out /tmp/cage.json
bun tools/validate-tet-cage.ts --isolated drop --presets lean_10_10
bun tools/validate-tet-cage.ts --scheme shell-only --presets lean_10_10
```

实测（pitch 与生产一致，`computeEffectiveVoxelPitch(0.02, …)`）：

| preset | 体素 | 基线 tet | 基线未引用 | 笼 tet | interior | shell | shard | ghost | 未引用 | 翻面 | 退化 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lean_10_10 | 3,671 | 390 | **78.0%** | 1,887 | 390 | 1,467 | 30 | 90 | **0** | **0** | **0** | PASS |
| avg_100_100 | 6,473 | 3,068 | 34.4% | 4,315 | 3,068 | 1,242 | 5 | 15 | **0** | **0** | **0** | PASS |
| highfat_190_80 | 11,077 | 11,276 | 11.3% | 12,025 | 11,276 | 742 | 7 | 21 | **0** | **0** | **0** | PASS |

各层质量（静止构型）：

| preset | 层 | 数量 | 最小体积 | 中位体积 | 最小 h/L | 中位 Σw‖∇V‖² |
|---|---|---|---|---|---|---|
| lean | interior | 390 | 2.67e-6 | 2.67e-6 | 0.707 | 6.47e-8 |
| lean | shell | 1,467 | 1.33e-6 | 2.67e-6 | 0.063 | 6.47e-8 |
| lean | shard | 30 | 1.98e-8 | 1.98e-8 | 0.062 | 7.57e-10 |
| avg | shell | 1,242 | 2.44e-6 | 4.89e-6 | 0.148 | 1.45e-7 |
| highfat | shell | 742 | 3.22e-6 | 6.45e-6 | 0.250 | 2.10e-7 |

对照实验：

- `--isolated drop`：ghost 归零，但 lean 出现 **20 个未引用顶点** → 严格 `unreferenced=0` 必须有 shard 兜底。
- `--scheme shell-only`：lean 1,808 tet 仍 PASS → 内部体可以去掉，用于"只给 NeDO 一个薄壳"的轻量路径。

成本：笼构建 `buildMs` 在 40–260 ms（一次性，离线）；运行时 tet 数 lean 390→1,887（4.8×）、avg 3,068→4,315（1.4×）、highfat 11,276→12,025（1.07×）。

---

## 3. 翻面防护重新标定

现有内核（`simWasmKernels.ts` `buildXpbdTetJacobi`）的保护是三项：

```
active = (invSixRest != 0) & (sixVol > 6e-10) & (|c| >= 2e-5),  c = clamp(sixVol*invSixRest - 1, -0.65, 0.65)
```

标定结论：

1. **绝对阈值 `6e-10` 实际等价于"只在完全翻面时才冻结"**：最薄壳体的静止 `sixVol` 为 `1.19e-7`（lean）～`2.87e-7`（highfat），比值 `≈ 0.005`。也就是说四面体塌陷到静止体积的 0.5% 之前，约束仍然"有效"，此时梯度已被放大数百倍。
   → 建议改为**相对判据** `J = sixVol * invSixRest`，取 `J_min = 0.10`（低于 10% 静止体积即冻结），对所有层自适应，不需要按层给不同的绝对 eps。
2. **shard 层不应参与体积约束**：其梯度范数比内部体低 86×，任何 alpha 都会让它形同虚设。最小改动是把 `invSixRest` 写 0 —— 内核已有 `invSixRest == 0 → skip` 的分支，零改动即生效；NeDO 侧仍视为合法元素（满足引用规则）。
3. **per-family alpha 缩放**：`calibrateCage()` 输出 `stiffFactorByFamily`。实测 shell/interior 的 `Σw‖∇V‖²` 中位值相等 → **shell 缩放 = 1.0**，即 `FAT_XPBD_TET_ALPHA_SCALE = 0.25`、`FAT_XPBD_TET_SCALE = 3.0` 对壳层可直接沿用；只有 shard 需要 0.0117（或按 2 直接禁用）。
4. 建议增加**冻结计数遥测**（每帧被 `sixVol` 判据跳过的 tet 数），否则"静默失效"无法观测——这正是 P0 那类问题再次发生的入口。

---

## 4. P1-1 锚点阶段抽取（已实现）

`src/anatomy/anchorSpawn.ts`（146 行，纯函数，不触碰 WASM arena / 不改 `softBody.ts`）：

```ts
export interface AnchorSpawnOptions {
  pitch: number;
  policy?: 'all' | 'connected';   // 'all' 保持现状；'connected' 按 minNeighbors 剔除
  minNeighbors?: number;          // 默认 1（剔除完全孤立）
  connect?: (a: number, b: number) => boolean;
}
export interface AnchorSpawn {
  keep: Int32Array;               // 严格升序的原始体素索引
  remap: Int32Array;              // 原始 → 压缩；-1 = 剔除
  dropped: { isolated: number; lowConnectivity: number };
  stats: { sourceVoxels; kept; keptPct; neighborHistogram: number[7]; planMs };
}
export function planAnchorSpawn(voxels: FatVoxel[], o: AnchorSpawnOptions): AnchorSpawn;
export function verifyAnchorSpawn(spawn: AnchorSpawn): string[];  // keep 升序/唯一 + remap 互逆
```

`tetCage` 新增 `keep?: Int32Array`：给出时笼只为这些体素建顶点，`vertexVoxel[i] === keep[i]`，
`connect` 回调统一收到**原始体素索引**；`stats.voxelCount` = 锚点数、`stats.sourceVoxelCount` = 输入全集。

验证结果（`bun tools/validate-tet-cage.ts --anchor connected --cache /tmp/cage-cache`）：

| preset | 体素 | keep | 保留率 | 剔除(孤立/低连接) | 笼锚点 | shard | 对齐 | 确定性 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| lean_10_10 | 3,671 | 3,612 | 98.39% | 59 / 0 | 3,612 | 30 | ok | yes | PASS |
| avg_100_100 | 6,473 | 6,462 | 99.83% | 11 / 0 | 6,462 | 8 | ok | yes | PASS |
| highfat_190_80 | 11,077 | 11,064 | 99.88% | 13 / 0 | 11,064 | 7 | ok | yes | PASS |

`--anchor all` 时 keep = 全量（100%），三预设同样 PASS 且对齐。

读法：

1. 剔除的全是**零邻居**体素（`isolated`），`lowConnectivity` 恒为 0（默认 `minNeighbors=1`）；调到 2 才会开始剪掉只有单邻居的薄边。
2. 即使剔除孤立体素，**shard 兜底仍然必要**（30/8/7 个）：这些节点有邻居，但没有任何三点组合能构成非退化四面体——这正是"有邻居 ≠ 可四面体化"的反例，`--isolated drop` 在 P1-2 里留下的 20 个未引用顶点也是同一批。
3. `planAnchorSpawn` 单次 4–8 ms（纯 JS，只在装配期跑一次），两次调用结果逐字节一致。

---

## 5. 工具与缓存

```bash
bun tools/validate-tet-cage.ts --anchor connected --cache /tmp/cage-cache   # 首次：建模 + 写缓存
bun tools/validate-tet-cage.ts --anchor connected --cache /tmp/cage-cache   # 再次：cacheHit=true
bun tools/validate-tet-cage.ts --anchor all --isolated drop --presets lean_10_10
bun tools/validate-tet-cage.ts --json --out /tmp/cage.json
```

`--cache <dir>` 以 `preset__pitch*.json` 缓存 `{bones, voxels}`（avg 约 4 MB），跳过解剖装配与体素化：

| 路径 | 三预设总耗时 |
|---|---|
| 冷启动（建模 + 体素化） | ~35–40 s |
| 缓存命中 | **0.63 s**（单预设 127–213 ms） |

`--json` 载荷新增 `anchor` 段：`policy / kept / keptPct / droppedIsolated / droppedLowConnectivity / neighborHistogram / planMs / deterministic / alignedToCage / problems`，以及每行的 `cacheHit`。

---

## 6. 本轮未做（留给 P2）

- 不把笼接入 `stepFatSimulation`（`soa` 容量、`FAT_STATE_STRIDE` 追加 16B、arena 1.25× 预留）。
- 不改 `packConstraintStiffness`（per-family `stiffFactor` 与 `invSixRest=0` 需要在 P2 一次性落地）。
- shell 层最大体积可达目标值 8×（跨 2-ring）；**`4×target` 上限按约定留到 P2 用 A/B 再定**，本轮不加。
- 不做"被剔除体素仍贡献皮肤绑定"的降级路径（当前剔除即完全退出物理与绑定）。
