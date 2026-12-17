# NeDO 布料/软体能力的渲染与交互接入设计

> 状态：设计稿，未改产品代码。
> 范围：在 SomaForge 3D（`tissue-sim-demo`）中接入实时可切割布料，复用现有 `src/scene` 视口主循环、Blender 风格相机、笔刷拾取与图层重建。
> 边界：跨层调用只经 `src/anatomy/index.ts` 与 `src/scene/index.ts`；默认物理仍在 CPU/WASM，WebGL 只渲染；不新增测试，不修改 `AGENTS.md`。

---

## 0. 结论先行

### 0.1 参考实现事实核查

| 参考 | 实际能力 | 对本项目的含义 |
|---|---|---|
| `https://zhoujingyu.com/nedo/` | 可交互 WebGPU demo：Cloth / Sphere / Squishy Ball 三场景；Pull / Orbit 双模式；网格 2K/3K/4K；迭代 5/10/20/30；阻尼四档；实时 VT/EE 自接触计数与 FPS。 | 交互范式可直接借鉴：**顶点级拉拽 + 相机模式切换 + 实时统计**。但该页的“撕裂/穿孔/玻璃破碎”是论文泛化展示视频，不是可操作的切割工具。 |
| `https://github.com/scottstts/NeDO-Web-Sim` | 生产级库：WGSL compute + 预训练权重；对外交互只有 `body.grab(vertex, target, { stiffness, radius, maxForce, damping })`、`setVertexForces()`、pin、stitch；Three.js `WebGLRenderer` 走 `webgl-async-ring`（1 帧异步延迟）。 | **没有暴露 cut/tear API**。库内不存在运行时拓扑切割；论文的“Cloth tearing / Spike puncturing”来自 PyTorch 参考实现，`nedo/collision/topology.py` 只做边-面关联与接触过滤。切割必须本项目自研。 |

参考实现里可直接复用的渲染/交互事实：

- 布料以 `position` / `normal` 两个动态 `BufferAttribute` 驱动，GPU 只做蒙皮/拷贝；
- 示例材质统一 `side: THREE.DoubleSide`；
- 拾取用“最近顶点 + 随深度增大的容差”（`tol = 0.012 + 0.011 * t`），排序分数 `score = t + dist * 2.5`，优先前层；
- 命中布料后 `stopImmediatePropagation()` + `controls.enabled = false`，用一个相机朝向的拖拽平面移动 `grab` 目标；
- 布局建议：`kinematicInterpolation` + 每渲染帧一次 collider/pin 更新 + 单 `queue.submit()`；
- 透明与双面同时开启时需要双 pass（或 `forceSinglePass = false`），否则背面排序错误。

### 0.2 本项目的四个关键取舍

1. **首个可切割对象是独立“布料层/布片”，不是 Surface Nets 外皮。**
   外皮是水密流形，带骨权重、体素绑定、自碰撞与脂肪耦合；直接切开需要补切面、重算绑定、破坏闭合体积。布料层拥有独立拓扑、独立材质、独立求解器，切割风险可控。外皮切割放到后续阶段，并带切口盖面与绑定重采样。
2. **默认仍走 CPU/WASM 物理。**
   新增 `src/anatomy/cloth*` 的 XPBD 膜 + 边撕裂求解；NeDO WebGPU 只作为同一 `ClothSolver` 接口后的可选后端，`navigator.gpu` 不可用或帧率不足时自动回退。这样不破坏“WebGL 只渲染”的仓库不变量。
3. **拓扑变更只在 pointerup 提交，拖动过程零重建。**
   拖动只做表面投影、切割预览和局部约束弱化；提交时一次性重三角化并上传 index。保证现有零分配单帧热路径不被切割打断。
4. **布料不进入脂肪求解器，也不触发全量解剖重建。**
   现有 `onDragEnd` 会调用 `rebuildVoxels()`（[AppCore.tsx L136](../src/AppCore.tsx#L136)），一次全量快照包含体素、外皮、筋膜与体重，切割绝不能走这条回调。布料需要独立的 `onClothStrokeCommit` 与 `clothRevision`。

---

## 1. 现有实现对齐（接入锚点）

| 关注点 | 现有实现 | 接入方式 |
|---|---|---|
| 模式枚举 | `EditMode` 定义于 [types.ts L11-L19](../src/anatomy/types.ts#L11-L19) | 新增 `'cloth'` |
| 指针分发 | [viewportPointerController.ts L134-L227](../src/scene/viewportPointerController.ts#L134-L227) 按 `mode` 分支 | 在 `inspect` 之后、`preview/paint` 之前插入 `cloth` 分支 |
| 表面拾取 | `raycastSkinSurface()` [L74-L101](../src/scene/viewportPointerController.ts#L74-L101)；`pickClosestSkinVertexAtClientPos()` [viewportInspectHelpers.ts L76-L103](../src/components/viewportInspectHelpers.ts#L76-L103) | 扩展为返回三角形 + 重心坐标的通用拾取 |
| 指针释放 | `onPointerUp` [L291-L312](../src/scene/viewportPointerController.ts#L291-L312) | 在这里提交 stroke，而不是逐点提交 |
| 滚轮 | `onWheel` [L314-L329](../src/scene/viewportPointerController.ts#L314-L329) | 布料模式下调整切割半径/深度 |
| 触控 | `onTouchTap` [L117-L132](../src/scene/viewportPointerController.ts#L117-L132)；`TouchNavigationTracker` 单指=旋转 [touchNavigation.ts L100-L111](../src/scene/touchNavigation.ts#L100-L111) | 布料模式需把单指改为切割，双指保留导航（或长按切割） |
| 相机 | `BlenderViewportControls`：左键仅在 Space 按下时旋转，右键/中键导航 [blenderControls.ts L226-L265](../src/scene/blenderControls.ts#L226-L265)；`isNavigating()` [L57-L59](../src/scene/blenderControls.ts#L57-L59) | 左键切割与相机天然不冲突；`isNavigating()` 继续作为守卫 |
| 帧循环 | `requestRender` 按需渲染 [useViewportSceneMount.ts L73-L151](../src/components/useViewportSceneMount.ts#L73-L151)；`keepRunning` [L118-L126](../src/components/useViewportSceneMount.ts#L118-L126) | 增加 `clothNeedsStep` 到 keepRunning，否则布料只走一帧 |
| 单帧步进 | [viewportFrameStep.ts L105-L564](../src/scene/viewportFrameStep.ts#L105-L564)；`simActive` [L241-L247](../src/scene/viewportFrameStep.ts#L241-L247)；网格回写 [L421-L472](../src/scene/viewportFrameStep.ts#L421-L472) | 布料独立步进，不并入 `simActive`，避免脂肪求解器被持续唤醒 |
| 图层重建 | [useViewportSyncEffects.ts L113-L213](../src/components/useViewportSyncEffects.ts#L113-L213)；`rebuildSkinMeshForRuntime` [viewportLayerSync.ts L246-L352](../src/scene/viewportLayerSync.ts#L246-L352) | 新增独立 `clothRevision` 与布料重建函数，不复用 `unifiedSkin` 依赖 |
| 材质与排序 | 皮肤 `FrontSide` [viewportSceneSetup.ts L205-L221](../src/scene/viewportSceneSetup.ts#L205-L221)；renderOrder [viewportLayerSync.ts L82-L85](../src/scene/viewportLayerSync.ts#L82-L85) | 布料 `DoubleSide`，单独 renderOrder 层 |
| UI 控制坞 | 分区表 [ControlDock.tsx L145-L154](../src/components/ControlDock.tsx#L145-L154)；展开状态 [L236-L247](../src/components/ControlDock.tsx#L236-L247)；渲染 [L460-L478](../src/components/ControlDock.tsx#L460-L478) | 新增 `ControlDockCloth` 分区 |
| 快捷键 | [useGlobalEditorHotkeys.ts L28](../src/hooks/useGlobalEditorHotkeys.ts#L28) 的 Tab 顺序 | 把 `'cloth'` 加入顺序 |
| 测试桥/URL | `VALID_MODES` [useEditorTestBridge.ts L49-L58](../src/hooks/useEditorTestBridge.ts#L49-L58)；`VALID_LAYERS` [L71](../src/hooks/useEditorTestBridge.ts#L71) | 同步加入 `cloth` 模式与图层 |
| 状态中枢 | `handleChangeMode` [useAnatomyEditorState.ts L361-L369](../src/hooks/useAnatomyEditorState.ts#L361-L369)；快照重建 [L216-L262](../src/hooks/useAnatomyEditorState.ts#L216-L262) | 新增布料状态与独立 revision |

---

## 2. 目标形态与模块边界

### 2.1 新增模块

```
src/anatomy/cloth/
  clothTypes.ts        // ClothMeshData / ClothSimBuffers / 工具设置 / Stroke
  clothMesh.ts         // 基础布片生成、容量管理、属性插值
  clothCut.ts          // 表面 stroke -> 局部重三角化 -> 缝合/撕裂
  clothSolver.ts       // CPU XPBD 膜求解器（默认）
  clothBindings.ts     // pin / 碰撞代理 / 可选骨权重采样
  clothSolverNedo.ts   // 可选 WebGPU 后端（feature-detect，非默认）
  index.ts             // 子域内部出口（不直接给 UI 用）

src/scene/
  clothLayer.ts        // BufferGeometry、双面材质、切口封边、可见性
  clothGizmos.ts       // 切割预览 ribbon / 半径环 / 命中点
  clothPointer.ts      // 或并入 viewportPointerController 的 cloth 分支

src/components/
  ControlDockCloth.tsx // 工具面板
```

公共出口只增加两处：

- `src/anatomy/index.ts`：`createClothMeshData`、`stepClothSimulation`、`cutClothSurface`、`createClothSolver`、`ClothToolSettings`、`CutStroke`、`ClothCutResult`。
- `src/scene/index.ts`：`createClothLayerForRuntime`、`updateClothLayerForRuntime`、`rebuildClothGeometryForRuntime`、`updateClothGizmoForRuntime`。

### 2.2 数据流

```
[UI: 布料工具设置 / 切割模式]
              │ props.cloth
              ▼
[useAnatomyEditorState] ── clothRevision / cut op log ──┐
              │                                          │
              ▼                                          ▼
[Viewport3D props] ──► [scene/clothLayer] ──► BufferGeometry(position/normal/index)
              │                 ▲                          │
              │                 │ rebuildTopology          │ GPU 上传
              ▼                 │                          ▼
[viewportPointerController] ──► [anatomy/clothCut]   [WebGLRenderer]
   stroke 采样 / 预览            局部重三角化
              │                 │
              ▼                 ▼
        [clothSolver CPU/WASM] ── 每帧位置/法线 ──► clothLayer 动态属性
```

---

## 3. 切割交互接入 pointer controller 与 UI 控制坞

### 3.1 模式与状态机

新增 `EditMode = 'cloth'`，内部状态机：

```
idle ──pointermove 命中布料──► hover（预览 ribbon）
hover ──pointerdown 左键──► stroke（pointer capture）
stroke ──pointermove──► stroke（追加采样点，仅预览）
stroke ──pointerup──► commit（重三角化 + 求解器重建）
stroke ──Esc / pointercancel──► cancel（丢弃缓冲）
commit ──Ctrl+Z──► undo（从 base + op log 重放）
```

工具子模式：

- `slice`：切开但两侧共享缝合顶点，只禁用跨缝约束，切口可张开但不像撕裂那样完全分离；
- `tear`：沿缝复制顶点，跨缝约束删除，布料真正分离；
- `pull`：不做拓扑变更，只复用 NeDO 式 `grab` 拉拽（用于对照参考实现的手感）。

### 3.2 事件优先级

| 输入 | 导航模式 | 切割模式 |
|---|---|---|
| 左键拖拽 | 无（仅 Space+左键旋转） | **切割 stroke** |
| 中键拖拽 | 平移 | 平移 |
| 右键拖拽 | 旋转 | 旋转 |
| Space + 左键 | 旋转 | 旋转（临时让位给相机） |
| 滚轮 | 缩放 | 切割半径（Shift 深度，Alt 撕裂阈值），`wheelZoomEnabled=false` |
| 单指触控 | 旋转 | 切割（长按进入，或 UI 显式开关） |
| 双指触控 | 平移/缩放 | 平移/缩放 |

关键点：`BlenderViewportControls` 构造函数早于 `attachViewportPointerController`（[useViewportSceneMount.ts L153-L185](../src/components/useViewportSceneMount.ts#L153-L185)），所以同一 `pointerdown` 上相机监听先执行。桌面左键不受影响；**触控必须显式让位**，否则单指旋转会先吞掉切割。建议在 `BlenderViewportControls` 增加 `oneFingerOrbitEnabled` 标志（或在 `TouchNavigationTracker` 增加 `oneFingerGesture: 'orbit' | 'none'`），由布料模式切换。

### 3.3 pointer controller 改造点

在 [viewportPointerController.ts](../src/scene/viewportPointerController.ts) 内：

```ts
if (p.mode === 'cloth') {
  const hit = raycastClothSurface();          // 优先布料，不回退皮肤
  if (!hit) return;
  cutState = {
    pointerId: e.pointerId,
    lastClientX: e.clientX,
    lastClientY: e.clientY,
    pointCount: 0,
  };
  pushCutSample(hit);                          // 写入预分配 Float32Array
  updateCutGizmo(hit, p.cloth);
  renderer.domElement.style.cursor = 'crosshair';
  renderer.domElement.setPointerCapture(e.pointerId);
  return;
}
```

- `onPointerMove`：屏幕距离阈值（3 px）+ 16 ms 节流，追加采样；不做 React setState，不重建几何。
- `onPointerUp`：把预分配 stroke 拷贝成一次 `CutStroke`，调用 `p.onClothStrokeCommit(stroke)`；清空 gizmo；`releasePointerCapture`。
- `onWheel`：复用现有 modifier 语义，`Shift` 调 `cutDepth`，`Alt` 调 `tearThreshold`，默认调 `cutRadius`。
- `onPointerCancel` 与 `Escape`：丢弃 stroke，恢复光标。
- 触控：保留 `onTouchTap` 的 inspect 行为；布料模式下长按 300 ms 进入 stroke，否则仍视为点击。
- 零分配：stroke 缓冲、`Raycaster`、`Plane`、`Vector3`、NDC 全部在闭包内预分配；禁止在 `pointermove` 中 `Array.from()` / `.map()`（现有 muscle 分支的 `Array.from(sr.muscleMeshes.values())` [L216](../src/scene/viewportPointerController.ts#L216) 是反例，布料分支不要复制）。

### 3.4 拾取契约

把现有 `pickClosestSkinVertexAtClientPos` 扩展为通用版本（保留旧函数做薄包装）：

```ts
export interface SurfacePick {
  object: THREE.Object3D;
  triangleIndex: number;
  vertexIndices: [number, number, number];
  barycentric: [number, number, number];
  point: Vec3;
  normal: Vec3;
  distance: number;
}

export function pickSurfaceAtClientPos(
  clientX: number, clientY: number,
  domElement: HTMLElement, camera: THREE.Camera,
  mesh: THREE.Mesh, raycaster: THREE.Raycaster,
  characterRoot?: THREE.Object3D,
): SurfacePick | null;
```

- 布料材质为 `DoubleSide`，因此 `Raycaster` 能命中背面；`face.normal` 需要与射线方向点乘判断正反面，供“只切正面 / 贯穿切割”开关使用。
- stroke 连续性：两次采样之间若射线未命中（孔洞/自遮挡），在屏幕空间线性插值后重新投射；若仍失败且间距 > `cutRadius * 3`，断开为多段 stroke，避免“隔空切线”。
- 对于可选的 NeDO WebGPU 后端：hover 用缓存快照，`pointerdown` 时再做一次精确 readback（参考 Atelier 示例）；1 帧延迟可接受，但**不能在拖动中依赖实时 readback**。

### 3.5 UI 控制坞

新增 `ControlDockCloth.tsx`，在 [ControlDock.tsx L145-L154](../src/components/ControlDock.tsx#L145-L154) 注册 `{ id: 'cloth', label: 'Cloth & Cut' }`，并加入 `ControlDockProps` 与 [AppCore.tsx](../src/AppCore.tsx) 的透传。

面板字段（第一版）：

| 分组 | 控件 | 说明 |
|---|---|---|
| Tool | Slice / Tear / Pull | 对应 3.1 子模式 |
| Cut | Radius `0.005–0.06 m`、Depth `0–0.08 m`、Tear threshold `0.05–0.9` | 滚轮可调 |
| Cloth | Material preset（silk/cotton/denim）、Opacity、Double-sided、Show cut edges | 材质与显示 |
| Sim | Iterations `3–8`、Self-contact on/off、Sleep on/off | 性能 |
| Actions | Reset cloth、Undo cut、Rebuild cloth | 独立于 “Reset anatomy” |
| Stats | Vertices / Triangles / Cut edges / Solver ms / Last commit ms | 供人 + Agent 读取 |

同步修改：

- `LayerVisibility` 增加 `cloth: boolean`；[TopBar.tsx L20-L26](../src/components/TopBar.tsx#L20-L26)、[ControlDock layerItems L271-L278](../src/components/ControlDock.tsx#L271-L278)、`VALID_LAYERS` 都要加。
- `defaultSkinOpacityForMode` / `defaultFatOpacityForMode`（[useAnatomyEditorState.ts L43-L57](../src/hooks/useAnatomyEditorState.ts#L43-L57)）：布料模式默认 `skinOpacity = 1.0`、`fatOpacity = 0`，让布料成为主角。
- Tab 顺序与 URL 模式白名单同步加入 `cloth`。
- 底部栏不新增第二套播放键；布料“启用/暂停”放面板，全局播放仍由现有 `ControlBottomBar` 控制。

---

## 4. 布料/软体几何的增量更新与渲染

### 4.1 数据模型与容量

```ts
export interface ClothMeshData {
  restPositions: Float32Array;   // 3V
  positions: Float32Array;       // 3V，求解器输出
  normals: Float32Array;         // 3V
  uvs: Float32Array;             // 2V
  indices: Uint32Array;          // 3T
  seamFlags: Uint8Array;         // V，切口顶点/边界标记
  vertexCapacity: number;
  indexCapacity: number;
  revision: number;              // 拓扑版本，React 侧只关心它
}

export interface CutStroke {
  points: Float32Array;          // 世界坐标，3N
  triangles: Uint32Array;        // N，命中的三角形
  radius: number;
  depth: number;
  mode: 'slice' | 'tear';
}

export interface ClothCutResult {
  mesh: ClothMeshData;           // 新拓扑（复用容量）
  removedEdges: number;
  addedVertices: number;
  commitMs: number;
}
```

容量策略：初始按 3k 顶点 / 5.9k 三角形（对齐 NeDO demo 默认网格）；扩容 1.5 倍并设硬上限（顶点 8k / 三角形 16k）。拓扑提交时只重建 index 与受影响属性区间，不做整份 `BufferGeometry` 替换。

### 4.2 每帧增量更新

1. 求解器把位置/法线写入预分配 `Float32Array`（`positions`/`normals`）。
2. 场景层只做：
   ```ts
   posAttr.needsUpdate = true;          // 或 addUpdateRange(dirtyStart, dirtyCount)
   normAttr.needsUpdate = true;
   ```
   如果 Three.js r187 的 `addUpdateRange`/`updateRanges` 可用，按“本轮实际移动的顶点区间”标记；否则整段上传。不要每帧 `new BufferAttribute`。
3. `frustumCulled = false`（与现有 skin/muscle/fascia 一致），避免每帧重算包围球；每 10 帧或拓扑提交时更新一次 `boundingSphere`。
4. 静止检测：连续 N 帧最大位移 < 0.1 mm 时进入 sleep，跳过求解与上传；收到切割、拉拽、pin 变化、动画恢复时唤醒。
5. 布料步进**不并入** `simActive`（[viewportFrameStep.ts L241-L247](../src/scene/viewportFrameStep.ts#L241-L247)）。否则脂肪 XPBD 会随布料一直跑，且 `transitioningToRest` 会重置脂肪历史。正确做法：
   - 新增 `sr.clothNeedsStep` 与 `stepClothSimulation(...)`；
   - 在 `keepRunning`（[useViewportSceneMount.ts L118-L126](../src/components/useViewportSceneMount.ts#L118-L126)）中追加 `Boolean(sceneRefs.current?.clothNeedsStep)`；
   - 在 `stepAnatomyViewportFrame` 的 `simGeneration` 守卫之后、网格回写段附近调用，独立累计固定子步（1/120 或 1/240，最多 4 子步/帧）。

### 4.3 切割提交的拓扑更新（核心算法）

不使用全局 Delaunay 或 Surface Nets 重抽；采用**局部三角形切分 + 缝顶点复制**，保证 O(k)（k = 受影响三角形）。

1. **stroke 落在表面**：每个采样点已是 `triangleIndex + barycentric`；相邻点若不共面，沿共享边插值出交点。
2. **边切分**：对每个受影响三角形，用有符号面积判断 stroke 段与三条边的相交；交点参数 `t = |P - A| / |B - A|`，按 `t` 插值所有逐顶点属性。
3. **局部扇形重三角化**：一个三角形被一条线段切成 2 或 3 个三角形；保持原绕序，删除零面积三角形。
4. **缝处理**：
   - `slice`：保留共享顶点，只把跨缝的膜/弯曲约束标记为失效；
   - `tear`：沿缝复制顶点，两侧各自持有副本，跨缝约束删除。
5. **约束更新**：删除穿过缝的三角形边约束；更新邻接表；`restLength` 对新边取当前长度或按材料预设重算。
6. **法线局部重算**：只重算受影响三角形 2-ring 内的顶点法线；其余保留。现有 WASM `computeNormals` 是全局的，布料模块应有自己的“区间法线”实现，避免每切一刀重算法线全表。
7. **属性插值**：位置、UV、颜色、`seamFlags`；若采用 skinned 绑定，还要插值 `boneIndices/boneWeights` 与体素绑定。若采用 pinned 布片（推荐第一版），只需位置/UV，无骨权重成本。
8. **上传**：仅上传 index 与新顶点区间；`posAttr.addUpdateRange(...)`。重建后把 `prevPositions = positions`，避免切割瞬间产生巨大速度冲量。
9. **undo**：保存 `baseMesh + cut op log`，撤销时从 base 重放（3k 顶点下单次 < 5 ms），比保存每刀全量快照更省内存。

边界情况：

- stroke 经过网格边界：允许，切口从边界开始；
- 自交 / 重复切割同一区域：先按三角形去重，已切开的边不再重复复制；
- 退化三角形：提交时剔除，并同步更新约束；
- 切割后布料出现孤立小块：标记为 `detached`，保留渲染但不参与主求解（或直接删除，需 UI 开关）。

### 4.4 渲染方案

- **材质**：`MeshPhysicalMaterial`，`side: THREE.DoubleSide`，`roughness ≈ 0.55`，`sheen` 用于布料绒感；第一版不使用 `transparent`（`opacity = 1`），避免双面透明排序问题。
- **透明/半透明**：仅作为检查态。`opacity < 0.99` 时：
  - `transparent = true`、`depthWrite = false`、`forceSinglePass = false`（双 pass）；
  - `renderOrder` 排在皮肤之后、线框之前；与现有 fascia（renderOrder 2）和 skin（透明时 4）显式排序，避免与筋膜互相穿插。
- **切口封边**：从边界环沿法线挤出 2–3 mm 的窄带网格，使用更深色、略粗糙的材质，表现布料厚度；这是“切口感”的主要来源，比单纯 alpha 更可靠。
- **预览 gizmo**：复用 [viewportGizmos.ts](../src/scene/viewportGizmos.ts) 的模式，新增：
  - 表面投影 ribbon（`Line` 或窄 `TubeGeometry`），`depthTest = false`；
  - 半径环（复用 brushSurfaceRing 思路）；
  - 颜色：`slice` 琥珀、`tear` 红、`pull` 青。
- **阴影**：高质量档 `castShadow = true`、`shadowSide = THREE.BackSide`；低质量/软件 GL 关闭。
- **防 z-fighting**：布料相对皮肤有 1–2 mm 的静止偏移；必要时用 `polygonOffset`（与 wire 材质同思路）。
- **绑定模式**：
  - `pinned`（默认）：布料在世界空间求解，肩/腰等少量顶点 pin 到动画后的皮肤位置；切割只影响布料，不碰外皮与骨权重；
  - `skinned`（可选）：从最近皮肤顶点采样骨权重，按 DQS 变形；成本更高，但布料能整体贴身。

### 4.5 与现有外皮/脂肪/碰撞的关系

- 布料图层在皮肤外侧；布料模式默认皮肤不透明、脂肪隐藏（沿用现有 `hideInteriorUnderOpaqueSkin` 逻辑，[viewportLayerSync.ts L60-L68](../src/scene/viewportLayerSync.ts#L60-L68)）。
- 碰撞代理第一版只用胶囊/球：躯干 1 个胶囊、四肢按关节胶囊、地面平面；复用 `selfCollision.ts` 的胶囊代理思路，但不把布料塞进脂肪体素求解。
- 双向耦合（布料压脂肪）放到后续阶段；第一版单向：身体推布料，布料不回推脂肪。

---

## 5. 性能注意事项与降级策略

### 5.1 预算

| 项 | 目标 | 硬上限 |
|---|---|---|
| 布料求解 | ≤ 2.5 ms/帧 | 4 ms |
| 切割提交（3k 顶点） | ≤ 8 ms | 16 ms |
| 顶点/法线上传 | ≤ 1.0 ms/帧 | 2 ms |
| 布料网格 | 3k 顶点 / 5.9k 三角形 | 8k / 16k |
| 单次 stroke 采样 | ≤ 256 点 | 512 点 |
| 撕裂传播 | ≤ 32 边/帧 | 64 边/帧 |

现有 CPU 纯仿真单帧约 3.2–6.1 ms（见 `ARCHITECTURE.md`），布料必须控制在同一量级，否则整体跌破 60 FPS。

### 5.2 关键性能点

1. **不要每帧重建几何**：只改 `position`/`normal` 属性；index 只在提交时换。
2. **不要逐点 React setState**：stroke 存在 runtime 可变缓冲，`pointerup` 才提交一次。
3. **不要走 `onDragEnd → rebuildVoxels()`**：切割提交走独立回调，只更新布料 revision。
4. **固定子步 + 累加器**：`1/120` 或 `1/240`，`maxSubsteps = 4`；`dt > 50 ms` 时只跑 1 子步。
5. **sleep**：静止布料不求解、不上传；唤醒条件明确（切割、拉拽、pin 变化、动画恢复）。
6. **局部法线**：只重算受影响 2-ring，避免全局 `computeNormals`。
7. **透明双面双 pass 只在检查态开启**；默认不透明单 pass。
8. **阴影与像素比**：低质量档关闭布料阴影，沿用 `isSoftwareGl` 的 `pixelRatio=1`。

### 5.3 降级阶梯

| 级别 | 触发 | 行为 |
|---|---|---|
| L0 完整 | 默认，桌面硬件 WebGL2 | CPU 布料 + 切割 + 撕裂传播 + 双面 + 阴影 |
| L1 中 | FPS < 50 持续 2 s，或布料求解 > 4 ms | 迭代 3、关闭自接触、关闭布料阴影、撕裂传播减半 |
| L2 低 | FPS < 35 持续 3 s，或提交 > 16 ms 连续 2 次 | 网格降到 1.5k 顶点、关闭撕裂传播、切口只做 slice |
| L3 视觉 | `detectSoftwareGl()`、WebGL 上下文受限、移动端低端 GPU | 只做“视觉切口”（顶点颜色/alpha 遮罩 + 约束弱化），不改拓扑；面板显式提示 |
| L4 关闭 | 用户关闭布料或连续异常 | 隐藏布料层，保留 UI 状态，可一键重建 |

降级由 runtime 内的轻量统计驱动（`solverMs`、`commitMs`、`fps`），写进 `window.__somaEditor.getState().cloth`，UI 顶部显示“Cloth: Full / Reduced / Visual only”。

### 5.4 关于 NeDO WebGPU 后端

- **不能默认启用**：项目渲染器是 `THREE.WebGLRenderer`（three 0.187），而 NeDO 实时求解要求 WebGPU；WebGL 路径是“无头 WebGPU + 异步环形回读”，有 1 帧延迟，且 CI/无 GPU 环境不可用。
- **切割语义**：NeDO 库没有增量拓扑 API。每次切割提交都要用新三角形数组 `world.addCloth(...)` 重建 body（并 `body.reset()`、`teleport: true` 处理 pin/collider），提交成本高于 CPU 局部重三角化。
- **适用场景**：只作为“高质量布料求解”实验后端；在 `createWorld()` 前 `probeCapabilities()`，失败回退 CPU；权重约 444 KiB（FP32），不应进入首屏关键路径。
- **结论**：先做 CPU 布料与切割闭环，把 NeDO 后端留到 Phase 5，用同一 `ClothSolver` 接口验证手感与性能后再决定是否引入依赖。

---

## 6. 实施清单

| 阶段 | 交付 | 主要文件 | 验收 |
|---|---|---|---|
| P0 骨架 | `'cloth'` 模式、图层、面板占位、门面导出、URL/快捷键 | `types.ts`、`ControlDock.tsx`、`ControlDockCloth.tsx`、`useAnatomyEditorState.ts`、两个 `index.ts` | 模式可切换；无布料时不报错；现有模式不受影响 |
| P1 布料层 | 生成布片 + 双面材质 + pinned 绑定 + 静态下垂 | `anatomy/cloth/clothMesh.ts`、`clothSolver.ts`、`scene/clothLayer.ts` | 布料可见、跟随动画、60 FPS；无每帧分配 |
| P2 拾取与预览 | 表面拾取、stroke 采样、ribbon/半径环、滚轮与触控仲裁 | `viewportPointerController.ts`、`scene/clothGizmos.ts`、`blenderControls.ts` | 悬停有预览；左键切割不触发相机；Esc 可取消 |
| P3 切割提交 | 局部重三角化、slice/tear、约束失效、局部法线、undo | `anatomy/cloth/clothCut.ts`、`clothMesh.ts` | 3k 顶点提交 ≤ 8 ms；切口稳定无 NaN；可撤销 |
| P4 视觉完成 | 切口封边、透明检查态、阴影、质量档、HUD 统计 | `scene/clothLayer.ts`、`ControlDockCloth.tsx` | 双面/透明排序正确；切口有厚度感；降级可观测 |
| P5 可选 NeDO | `ClothSolver` WebGPU 适配、能力探测、提交重建 body | `anatomy/cloth/clothSolverNedo.ts` | WebGPU 可用时手感对照；不可用自动回退；不进入默认包 |
| P6 文档与工具 | `ARCHITECTURE.md`、`INDEX.md`、`simulation-api.md`、`EDIT_GUIDE.md`、CLI 扩展 | 文档 + `tools/inspect-sim.mjs` | 单命令可复现切割截图与状态 JSON |

每个阶段的共同约束：

- 不新增测试（遵循 `AGENTS.md`）；
- 不修改 `AGENTS.md`；
- 跨层只走两个门面；
- 现有 `npm run lint`、`npm run build`、`npm run bench` 必须保持通过；
- 热路径零堆分配。

### 6.1 调试工具扩展（面向人 + Agent）

在 `tools/inspect-sim.mjs` 增加：

```bash
node tools/inspect-sim.mjs \
  --mode cloth \
  --cloth-opacity 0.85 \
  --cut 0.42,0.55,0.12,0.55 \
  --cut-mode tear \
  --hide skin \
  --region chestFront \
  --cut-stats
```

- `--cut x1,y1,x2,y2,...`：世界空间 stroke 点，自动投射到布料表面；
- `--cut-mode slice|tear`、`--cut-radius`、`--tear-threshold`；
- `--cloth-solver cpu|nedo`、`--quality full|reduced|visual`；
- 返回 JSON 增加 `cloth: { vertices, triangles, cutEdges, solverMs, commitMs, sleeping, quality }`；
- 截图可单命令复现“切割前/后/剖面”三张，便于 Agent 视觉回归。

---

## 7. 待确认项

1. **切割对象**：第一版切独立布片，还是必须直接切人体外皮？后者需要切口盖面、外皮-脂肪耦合与骨权重重采样，工作量与风险显著更高。
2. **NeDO 依赖**：是否接受引入 `nedo-web-sim`（WebGPU 运行时 + 权重）？若不接受，CPU 布料是唯一路径，NeDO 仅作为算法参考。
3. **切割手感**：slice / tear / pull 三种是否都要首版？建议首版只做 slice + pull，tear 留到 P3 后半。
4. **触控策略**：布料模式下单指切割、双指导航，还是长按切割、单指仍旋转？
5. **视觉风格**：切口是否需要“布料厚度封边”，还是保持零厚度薄片（性能更低）？

---

## 8. 参考

- NeDO 项目页：<https://zhoujingyu.com/nedo/>
- NeDO 参考实现：<https://github.com/zhojyu/nedo>
- NeDO Web Sim：<https://github.com/scottstts/NeDO-Web-Sim>
- `nedo-web-sim` 下游集成指南（包内 `GUIDE.md` / `llms.txt`）
