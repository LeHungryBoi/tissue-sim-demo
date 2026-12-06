# 当前架构

## 应用入口

- `index.html` → `src/main.tsx` → `src/App.tsx` → `src/AppCore.tsx`：解剖编辑器。
- `run.html` → `src/run.tsx` → `src/RunnerApp.tsx` → `src/AppCore.tsx`：运行场景，共用编辑器状态与控制面板，注入不同视口变体（`RunnerViewport3D`）。
- `visual.html` → `src/visual.tsx` → `src/VisualTestApp.tsx`：单视口渲染与几何诊断页（支持 `skin` / `cage` / `muscles` / `anatomy` / `fascia` / `skeleton` / `combined` 视图、13 组局部特写预设 `region`、60 帧步态步进 `frame`、自定义相机、体脂/肌量/骨架比例、皮肤与脂肪透明度、`fatVoxels` 开关及 `window.__somaVisual` 桥接）。
- `compare.html` → `src/compare.tsx` → `src/ComparisonTestApp.tsx`：双视口对照页；左右两侧共享静态解剖模型并独立配置求解器（XPBD / Legacy）、软组织参数与皮肤网格构建选项，同步方位角旋转相机。

## 分层与黑盒边界

UI 展示与交互层只通过公共门面（`src/anatomy/index.ts` 与 `src/scene/index.ts`）调用底层引擎，不直接引用内部实现子模块：

1. **应用外壳与状态层（`src/` 根组件、`src/hooks/`）**
   - `AppCore.tsx`：纯 UI 组合壳，串联 `useAnatomyEditorState`、`useGlobalEditorHotkeys`、`useEditorTestBridge` 与 `TopBar` / `Viewport` / `ControlDock`。
   - `VisualTestApp.tsx` 与 `ComparisonTestApp.tsx`：通过 `src/anatomy` 公共门面构建静态模型并驱动 `Viewport3D`。
   - `src/hooks/`：`useAnatomyEditorState.ts`（编辑状态与防抖重建）、`useEditorTestBridge.ts`、`useVisualTestBridge.ts`、`useGlobalEditorHotkeys.ts`。
2. **薄 UI 组件层（`src/components/`）**
   - `TopBar.tsx`、`ControlDock.tsx` 及其子面板（`ControlDockPreview.tsx`、`ControlDockArmature.tsx`、`ControlDockMuscle.tsx`、`ControlDockSkin.tsx`、`ControlDockPaint.tsx`、`ControlDockInspect.tsx`）：控制面板与图层交互。
   - `Viewport3D.tsx`、`RunnerViewport3D.tsx`、`useViewportSceneMount.ts`、`useViewportSyncEffects.ts`、`viewportRuntimeTypes.ts`、`viewportTypes.ts`、`viewportSimLifecycle.ts`、`viewportInspectHelpers.ts`、`viewportInteractionHelpers.ts`：共享的 React 视口包装，通过 `variant: 'editor' | 'runner'` 与 `src/scene` 公共门面交互。
3. **Three.js 场景引擎（公共门面 `src/scene/index.ts`）**
   - `viewportSceneSetup.ts` + `viewportGizmos.ts`：渲染器、阴影、光照、舞台、材质、gizmo、骨架与初始 GPU/CPU 模拟资源。
   - `viewportFrameStep.ts`：单帧零堆分配步进主循环（奔跑椭圆轨迹、`runCycle`、按压探针、肌肉物理、XPBD/Legacy 软体求解与缓冲更新）。
   - `viewportPointerController.ts`：指针拾取、画笔喷涂、节点/骨关节拖拽与触控检视。
   - `viewportLayerSync.ts`、`viewportHandles.ts`、`armatureGeometry.ts`、`osteologyBuilders.ts`、`syncArmatureRuntime.ts`、`blenderControls.ts`、`RunnerViewportControls.ts`、`touchNavigation.ts`、`textures.ts`、`frameRateTracker.ts`：图层重建、拖拽手柄、完整骨科网格构建及相机控制。
4. **纯领域与物理计算引擎（公共门面 `src/anatomy/index.ts`）**
   - `anatomyBuilder.ts`、`bindPose.ts`：共享解剖快照与比例构建（`buildProportionalAnatomy`、`buildAnatomySnapshot`、`computeEffectiveVoxelPitch` 与不可变半径编辑/重置），静态生成时统一将解剖预设转换为 45° A-pose 绑定姿势（双臂与双腿各从垂直方向向两侧外展 45°，兼具大角度形变余量与 200% 体脂间隙隔离），先生成包络外皮流形并在脂肪体素化、外皮网格与筋膜之间复用。
   - **骨骼与骨科体积**（`skeleton.ts`、`osteologySdf.ts`）：20 关节 / 19 骨骼生成与胸廓/骨盆/肩胛/髌骨骨科 SDF、胸腹内脏空腔排空。
   - **肌肉系统与动力学**（`muscles.ts`、`musclePresets*.ts`、`musclePresetHelpers.ts`、`muscleGeometry.ts`、`muscleSdf.ts`、`musclePhysics.ts`、`muscleDeformation.ts`、`pokeProbe.ts`）：219 块肌肉定义（胸大肌/背阔肌/肩袖肌群完整止点附着肱骨结节间沟，背阔肌 `lat`/`latLat` 内收贴合肋弓以抑制翼状外张，核心腰腹与四肢肌群支持 `200%` 肌量维度放大）、晶格体素清除、DQS 形变、主动向心收缩发力（肌腹峰值前移与径向鼓胀）及多点活体胸廓骨科滑移推斥。
   - **皮下筋膜**（`fascia.ts`、`fasciaTracts.ts`）：基于包络外皮流形平滑内缩偏移的水密珠光筋膜鞘与骨筋膜室刚度场，并在肌肉间隙与外皮边界之间双向钳制以保持 `肌肉 < 筋膜 < 皮肤` 层级顺序，同步执行折痕舒缓与表面自碰撞隔离。
   - **皮肤、参数化脂肪场与体素**（`fatDistribution.ts`、`skinEnvelope.ts`、`surfaceNets.ts`、`skin.ts`、`skinPresets.ts`、`skinSdf.ts`、`meshSdf.ts`、`skinMesh.ts`、`skinMeshVertexBindings.ts`、`skinZoneRules.ts`、`skinVoxelBinding.ts`、`skinBindingSmoothing.ts`、`skinWeightInspect.ts`、`voxelizer.ts`、`bodyWeight.ts`）：连续包络 + 解剖细节混合生成式外皮——躯干采用按 Y 轴单调重采样的水平切片表（`TorsoSliceTable`，避免高体脂 142%–200% 时弯曲脊柱最近点投影产生焦散折棱），搭配平滑中性耻骨丘/会阴拱桥、左右紧闭贴合的双侧水滴形臀瓣与随外表面自适应追踪的臀沟/脊柱沟/臀下褶，四肢沿用 45° A-pose 连续分支 Catmull-Rom SDF（并在高体脂时扩大肩臂过渡以消除方肩/臂夹角凹陷）；低脂时融合 219 块肌肉浮雕并强制无穿模间隙，随体脂与 `fatRounding`（脂肪圆润化程度，默认 `0.85`）增加逐渐平滑肌肉起伏与轮廓棱线、叠加腹壁筋膜沾黏折线，经 `surfaceNets.ts` 窄带等值面提取 + 独特边 Taubin 平滑生成水密外皮；配合有向缠绕数 `meshSdf.ts`、基于骨骼轴向投影与后内侧臀部骨盆锚定的 16 分区严格隔离 DQS 蒙皮、姿态无关的骨骼体素绑定及物理体重评估。
   - **脂肪求解、自碰撞、双向拉伸耦合与步态**（`softBody.ts`、`xpbdFatSolver.ts`、`softBodyTopology.ts`、`skinStretchCoupling.ts`、`selfCollision.ts`、`webgpuSoftBody*.ts`、`legacySoftBody.ts`、`legacyFatSolver.ts`、`legacyWebGpuSoftBody*.ts`、`runCycle.ts`、`skinDeformation.ts`）：XPBD（支持全部 219 块肌肉 WebGPU 耦合）与 Legacy 独立 CPU/WebGPU 求解路径；`skinStretchCoupling.ts` 实现皮肤–脂肪双向拉伸耦合（跨关节 DQS 应变力拉动浅层脂肪体素位移 + 基于脂肪活动度加权的真皮膜切向 Jacobi 应变松弛）；`runCycle.ts` 引入肩肱节律（锁骨与肩胛随摆臂联动上旋、上提与前引）减轻单关节腋窝折叠；`selfCollision.ts` 提供实时胶囊体碰撞代理、XPBD 子步内肢体压迫腹部/躯干的体积守恒脂肪凹陷形变、腋窝/腹股沟分区切向防折叠平滑及姿态骨盆局部坐标系下的臀沟防张开钳制。

## 模型构建与每帧数据流

1. **静态构建**：UI hooks / app 仅通过 `src/anatomy` 门面调用 `buildProportionalAnatomy` 与 `buildAnatomySnapshot`，内部依次完成骨架 → 219 块肌肉 → 45° A-pose 绑定姿势变换 → 筋膜沾黏折线与 `fatRounding` 平滑生成式外皮流形 → 脂肪体素 → 外皮绑定 → 皮下筋膜的生成。
2. **帧级物理步进**：React 挂载层通过 `src/scene` 门面调用 `stepAnatomyViewportFrame`，驱动骨骼姿态与肩肱节律、更新自碰撞胶囊体、步进肌肉主动发力收缩与骨科推斥、计算皮肤应变对脂肪体素的牵引力、步进 XPBD/Legacy 软体求解（WebGPU 优先 + CPU 回退）及各图层就地零堆分配更新，并以 `simGeneration` 校验隔离异步重建竞争。

## 研究资料与约定

- `research/anatomy/`：保存人体测量与 Z-Anatomy 基准指标；Z-Anatomy 仅用于 `0%` 基准。
- 当前项目为纯客户端多入口 Vite 应用，无 HTTP 后端路由；前端可直接消费的公共接口契约见 `docs/simulation-api.md`。
