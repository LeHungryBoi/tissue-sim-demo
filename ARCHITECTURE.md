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
   - `src/hooks/`：`useAnatomyEditorState.ts`（编辑状态、体型预设原子切换与防抖重建、静态极限姿检查状态 `staticPose` 与组织稳定触发）、`useEditorTestBridge.ts`、`useVisualTestBridge.ts`（含 `chestFront`、`kneeLeft` 等 15 组区域镜头）、`useGlobalEditorHotkeys.ts`。
2. **薄 UI 组件层（`src/components/`）**
   - `TopBar.tsx`、`ControlDock.tsx` 及其子面板（`ControlDockPreview.tsx`、`ControlDockPoseCheck.tsx`、`ControlDockArmature.tsx`、`ControlDockMuscle.tsx`、`ControlDockSkin.tsx`、`ControlDockPaint.tsx`、`ControlDockInspect.tsx`）：控制面板与图层交互；`ControlDockPreview.tsx` 提供快速体型预设按钮（`0% Fat / 0% Muscle`、`150% Fat / 180% Muscle`、`190% Fat / 80% Muscle`）；`ControlDockPoseCheck.tsx` 在独立标签页内集中提供极限静态姿势（举臂后伸、前伸后摆、步态左右极值、手动相位）、组织稳定、体型比例、软体参数、按压设定与图层显示控制。
   - `Viewport3D.tsx`、`RunnerViewport3D.tsx`、`useViewportSceneMount.ts`、`useViewportSyncEffects.ts`、`viewportRuntimeTypes.ts`、`viewportTypes.ts`、`viewportSimLifecycle.ts`、`viewportInspectHelpers.ts`、`viewportInteractionHelpers.ts`：共享的 React 视口包装，通过 `variant: 'editor' | 'runner'` 与 `src/scene` 公共门面交互。
3. **Three.js 场景引擎（公共门面 `src/scene/index.ts`）**
   - `viewportSceneSetup.ts` + `viewportGizmos.ts`：渲染器、阴影、光照、舞台、材质（含透明软骨材质 `cartilageMat`）、gizmo、骨架与初始 GPU/CPU 模拟资源。
   - `viewportFrameStep.ts`：单帧零堆分配步进主循环（奔跑椭圆轨迹、`runCycle`、`staticPoses` 静态极值检查、18 帧组织稳定步进、按压探针、肌肉物理、XPBD/Legacy 软体求解与缓冲更新）。
   - `viewportPointerController.ts`：指针拾取、画笔喷涂、节点/骨关节拖拽与触控检视。
   - `viewportLayerSync.ts`、`viewportHandles.ts`、`armatureGeometry.ts`、`osteologyBuilders.ts`、`syncArmatureRuntime.ts`、`blenderControls.ts`、`RunnerViewportControls.ts`、`touchNavigation.ts`、`textures.ts`、`frameRateTracker.ts`：图层重建、拖拽手柄、完整骨科网格构建（包含股骨内外侧髁、胫骨平台/隆突/粗隆、盾形髌骨以及半透明透明软骨帽与 C 形半月板软骨垫）及相机控制。
4. **纯领域与物理计算引擎（公共门面 `src/anatomy/index.ts`）**
   - `math.ts`、`anatomyBuilder.ts`、`bindPose.ts`：`evalProgressBlend` 分段 C1 平滑进度混合插值曲线、`buildProportionalAnatomy`、`buildAnatomySnapshot`、`computeEffectiveVoxelPitch` 与不可变半径编辑/重置，静态生成时统一将解剖预设转换为 45° A-pose 绑定姿势，先生成包络外皮流形并在脂肪体素化、外皮网格与筋膜之间复用。
   - **骨骼与骨科体积**（`skeleton.ts`、`osteologySdf.ts`）：20 关节 / 19 骨骼生成（基于进度曲线的肩宽/髋宽/胸廓/骨盆/骨径尺度混合）与胸廓/骨盆/肩胛/髌骨/股骨髁/胫骨平台骨科 SDF、胸腹内脏空腔排空。
   - **肌肉系统与动力学**（`muscles.ts`、`musclePresets*.ts`、`musclePresetHelpers.ts`、`muscleGeometry.ts`、`muscleSdf.ts`、`musclePhysics.ts`、`muscleDeformation.ts`、`pokeProbe.ts`）：219 块肌肉定义与基于进度曲线（`0% -> 10% -> 100% -> 150% -> 200%`）的比例缩放及高体脂内在姿势支撑肌群联动放大（确保高体型下内部肌肉支撑比例相称）、晶格体素清除、DQS 形变、主动向心收缩发力及多点活体胸廓骨科滑移推斥。
   - **皮下筋膜**（`fascia.ts`、`fasciaTracts.ts`）：基于包络外皮流形平滑内缩偏移的水密珠光筋膜鞘与骨筋膜室刚度场，并在肌肉间隙与外皮边界之间双向钳制以保持 `肌肉 < 筋膜 < 皮肤` 层级顺序，同步执行折痕舒缓与表面自碰撞隔离。
   - **皮肤、参数化脂肪场与体素**（`fatDistribution.ts`、`skinEnvelope.ts`、`surfaceNets.ts`、`skin.ts`、`skinPresets.ts`、`skinSdf.ts`、`meshSdf.ts`、`skinMesh.ts`、`skinMeshVertexBindings.ts`、`skinZoneRules.ts`、`skinVoxelBinding.ts`、`skinBindingSmoothing.ts`、`skinWeightInspect.ts`、`voxelizer.ts`、`bodyWeight.ts`）：连续包络 + 解剖细节混合生成式外皮——采用进度曲线塑造高体脂（`100%..200%`）下自然圆润下垂的腹部脂垫（pannus）、立体的肱三头肌后外侧脂肪悬垂与远端前臂收束、以及相互独立隆起且保留饱满体量的双侧胸部乳房体积（通过胸骨中线凹槽与胸下皱襞粘连避免胸前中央突起成块）；躯干采用按 Y 轴单调重采样的水平切片表，低脂时融合肌肉浮雕并随 `fatRounding` 平滑轮廓；骨骼权重与体素绑定基于分支外皮 SDF 在 **5 个独立解剖区隔**内隔离并在关节环带做宽过渡羽化（含腋下胸壁支撑衰减与颈/锁骨严格门控），经 48 轮区隔内 Laplacian 扩散后采用 C0 软阈值（扣减第 5 权重）修剪前 4 骨骼，彻底消除高体型跨边缘权重跳变。
   - **脂肪求解、自碰撞、双向拉伸耦合与步态**（`softBody.ts`、`xpbdFatSolver.ts`、`softBodyTopology.ts`、`skinStretchCoupling.ts`、`selfCollision.ts`、`webgpuSoftBody*.ts`、`legacySoftBody.ts`、`legacyFatSolver.ts`、`legacyWebGpuSoftBody*.ts`、`runCycle.ts`、`staticPoses.ts`、`skinDeformation.ts`）：XPBD（默认耦合强度 `0.80`、5 次约束迭代）与 Legacy 独立 CPU/WebGPU 求解路径；`skinStretchCoupling.ts` 基于 2 环活跃应变邻域提取执行交替前/后向 Gauss-Seidel 真皮膜 PBD 拉伸约束（J 型胶原锁定阈值 + 高脂滑动迁移率加权），联合皮肤应变对脂肪体素的牵引力将跨关节剧烈形变分散为自然的软组织滑移；`runCycle.ts` 引入肩肱节律，`staticPoses.ts` 提供独立静态极限检查姿势（`armUpBack`、`strideLeft`、`strideRight`、`armReachBack`、`customPhase`）；`selfCollision.ts` 提供实时胶囊体碰撞代理、脂肪凹陷形变、关节窝边界渐入防突跃平滑及姿态臀沟防张开钳制。

## 模型构建与每帧数据流

1. **静态构建**：UI hooks / app 仅通过 `src/anatomy` 门面调用 `buildProportionalAnatomy` 与 `buildAnatomySnapshot`，内部依次完成骨架 → 219 块肌肉 → 45° A-pose 绑定姿势变换 → 筋膜沾黏折线与 `fatRounding` 平滑生成式外皮流形 → 脂肪体素 → 5 区隔隔离与 C0 软阈值外皮绑定 → 皮下筋膜的生成。
2. **帧级物理步进**：React 挂载层通过 `src/scene` 门面调用 `stepAnatomyViewportFrame`，在奔跑或 `poseCheck` 静态极值检查下驱动骨骼姿态与肩肱节律、更新自碰撞胶囊体、步进肌肉主动发力收缩与骨科推斥、计算皮肤应变对脂肪体素的牵引力、步进 XPBD/Legacy 软体求解（WebGPU 优先 + CPU 回退）及各图层就地零堆分配更新（含活跃邻域 Gauss-Seidel 真皮膜耦合与折痕舒缓），并以 `simGeneration` 校验隔离异步重建竞争。

## 研究资料与约定

- `research/anatomy/`：保存人体测量与 Z-Anatomy 基准指标；Z-Anatomy 仅用于 `0%` 基准。
- 当前项目为纯客户端多入口 Vite 应用，无 HTTP 后端路由；前端可直接消费的公共接口契约见 `docs/simulation-api.md`。
