# 当前系统架构 (System Architecture)

本项目为基于 Three.js WebGL 渲染与 CPU/WASM 物理计算的纯前端解剖与软组织仿真系统（SomaForge 3D），无 HTTP 后端服务；另提供可选的 NeDO（WebGPU 神经软体）脂肪笼求解器（默认关闭，按需懒加载，失败自动回退 XPBD）。系统遵循清晰的单向依赖与黑盒边界原则：UI 与视口层仅通过两个公共门面（`src/anatomy/index.ts` 与 `src/scene/index.ts`）与底层通信，杜绝穿透内部私有子模块。

---

## 一、应用入口 (Application Entry Points)

系统提供 4 个独立的 HTML 页面入口，面向不同交互与诊断场景：

1. **主解剖工作室 (`index.html` → `src/main.tsx` → `src/App.tsx` → `src/AppCore.tsx`)**
   - 完整的交互式人体解剖与软组织塑形编辑器。
   - 包含骨架装配、肌肉拓扑、皮肤截面环编辑、皮下脂肪球形画笔刚度喷涂、脂肪晃动热力图调参、蒙皮权重检视及 8 组独立控制面板。
   - 支持实时动画步态及 `poseCheck` 静态极限姿势检查，集成 `window.__somaEditor` 全局测试桥。

2. **动态奔跑测试场景 (`run.html` → `src/run.tsx` → `src/RunnerApp.tsx` → `src/AppCore.tsx`)**
   - 奔跑动力学模拟场景，复用主编辑器状态与控制面板，注入 `RunnerViewport3D` 视口变体。
   - 驱动角色沿椭圆跑道奔跑，实时模拟 XPBD 脂肪软组织惯性晃动、肩肱节律与地面阴影。

3. **视觉与几何诊断台 (`visual.html` → `src/visual.tsx` → `src/VisualTestApp.tsx`)**
   - 高性能单视口几何检视与渲染诊断台，解剖渲染速度相比完整编辑器提升显著。
   - 支持图层隔离（`skin` / `cage` / `muscles` / `anatomy` / `fascia` / `skeleton` / `combined`）。
   - 内置 15 组解剖局部特写镜头（`chestFront`、`kneeLeft`、`shoulderRight` 等）、60 帧步态相位冻结、双层透明度（皮肤/脂肪）控制及 `window.__somaVisual` 桥接。

4. **双视口对比测试台 (`compare.html` → `src/compare.tsx` → `src/ComparisonTestApp.tsx`)**
   - 双视口 A/B 对照工作台，左右两侧共享底层解剖几何配置（体脂/肌量/骨架比例）。
   - 左右视口可独立选择物理求解器（XPBD vs. Legacy）、软组织物理参数（柔软度、阻尼、耦合度）及外皮重建网格分辨率，相机方位角与俯仰角保持实时双向同步。

---

## 二、系统分层与黑盒边界 (Layering & Black-Box Boundaries)

```
┌────────────────────────────────────────────────────────────────────────┐
│ 1. 应用入口与外壳层 (App Shell & Page Apps)                             │
│    AppCore.tsx, VisualTestApp.tsx, ComparisonTestApp.tsx               │
└───────────────────┬────────────────────────────────────────────────────┘
                    │ 消费状态与门面
┌───────────────────▼────────────────────────────────────────────────────┐
│ 2. 状态管理与测试桥 (Hooks & Bridges)                                   │
│    useAnatomyEditorState, useEditorTestBridge, useVisualTestBridge     │
└─────────┬───────────────────────────────────────────────────┬──────────┘
          │ 驱动 UI 组件                                       │ 驱动视口
┌─────────▼──────────────────────────────────┐ ┌──────────────▼───────────┐
│ 3. 薄 UI 组件层 (Thin UI Components)       │ │ 4. React 视口包装器        │
│    TopBar、左侧 Body/Camera ControlDock、右侧 Muscle/Tools ControlDock │ │ Viewport3D, │
│    底部常驻 ControlBottomBar（播放 / 动画 / 模式切换 / 内联显示开关）│ │ RunnerViewport3D, │
│    右侧含 activation 图与 8 个独立工具分区                         │ │ useViewportSceneMount│
└────────────────────────────────────────────┘ └──────────────┬─────────────┘
                                                              │ 仅通过门面通信
┌─────────────────────────────────────────────────────────────▼──────────┐
│ 5. Three.js 场景引擎公共门面 (src/scene/index.ts)                       │
│    createAnatomyViewportScene, stepAnatomyViewportFrame,               │
│    attachViewportPointerController, rebuild*Meshes, syncArmatureRuntime│
└─────────────────────────────┬──────────────────────────────────────────┘
                              │ 仅通过门面消费领域几何与物理模型
┌─────────────────────────────▼──────────────────────────────────────────┐
│ 6. 纯领域与物理计算引擎公共门面 (src/anatomy/index.ts)                   │
│    buildProportionalAnatomy, buildAnatomySnapshot, clamp,              │
│    calculateBodyWeightFromGeometry, resetFatSimBuffers, ...            │
└────────────────────────────────────────────────────────────────────────┘
```

### 1. 应用外壳与状态层 (`src/AppCore.tsx`, `src/hooks/`)
- `AppCore.tsx`：纯 UI 组合壳，组装编辑器核心工作流，串联 `useAnatomyEditorState`、`useGlobalEditorHotkeys` 与视口及控制坞。
- `useAnatomyEditorState.ts`：编辑器状态中枢，负责比例平滑插值参数、分支拓扑、体型预设原子切换与防抖异步重建、静态姿势检查（`staticPose`）及组织稳定步进触发；同时持有 NeDO 实时调参状态 `nedoPhysics`（默认 `DEFAULT_NEDO_PHYSICS`，更新/读取经 `normalizeNedoPhysics` 截断，持久化到 `localStorage['soma.nedoPhysics']`，`Reset All` 一并恢复默认）。
- `useEditorTestBridge.ts` / `useVisualTestBridge.ts`：将状态与相机挂载至 `window.__somaEditor` / `window.__somaVisual`，提供给 CLI 工具和自动化脚本进行零刷新控制。
- `useNedoRuntime.ts`：持有 NeDO 求解器生命周期（`off / starting / active / fallback`）。按 `fatSolver === 'nedo'` 与硬件能力门控懒加载 `nedo-web-sim`、创建/销毁离屏 WebGPU backend，产出 `NedoUiStatus`（含 `adapterLabel / precision / createMs / avgFrameMs / readbackReady / maxDispM / cageVertices / cageTets / maxSpeed / invertedTetCount / lastError`）。trip 或创建失败只把状态切到 `fallback`、释放 backend 并让 XPBD 接管，不改写用户选择；`retry()` 重新尝试创建。

### 2. 薄 UI 组件层 (`src/components/`)
- 左右双侧可折叠控制面板 (`ControlDock.tsx`)：左侧固定承载全局体型、Reset anatomy 与相机控制；右侧承载肩膀 GIF 肌肉激活图，以及 8 个独立工具分区。工具分区标题负责切换编辑模式，独立箭头负责展开/收起，不会因当前显示模式而卸载其他控制。左右侧栏可分别折叠，H 快捷键仍可统一显隐两侧；各自只有一个纵向滚动容器，activation 列表维持固定解剖顺序且不嵌套滚动，避免动画刷新时的列表跳位与滚轮边界卡滞。
  - `ControlBottomBar.tsx`：底部常驻工作模式切换、动画与显示控制，集中提供播放/暂停、动画选择、速度、相位、poke 和重置；所有模式通用的显示开关直接内联在底部栏第三行（X-Mirror、Grey Skin、Wireframe、Skin/Fat opacity、图层显隐），无弹窗/子菜单；不随侧栏滚动或折叠。
  - `ControlDockPreview.tsx`：脂肪组织物理求解器控制；XPBD 模式下显示 Softness/Damping/Tissue Coupling/Fascia 四项滑杆，NeDO 模式下显示 6 项实时 GPU 调参（Stiffness/Damping/Poisson ν/Tether Strength/Tether Damping/Max Disp，带 tooltip、改动高亮、双击复位与 `Reset NeDO` 按钮，`data-testid="nedo-physics-controls"`）；动画播放与相位定位已移至底部常驻栏，全局体成分参数留在左侧 Universal Controls。
  - `ControlDockSolver.tsx`：组织求解器显式切换（XPBD / Legacy / NeDO）、WebGPU 硬件能力门控与不支持原因、NeDO 实时状态（active/readback live、精度、适配器、笼顶点/tets、CPU ms、最大位移、子步、最大速度、inverted tets）以及 fallback 横幅（`Retry NeDO` / `Switch to XPBD`，软件适配器无 Retry）。`solver` 持久化在 `localStorage['soma.fatSolver']`。
  - `ControlDockSwing.tsx`：脂肪晃动强度热力图（`Swing (mm)` / `Cap Pressure (%)`）与 16 项实时物理调参（4×4 分组）、一键手感预设及悬停/聚焦方向说明浮窗。
  - `ControlDockPoseCheck.tsx`：静态极值姿势检查与组织稳定步进；`ManualArmPoseControls.tsx` 提供左右手臂独立侧举、前后伸與肘屈曲滑杆。
  - `ControlDockArmature.tsx`：骨骼尺度与关节位置控制。
  - `ControlDockMuscle.tsx`：肌肉形貌、截面半径调节与肌肉重置。
  - `ControlDockSkin.tsx`：外皮截面环与对角半径调节。
  - `ControlDockPaint.tsx`：脂肪体素球形刚度笔刷设置（半径、刚度增减、极性）。
  - `ControlDockInspect.tsx`：蒙皮骨骼权重热力图与顶点着色检视。
- 视口挂载辅助：`useViewportSceneMount.ts`（Three.js 上下文与生命周期）、`useViewportSyncEffects.ts`（图层参数同步）、`viewportSimLifecycle.ts`、`viewportInteractionHelpers.ts`、`viewportInspectHelpers.ts`。

### 3. Three.js 场景引擎 (`src/scene/`)
通过公共门面 `src/scene/index.ts` 对外输出，内部隔离渲染与交互逻辑：
- **场景构建与材质** (`viewportSceneSetup.ts`, `viewportGizmos.ts`, `textures.ts`)：渲染器初始化、阴影、光照、地台、半透明软骨材质（`cartilageMat`）、gizmo 与相机。
- **单帧物理步进主循环** (`viewportFrameStep.ts`, `frameRateTracker.ts`)：零堆分配的单帧步进主循环，统一调度奔跑轨迹计算、肩肱节律、静态姿势步进、组织稳定迭代、肌肉动力学收缩、XPBD/Legacy 软体求解及网格缓冲回写；暂停状态下的向前手动 scrub 以有界时间步推进模拟，避免遗漏 slider 事件累计的时间。
- **用户交互与射线拾取** (`viewportPointerController.ts`, `viewportHandles.ts`, `blenderControls.ts`, `RunnerViewportControls.ts`, `touchNavigation.ts`)：支持 Blender 风格相机平移/旋转/缩放（轨道旋转围绕当前 target）、移动端触控手势、控制点拖拽、画笔笔刷投射与顶点射线拾取。
- **骨架与骨科几何** (`armatureGeometry.ts`, `osteologyBuilders.ts`, `syncArmatureRuntime.ts`)：生成包含股骨内外侧髁、胫骨平台/隆突/粗隆、盾形髌骨、半透明软骨帽与 C 形半月板的完整解剖级骨架网格。
- **图层生命周期同步** (`viewportLayerSync.ts`, `skinQuadWire.ts`)：在解剖结构变更时按需重建外皮、肌肉、筋膜、脂肪体素与手柄图层；外皮线框叠加使用共享动态位置缓冲的 `LineSegments`，由 `buildQuadWireSegmentIndices` 去掉成对三角的共享对角线，只画四边面边线（与参考模型的 Blender 四边面线框一致）。
- **NeDO 可选求解器接入点** (`nedoCapability.ts`, `nedoLoader.ts`)：`probeNedoCapability()` 只请求 `GPUAdapter`（不创建设备）并缓存 `{ supported, reason, adapterLabel, vendor, architecture, isSoftwareAdapter, shaderF16, limits }`，SwiftShader / llvmpipe / fallback 适配器判为 `software-adapter` 并禁用；`loadNedoCore()` 通过动态 `import()` 拉取 `nedo-web-sim`（含权重 chunk），不进入首屏 chunk。XPBD 仍是默认求解器；只有 `solver === 'nedo' && supported && backend 存活且未 trip` 时 NeDO 才接管脂肪求解，否则帧循环走 XPBD（包括 `starting` / `fallback`）。
- **NeDO WebGPU 后端** (`nedoFatBackend.ts`, `nedoFatSnapshot.ts`, `nedoFatMonitor.ts`)：后端创建离屏 `World`（零重力、固定子步 1/180、最多 3 子步、4 次迭代、仅预热 `tet` 管线、`precision: auto`）、`SoftBody`、逐顶点锚点弹簧与 `ringSize=3` 非阻塞回读流；`configureBody` 在体素/骨骼/动画/姿势重置时以当前姿势锚点重建体（不重建 World/Device）并读取当前 `physics` 设定材质与弹簧，`releaseBody` 移除旧体（World 自动清理其弹簧）。`setPhysics(settings)` 实时更新：材料经 `SoftBody.setMaterial`（下一步上传材质缓冲），锚点弹簧经 `SpringHandle.setStiffness/setDamping/setMaxForce` 按 `m = vertexVolume × density` 重算（`stiffness = m·ω²`, `damping = 2ζmω`, `maxForce = m·accelLimit`），`maxDisplacementM` 在下一次回读截断时读取；不重建 World/体，显式 `__nedoOverrides` 物理字段保持锁定。回读快照在提交时记录锚点与骨骼旋转，消费时按 `R_cur · R_submitᵀ` 将位移输运到当前骨骼坐标系并按当前 `maxDisplacementM` 截断；任意时刻最多一个在途回读，不会重复应用或丢帧。`NedoFatMonitor` 监听 NaN / deviceLost / contactOverflow 并节流读取诊断，在 NaN、速度（默认 60 m/s）或 inverted tets 超过 `max(16, 1.5% × tets)` 时一次性触发 trip，由 `useNedoRuntime` 切到 fallback 并销毁 backend。
- **NeDO 视口步进** (`viewportNedoStep.ts`)：每帧按「`resolveNedoPhysics(props.nedoPhysics)` → `backend.setPhysics`（无变化 no-op）→ 共享 `computeFatAnchorStage` → 笼/体按需构建 → `backend.step`（消费回读 → 更新 pins/springs → `world.advance` → 调度新回读）→ `applyFatCageDisplacement`」执行；笼顶点位移经三线性权重写入 `voxelDisp/skinDisp/voxelWorldPos`，皮肤仍由 CPU `deformSkinMesh` 消费 `skinDisp`（DQS + 肌肉膨起 + 膜拉伸 + 皮肤折痕/臀沟自碰撞），不新增 GPU 蒙皮。静止/暂停姿势在首帧回读落地且位移收敛后停止请求渲染；`nedoPhysics` 变化时 `useViewportSyncEffects` 唤醒一帧以应用新参数；手动 scrub 结束后仍等待 NeDO 回读与笼稳定。NeDO 模式使用独立 `nedoPhysics` 面板，不消费 XPBD `fatPhysics`、`activePoke` 与皮肤→脂肪应变牵引（这些仍为 XPBD/Legacy 专属）。

### 4. 纯领域与物理计算引擎 (`src/anatomy/`)
纯计算模块，无任何 DOM 或 React 依赖，公共 API 均汇集于 `src/anatomy/index.ts`：
- **核心装配与数学工具** (`math.ts`, `anatomyBuilder.ts`, `bindPose.ts`, `types.ts`)：
  - `evalProgressBlend`：C1 连续分段平滑插值曲线，支持骨骼尺度、肌肉体量与脂肪堆积在 `0% -> 10% -> 100% -> 150% -> 200%` 间的自然过度。
  - `buildProportionalAnatomy` / `buildAnatomySnapshot`：生成解剖结构并统一转换至 45° 上肢 / ~19° 下肢 A-pose 规范绑定姿势（确保左右大腿与双侧臀部在静态编辑时保持独立分瓣、绝不粘连），一次性生成骨架、肌肉、生成式外皮流形、脂肪体素与筋膜鞘。
- **NeDO 脂肪四面体笼与耦合** (`fatTetCage.ts`, `fatCageCoupling.ts`, `nedoPhysics.ts`)：
  - `nedoPhysics.ts` 是 NeDO 实时调参的唯一来源：`NedoPhysicsSettings` 字段、`DEFAULT_NEDO_PHYSICS`（`stiffnessKPa 20, dampingRate 0.45, poissonRatio 0.44, tetherOmega 36, tetherZeta 0.18, maxDisplacementM 0.10`）、`NEDO_PHYSICS_RANGES`（真机标定的安全范围）与 `normalizeNedoPhysics/resolveNedoPhysics`；`stiffnessKPa` 映射 `youngModulus = kPa×1000`，`tetherOmega` 是 tNorm≈0.2 的基准频率，实际每顶点弹簧频率 `ω = computeNedoTetherOmega(tetherOmega, cage.meanDepthT, cage.vertexDepthT[c])`（体型级倍率 × 局部深度因子：浅层脂肪收紧、深层脂肪放松，对齐 XPBD 的深度顺应性，使胸/臀比四肢摆得更多），`tetherZeta` 换算 `damping = 2ζmω`；回读截断按 `computeNedoLocalDispCap(maxDisplacementM, vertexDepthT)` 逐顶点取局部限幅（复现 XPBD 的 `rawCap≈6mm+0.78·muscleDist`）。
  - `buildFatTetCage` 将脂肪体素归并到粗格（默认 `voxels > 4200 ? stride 2 : stride 1`），逐格贪心四面体化；tet 仅连接同一主导骨骼的格点，骨骼运动对每个 tet 均为刚体变换（不折叠/翻转），并自动剔除未引用格点（NeDO 要求 `unreferenced = 0`）。体素通过 8 角三线性归一化权重映射到笼位移，缺失笼角的体素回退到优先同主导骨骼的最近笼顶点；同时按体素 `tNorm = clamp((muscleDist − 4mm)/110mm, 0, 1)` 记录笼平均脂肪深度 `FatTetCage.meanDepthT` 与逐笼顶点加权平均 `FatTetCage.vertexDepthT`，供锚点系绳的体型/局部深度自适应与逐顶点位移限幅使用。
  - `computeFatCageAnchors` 用主导骨骼矩阵刚体变换 bind 格子位置生成当前锚点；`applyFatCageDisplacement` 将笼位移混合写回 `FatSimBuffers.voxelDisp/skinDisp/voxelWorldPos`。`computeFatAnchorStage` 从 XPBD Stage 1 提取，供两条求解路径共用同一套骨-肌-脂锚点（NeDO 只取 `anchorWorldPos` 与 `muscleOffset`）。
- **骨骼与骨科 SDF** (`skeleton.ts`, `osteologySdf.ts`)：
  - 定义 20 个关节与 19 根骨骼；生成胸廓、骨盆、肩胛骨、股骨髁与胫骨平台骨科 SDF；实现胸腹内脏空腔排空。
- **肌肉系统与动力学** (`muscles.ts`, `muscleGeometry.ts`, `muscleSdf.ts`, `musclePhysics.ts`, `muscleDeformation.ts`, `muscleAxialParam.ts`, `musclePresets*.ts`)：
  - 定义全身 219 块肌肉几何；基于双四元数（DQS）进行骨骼形变。四肢（上臂、前臂、大腿、小腿、三角肌）在 `muscles.ts` 中按肌肉量做方向性体积补偿：10% 基线保持不变，随肌肉量升高主要扩展冠状面侧向宽度并选择性增加前侧/前臂深度，使 100% 脂肪 / 100% 肌肉时肌腹贴近皮肤轮廓（约 80% 径向填充、保留 10~20% 皮下脂肪间隙），不改变皮肤笼造型；0% / 10% 体型与皮肤逐顶点保持一致。`shoulderFlex.ts` 将目标肩外展/肘屈角映射为 deltoid、rotator cuff、biceps、triceps、serratus 与 trapezius 的显式 activation signal；CPU/WASM 肌肉求解使用逐肌肉 activation buffer，并将主动张力/肌腹膨起叠加到原有长度驱动变形。多点骨科滑移推斥防止肌肉穿透骨骼。背闊肌（lat / latLat）是特例：胸廓侧前三个站点跟随 thorax，末端止点跟随 humerus；CPU/WASM 以这四个真实附着/路径站点重建中心线，并用站点折线长度计算被动拉伸比，避免 DQS 平移混合凭空制造外拱。
  - 手动 forward scrub 会累积 slider 事件，并按最近一次播放的实际 solver timestep 重播，避免以 60 Hz 的较大步长取代高刷新率播放的小步长；反向或大幅跳帧时先清除物理历史，再从 phase 0 重播到目标。暂停停格只执行一次姿势刷新，不持续以 `running=false` 重跑 solver 清除惯性。
  - **重要限制**：目前 Shoulder Flex 仍是运动学目标姿态；activation 由动画相位指定，肌肉收缩尚未通过 moment arm / muscle force / joint torque 反向驱动骨骼。这是一条主动肌肉形变与被动拉伸检视管线，还不是用户要求的 muscle-driven rig。
- **皮下筋膜系统** (`fascia.ts`, `fasciaTracts.ts`)：
  - 基于包络外皮流形平滑内缩生成的珠光色水密筋膜网格；通过各解剖分区刚度场在肌肉与外皮之间维持严密的层级间距（`肌肉 < 筋膜 < 外皮`），并对深层折痕执行自碰撞舒缓。
- **皮肤、脂肪场与体素化** (`skinEnvelope.ts`, `skinEnvelopeMounds.ts`, `skinTorsoSlice.ts`, `skinMorphTargets.ts`, `surfaceNets.ts`, `skinTopologyFit.ts`, `meshClosestPoint.ts`, `skinTopologyTemplateData.ts`, `skin.ts`, `skinPresets.ts`, `skinMesh.ts`, `skinMeshVertexBindings.ts`, `skinZoneRules.ts`, `skinVoxelBinding.ts`, `skinBindingSmoothing.ts`, `voxelizer.ts`, `fatDistribution.ts`)：`
  - 基于 Surface Nets 的连续包络、多节点皮肤笼（11 躯干环、9 臂环含远端上臂 `lowerUpperArm` 与肱桡肌过渡 `brachioradialis`、9 腿环含臀下过渡 `subGlute`，支持 `0% / 10% / 100% / 150% / 200%` 截面环缩放 + 8 向 `diagRadii` 躯干切片）与解剖细节混合外皮，对齐 `research/*.glb` 与 `ImageReference/` 参考体型，塑造匀称肩斜方肌、自然手腕收束与圆润臀腿过渡，并针对高体脂支持腹部悬垂脂垫（pannus）、三头肌后侧脂肪堆积与独立双侧胸部体积（胸骨中线粘连凹槽与胸下皱襞）。
  - 皮下脂肪采用「肌肉表面 + 脂肪壳」模型：`skinEnvelope.ts` 以肌肉融合 SDF 向外偏移 `fatShellLimb` / `fatShellTorso` 生成外皮（厚度仅由 `bodyFat` 与骨架缩放决定，不依赖肌肉尺寸），再与体脂脂垫/控制网 SDF 平滑并集；`roundWeight` 控制肌肉间沟槽融合半径，随体脂与 `fatRounding` 升高而柔化。100% 脂肪 / 100% 肌肉保留略可读的肌肉轮廓，高脂肪低肌肉由脂垫主导并隐藏肌肉，低脂肪高肌肉时皮肤紧贴肌肉表面；脂肪体素仍填充在皮肤内侧与肌肉表面之间。
  - **皮肤拓扑重定向**：Surface Nets 抽取后（`extractSurfaceNetsMesh(..., fullField=true)` 返回全网格真实 SDF，含边界体素），`skinTopologyFit.ts` 将项目自有的四边面流参考模板（`skinTopologyTemplateData.ts`，由 `tools/skin-topology/buildSkinTemplate.mjs` 从 `research/body-reference/*.glb` 生成：5,351 顶点 / 10,698 三角面、94.8% quad-graph valence-4、0 边界/非流形/错向边，5 个切口环用 a×b Coons 四边面网格封盖，无高 valence 极点）拟合到当前外皮形状：四态体型 RBF 混合 → 按烘焙参考骨段权重 LBS 到 SomaForge 骨架 → 320 轮 {全网格 SDF 零等值面牛顿投影（每次移动夹取在采样域内，防止逃出后梯度为零无法回投）+ 3 轮切向拉普拉斯再分布（邻接只取四边面边界环，排除三角化对角线，否则仅对角线两端的角点多一个邻点而被拉向对角，边线呈锯齿/菱形）+ 仅压缩方向的静止边长弹簧（目标长度 = 参考边长 × √(目标面积/参考面积)，沿边界边与两条四边面对角线，防止四边形剪切成菱形）}。骨盆底/耻骨丘由躯干切片椭球封底深度按体脂分段加长（`torsoCapH` 0.130 / 0.137 / 0.160 / 0.120，对应 0% / 10% / 100% / 200% 脂肪）平滑收束到会阴，使耻骨丘与大阴唇/腹股沟区域在任意体脂下都与下腹/内腿融合，替代旧版固定尺寸的独立耻骨球/泪滴垫块（0% 时呈悬垂球、200% 时被吞没）。下游绑定/脂肪体素/筋膜全部自动继承干净拓扑；0–150% 体型质量干净（1/1 时四边形最小角中位 82.5°、边偏斜中位 0.072、纵向边转折异常 3.3%、<15° 三角 0.2%），200/200 极端体型在参考模板固有密集环（乳头/肚脐/腹股沟）与腋窝仍有局部密集（<15° 4.9%，320 轮），无整体塌陷或尖刺。
  - **5 个独立解剖区隔**（躯干、左右臂、左右腿）严格隔离蒙皮权重与体素绑定；经 48 轮区隔内 Laplacian 扩散与 C0 软阈值修剪，彻底根除关节过度弯曲时的撕裂跳变。
- **软组织求解器与 CPU/WASM 内核** (`softBody.ts`, `xpbdFatSolver.ts`, `softBodyTopology.ts`, `skinStretchCoupling.ts`, `skinSwingHeatmap.ts`, `selfCollision.ts`, `gluteThighContact.ts`, `wasmEmit.ts`, `simWasmKernels.ts`, `simWasmFatKernels.ts`, `simWasmMeshKernels.ts`, `simWasmMuscleKernel.ts`, `simWasmContactKernels.ts`, `animations/`, `staticPoses.ts`)：
  - 核心求解器采用 `CUBE2` 四面体/晶格拓扑（每个体素立方体 2 个中心对角四面体）与扩展位置动力学（XPBD），默认耦合度 `0.80`（正向增强锚点刚度并收敛位移上限）、平滑加速度限幅（`20 / 30 / 20 m/s²`）与渐进式胶原牵拉软膝上限（超出 `75%` 局部上限平滑饱和，硬上限 `88mm`）；所有 12 项扩展晃动参数均通过 `resolveFatSwingTuning` 实时同步至 CPU WASM/JS 路径，`skinSwingHeatmap.ts` 提供零堆分配顶点热力图着色并直接写入 `skinColorAttr`。CPU 路径采用融合双半步隐式欧拉积分、3 轮 Jacobi 约束迭代（按整帧 `dt` 折算速度回写；紧致 24B 边 / 40B 四面体布局）、活跃边压缩 Gauss-Seidel PBD 真皮膜拉伸（皮肤前/后各 5 轮、筋膜 1 轮）与 2 帧步幅的皮肤-脂肪应变牵引。
  - **零依赖运行时 WebAssembly `f32` 内核集群** (`wasmEmit.ts`, `simWasm*.ts`)：在 CPU 路径下即时生成并执行 13 个 `f32` 导出内核：
    1. `fatStage1AndIntegrate` / `fatPostXpbdAndFinish`：脂肪融合积分、惯性平滑、渐进软膝钳制与后处理；
    2. `xpbdEdgeJacobi` / `xpbdTetJacobi` / `xpbdApplyJacobi`：4-wide SIMD 边与四面体体积保持投影约束求解；
    3. `evalDqsBlend`：紧致 176B 布局的四元数骨骼蒙皮，支持同骨跳过旋转与可选肌肉发力膨起；
    4. `addFatDisp`：4-wide/6-wide SIMD 体素粘弹性脂肪位移加成；
    5. `skinStretchGs`：分离式 48B 筛查 / 64B 载荷 AoSoA-4 边缓冲、贪心着色无冲突并发、L1 紧凑重排的高斯-赛德尔表面真皮膜拉伸约束；
    6. `skinEdgeStrain` / `skinScatterPull`：SIMD 表面应变张量累加与体素反作用力快速散射；
    7. `creaseRelax`：密集局部折叠子图的高速折痕平滑；
    8. `surfaceCapsulePushout`：18 区分桶 4-wide SIMD AABB 快速粗筛与解剖接触面胶囊体推斥；
    9. `computeNormals`：展开式三角面积加权法线累加与原地 16B->12B SIMD 紧凑压包；
    10. `deformMuscle`：219 块肌肉共享 WASM 内存池的实时向心发力膨胀、滞后晃动与骨骼包裹形变；
    - 结合平坦化零分配骨科 SDF 缓存（`OsteoSdfFlatCache`），CPU 纯仿真单帧耗时全面收敛至 ≤3~6ms（`zero_0_0` ~3.2ms、`lean_10_10` ~3.9ms、`avg_100_100` ~6.1ms / 无筋膜 4.8ms），并保留数值等价（RMS 误差 <0.65mm）的纯 JS 回退实现。
  - **CPU/WASM 默认物理 + 可选 NeDO WebGPU 脂肪笼**：脂肪 XPBD/Legacy、肌肉动力学、皮肤-脂肪耦合、自碰撞、皮肤/筋膜/肌肉形变及法线更新默认全部在 CPU 执行（有 WASM 内核时用 WASM `f32`/SIMD，否则等价 JS 回退）。唯一的 GPU 求解路径是显式选择的 `nedo` 模式：它只把脂肪笼的积分/约束交给独立离屏 WebGPU `World`，结果经回读流写回 CPU `FatSimBuffers`，肌肉/自碰撞/皮肤形变仍走 CPU/WASM；Three.js WebGL 负责全部渲染。
  - **独立单文件动画序列库** (`src/anatomy/animations/`：`static.ts`、`run.ts`、`walk.ts`、`shoulderFlex.ts`、`armFlex.ts`、`tripleSpinKick.ts`、`aerialSplitJump.ts`、`airSplitDescent.ts` 与共用助手 `mathHelpers.ts`、`armSolver.ts`)：`armSolver.ts` 以动画当前的胸廓姿态（俯仰/偏航/翻滚）建立正交参考系，求解锁骨/肩胛肩带升降与矢状面肩屈/外展 + 上臂局部肘铰链（参考 `research/ImageReference/側面手臂合成數據/` 侧面抬臂/屈臂动作），使上臂、前臂与正面朝向提示随躯干倾斜一致且无扭转，并提供冠状面屈臂求解 `solveCoronalFlexArm`；`run.ts` 与 `walk.ts` 共用该求解器，`run` 后摆阶段肘部伸展至接近 0°（整条手臂成直线），前摆屈肘；`armFlex.ts` 提供双臂对称测试循环（垂放 → 侧平举 → 屈肘肱二头肌收紧 → 回落），适合检查皮肤/肌肉轮廓；`shoulderFlex.ts` 逐段重建 `肩膀_big_good樣式_07.gif` 的左右交替屈臂/过顶动作，并输出逐肌肉 activation；`mathHelpers.ts` 同步驱动锁骨抬升、肩胛上旋，肩/上臂正面提示沿肢体长轴做旋转。其他动画由 `animations/index.ts` 统一注册，支持帧滑条暂停定位；`selfCollision.ts` 与 `gluteThighContact.ts` 提供胶囊体碰撞代理、脂肪凹陷及姿态驱动的双侧臀沟贴合开合；`staticPoses.ts` 提供 9 组静态姿势评估，新增 `manualArms` 以左右独立侧举、前后伸和肘屈曲控制两侧手臂；通用姿势求解器按上臂实际 3D 抬升角驱动锁骨抬升与肩胛上旋，不再遗漏纯冠状面侧举。
- **组织密度与体成分重量基准** (`bodyWeight.ts`, `anatomy.invariants.test.ts`)：
  - 严格根据国际医学密度标准（骨骼 1850 kg/m³、肌肉 1060 kg/m³、脂肪 916 kg/m³）从三维几何体素中实时积分计算体成分重量。

---

## 三、模型构建与帧级数据流向 (Data Flow Pipeline)

```
[体型参数: fat, muscle, skeletonScale, fatRounding]
                       │
                       ▼
         buildProportionalAnatomy()
  ├── 骨架骨骼比例伸缩 (20 关节 / 19 骨骼)
  ├── 219 块肌肉几何与预设尺度混合
  └── 皮肤截面控制环变换
                       │
                       ▼
           45° / ~19° A-Pose 规范姿态绑定 (bindPose.ts)
                       │
                       ▼
            buildAnatomySnapshot()
  ├── 连续外皮包络与胸腹轮廓生成 (skinEnvelope.ts)
  ├── 骨科空腔排空与脂肪体素化 (voxelizer.ts, fatDistribution.ts)
  ├── Surface Nets 抽取水密外皮 (surfaceNets.ts, skinMesh.ts)
  ├── 5 分区隔离骨骼权重与体素绑定 (skinMeshVertexBindings.ts)
  ├── 珠光皮下筋膜鞘生成 (fascia.ts)
  └── 几何真实体成分重积分 (bodyWeight.ts)
                       │
                       ▼
       ┌──────────────────────────────┐
       │     渲染与帧级模拟主循环      │
       │ (stepAnatomyViewportFrame)   │
       └──────────────┬───────────────┘
                      │ 每帧执行 (零堆分配):
                      ├─ 1. 计算动画序列或静态极值姿势 (animations/*.ts / staticPoses.ts)
                      ├─ 2. 骨骼双四元数、肩肱节律与自碰撞胶囊体更新 (selfCollision.ts)
                      ├─ 3. CPU/WASM 物理与几何计算：
                      │    ├─ 3a. 肌肉 activation、收缩、SDF 推斥与网格形变
                      │    ├─ 3b. 皮肤-脂肪应变耦合与 XPBD/Legacy 脂肪求解（或可选 NeDO 脂肪笼 `stepNedoSoftStage` → CPU 写回）
                      │    ├─ 3c. 体素与软组织自碰撞、皮肤/筋膜形变
                      │    └─ 3d. 可见网格缓冲和法线就地更新
                      └─ 4. Three.js WebGL GPU 渲染、材质与阴影绘制
```

---

## 四、调试与工程工具体系 (Tooling & Diagnostics Infrastructure)

项目配备了面向开发者与自动化 Agent 的高效调试与基准工具链，支持单次命令行调用完成精细化状态检视：

1. **细粒度 CLI 检视工具 (`tools/inspect-sim.mjs`)**
   - 专为人类与编码 Agent 设计的高效状态检视器。
   - 单条命令可同时指定体型、静态姿势、举臂角度、图层显隐、皮肤/脂肪透明度、观察部位或相机轨道参数，并直接捕获渲染截图及返回状态 JSON：
     ```bash
     node tools/inspect-sim.mjs --pose armUpBack --arm-deg 135 --fat 1.5 --muscle 1.8 --skin-opacity 0.9 --region chestFront --hide skinMesh
     ```
   - 支持多角度举臂扫掠（`--arm-angles 0,45,90,135,180`），单次调用完成全套姿态评估。
   - 支持 `--solver xpbd|legacy|nedo` 与 `--nedo-status`（输出 `{ solver, nedo }` 状态 JSON；`--solver nedo` 时最多等待 20 s 冷启动）。工具在进程内直接驱动 Playwright（复用 `tools/visual-inspector` 的 `playwright` 依赖）；默认无头 SwiftShader WebGL，`--real-gpu`（或 `SOMA_REAL_GPU=1`）启动本机 Chrome/Edge headed 以使用硬件 WebGPU（NeDO 验证用）。
   - 主编辑器 URL 支持 `?fat=1&muscle=1&solver=nedo`（`fat/muscle` 0..2，`solver` 覆盖 localStorage 默认值）。

2. **CPU 性能基准测试 (`tools/perf-benchmark.ts`)**
   - `npm run bench`：阶段级逐项剖析解剖构建（`buildAnatomySnapshot`）与帧级模拟（`stepAnatomyViewportFrame`）的耗时。
   - 对骨架、肌肉网格、外皮生成、体素化、筋膜生成、XPBD 与 Legacy 求解器进行毫秒级性能测量。

3. **奔跑外皮顶点偏差对比工具 (`tools/compare-skin-run.ts`)**
   - `npm run compare-skin`：录制或对比奔跑动画采样帧中的外皮网格顶点位置（基线存档位于 `tests/baselines/highfat_190_80.sksn`），输出欧氏误差、相对软组织位移 RMS/均值/最差帧百分比、阶段耗时加速比及 ≤10% 通过判定。

4. **视觉测试基准与 CI 截屏工具 (`tools/visual-inspector/`)**
   - 本地基于 Playwright 的无头截屏诊断工具，自动加载 `/visual.html` 与主界面，输出各组织图层对照截图至 `.playwright-cli/`。

5. **物理体成分漂移隔离网 (`tests/fixtures/body-weight-reference.json`, `src/anatomy/anatomy.invariants.test.ts`)**
   - 执行 `npm test`：包含各体型网格点体成分（骨骼/肌肉/脂肪）质量积分校验逻辑；当前按用户要求使用 `test.skip` 禁用体重漂移校验以便自由雕琢体型预设。

6. **常驻浏览器会话桥 (`tools/live-page.mjs`)**
   - 保持单个 Chrome/Edge 窗口常驻（默认 headed 本机 Chrome 硬件 WebGPU/WebGL；`--headless` 为无头 SwiftShader），在 `127.0.0.1:9333` 暴露命令通道，避免每次检查都重新启动/关闭浏览器：
     `goto <url>`、`params k=v,k=v`（经 `__somaEditor/__somaVisual.setParams` 原地改参不刷新）、`eval <js>`、`shot <path> [--hide-ui]`、`wait --fn/--selector/ms`、`resize`、`reload`、`errors`/`clear`、`status`/`stop`。
   - 通过 `node tools/live-page.mjs __serve --url ...` 以后台命令启动（agent Shell 结束时会清理普通子进程）；Vite HMR 会直接刷新同一页面。`SOMA_LIVE_PAGE` 可覆盖默认端口地址。

7. **皮肤拓扑模板与评估工具 (`tools/skin-topology/`)**
   - 生产资产生成器：`buildSkinTemplate.mjs` 求值项目自有参考模型（`research/body-reference/*.glb`）的形态键、裁剪到 SomaForge 身体域、保留四边面配对并封盖 5 个切口环，输出 `src/anatomy/skinTopologyTemplateData.ts`（含四态位置、索引与骨段权重）。
   - 离线评估工具：`meshTopology.mjs` / `analyzeRef.mjs`（参考模型与 Surface Nets 拓扑指标）、`dumpCurrentSkin.ts`、`remeshSpike.mjs`（各向同性三角重网格原型）、`templateWarpSpike.mjs`（早期 ICP 原型）、`closestPointMesh.mjs`、`viewer.html` + `captureWire.mjs`（离线线框查看/截图）。
   - 实现细节、实测对比与已知遗留问题见 `docs/skin-topology-plan.md`。

8. **Blender 明暗与深度检视工具 (`tools/blender/`)**
   - `focus_view.py` 除相机/线框/材质色外支持 solid shading 参数（`light`、`studio_light`、`color_type`、`cavity`/`cavity_type`、`shadow`、`specular`、`outline`、`xray`、`background` 等）。
   - `shading_sheet.mjs` + `.playwright-cli/blender/shade_lab.json` / `shade_curated.json`：按同一机位批量捕获 Studio 灯（6）/MatCap（全部 27）/Flat 及 cavity+shadow 组合，并生成带标注的接触表。**当前推荐**：默认静态检视用 **MatCap `clay_studio`**（中性柔和泥塑感、无眩光），运动/细微高光检视用 **MatCap `basic_dark`**（暗底高光抓细微晃动与起伏）；`clay_warm/brown/green`、`ceramic_dark`、`basic_side/grey/bright` 可作备选。已移除不用：toon、pearl、check_*、rim.sl、studio.sl、paint.sl、金属/高光玩具类及 cavity+shadow 组合（见 `docs/shading-depth-lab.md`）。另记录内置 **MatCap `check_normal+y`** 存在（视空间法线 RGB 可视化，用于法线朝向/翻转/接缝诊断，不用于深度；截图为 `.playwright-cli/blender/shading/matcap_check_normal_y.png`）。
   - `dump_depth_scene.py` + `depth_perception.py`：导出实时 3D 视口相机与可见网格三角形，numpy z-buffer 光栅化（2× 超采样、透视校正）生成按**相机欧氏距离**着色的假彩色深度图（默认 `thermal` 第一版：近暖米黄→琥珀→珊瑚→品红→紫→深蓝远端；可选 `viridis`/`turbo`/`coolwarm`/`spectrum`/`bands8`/`gray` 及 `--contours 0.05` 等深线），并在图像上方另加不遮挡画面的图例条（米制刻度、NEAR/FAR、自动整范围）；盲测报告见 `docs/depth-perception-benchmark.md`（viridis 估计误差最低 2.22 cm，thermal 人类直觉偏好；gray/bands8 已过滤）。注意 Blender 3D 视口将 36 mm 传感器高度映射到视口高度（`f_px = lens/36 × H`）。

---

## 五、规范与边界守则 (Engineering Invariants)

1. **单文件行数软上限**：核心代码库提倡模块细分，单文件建议控制在 500 行以内，绝对硬上限为 1200 行；接近或超过上限的大型文件应优先拆分提取独立子模块。
2. **零堆分配热路径**：`src/scene/viewportFrameStep.ts` 及各物理求解子循环严禁在单帧步进内分配临时数组或对象，一律通过预分配的 Scratch 缓冲原地更新。
3. **测试约束**：遵照 `AGENTS.md` 规定，不随意编写非必要的单元测试，唯一维护的测试集为 `npm test` 对应的物理质量不变量网（`anatomy.invariants.test.ts`）。
4. **文档同步**：代码结构或导出新增时，务必保持 `ARCHITECTURE.md`（系统宏观架构）与 `INDEX.md`（代码全景索引表）以及 `docs/` 下的指南实时同步。
