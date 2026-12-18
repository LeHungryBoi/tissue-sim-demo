# SomaForge 3D 代码库全景索引 (Project Index)

本项目使用 Three.js WebGL 进行 GPU 渲染，默认解剖与软组织物理计算运行于 CPU/WASM；另提供可选的 NeDO（WebGPU 神经软体）脂肪笼求解器（默认关闭，按需懒加载，失败回退 XPBD）。本索引旨在为人类开发者与编码 Agent 提供快速导航索引、模块权责边界、文件规模监控及任务路由。

---

## 1. 快速导航与任务路由 (Task-to-File Matrix)

当需要执行特定修改任务时，**优先只打开目标文件**，无需通读整个项目：

| 任务类别 / 关注点 | 核心目标文件 | 门面接口 / 关联参考 | 说明 |
|---|---|---|---|
| **人体质量密度与物理不变量** | `src/anatomy/bodyWeight.ts` | `npm test`, `anatomy.invariants.test.ts` | 骨骼/肌肉/脂肪 kg/m³ 真实医学密度与体成分重量积分 |
| **全身体型解剖装配顺序** | `src/anatomy/anatomyBuilder.ts` | `src/anatomy/index.ts` | `buildProportionalAnatomy` 与 `buildAnatomySnapshot` |
| **体素化与皮下脂肪网格** | `src/anatomy/voxelizer.ts` | `src/anatomy/fatDistribution.ts` | 空间哈希网格、脂肪体素采样与球形刚度笔刷 |
| **XPBD 软组织物理求解器** | `src/anatomy/xpbdFatSolver.ts` | `src/anatomy/softBody.ts` | 默认 XPBD 求解器（`CUBE2` 拓扑、融合双半步积分、3 轮 Jacobi 约束） |
| **脂肪晃动热力图与实时调参** | `src/anatomy/skinSwingHeatmap.ts` | `src/components/ControlDockSwing.tsx` | 16 项实时晃动参数定义、手感预设、悬停说明文档与零分配线性 RGB 热力图 |
| **零依赖 WASM f32 物理内核** | `src/anatomy/simWasmKernels.ts` | `src/anatomy/wasmEmit.ts` | CPU 端脂肪 XPBD、皮肤/筋膜 DQS/折痕/拉伸/自碰撞与肌肉形变 WASM 内核 |
| **单帧物理步进调度** | `src/anatomy/softBody.ts` | `src/anatomy/xpbdFatSolver.ts` | CPU/WASM 软体步进、自碰撞代理与物理上下文维护 |
| **皮下珠光筋膜鞘与刚度场** | `src/anatomy/fascia.ts` | `src/anatomy/fasciaTracts.ts` | 基于包络外皮内缩生成的筋膜网格、双向层级钳制 |
| **肌肉几何生成与截面** | `src/anatomy/muscleGeometry.ts` | `src/anatomy/muscles.ts` | 3~4 站点的截面椭圆放样网格构建 |
| **肌肉 recruitment / 主动形变** | `src/anatomy/animations/shoulderFlex.ts`, `src/anatomy/musclePhysics.ts` | `src/anatomy/muscleDeformation.ts` | GIF 相位驱动逐肌肉 activation；CPU/WASM 共用 activation buffer。背阔肌使用胸廓路径站点 + 肱骨止点重建中心线，并按路径长度计算拉伸；关节目前仍是运动学目标，未实现肌力矩驱动骨骼 |
| **动画暂停与逐帧 scrub** | `src/components/viewportInteractionHelpers.ts`, `src/scene/viewportFrameStep.ts` | `src/components/viewportRuntimeTypes.ts`, `src/components/useViewportSyncEffects.ts` | 累积 forward seek，并按最近一次播放 timestep 回放；反向/大幅 seek 从 phase 0 重新模拟，暂停停格不持续清除惯性 |
| **肌肉参数预设与骨骼关联** | `src/anatomy/muscles.ts` | `musclePresetsUpper/Lower/Arm.ts` | 219 块肌肉预设参数、质心与 4 向截面半径 |
| **骨骼拓扑与比例混合曲线** | `src/anatomy/skeleton.ts` | `src/anatomy/math.ts` | 20 关节/19 骨骼、C1 平滑 `evalProgressBlend` 曲线 |
| **骨科 SDF 与内脏空腔排空** | `src/anatomy/osteologySdf.ts` | `src/scene/osteologyBuilders.ts` | 胸廓、骨盆、肩胛骨、股骨髁/胫骨平台骨科 SDF |
| **外皮截面环与多段变形预设** | `src/anatomy/skinPresets.ts` | `src/anatomy/skinMorphTargets.ts` | 各体型外皮截面预设与 `[0%, 10%, 100%, 150%, 200%]` 截面环多节点偏移变形 |
| **外皮生成式包络与脂肪堆积** | `src/anatomy/skinEnvelope.ts` | `skinEnvelopeMounds.ts`, `skinTorsoSlice.ts` | 连续外皮包络、基于肌肉表面外扩的皮下脂肪壳（厚度仅随体脂变化）、8 向躯干切片插值、乳房/胸下皱襞与下垂脂垫（pannus） |
| **水密皮肤网格抽取与四边面流重拓扑** | `src/anatomy/surfaceNets.ts` | `src/anatomy/skinTopologyFit.ts`, `src/anatomy/skinTopologyTemplateData.ts`, `src/anatomy/meshClosestPoint.ts`, `src/anatomy/skinMesh.ts` | Surface Nets 全字段 SDF 抽取（fullField）+ 参考模板骨架对齐 LBS / 牛顿投影 + 切向松弛 + 静止边长弹簧拟合重拓扑 |
| **蒙皮 5 分区权重与体素绑定** | `src/anatomy/skinMeshVertexBindings.ts` | `src/anatomy/skinZoneRules.ts` | 躯干/双臂/双腿隔离绑定、48 轮扩散与 C0 软阈值 |
| **真皮膜拉伸与脂肪耦合** | `src/anatomy/skinStretchCoupling.ts` | `src/anatomy/skinDeformation.ts` | 2 环活跃邻域 Gauss-Seidel PBD 约束与应变牵引 |
| **自碰撞代理与臀沟贴合** | `src/anatomy/selfCollision.ts` | `src/anatomy/gluteThighContact.ts` | 胶囊体碰撞、脂肪凹陷与姿态驱动臀沟/大腿根内侧贴合开合 |
| **动画注册与姿态序列（独立单文件）** | `src/anatomy/animations/` | `src/anatomy/index.ts` | 含 `armSolver.ts`（胸廓坐标系肩带、矢状面手臂链与冠状面屈臂求解）、`shoulderFlex.ts`（GIF 参考肩臂动作与 activation map）、`armFlex.ts`（双臂对称垂放→侧举→屈肘收紧→回落测试循环）、`static.ts`、`run.ts`、`walk.ts`、跳跃/踢腿动作及公共数学助手 |
| **静态姿势与手动肩臂 posing** | `src/anatomy/staticPoses.ts` | `src/components/ControlDockPoseCheck.tsx`, `src/components/ManualArmPoseControls.tsx` | 左右手臂独立侧举、前后伸与肘屈曲；肩胛／锁骨依照实际 3D 上臂抬升角更新 |
| **肩臂动作参考 GIF** | `research/animations/arm/`, `research/ImageReference/側面手臂合成數據/` | `research/animations/arm/README.md` | 原始逐帧全身/肩部裁切动作与侧面抬臂/屈臂（矢状面肘铰链）参考动画 |
| **视口 3D 场景与光照材质** | `src/scene/viewportSceneSetup.ts` | `src/scene/index.ts` | Three.js WebGLRenderer、舞台、阴影与关节软骨材质 |
| **视口零堆分配单帧步进** | `src/scene/viewportFrameStep.ts` | `src/scene/index.ts` | 帧率监控、步态/跳跃踢腿动画、肌肉发力、XPBD 求解与网格刷新 |
| **NeDO 可选软体求解器与实时调参** | `src/scene/viewportNedoStep.ts`, `src/anatomy/nedoPhysics.ts` | `src/hooks/useNedoRuntime.ts`, `src/anatomy/fatTetCage.ts`, `src/scene/nedoFatBackend.ts`, `src/components/ControlDockPreview.tsx` | XPBD 默认；`solver=nedo` 且硬件 WebGPU 可用时，脂肪笼（同骨 tet + 锚点弹簧）离屏 GPU 推进，非阻塞回读并做骨骼旋转输运后写回 `skinDisp`；`NedoPhysicsSettings` 6 项参数经 `backend.setPhysics` 实时更新材质/弹簧（不重建），持久化于 `soma.nedoPhysics`；软件适配器禁用，trip 自动 fallback XPBD |
| **相机操作与射线拾取** | `src/scene/blenderControls.ts` | `src/scene/viewportPointerController.ts` | Blender 风格相机平移/旋转/缩放、手柄拖拽与笔刷交互 |
| **骨架骨骼解剖 3D 网格** | `src/scene/armatureGeometry.ts` | `src/scene/osteologyBuilders.ts` | 股骨髁、胫骨平台、髌骨、半月板与关节软骨网格 |
| **主编辑器状态与防抖重建** | `src/hooks/useAnatomyEditorState.ts` | `src/AppCore.tsx` | 体型切换原子状态、防抖异步重建、动画切换与静态姿势检查；NeDO 调参状态与 `localStorage['soma.nedoPhysics']` 持久化 |
| **CLI 自动化状态检视工具** | `tools/inspect-sim.mjs` | `docs/simulation-api.md` | 单命令指定体型/动画/多相位/姿势/图层/透明度/部位截图并输出 JSON |
| **CPU 性能阶段级剖析** | `tools/perf-benchmark.ts` | `package.json` (`npm run bench`) | 解剖构建与帧级模拟阶段耗时基准分析 |
| **奔跑外皮顶点偏差对比工具** | `tools/compare-skin-run.ts` | `package.json` (`npm run compare-skin`) | 录制/对比奔跑动画外皮网格逐帧顶点位置偏差（默认 ≤10% 门限） |
| **NeDO 真机验证记录与调参验证** | `docs/nedo-progress.md` | `.playwright-cli/nedo-verify/final/`, `.playwright-cli/nedo-tuning/`（本地） | 硬件适配器、笼统计、运动连续性、XPBD A/B、切换/降级/重载验证；NeDO 6 项实时参数在 0/0、100/100、2/2 体型上的极值/组合/持久化/重置/DEV 覆盖验证 |

---

## 2. 代码库文件全景索引 (Complete File Catalog)

按系统分层组织，包含文件路径、行数、权责范围及文件大小状态（**软上限 500 行，硬上限 1200 行**）：

### 2.1 应用入口与页面外壳 (`src/`, 根目录 HTML)

| 路径 | 行数 | 状态 | 职责描述 |
|---|---|---|---|
| `index.html` | 22 | 🟢 合规 | 主解剖编辑器 Web 入口，挂载 `src/main.tsx` |
| `run.html` | 18 | 🟢 合规 | 奔跑动态模拟 Web 入口，挂载 `src/run.tsx` |
| `visual.html` | 13 | 🟢 合规 | 单视口几何诊断与快速截图台 Web 入口，挂载 `src/visual.tsx` |
| `compare.html` | 18 | 🟢 合规 | 双视口 A/B 求解器与外皮分辨率对比台 Web 入口，挂载 `src/compare.tsx` |
| `src/main.tsx` | 5 | 🟢 合规 | `index.html` 的 React 挂载点，渲染 `App.tsx` |
| `src/run.tsx` | 5 | 🟢 合规 | `run.html` 的 React 挂载点，渲染 `RunnerApp.tsx` |
| `src/visual.tsx` | 10 | 🟢 合规 | `visual.html` 的 React 挂载点，渲染 `VisualTestApp.tsx` |
| `src/compare.tsx` | 11 | 🟢 合规 | `compare.html` 的 React 挂载点，渲染 `ComparisonTestApp.tsx` |
| `src/App.tsx` | 6 | 🟢 合规 | 主编辑器应用容器，注入 `editor` 视口模式 |
| `src/RunnerApp.tsx` | 6 | 🟢 合规 | 奔跑应用容器，注入 `runner` 视口模式 |
| `src/AppCore.tsx` | 242 | 🟢 合规 | 共享核心应用外壳，组装 TopBar、Viewport3D 与 ControlDock（含 NeDO 调参状态透传） |
| `src/VisualTestApp.tsx` | 304 | 🟢 合规 | 视觉几何诊断台主界面，处理 URL 参数、相机预设与多图层检视 |
| `src/ComparisonTestApp.tsx` | 489 | 🟢 合规 | 双视口对比台主界面，驱动左右独立求解器与参数面板 |
| `src/ComparisonTestApp.css` | 312 | 🟢 合规 | 对比页双视口分栏与控制样式 |
| `src/index.css` | 77 | 🟢 合规 | 全局 Tailwind CSS 引入与基础样式 |

### 2.2 状态管理与浏览器测试桥 (`src/hooks/`)

| 路径 | 行数 | 状态 | 职责描述 |
|---|---|---|---|
| `src/hooks/useAnatomyEditorState.ts` | 674 | 🟡 临界 | 编辑器全局状态中枢：体型比例、截面环编辑、静态极限姿势与防抖重建；NeDO 调参状态、范围截断与 `soma.nedoPhysics` 持久化 |
| `src/hooks/useEditorTestBridge.ts` | 460 | 🟢 合规 | 主编辑器测试桥，暴露 `window.__somaEditor`（含 15 组局部特写镜头、`nedoPhysics` 读写） |
| `src/hooks/useVisualTestBridge.ts` | 377 | 🟢 合规 | 视觉诊断台测试桥，暴露 `window.__somaVisual`，支持无刷新批次切参 |
| `src/hooks/useGlobalEditorHotkeys.ts` | 50 | 🟢 合规 | 全局快捷键监听（空格暂停/播放、数字键快速切换面板等） |

### 2.3 薄 UI 组件与视口包装 (`src/components/`)

| 路径 | 行数 | 状态 | 职责描述 |
|---|---|---|---|
| `src/components/TopBar.tsx` | 132 | 🟢 合规 | 顶部导航栏，展示标题、预设体型切换与全局状态 |
| `src/components/ControlDock.tsx` | 465 | 🟢 合规 | 左右双侧控制面板：左侧体型/重置/相机，右侧 activation map 与 8 个工具分区；单滚动容器避免嵌套滚动；透传 NeDO 调参 props |
| `src/components/ControlBottomBar.tsx` | 276 | 🟢 合规 | 底部常驻工作模式、动画播放与显示控制；X-Mirror、Grey Skin、Wireframe、Skin/Fat opacity 与图层显隐直接内联在第三行，无弹窗，侧栏滚动或折叠时保持可见 |
| `src/components/ControlDockPreview.tsx` | 283 | 🟢 合规 | 脂肪组织物理求解器控制：XPBD 四项滑杆 / NeDO 六项实时 GPU 调参 + `Reset NeDO`（tooltip、修改高亮、双击复位）；动画播放和帧相位定位已移至底部常驻栏 |
| `src/components/ControlDockSolver.tsx` | 148 | 🟢 合规 | 组织求解器选择（XPBD/Legacy/NeDO）、能力门控、NeDO 实时状态与 fallback 横幅 |
| `src/components/ControlDockSwing.tsx` | 546 | 🟡 临界 | 脂肪晃动强度热力图（Swing mm / Cap Pressure %）、16 项实时调参与悬停说明面板 |
| `src/components/ControlDockPoseCheck.tsx` | 442 | 🟢 合规 | 静态极限姿势检查与组织稳定；将手动手臂控制委派给独立组件 |
| `src/components/ManualArmPoseControls.tsx` | ~120 | 🟢 合规 | 左右手臂独立侧举、前后伸与肘屈曲滑杆 |
| `src/components/ControlDockArmature.tsx` | 64 | 🟢 合规 | 骨骼骨架尺度与关节编辑面板 |
| `src/components/ControlDockMuscle.tsx` | 149 | 🟢 合规 | 肌肉截面椭圆半径、发力强度与单侧肌肉重置 |
| `src/components/ControlDockSkin.tsx` | 122 | 🟢 合规 | 外皮截面环 4 向与对角 8 向半径编辑面板 |
| `src/components/ControlDockPaint.tsx` | 212 | 🟢 合规 | 皮下脂肪球形刚度笔刷设置面板（半径、刚度强度、极性增减） |
| `src/components/ControlDockInspect.tsx` | 262 | 🟢 合规 | 蒙皮骨骼权重热力图着色与选中骨骼检视面板 |
| `src/components/Viewport3D.tsx` | 120 | 🟢 合规 | 主 React 3D 视口容器，封装 Three.js 挂载与事件代理 |
| `src/components/RunnerViewport3D.tsx` | 89 | 🟢 合规 | 奔跑场景专用 3D 视口容器，配置奔跑相机控制器 |
| `src/components/useViewportSceneMount.ts` | 229 | 🟢 合规 | 视口挂载生命周期 hook，初始化 Three.js 场景并绑定动画帧循环 |
| `src/components/useViewportSyncEffects.ts` | 243 | 🟢 合规 | 监听 props 变化并同步图层显隐、材质与参数至 Three.js 运行时；NeDO 参数变化时唤醒已收敛的静态模拟 |
| `src/components/viewportRuntimeTypes.ts` | 124 | 🟢 合规 | 视口内部运行时状态接口与共享引用类型 |
| `src/components/viewportTypes.ts` | 131 | 🟢 合规 | 视口公共属性接口定义（`Viewport3DProps` 含 `nedoPhysics` 等） |
| `src/components/viewportSimLifecycle.ts` | 47 | 🟢 合规 | CPU 求解器缓冲重建与视口代数管理 |
| `src/components/viewportInteractionHelpers.ts` | 66 | 🟢 合规 | 视口指针交互与笔刷命中辅助函数 |
| `src/components/viewportInspectHelpers.ts` | 103 | 🟢 合规 | 顶点权重检视与提示框数据映射辅助函数 |
| `src/components/viewportUtils.ts` | 14 | 🟢 合规 | 视口通用小工具函数 |

### 2.4 Three.js 场景引擎 (`src/scene/`)

| 路径 | 行数 | 状态 | 职责描述 |
|---|---|---|---|
| `src/scene/index.ts` | 57 | 🟢 合规 | **场景公共门面**：统一向外暴露场景构造、单帧步进、手柄、控制器与 NeDO API |
| `src/scene/viewportSceneSetup.ts` | 476 | 🟢 合规 | Three.js 渲染器、主灯光、阴影、地台网格、透明软骨材质、外皮线框 `LineBasicMaterial` 与初始场景 |
| `src/scene/viewportFrameStep.ts` | 573 | 🟡 临界 | 单帧步进主循环：动画姿态与 activation、CPU/WASM 组织求解及网格写回；NeDO 激活时切换脂肪分支，DEV 记录 `__fatDebugLog` |
| `src/scene/viewportNedoStep.ts` | 275 | 🟢 合规 | NeDO 视口步进：每帧 `setPhysics` 实时同步、共享锚点、笼/体按需重建、回读消费与位移写回、DEV 连续性日志 |
| `src/scene/nedoFatBackend.ts` | 514 | 🟡 临界 | 离屏 WebGPU World/软体/锚点弹簧/ringSize=3 回读流、重建与释放；`setPhysics/getPhysics` 实时更新材料与弹簧句柄（不重建） |
| `src/scene/nedoFatSnapshot.ts` | 195 | 🟢 合规 | 提交锚点/骨骼旋转快照、骨骼坐标系位移输运、0.1m 截断与 tet 朝向修正 |
| `src/scene/nedoFatMonitor.ts` | 126 | 🟢 合规 | NaN/deviceLost/contactOverflow/maxSpeed/invertedTets 监控与节流诊断 |
| `src/scene/nedoCapability.ts` | 149 | 🟢 合规 | WebGPU 硬件适配器探测与软件适配器拒绝（缓存） |
| `src/scene/nedoLoader.ts` | 37 | 🟢 合规 | `nedo-web-sim` 动态 import 懒加载与耗时记录 |
| `src/scene/viewportPointerController.ts` | 342 | 🟢 合规 | 指针拾取、射线投射、手柄拖拽与笔刷交互控制器 |
| `src/scene/viewportHandles.ts` | 187 | 🟢 合规 | 关节、肌肉站位与截面环 3D 拖拽手柄及笔刷 gizmo 构建与同步 |
| `src/scene/viewportLayerSync.ts` | 552 | 🟡 临界 | 骨架、肌肉、外皮、筋膜、体素网格的图层按需增量重建与材质同步；外皮线框为共享动态位置的 `LineSegments`（仅四边面边线） |
| `src/scene/skinQuadWire.ts` | 52 | 🟢 合规 | 成对三角索引 → 四边面线框线段索引（跳过共享对角线，仅保留每个四边面的 4 条边；未成对三角回退三边） |
| `src/scene/armatureGeometry.ts` | 544 | 🟡 临界 | 骨架骨骼解剖 3D 网格生成（含内外侧髁、胫骨平台、髌骨、半月板与软骨帽） |
| `src/scene/osteologyBuilders.ts` | 298 | 🟢 合规 | 骨科专用辅助网格构建器（髌骨盾、关节腔软骨层） |
| `src/scene/syncArmatureRuntime.ts` | 128 | 🟢 合规 | 骨骼姿态变换矩阵写回 Three.js 骨架运行时网格 |
| `src/scene/blenderControls.ts` | 352 | 🟢 合规 | Blender 风格轨道平移/旋转/缩放相机控制器（围绕 target 轨道旋转、平移、滚轮/拖拽缩放与触控导航） |
| `src/scene/RunnerViewportControls.ts` | 334 | 🟢 合规 | 奔跑场景跟随相机控制器，平滑跟踪奔跑角色中心 |
| `src/scene/touchNavigation.ts` | 258 | 🟢 合规 | 移动端多指触控手势导航（双指缩放/平移） |
| `src/scene/viewportGizmos.ts` | 155 | 🟢 合规 | 坐标轴 gizmo、网格底座与姿态调试辅助线 |
| `src/scene/textures.ts` | 167 | 🟢 合规 | 程序化皮肤微法线贴图与阴影纹理生成器 |
| `src/scene/frameRateTracker.ts` | 117 | 🟢 合规 | 帧率、帧耗时与掉帧平滑统计器 |

### 2.5 纯领域与物理计算引擎 (`src/anatomy/`)

| 路径 | 行数 | 状态 | 职责描述 |
|---|---|---|---|
| `src/anatomy/index.ts` | 155 | 🟢 合规 | **领域公共门面**：统一向外暴露解剖构建、CPU/WASM 求解器参数、NeDO 笼耦合/调参默认值与 API |
| `src/anatomy/types.ts` | 397 | 🟢 合规 | 核心领域类型定义（关节、骨骼、肌肉、截面环、体素、求解器/NedoUiStatus/FatPhysics/NedoPhysics 设置接口） |
| `src/anatomy/fatTetCage.ts` | 550 | 🟡 临界 | NeDO 脂肪粗格四面体笼：体素归并、同骨 tet、体素三线性映射与同骨回退 |
| `src/anatomy/fatCageCoupling.ts` | 103 | 🟢 合规 | 笼锚点（主导骨骼刚体变换）与笼位移→体素/皮肤写回 |
| `src/anatomy/nedoPhysics.ts` | 64 | 🟢 合规 | NeDO 实时调参唯一来源：`DEFAULT_NEDO_PHYSICS`、`NEDO_PHYSICS_RANGES`、`normalizeNedoPhysics/resolveNedoPhysics` |
| `src/anatomy/math.ts` | 349 | 🟢 合规 | 向量/四元数数学、`evalProgressBlend` C1 平滑多段插值曲线 |
| `src/anatomy/anatomyBuilder.ts` | 259 | 🟢 合规 | 解剖装配管线：调度骨架、肌肉、外皮、体素与筋膜整体构建 |
| `src/anatomy/bindPose.ts` | 273 | 🟢 合规 | 45° 上肢 / ~19° 下肢 A-pose 规范绑定姿态变换，统一静态生成坐标系 |
| `src/anatomy/bodyWeight.ts` | 169 | 🟢 合规 | 基于骨骼/肌肉/脂肪网格几何的真实体成分重量积分计算 |
| `src/anatomy/skeleton.ts` | 423 | 🟢 合规 | 20 关节 / 19 骨骼生成，骨盆/胸廓/四肢比例尺度计算 |
| `src/anatomy/osteologySdf.ts` | 692 | 🟢 合规 | 胸廓/骨盆/肩胛/膝关节骨科 SDF 代理与胸腹空腔排空 |
| `src/anatomy/muscles.ts` | 704 | 🟡 临界 | 219 块肌肉定义、骨骼锚定、镜像对称与截面质心查找；含四肢按肌肉量分段的方向性体积补偿（100% 肌肉时贴近皮肤轮廓） |
| `src/anatomy/musclePresets.ts` | 30 | 🟢 合规 | 肌肉预设汇总入口与加载工具 |
| `src/anatomy/musclePresetsUpper.ts` | 339 | 🟢 合规 | 上半身肌肉截面预设（胸大肌、背阔肌、斜方肌、三角肌等） |
| `src/anatomy/musclePresetsLower.ts` | 349 | 🟢 合规 | 下半身肌肉截面预设（股四头肌、臀大肌、小腿三头肌等） |
| `src/anatomy/musclePresetsArm.ts` | 192 | 🟢 合规 | 手臂与前臂肌群截面预设（肱二头肌、肱三头肌等） |
| `src/anatomy/musclePresetHelpers.ts` | 73 | 🟢 合规 | 肌肉截面预设计算与比例插值辅助函数 |
| `src/anatomy/muscleGeometry.ts` | 327 | 🟢 合规 | 肌肉 3D 截面放样网格几何生成 |
| `src/anatomy/musclePhysics.ts` | 477 | 🟢 合规 | 双四元数蒙皮（DQS）、逐肌肉 activation buffer、主动膨起与骨科推斥动力学（推斥 3 帧步幅缓存） |
| `src/anatomy/muscleDeformation.ts` | 485 | 🟢 合规 | 肌肉网格顶点与法线形变（共享 8MB WASM 池 + 零分配 subarray 视图，含 JS 回退） |
| `src/anatomy/muscleSdf.ts` | 253 | 🟢 合规 | 肌肉椭圆体梯度归一化 SDF 场求值器（消除扁平肌侧向膨胀与外皮间隙尖刺） |
| `src/anatomy/muscleAxialParam.ts` | 49 | 🟢 合规 | 肌肉沿长轴方向参数化插值工具 |
| `src/anatomy/fascia.ts` | 656 | 🟡 临界 | 珠光皮下筋膜网格生成、水密流形内缩与精简自碰撞/拉伸舒缓 |
| `src/anatomy/fasciaTracts.ts` | 152 | 🟢 合规 | 筋膜束、骨筋膜室刚度场及肌肉/外皮双向钳制规则 |
| `src/anatomy/skin.ts` | 207 | 🟢 合规 | 皮肤截面控制环初始化与节点拖拽应用 |
| `src/anatomy/skinPresets.ts` | 640 | 🟡 临界 | 各体型外皮截面预设参数（11 躯干环、9 臂环含 `lowerUpperArm`/`brachioradialis`、9 腿环含 `subGlute`） |
| `src/anatomy/skinMorphTargets.ts` | 348 | 🟢 合规 | `[0%, 10%, 100%, 150%, 200%]` 多节点皮肤笼形变（center / 4 向 radii / 8 向 diagDelta + 100% 协同） |
| `src/anatomy/skinEnvelopeMounds.ts` | 289 | 🟢 合规 | 多节点胸大肌、臀部与腹壁包络隆起及褶皱参数曲线 |
| `src/anatomy/skinTorsoSlice.ts` | 209 | 🟢 合规 | 躯干单调切片表、8 向 `diagRadii` SDF 求值与泪滴形颊部隆起 SDF |
| `src/anatomy/skinEnvelope.ts` | 1290 | 🟡 临界 | 连续外皮包络、肌肉表面+体脂皮下脂肪壳（厚度不随肌肉量改变，保留肌肉轮廓与沟槽）、乳房/胸下皱襞分离、双臀/腿根防粘连、腹部下垂脂垫；全字段 SDF Surface Nets 抽取后接参考四边面流模板重拓扑（含 `debugTargetMesh` 阶段诊断输出） |
| `src/anatomy/surfaceNets.ts` | 459 | 🟢 合规 | 双线性 Surface Nets 算法，从 3D 标量场抽取平滑等值面网格并返回采样场供模板拟合复用；`fullField` 模式评估全网格真实 SDF（含边界体素） |
| `src/anatomy/skinTopologyFit.ts` | 647 | 🟡 临界 | 参考四边面流模板拟合：四态体型 RBF 混合、骨架对齐 LBS、全字段 SDF 零等值面投影（夹取在采样域内）+ 四边面边界环切向拉普拉斯再分布（排除三角化对角线，消除边线锯齿）+ 仅压缩方向静止边长弹簧（边界边 + 双对角线，目标面积比例缩放） |
| `src/anatomy/skinTopologyTemplateData.ts` | 21（生成） | 🟢 合规 | 生成资产：4 态参考模板位置/索引/骨段权重 base64（5,351 顶点 / 10,698 三角面 / 94.8% valence-4 / 5 个全四边面 Coons 网格封盖，最高 valence 5） |
| `src/anatomy/meshClosestPoint.ts` | 88 | 🟢 合规 | 均匀网格最近顶点查询（模板拟合覆盖拉取加速） |
| `src/anatomy/skinMesh.ts` | 97 | 🟢 合规 | 最终水密人体外皮网格装配与法线平滑 |
| `src/anatomy/skinMeshVertexBindings.ts` | 558 | 🟡 临界 | 5 区隔严格隔离的骨骼蒙皮权重绑定，48 轮区隔内 Laplacian 扩散 |
| `src/anatomy/skinZoneRules.ts` | 302 | 🟢 合规 | 5 个独立解剖区隔规则（躯干/双臂/双腿）、关节环带与腋下衰减 |
| `src/anatomy/skinBindingSmoothing.ts` | 198 | 🟢 合规 | 区隔内顶点权重平滑与 C0 软阈值（第 5 权重剔除）修剪 |
| `src/anatomy/skinVoxelBinding.ts` | 160 | 🟢 合规 | 皮肤网格顶点与皮下脂肪体素的双向索引绑定 |
| `src/anatomy/skinWeightInspect.ts` | 304 | 🟢 合规 | 顶点骨骼权重热力图着色计算与骨骼标签格式化 |
| `src/anatomy/skinSwingHeatmap.ts` | 646 | 🟡 临界 | 脂肪晃动实时调参解析、4 组手感预设、方向说明文档与零分配顶点热力图 LUT |
| `src/anatomy/skinSdf.ts` | 344 | 🟢 合规 | 外皮 SDF 场求值器与截面环距离场映射 |
| `src/anatomy/meshSdf.ts` | 367 | 🟢 合规 | 任意三角网格的三维带符号距离场（SDF）计算器 |
| `src/anatomy/skinStretchCoupling.ts` | 1457 | 🟡 临界 | 活跃边压缩 Gauss-Seidel PBD 真皮膜拉伸约束与 2 帧步幅皮肤-脂肪应变牵引 |
| `src/anatomy/skinDeformation.ts` | 118 | 🟢 合规 | 外皮网格顶点形变调度（前/后各 6 轮拉伸、4 轮折痕松弛、自碰撞与法线） |
| `src/anatomy/voxelizer.ts` | 479 | 🟢 合规 | 空间体素网格生成、脂肪体素采样、体素统计与球形刚度笔刷 |
| `src/anatomy/fatDistribution.ts` | 358 | 🟢 合规 | 皮下脂肪厚度场分布、粘连线定义与体型厚度系数映射 |
| `src/anatomy/softBody.ts` | 745 | 🟡 临界 | 软组织模拟主调度器、自碰撞上下文维护与渐进软膝上限后处理 |
| `src/anatomy/xpbdFatSolver.ts` | 1075 | 🟡 临界 | XPBD 软体物理求解器（24B 边/40B 四面体紧致布局、正向耦合刚度、3 轮 Jacobi） |
| `src/anatomy/softBodyTopology.ts` | 307 | 🟢 合规 | 软组织 `CUBE2` 晶格拓扑（2 中心四面体/体素立方体）与边约束构建 |
| `src/anatomy/wasmEmit.ts` | 389 | 🟢 合规 | 零依赖运行时 WebAssembly 二进制字节码发射器（LEB128、函数/内存构造） |
| `src/anatomy/simWasmKernels.ts` | 1112 | 🟡 临界 | WASM 物理模块装配与 13 个 f32 导出内核（边/四面体 Jacobi、拉伸 GS、胶囊推斥） |
| `src/anatomy/simWasmFatKernels.ts` | 575 | 🟡 临界 | WASM 脂肪融合双半步积分、渐进软膝钳制与后处理/速度回写内核 |
| `src/anatomy/simWasmMeshKernels.ts` | 884 | 🟡 临界 | WASM 网格 DQS 蒙皮（单骨快路径）、脂肪位移叠加与折痕松弛内核 |
| `src/anatomy/simWasmMuscleKernel.ts` | 324 | 🟢 合规 | WASM 肌肉批量形变与法线旋转内核（36B/顶点、刚体 3x3 预计算、Bhaskara 正弦） |
| `src/anatomy/selfCollision.ts` | 1187 | 🟡 临界 | 实时胶囊体碰撞代理（预扩展 AABB + WASM 推斥）、脂肪凹陷与臀沟上下文 |
| `src/anatomy/gluteThighContact.ts` | 232 | 🟢 合规 | 姿态驱动臀沟/大腿根内侧贴合、会阴底上托与抬腿外展开合修正（与 WGSL 等价） |
| `src/anatomy/pokeProbe.ts` | 136 | 🟢 合规 | 交互式按压探针物理模型与脂肪凹陷驱动 |
| `src/anatomy/animations/index.ts` | ~60 | 🟢 合规 | **动画模块总控与注册表**：`ANIMATION_PRESETS` 与 `evaluateAnimationPose` 分发器 |
| `src/anatomy/animations/shoulderFlex.ts` | 199 | 🟢 合规 | GIF 参考肩膀/手臂相位姿势、肌肉 activation recruitment 与轴向旋转提示（复用 `armSolver.solveCoronalFlexArm`） |
| `src/anatomy/animations/armFlex.ts` | 106 | 🟢 合规 | 手臂屈曲测试循环（`armFlex`）：双臂对称垂放 → 侧平举 → 屈肘肱二头肌收紧 → 回落 |
| `src/anatomy/animations/types.ts` | ~45 | 🟢 合规 | 动画标识 `AnimationId`、元数据 `AnimationMeta` 与骨骼缓存接口 |
| `src/anatomy/animations/mathHelpers.ts` | 529 | 🟡 临界 | 刚体矩阵、正交基底构建、脊柱/肩带及关节肢体解析辅助函数 |
| `src/anatomy/animations/armSolver.ts` | 226 | 🟢 合规 | 共用肩带（锁骨/肩胛随胸廓俯仰偏航旋转）、矢状面手臂链求解器（肩屈/外展、上臂局部肘铰链）与冠状面屈臂求解器（`solveCoronalFlexArm`） |
| `src/anatomy/animations/static.ts` | ~25 | 🟢 合规 | 静态休止姿态（`static`，标准 A-pose，无步态运动） |
| `src/anatomy/animations/run.ts` | 234 | 🟢 合规 | 奔跑周期步态动画（`run`，含腾空浮空期、高抬膝驱动、深后折叠与胸廓相对摆臂；后摆时肘伸直整臂成直线） |
| `src/anatomy/animations/walk.ts` | 156 | 🟢 合规 | 行走周期步态动画（`walk`，含双支撑过渡与直立躯干自然摆臂，复用 `armSolver.ts`） |
| `src/anatomy/animations/tripleSpinKick.ts` | ~130 | 🟢 合规 | 三段升空回旋高踢（右高踢→左回旋高踢→双腿张开回旋踢，`tripleSpinKick`） |
| `src/anatomy/animations/aerialSplitJump.ts` | ~100 | 🟢 合规 | 离地腾空 180° 一字马劈叉跳跃（`aerialSplitJump`） |
| `src/anatomy/animations/airSplitDescent.ts` | ~105 | 🟢 合规 | 空中 180° 劈叉起手并随下落逐渐并拢双腿（`airSplitDescent`） |
| `src/anatomy/runCycle.ts` | ~30 | 🟢 合规 | 向后兼容的动画模块重导出门面 |
| `src/anatomy/staticPoses.ts` | ~415 | 🟢 合规 | 9 组静态姿势评估器；手动双臂姿势驱动肩胛/锁骨节律及肢体朝向 |
| `src/anatomy/legacyFatSolver.ts` | 199 | 🟢 合规 | *历史遗留* Legacy 弹性求解器（保留用于对照页） |
| `src/anatomy/legacySoftBody.ts` | 265 | 🟢 合规 | *历史遗留* Legacy 软体模拟调度（保留用于对照页） |
| `src/anatomy/anatomy.invariants.test.ts` | 34 | 🟢 合规 | **核心物理不变量漂移测试**（`npm test` 入口，当前已按用户要求跳过体重漂移校验） |

### 2.6 工具与基准系统 (`tools/`)

| 路径 | 行数 | 状态 | 职责描述 |
|---|---|---|---|
| `tools/compare-skin-run.ts` | 947 | 🟡 临界 | 奔跑动画外皮顶点位置录制与基线偏差对比工具（`npm run compare-skin`，≤10% 判定） |
| `tools/inspect-sim.mjs` | 523 | 🟡 临界 | 细粒度 CLI 仿真与姿态检视工具（支持体型、姿态、多角度扫掠、部位聚焦、`--solver nedo`、`--nedo-status`、`--real-gpu`、单命令截图；进程内驱动 Playwright，复用 `tools/visual-inspector` 的依赖） |
| `tools/visual-inspector/capture.mjs` | 251 | 🟢 合规 | 批量多状态截图 CLI：单浏览器会话依次切换体型/图层/视图/姿态，输出 PNG 与状态 JSON（`--real-gpu` 启用硬件 GPU） |
| `tools/live-page.mjs` | 426 | 🟢 合规 | 常驻浏览器会话桥：单 Chrome 窗口 + 本地 HTTP 命令通道（`goto`/`params` 原地改参/`eval`/`shot`/`wait`/`errors`），避免反复启停浏览器 |
| `tools/skin-topology/*` | — | 🟢 合规 | 皮肤拓扑实验台（11 文件）：参考 GLB/当前网格拓扑指标（`meshTopology.mjs` 含四边形角度/对角线偏斜 quadQuality）、`meshMetrics.mjs`（任意网格 JSON 指标打印）、各向同性 remesh 原型、参考模板 warp 原型、离线线框 viewer、`fitLab.ts`（分阶段拟合缓存/实验台） |
| `tools/perf-benchmark.ts` | 683 | 🟡 临界 | CPU 阶段级性能基准（`npm run bench`），精确测量装配与每帧模拟毫秒数 |
| `tools/snapshot-body-weight.ts` | 67 | 🟢 合规 | 体成分重量基准网格生成器（生成 `body-weight-reference.json`） |
| `tools/visual-inspector/render.mjs` | 272 | 🟢 合规 | 本地无头浏览器截屏诊断套件（`SOMA_REAL_GPU=1` 使用 headed 真实 GPU） |
| `tools/blender/*` | — | 🟢 合规 | 本地 Blender 5.3 桥接与诊断脚本：`blender-rpc.mjs`（MCP addon 9877 端口直连 CLI）、`import_meshes.py`/`import_live_skin.py`（导入拟合网格 JSON）、`import_quads.py`（成对三角合并回四边面）、`focus_view.py`（相机/线框/材质色/完整 solid shading 参数/截图）、`section_view.py`（CAD 式平面剖切 + 封盖着色）、`shading_sheet.mjs`（Studio/MatCap/Flat 明暗对比接触表；内置 `check_normal+y` 法线可视化亦已记录）、`dump_depth_scene.py` + `depth_perception.py`（视口相机欧氏距离多色相假彩色深度图 + 顶部图例条） |
| `tools/visual-inspector/package.json` | 1 | 🟢 合规 | 视觉检视套件包配置 |
| `tools/visual-inspector/README.md` | 7 | 🟢 合规 | 视觉检视套件说明 |

### 2.7 文档与参考研究资料 (`docs/`, `research/`, 根目录)

| 路径 | 职责描述 |
|---|---|
| `ARCHITECTURE.md` | 系统宏观架构、分层黑盒边界、数据流向与工程规范 |
| `INDEX.md` | 本文件，代码库模块索引表、文件规模监控与任务速查表 |
| `AGENTS.md` | 编码 Agent 工作准则、规范约束与工作流规则 |
| `README.md` | 项目介绍、在线演示地址与本地开发/构建命令 |
| `docs/EDIT_GUIDE.md` | 开发者轻量任务导向编辑路由表（"我想要修改 X → 打开文件 Y"） |
| `docs/simulation-api.md` | 引擎前端公共 API 契约文档（`src/anatomy` 与 `src/scene`） |
| `docs/nedo-progress.md` | NeDO 可选脂肪笼求解器当前实现、修复记录、硬件 WebGPU 验证证据（适配器/笼/连续性/A-B/切换/降级/实时调参极值与持久化/截图路径）与已知限制 |
| `docs/verification-baseline.md` | 主编辑器/视觉诊断台截图确定性与 XPBD CPU 分阶段性能基线 |
| `docs/nedo-cut-research.md` | NeDO 切割/撕裂源码与论文调研存档（当前暂缓，不排期） |
| `docs/cut-solver-design.md` | 可切割软组织求解器设计稿存档（当前暂缓，不排期） |
| `docs/nedo-cloth-integration.md` | NeDO 布料/软体渲染与交互接入设计稿存档（当前暂缓，不排期） |
| `docs/skin-topology-plan.md` | 皮肤网格拓扑评估：参考 GLB 与当前 Surface Nets 指标、候选方案对比、原型结果与混合路线建议 |
| `lib/NeDO-Web-Sim`、`lib/nedo`、`lib/voxel_ray_traversal` | 嵌套普通 git clone 的外部调研仓库（非 submodule） |
| `research/anatomy/AGENT_WORKFLOW_GUIDE.md` | 解剖参考数据坐标系、查询脚本与高效工作流指南 |
| `research/anatomy/EXTERNAL_BODY_REFERENCES.md` | 人体测量学数据与外部标准参考 |
| `research/anatomy/README.md` | 解剖系统研发背景与 Z-Anatomy 资料整合说明 |
| `research/anatomy/z-anatomy-metrics.json` | Z-Anatomy 0% 基础体型 3D 肌肉与骨骼度量指标数据表 |
| `research/ImageReference/` | 人体肩膀、腿部、体型艺术化参考图像集 |
| `research/*.glb` | 多档位体型（0%/15%/45%/100%）三维人体参考网格（GLB） |
| `tests/fixtures/body-weight-reference.json` | 体成分质量漂移基准数据网格（供 `npm test` 校验） |

---

## 3. 文件规模与健康度监控 (File Size Status)

依据工程规范（**单文件建议 500 行以内，硬上限 1200 行**），对接近或超出上限的文件特别标注：

- 🟡 **超出软上限（建议注意职责隔离）**：
  - `src/anatomy/skinEnvelope.ts` (1279 行)
  - `src/anatomy/skinStretchCoupling.ts` (1114 行)
  - `src/anatomy/selfCollision.ts` (1101 行)
  - `src/anatomy/simWasmKernels.ts` (1069 行)
  - `tools/compare-skin-run.ts` (947 行)
  - `src/anatomy/xpbdFatSolver.ts` (945 行)
  - `src/anatomy/softBody.ts` (723 行)
  - `tools/perf-benchmark.ts` (683 行)
  - `src/anatomy/simWasmFatKernels.ts` (672 行)
  - `src/anatomy/fascia.ts` (655 行)
  - `src/anatomy/skinSwingHeatmap.ts` (646 行)
  - `src/anatomy/skinPresets.ts` (640 行)
  - `src/anatomy/skinMeshVertexBindings.ts` (557 行)
  - `src/components/ControlDockSwing.tsx` (546 行)
  - `src/hooks/useAnatomyEditorState.ts` (674 行)
  - `src/scene/nedoFatBackend.ts` (514 行)
  - `src/components/ControlDock.tsx` (504 行)
  - `src/scene/armatureGeometry.ts` (544 行)
  - `src/anatomy/muscles.ts` (704 行)
  - `src/scene/viewportLayerSync.ts` (552 行)
  - `src/anatomy/simWasmMeshKernels.ts` (511 行)
  - `src/scene/viewportFrameStep.ts` (605 行)
  - `src/anatomy/fatTetCage.ts` (550 行)
  - `tools/inspect-sim.mjs` (523 行)
- 🟢 **完全合规**：其余 75+ 个源文件均维持在 500 行以内，结构精炼。

---

## 4. 调试与自动化常用命令 (CLI Quick Reference)

```bash
# 1. 物理体成分漂移不变量测试 (唯一允许的测试)
npm test

# 2. 类型检查与语法编译
npm run lint
npm run build

# 3. CPU 性能阶段级基准分析与奔跑外皮偏差对比
npm run bench -- --presets all --solver both --frames 50
npm run compare-skin -- --compare tests/baselines/highfat_190_80.sksn

# 4. Agent / 开发者单命令精准检视 (以 90% 皮肤透明度聚焦观察胸部与举臂)
node tools/inspect-sim.mjs --pose armUpBack --arm-deg 135 --fat 1.5 --muscle 1.8 --skin-opacity 0.9 --region chestFront

# 5. 举臂 5 个关键角度全套评估截图
node tools/inspect-sim.mjs --pose armUpBack --arm-angles 0,45,90,135,180 --fat 1.8 --muscle 0.8 --name arm-sweep

# 6. NeDO 求解器状态与截图（--real-gpu 启动本机 Chrome/Edge headed 使用硬件 WebGPU）
node tools/inspect-sim.mjs --real-gpu --fat 1 --muscle 1 --solver nedo --nedo-status --name nedo-100-100

# 7. 主编辑器 URL 直接以 NeDO 运行
#    http://127.0.0.1:3000/?fat=1&muscle=1&solver=nedo

# 8. 常驻浏览器会话（后台启动一次，后续命令复用同一 Chrome，AVOID 反复启停）
node tools/live-page.mjs __serve --url "http://127.0.0.1:3210/?fat=1&muscle=1&solver=nedo"   # 作为后台命令运行
node tools/live-page.mjs params bodyFat=0,muscleMass=0   # 原地切换体型，不刷新页面
node tools/live-page.mjs shot .playwright-cli/live-page/shot.png --hide-ui
node tools/live-page.mjs eval "() => window.__somaEditor.getState().nedo"
```
