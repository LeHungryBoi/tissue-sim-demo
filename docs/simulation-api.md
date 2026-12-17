# 前端调用接口文档（引擎公共 API）

本项目为纯客户端 Vite 应用，无 HTTP 后端。**所有 UI 组件、Hooks 与页面只需从两个公共门面导入**，无需查看内部子模块源码：

- **解剖与软组织引擎门面**：`src/anatomy`（`src/anatomy/index.ts`）
- **Three.js 视口引擎门面**：`src/scene`（`src/scene/index.ts`）

---

## 一、解剖与物理引擎接口（`import { ... } from '../anatomy'`）

### 1. 解剖模型生成与快照装配
- `buildProportionalAnatomy(bodyFat: number, muscleMass: number, skeletonScale: number, fatRounding = 0.85)`
  返回对齐比例的 `{ joints, bones, muscles, skinBranches }`。`0.10, 0.10, 1.0` 为基准成年体态；`bodyFat`/`muscleMass` 范围 `0..2`，`skeletonScale` 范围 `0.75..1.35`，`fatRounding` 范围 `0..1`（控制皮下脂肪对肌肉棱线的圆润覆盖程度）。
- `buildAnatomySnapshot(input: AnatomyBuildInput): AnatomySnapshot`
  一次生成体素、外皮与筋膜鞘：
  - `input`: `{ skinBranches, muscles, joints, bones, bodyFat, muscleMass, fatRounding?, voxelPitch?, stiffnessMemory?, skinOptions? }`
  - `output`: `{ voxels, voxelStats, effectivePitch, unifiedSkin, unifiedFascia, bodyWeight }`（其中 `bodyWeight` 包含 `boneMassKg`、`muscleMassKg`、`fatMassKg`、`totalBodyWeightKg` 及对应立方米体积，分别按 `BONE_DENSITY_KG_M3 = 1850`、`MUSCLE_DENSITY_KG_M3 = 1060`、`FAT_DENSITY_KG_M3 = 916` 独立计算）。
- `calculateBodyWeightFromGeometry(params): BodyWeightBreakdown`
  基于肌肉三维网格、脂肪体素体积与骨科代理几何体积，使用三类组织独立密度估算体成分重量。
- `buildUnifiedHumanSkinMesh(skinBranches, muscles, joints, bones, voxels, options?: UnifiedSkinBuildOptions)`
  当只需要重建特定分辨率/平滑度的外皮（如对照页）时单独调用。
- `computeEffectiveVoxelPitch(basePitch, bodyFat, muscleMass): number`
  根据高体型额外体积自适应调整体素步长（`basePitch..0.030m`）。
- `createDefaultSkinBranches(bodyFat?, muscleMass?, skeletonScale?)`
  创建默认皮肤截面环集合（常用于获取默认索引）。

### 2. 不可变控制点编辑与画笔修改
- `updateMuscleStationRadius(muscles, muscleId, stationIdx, nodeIdx, value, mirrorX): MuscleDef[]`
- `updateSkinRingRadius(branches, branchId, ringIdx, nodeIdx, value, mirrorX): SkinBranch[]`（支持主 4 向及 8 向对角 `diagRadii`）
- `resetSingleMusclePair(muscles, muscleId, muscleMass, bodyFat, skeletonScale, mirrorX): MuscleDef[]`
- `applyMuscleNodeEdit(...)` / `applySkinNodeEdit(...)`：将 3D 拖拽世界坐标写回控制点并处理 X 轴镜像。
- `paintVoxelsWithSphereBrush(voxels, point, normal, brush, stiffnessMemory): number[]`
  用球形画笔修改受影响脂肪体素刚度，返回被修改的体素索引数组。
- `stiffnessToRgb(stiffness): [number, number, number]` / `computeVoxelStats(voxels, buildMs): VoxelStats`

### 3. 蒙皮权重检视
- `getVertexInspectInfo(unifiedSkin, vertexIdx, bones, selectedBoneIdx): VertexInspectInfo`
- `computeInspectVertexColors(unifiedSkin, mode: SkinInspectMode, selectedBoneIdx): Float32Array`
- `findClosestVertexInTriangle(hitPos: Vec3, positions: Float32Array, tri: [number, number, number]): number`
- `formatBoneLabel(boneId: string): string`

### 4. 求解器默认参数与运行时缓冲控制
- 常量：`DEFAULT_FAT_PHYSICS`（XPBD 默认 `{ softness: 1.4, damping: 0.9, coupling: 0.80 }`）、`DEFAULT_LEGACY_FAT_PHYSICS`（Legacy 默认 `{ bulge }`）。
- 缓冲重置与 CPU 求解器：`resetFatSimBuffers(sim)`、`resetMuscleSimBuffers(sim)`、`createSelfCollisionContext()`、`updateSelfCollisionContext(...)`、`createLegacyFatSimBuffers(voxels)`。脂肪、肌肉、皮膚與筋膜的物理計算和網格形變統一在 CPU/WASM 路徑執行；GPU 僅用於 Three.js WebGL 渲染。
- 数学工具：`clamp(value, min, max)`（底层比例插值另由引擎内部 `evalProgressBlend` 分段曲线支持）。
- 动画系统与静态极值姿势检查：`ANIMATION_PRESETS`、`getAnimationMeta(animationId)`、`evaluateAnimationPose(cache, animationId, phase, active)`（支持 `static`、`run`、`walk`、`tripleSpinKick`、`aerialSplitJump`、`airSplitDescent`）及 `evaluateStaticPose(cache, settings)` / `STATIC_POSE_PRESETS`。`manualArms` 姿势可通过 `armRaiseLDeg` / `armRaiseRDeg`（0°垂放、90°水平、180°过顶）、`armForwardLDeg` / `armForwardRDeg`（负值后伸、正值前伸）及 `elbowFlexLDeg` / `elbowFlexRDeg` 独立控制左右手臂。
- 领域类型：完整类型均从 `../anatomy` 导出（含 `EditMode`、`AnimationId`、`AnimationMeta`、`StaticPoseId`、`StaticPoseSettings`、`BodyWeightBreakdown`、`LayerVisibility`、`RunSettings`、`FatPhysicsSettings`、`PokeSettings`、`BrushSettings`、`CameraPreset`、`SkinInspectMode`、`MuscleDef`、`SkinBranch`、`UnifiedSkinMeshData`、`FasciaMeshData`、`FatVoxel`、`VoxelStats`、`SelfCollisionContext` 等）。

### 5. NeDO 软体（可选 WebGPU 求解器，P1 核心）
- `buildTetCage(voxels, options): TetCage`：P1-2 双层壳四面体化，保证每个保留体素至少属于一个四面体（`unreferenced = 0`），ghost 顶点追加在锚点之后（`vertexVoxel = -1`）。离线校验：`bun tools/validate-tet-cage.ts`。
- `planAnchorSpawn(voxels, options): AnchorSpawn` / `verifyAnchorSpawn(spawn)`：P1-1 锚点集合与 `remap`，`keep` 严格升序、与 `remap` 互逆。
- `buildNedoSoftCage(voxels, options?): NedoSoftCage`：串起 P1-1（剔除孤立体素）+ P1-2（补壳层/ghost），并按刚度阈值选钉扎；默认体型刚度均匀时按最深层补到 10% 锚点（`stats.pinFallback`）。
- `createNedoSoftLayer({ backend, sim, voxels, cage?, material?, maxDisplacementM? }): NedoSoftLayer`：创建 NeDO 软体，持有 `pins`、`pinTargets`、`anchorAtSubmit`、`readbackPositions`（全部预分配）。
- `syncNedoPins(layer, sim)`：在锚点阶段之后调用，把 `sim.voxelWorldPos` 同步为钉扎目标并快照整笼锚点。
- `writeNedoVoxelDisp(layer, sim, positions?)`：消费 1 帧延迟的 NeDO 位置，写回 `voxelDisp` / `skinDisp`（叠加 `muscleOffset`）/ `voxelWorldPos`，单帧位移按 `maxDisplacementM`（默认 80 mm）截断；无新快照时返回 `false`。
- `disposeNedoSoftLayer(layer)`。
- 平台窄接口：`NedoBackend`、`NedoSoftBodyHandle`、`NedoSoftBodyDescriptor`、`NedoSoftMaterial`、`NedoBodyDiagnostics`（领域侧不出现 GPU 类型）。

---

## 二、Three.js 视口场景接口（`import { ... } from '../scene'`）

供 React 视口包装器（`Viewport3D` / `RunnerViewport3D`）驱动三维渲染与物理主循环：

- `createAnatomyViewportScene({ variant: 'editor' | 'runner', container, initialProps, isSoftwareGl, requestRender, onContextLost, onContextRestored })`
  返回 `{ runtime, dispose }`；初始化渲染器、灯光、舞台（底座或奔跑地面网格）、材质（含关节透明软骨材质 `cartilageMat`）、gizmo、骨科骨架（含股骨髁、胫骨平台、髌骨、半月板与软骨）、初始模拟与相机控制器。
- `createFrameStepScratch()` 与 `stepAnatomyViewportFrame({ sr, getProps, isDisposed, interactivePoke, dt, isSoftwareGl, scratch })`
  单帧执行奔跑轨迹、步态姿态或 `poseCheck` 静态极值姿势（支持组织稳定步进），统一通过 CPU/WASM 执行肌肉动力学、真皮膜耦合、软体求解、自碰撞及外皮/筋膜/肌肉网格形变，再就地更新 Three.js 可见网格缓冲；GPU 只负责 WebGL 绘制。
- `attachViewportPointerController(runtime, callbacks)`
  绑定射线拾取、画笔喷涂、控制手柄拖拽与移动端触控点击检视，返回清理函数。
- 图层与手柄同步：
  - `syncVisibilityAndInspectForRuntime(sr, props)`
  - `syncArmatureRuntime(sr, joints, bones, poseActive, castShadow)`
  - `rebuildMuscleMeshesForRuntime(sr, props)`、`rebuildSkinMeshForRuntime(sr, props)`、`rebuildFasciaMeshForRuntime(sr, props)`、`rebuildSkinCageLinesForRuntime(sr, props)`、`rebuildFatVoxelsForRuntime(sr, props)`
  - `rebuildHandleMeshesForRuntime(sr, props)`、`updateBrushGizmoForRuntime(sr, mode, brush, hit)`
- NeDO（可选 WebGPU 求解器）能力与懒加载：
  - `probeNedoCapability(): Promise<NedoCapability>`：只请求 `GPUAdapter`，不创建设备；返回 `{ supported, reason?, adapter?, features, f16, limits, probedAtMs }`，`reason` 取 `no-navigator-gpu` / `no-adapter` / `probe-failed`。
  - `getCachedNedoCapability()` / `clearNedoCapabilityCache()`：读取或清空同一份探测缓存。
  - `loadNedoCore()` / `loadNedoWeights(kind?: 'fp32' | 'fp16')` / `loadNedoWeightsModule()`：动态 `import()`，NeDO 主包不会进入首屏 chunk；`getNedoLoadTimings()` 返回首次加载耗时。
  - `createNedoViewportBridge({ fixedDt, maxSubsteps, solverIterations, preload }): Promise<NedoViewportBridge>`：离屏世界 + 软体句柄；`addSoftBody` / `advance` / `diagnostics` 实现领域 `NedoBackend`，另暴露 `createMs`、`backend`、`precision`、`lastEncodeMs`、`onTrip`（`nan` / `device-lost` / `contact-overflow`）与 `dispose()`。
  - 软体句柄的 `scheduleReadback()` / `consumePositions(out)` 组成 **1 帧延迟** 回读环（`ringSize = 2`，in-flight 时不再排队），供 `writeNedoVoxelDisp` 使用。
  - `NedoBudgetGuard`：`reportFrame(ms)` / `reportDiagnostics({ nanDetected, maxSpeed })` / `reportTrip(kind, detail)` / `consumeTrip()` / `snapshot()` / `reset()`；连续超预算（默认 6 ms × 8 帧）、NaN、最大速度（默认 8 m/s）、设备丢失与接触溢出均只产出一次降级原因，不改 `fatSolver` 选择。

---

## 三、页面 URL 与全局测试桥接口

- **视觉诊断页（`visual.html` / `useVisualTestBridge.ts`）**：
  - URL 参数：`fat`、`muscle`、`fatRounding`、`skeletonScale`/`skelScale`、`view`（`skin`/`cage`/`muscles`/`anatomy`/`fascia`/`skeleton`/`combined`）、`camera`、`region`（含 `chestFront`、`kneeLeft` 等 15 组区域镜头）、`target`、`radius`、`polar`、`azimuth`、`pose`、`phase`、`frame`、`opacity`、`fatOpacity`、`fatVoxels`、`grey`、`wireframe`、`quality`、`relief`、`smoothing`、`bump`。
  - 全局 API：`window.__somaVisual = { setParams, setCamera, setCameraView, setRegionView, setFrame, listMuscles, getStats }`（`getStats()` 额外返回 `solver: 'xpbd'` 与 `nedo` 能力状态，该页始终运行 XPBD）。
- **主编辑器（`index.html` / `useEditorTestBridge.ts`）**：
  - URL 参数：`fat`、`muscle`、`fatRounding`、`skeletonScale`/`skelScale`、`fatOpacity`、`skinOpacity`、`mode`（含 `poseCheck`）、`animation`（`static`/`run`/`walk`/`tripleSpinKick`/`aerialSplitJump`/`airSplitDescent`）、`speed`、`pose`（`armUpBack`/`legsDown`/`armSweep`/`strideLeft`/`strideRight`/`armReachBack`/`legLiftAbduct`/`customPhase`）、`armDeg`（`0..180`）、`phase`、`camera`、`region`、`target`、`radius`、`polar`、`azimuth`、`hide`（逗号分隔隐藏图层）、`running`、`grey`、`wireframe`、`solver`（`xpbd`/`legacy`/`nedo`，缺省时读取 localStorage `soma.fatSolver`，再缺省为 `xpbd`）。
  - 全局 API：`window.__somaEditor = { setParams, selectSkinRing, updateSkinRadius, rebuild, getState }`（`getState()` 返回含 `bodyWeight`、`staticPose`、`runSettings`、图层显隐、分支统计、`solver` 与 `nedo: NedoUiStatus` 在内的实时快照）。
- **求解器选择语义**：`fatSolver` 为用户显式选择并持久化；NeDO 在无 WebGPU 时禁用并展示原因；运行期失败只把 `nedo.mode` 降为 `shadow`/`off` 并提示，不改写用户选择；切换求解器会重置脂肪物理历史。
- **CLI 视觉检查工具（`tools/inspect-sim.mjs`）**：
  - 单条命令支持 `--mode`、`--animation`、`--speed`、`--phases p1,p2,...`、`--pose`、`--arm-deg`、`--arm-angles 0,45,90,135,180`、`--fat`、`--muscle`、`--skin-opacity`、`--fat-opacity`、`--hide`/`--show`、`--region` 或 `--target/--radius/--polar/--azimuth`、`--solver xpbd|legacy|nedo`、`--nedo-status`（输出 `{ solver, nedo }` 状态 JSON，`nedo` 冷启动最多等待 15 s），自动输出截图与完整状态 JSON。
