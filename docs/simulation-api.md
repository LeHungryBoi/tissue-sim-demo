# 前端调用接口文档（引擎公共 API）

本项目为纯客户端 Vite 应用，无 HTTP 后端。**所有 UI 组件、Hooks 与页面只需从两个公共门面导入**，无需查看内部子模块源码：

- **解剖与软组织引擎门面**：`src/anatomy`（`src/anatomy/index.ts`）
- **Three.js 视口引擎门面**：`src/scene`（`src/scene/index.ts`）

默认软体求解路径是 CPU/WASM XPBD；`nedo` 是可选 WebGPU 脂肪笼求解器（按需动态 `import('nedo-web-sim')`，失败或软件适配器时自动回退 XPBD）。Three.js WebGL 仍负责全部渲染。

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
- 常量：`DEFAULT_FAT_PHYSICS`（XPBD 默认 `{ softness: 1.4, damping: 0.9, coupling: 0.80 }`）、`DEFAULT_LEGACY_FAT_PHYSICS`（Legacy 默认 `{ bulge }`）、`DEFAULT_NEDO_PHYSICS`（NeDO 默认 `{ stiffnessKPa: 20, dampingRate: 0.45, poissonRatio: 0.44, tetherOmega: 36, tetherZeta: 0.18, maxDisplacementM: 0.10 }`）、`NEDO_PHYSICS_RANGES`（每字段 `{ min, max, step }`：`stiffnessKPa 5–30`、`dampingRate 0–2`、`poissonRatio 0.20–0.46`、`tetherOmega 10–90`、`tetherZeta 0–0.40`、`maxDisplacementM 0.02–0.15`）、`computeNedoBodyTetherScale(meanDepthT)`（体型级倍率：薄脂 0/0 ×3.3，100/100 ×1.03，200/200 ×1.56）、`computeNedoTetherOmega(baseOmega, meanDepthT, localDepthT)`（逐笼顶点有效 ω：浅层脂肪 tNorm<0.24 收紧至 ×3.2，深层脂肪按 XPBD 顺应性权重的反平方根放松至 ×0.39，上限 190 rad/s，使胸/臀摆动大于四肢）、`computeNedoLocalDispCap(maxDisp, localDepthT)`（逐顶点回读限幅比例 `clamp(0.11+0.85·tNorm, 0.12, 1)`，对应 XPBD 的局部 `rawCap = 6mm + 0.78·muscleDist`）。辅助函数 `normalizeNedoPhysics(value?)` / `resolveNedoPhysics(value?)` 将部分或持久化输入按范围截断并回退默认值。NeDO 调参独立于 XPBD `fatPhysics`，持久化在 `localStorage['soma.nedoPhysics']`。
- 缓冲重置与 CPU 求解器：`resetFatSimBuffers(sim)`、`resetMuscleSimBuffers(sim)`、`syncFatVoxelStiffness(sim, voxels)`、`computeFatAnchorStage(...)`（Bone→Muscle→Fat 共享锚点阶段，XPBD 与 NeDO 共用）、`createSelfCollisionContext()`、`updateSelfCollisionContext(...)`、`createLegacyFatSimBuffers(voxels)`。脂肪、肌肉、皮膚與筋膜的物理計算和網格形變默认在 CPU/WASM 路径执行；`nedo` 模式仅把脂肪笼的积分/约束交给离屏 WebGPU，皮肤/筋膜/肌肉/自碰撞形变与渲染仍在 CPU/WebGL。
- 数学工具：`clamp(value, min, max)`（底层比例插值另由引擎内部 `evalProgressBlend` 分段曲线支持）。
- 动画系统与静态极值姿势检查：`ANIMATION_PRESETS`、`getAnimationMeta(animationId)`、`evaluateAnimationPose(cache, animationId, phase, active)`（支持 `static`、`run`、`walk`、`shoulderFlex`、`armFlex`、`armRaise`、`tripleSpinKick`、`aerialSplitJump`、`airSplitDescent`）；`armFlex` 为双臂对称测试循环（垂放 → 侧平举 → 屈肘肱二头肌收紧 → 回落），阶段角度可由 `evaluateArmFlexAngles(phase)` 查询；`armRaise` 为 T-pose → 双臂垂放 → 约 170° 过顶 → 回落循环，角度可由 `evaluateArmRaiseAngles(phase)` 查询及 `evaluateStaticPose(cache, settings)` / `STATIC_POSE_PRESETS`。`manualArms` 姿势可通过 `armRaiseLDeg` / `armRaiseRDeg`（0°垂放、90°水平、180°过顶）、`armForwardLDeg` / `armForwardRDeg`（负值后伸、正值前伸）及 `elbowFlexLDeg` / `elbowFlexRDeg` 独立控制左右手臂。
- 领域类型：完整类型均从 `../anatomy` 导出（含 `EditMode`、`AnimationId`、`AnimationMeta`、`StaticPoseId`、`StaticPoseSettings`、`BodyWeightBreakdown`、`LayerVisibility`、`RunSettings`、`FatPhysicsSettings`、`NedoPhysicsSettings`、`PokeSettings`、`BrushSettings`、`CameraPreset`、`SkinInspectMode`、`MuscleDef`、`SkinBranch`、`UnifiedSkinMeshData`、`FasciaMeshData`、`FatVoxel`、`VoxelStats`、`SelfCollisionContext`、`FatSolverMode = 'xpbd' | 'legacy' | 'nedo'`、`NedoUiStatus` 等）。

### 5. NeDO 脂肪四面体笼耦合（纯数据，无 GPU 依赖）
- `buildFatTetCage(voxels, bones, options): FatTetCage`
  - `options`: `{ pitch, stride?, pinFraction?, pinMask? }`；默认 `stride = voxels.length > 4200 ? 2 : 1`，`pinFraction = 0`（所有笼顶点由锚点弹簧牵引）。
  - 将脂肪体素归并到粗格点，逐格贪心四面体化；**四面体只连接同一主导骨骼的格点**，因此骨骼运动对每个 tet 都是刚体运动、不会折叠或翻转。自动剔除未被任何 tet 引用的格点（NeDO 拒绝零质量顶点），输出 `positions / tetrahedra / tetVolumes / vertexVolumes / cageRepBone / voxelCageIndices / voxelCageWeights / pinVertices / stats`。体素→笼的 8 角三线性权重按体素归一化；无笼角可用的体素对同骨骼最近笼顶点回退。`FAT_CAGE_INVALID_INDEX = 0xffffffff`、`FAT_CAGE_DEFAULT_STRIDE`、`FAT_CAGE_DEFAULT_PIN_FRACTION` 一并导出。
- `computeFatCageAnchors(cage, boneSkinMatrices, out): Float32Array`
  按每个笼顶点的主导骨骼刚体变换其 bind 格子位置，得到当前姿势的世界锚点（仅依赖骨架，不依赖软组织/肌肉状态）。
- `applyFatCageDisplacement(cage, cageDisp, sim): number`
  将笼顶点相对位移三线性混合到每个脂肪体素，写入 `voxelDisp`、`skinDisp = voxelDisp + muscleOffset`、`voxelWorldPos = anchorWorldPos + voxelDisp`，返回最大体素位移（m）。

---

## 二、Three.js 视口场景接口（`import { ... } from '../scene'`）

供 React 视口包装器（`Viewport3D` / `RunnerViewport3D`）驱动三维渲染与物理主循环：

- `createAnatomyViewportScene({ variant: 'editor' | 'runner', container, initialProps, isSoftwareGl, requestRender, onContextLost, onContextRestored })`
  返回 `{ runtime, dispose }`；初始化渲染器、灯光、舞台（底座或奔跑地面网格）、材质（含关节透明软骨材质 `cartilageMat`）、gizmo、骨科骨架（含股骨髁、胫骨平台、髌骨、半月板与软骨）、初始模拟与相机控制器。
- `createFrameStepScratch()` 与 `stepAnatomyViewportFrame({ sr, getProps, isDisposed, interactivePoke, dt, isSoftwareGl, scratch })`
  单帧执行奔跑轨迹、步态姿态或 `poseCheck` 静态极值姿势（支持组织稳定步进），统一通过 CPU/WASM 执行肌肉动力学、真皮膜耦合、软体求解、自碰撞及外皮/筋膜/肌肉网格形变，再就地更新 Three.js 可见网格缓冲；当 `isNedoSoftStepActive(props)` 时脂肪分支改为调用 `stepNedoSoftStage`（CPU 肌肉/自碰撞/肤色形变不变）。GPU 仍由 WebGL 绘制；只有 NeDO 脂肪笼使用独立离屏 WebGPU 设备。
- `attachViewportPointerController(runtime, callbacks)`
  绑定射线拾取、画笔喷涂、控制手柄拖拽与移动端触控点击检视，返回清理函数。
- 图层与手柄同步：
  - `syncVisibilityAndInspectForRuntime(sr, props)`
  - `syncArmatureRuntime(sr, joints, bones, poseActive, castShadow)`
  - `rebuildMuscleMeshesForRuntime(sr, props)`、`rebuildSkinMeshForRuntime(sr, props)`、`rebuildFasciaMeshForRuntime(sr, props)`、`rebuildSkinCageLinesForRuntime(sr, props)`、`rebuildFatVoxelsForRuntime(sr, props)`
  - `rebuildHandleMeshesForRuntime(sr, props)`、`updateBrushGizmoForRuntime(sr, mode, brush, hit)`

### NeDO 可选 WebGPU 求解器（按需懒加载）
- 能力探测（不创建设备、不加载主包）：
  - `probeNedoCapability(): Promise<NedoCapability>`：请求 `GPUAdapter`，返回 `{ supported, reason?, adapterLabel, vendor, architecture, device, description, isSoftwareAdapter, shaderF16, maxStorageBuffersPerShaderStage, maxComputeWorkgroupStorageSize, maxBufferSize, probedAtMs }`。SwiftShader / llvmpipe / fallback 软件适配器会被判为 `supported: false, reason: 'software-adapter'`；其余原因：`no-navigator-gpu` / `no-adapter` / `probe-failed`。
  - `getCachedNedoCapability()` / `clearNedoCapabilityCache()` / `describeNedoUnsupportedReason(reason)`。
  - `loadNedoCore()` / `getNedoLoadTimings()`：动态 `import('nedo-web-sim')`（内嵌权重 chunk 随之按需加载，不进入首屏 chunk）。
- 后端（`nedoFatBackend.ts` / `nedoFatSnapshot.ts` / `nedoFatMonitor.ts`）：
  - `createNedoFatBackend(core, options?): Promise<NedoFatBackend>`：请求硬件适配器与 `GPUDevice`，创建 `precision: 'auto'`（有 `shader-f16` 用 f16，否则 fp32）的离屏 `World`（零重力、固定步长 1/180、最多 3 子步、4 次迭代、仅预热 `tet` 管线、关闭软体自接触）。物理参数默认值来自 `DEFAULT_NEDO_PHYSICS`；`options` 中的 `youngModulus/dampingRate/poissonRatio/springOmega/springZeta/maxDisplacementM` 作为显式覆盖并保持锁定（供 DEV `__nedoOverrides` 使用），不被后续 `setPhysics` 改写。
  - `backend.configureBody(cage, initialAnchors)`：用当前姿势锚点作为 rest/initial 位置创建唯一软体体（`renderExport: false`）；若极端姿势下建体失败，回退为 bind 笼 rest 位置。材质与锚点弹簧使用 `this.physics` 的当前值（而不是构造时旧值）：`youngModulus = stiffnessKPa × 1000`、`poissonRatio`、`dampingRate`；未钉扎顶点弹簧 `stiffness = m·ω²`, `damping = 2ζmω`, `maxForce = m·accelLimit`（`ω = computeNedoTetherOmega(tetherOmega, cage.meanDepthT, cage.vertexDepthT[c])`，100/100 有效 ω≈15–127 rad/s（浅层四肢≈70–127、深层胸臀≈15–40），0/0≈104–190，200/200≈23–190；`ζ` 默认 0.18，`accelLimit = 1200 m/s²`），并创建 `ringSize = 3` 非阻塞回读流。再次调用会 `removeBody` 旧体并重建（不重建 World/Device）。
  - `backend.setPhysics(settings: NedoPhysicsSettings)` / `backend.getPhysics()`：实时更新材料与锚点弹簧，不重建 World/SoftBody。`stiffnessKPa/poissonRatio/dampingRate` 变化时调用 `body.setMaterial(patch)`（NeDO 在下一步重传材质缓冲）；`tetherOmega` 变化时先 `recomputeVertexOmega(cage)` 逐顶点重算有效 ω，`tetherOmega/tetherZeta` 变化时按 `cage.vertexVolumes[c] × density` 重算每个 `SpringHandle` 的 `setStiffness/setDamping/setMaxForce`；`maxDisplacementM` 在下一次回读截断时读取。值未变化时为 no-op；未建体时仅保存，后续 `configureBody` 生效。`backend.getInfo()` 额外返回生效中的 `physics` 副本与 `tetherOmegaRange`（当前笼逐顶点 ω 的 min/max/mean）。
  - `backend.step(cageAnchors, frameDt, boneSkinMatrices?)`：先消费在途回读（`NedoFatSnapshot.applyReadback`，`disp = R_cur · R_submitᵀ · (p_readback - anchor_submit)`，逐顶点按 `computeNedoLocalDispCap(physics.maxDisplacementM, cage.vertexDepthT[c])` 截断（`maxDisplacementM` 是最厚脂肪的限幅，薄脂按比例更小）；提交时快照锚点与骨骼旋转，把一帧以上延迟的回读旋转输运到当前骨骼坐标系），再把当前锚点推给 pins/springs，`world.advance(frameDt)`，必要时调度下一次回读并快照提交姿态；返回 `{ substeps, appliedReadback, maxCageDispM, cpuMs, reinitialized }`。任意时刻最多一个在途回读，不会重复应用或丢帧。
  - `NedoFatMonitor`：监听 `nanDetected` / `deviceLost` / `contactOverflow` / `device.lost`，节流调用 `world.readDiagnostics()`，超过 `maxSpeedLimit`（默认 60 m/s）或 `invertedTetLimit`（默认 `max(16, 1.5% × tets)`）或 NaN 时一次性触发 `onTrip`；`getDiagnostics()` 返回 `{ nanDetected, invertedTetCount, maxSpeed, activeVtPairs, activeEePairs }`。
  - `backend.dispose()`：销毁回读流、移除软体、释放 World 与 GPUDevice。
- 视口桥（`viewportNedoStep.ts`）：
  - `stepNedoSoftStage({ sr, pose, props, dt, running })`：每帧先以 `resolveNedoPhysics(props.nedoPhysics)` 调用 `backend.setPhysics`（无变化即 no-op）→ 共享 `computeFatAnchorStage` → 检测 voxel/pose/simGeneration 变化并重建笼/体 → `backend.step` → `applyFatCageDisplacement`。笼/体仅在体素集、支配骨骼、simGeneration 或模拟历史重置（`!sim.hasPrevFrame`，如动画/姿势重置）时重建，重建时使用当前 `physics`。返回体素最大位移（m）。静止姿势在首次回读落地且位移收敛后停止请求渲染（`tissueSettling` 不因常规在途回读常驻）；暂停/手动 scrub 在 NeDO 下仍会等到首帧回读与笼稳定；`props.nedoPhysics` 变化时 `useViewportSyncEffects` 会唤醒已收敛的静态姿态一帧以应用新参数。
  - `isNedoSoftStepActive(props)`：仅当 `fatSolver === 'nedo'`、能力 `supported`、backend 存活且未 trip 时才接管脂肪求解；否则帧循环自动走 XPBD（包括 `starting` / `fallback`）。
  - `releaseNedoSoftLayer(sr)`：清空视口层引用（backend 生命周期由 `useNedoRuntime` 管理）。
- 运行时生命周期（`useNedoRuntime.ts`）：`NedoUiStatus.mode` 为 `'off' | 'starting' | 'active' | 'fallback'`；`status` 还包含 `supported / reason / adapterLabel / precision / createMs / avgFrameMs / lastStepMs / substeps / readbackReady / maxDispM / cageVertices / cageTets / pinnedVertices / nanDetected / invertedTetCount / maxSpeed / lastError`。求解器选择持久化在 `localStorage['soma.fatSolver']`；NeDO 调参状态由 `useAnatomyEditorState` 持有并持久化在 `localStorage['soma.nedoPhysics']`；trip/创建失败只把状态置为 `fallback` 并释放 backend，不改写用户选择，UI 提供 Retry NeDO / Switch to XPBD。
- 开发期调试（`import.meta.env.DEV`）：
  - `window.__nedoOverrides`：在创建 backend 前设置可覆盖后端参数（如 `{ stride, pinFraction, maxSpeedLimit, springOmega, diagnosticsIntervalMs }`），用于调参与安全触发 trip。其中 `springOmega/springZeta/youngModulus` 等物理字段会锁定对应实时调参项，UI 滑杆不会覆盖它们。
  - `window.__nedoDebug = { cage, anchors, disp, maxCageDisp, maxVoxelDisp, skinPos, skinDisp, backend, phase }`；`window.__nedoDebugLog`（每帧 `{ t, phase, substeps, applied, maxAnchorStep, maxDisp, maxVoxDisp, maxDispDelta, nonFiniteDisp, rebuildCause, tripped, pending }`，保留最近 1200 条）；`window.__nedoStats`（帧数、回读应用次数与间隔）。
  - `window.__fatDebugLog`（XPBD/Legacy/NeDO 通用每帧 `{ t, solver, maxDisp, phase, simDt }`，便于 A/B 对比）。
- **NeDO 模式当前边界**：脂肪笼使用可实时调节的 Neo-Hookean 材料与锚点弹簧（`NedoPhysicsSettings`：`stiffnessKPa 5–30`、`dampingRate 0–2`、`poissonRatio 0.20–0.46`、`tetherOmega 10–90 rad/s`（tNorm≈0.2 基准值，逐顶点深度自适应 ω≈4–190 rad/s）、`tetherZeta 0–0.40`、`maxDisplacementM 0.02–0.15 m`（最厚脂肪限幅，薄脂按深度取 0.12–1 倍局部限幅）；密度、`strainDamping`、`springAccelLimit`、`fixedDt` 仍为内部固定标定值）；XPBD `fatPhysics` 晃动参数、`jiggleScale`、`activePoke`、皮肤→脂肪应变牵引（`computeSkinToFatCoupling`）与脂肪体素的自碰撞/肌肉壁接触仅在 XPBD/Legacy 路径生效；皮肤折痕/臀沟贴合与胶囊体自碰撞仍由 CPU `deformSkinMesh` 执行。

---

## 三、页面 URL 与全局测试桥接口

- **视觉诊断页（`visual.html` / `useVisualTestBridge.ts`）**：
  - URL 参数：`fat`、`muscle`、`fatRounding`、`skeletonScale`/`skelScale`、`view`（`skin`/`cage`/`muscles`/`anatomy`/`fascia`/`skeleton`/`combined`）、`camera`、`region`（含 `chestFront`、`kneeLeft` 等 15 组区域镜头）、`target`、`radius`、`polar`、`azimuth`、`pose`、`phase`、`frame`、`opacity`、`fatOpacity`、`fatVoxels`、`grey`、`wireframe`、`quality`、`relief`、`smoothing`、`bump`。
  - 全局 API：`window.__somaVisual = { setParams, setCamera, setCameraView, setRegionView, setFrame, listMuscles, getStats }`（`getStats()` 额外返回 `solver: 'xpbd'` 与 NeDO 硬件能力状态 `nedo`，该页始终运行 XPBD）。
- **主编辑器（`index.html` / `useEditorTestBridge.ts`）**：
  - URL 参数：`fat`、`muscle`、`fatRounding`、`skeletonScale`/`skelScale`、`fatOpacity`、`skinOpacity`、`mode`（含 `poseCheck`）、`animation`（`static`/`run`/`walk`/`tripleSpinKick`/`aerialSplitJump`/`airSplitDescent`）、`speed`、`pose`（`armUpBack`/`legsDown`/`armSweep`/`strideLeft`/`strideRight`/`armReachBack`/`legLiftAbduct`/`customPhase`）、`armDeg`（`0..180`）、`armRaiseL`/`armRaiseR`/`armForwardL`/`armForwardR`/`elbowFlexL`/`elbowFlexR`、`phase`、`camera`、`region`、`target`、`radius`、`polar`、`azimuth`、`hide`（逗号分隔隐藏图层）、`running`、`grey`、`wireframe`、`solver`（`xpbd`/`legacy`/`nedo`，缺省时读取 localStorage `soma.fatSolver`，再缺省为 `xpbd`）。
  - 全局 API：`window.__somaEditor = { setParams, setCameraView, setRegionView, selectSkinRing, updateSkinRadius, rebuild, getState }`。`setParams({ solver: 'nedo', nedoPhysics: { stiffnessKPa: 26, ... }, ... })` 可运行时切换求解器并实时调整 NeDO 参数（自动截断到安全范围）；`getState()` 返回 `bodyWeight`、`staticPose`、`runSettings`、图层显隐、分支统计、`solver`、`nedoPhysics: NedoPhysicsSettings` 与完整的 `nedo: NedoUiStatus`。
  - 示例：`/?fat=1&muscle=1&solver=nedo`（100/100 体型 + NeDO，运行周期默认开启）；`/?fat=0&muscle=0&solver=nedo`；`/?fat=2&muscle=2&solver=nedo`。
- **CLI 视觉检查工具（`tools/inspect-sim.mjs`）**：
  - 单条命令支持 `--mode`、`--animation`、`--speed`、`--phases p1,p2,...`、`--pose`、`--arm-deg`、`--arm-angles 0,45,90,135,180`、`--fat`、`--muscle`、`--skin-opacity`、`--fat-opacity`、`--hide`/`--show`、`--region` 或 `--target/--radius/--polar/--azimuth`、`--solver xpbd|legacy|nedo`、`--nedo-status`（输出 `{ solver, nedo }` 状态 JSON；`--solver nedo` 时最多等待 20s 冷启动到 `active` 或 `fallback`），自动输出截图与完整状态 JSON。
  - 在进程内直接驱动 Playwright（复用 `tools/visual-inspector` 的 `playwright` 依赖，无需 PATH 中的 `playwright-cli`）；默认无头 SwiftShader WebGL，加 `--real-gpu`（或 `SOMA_REAL_GPU=1`）启动本机 Chrome/Edge headed 以启用硬件 WebGPU 验证 NeDO。
