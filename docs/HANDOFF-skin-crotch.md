# 临时交接说明：皮肤拓扑修复 / 胯部（crotch）几何

> 临时文件。工作完成后删除（上一个临时交接文件已在 e6b3760 中删除）。
> 编写时间：2026-12-18 15:50 (GMT+8)。编写原因：会话触发速率限制，工作暂停。

## 1. 任务背景

- 项目：Tissue Sim（`D:/Project/tissue-sim-demo`）。
- 问题：运行时生成的皮肤网格拓扑质量差（大量狭长三角形、极点），参考是 Daz Genesis 8 “The Brute 8”（全四边面，16,384 顶点），见 `research/body-reference/`。
- 阶段一（已完成并提交）：SDF 全字段 + 四边面流模板拟合。
- 阶段二（进行中，**代码未提交**）：胯部几何——参考模型裆部有一个“向下的三角形过渡区域”，Tissue Sim 原本缺失，导致腿部看起来不自然。

## 2. 已完成并提交的保存点（main 分支，按时间顺序）

| commit | 内容 |
| --- | --- |
| 3e9e0d1 | full-field SDF 目标网格；切向松弛 + 静止边长弹簧 |
| 40fcfde | 真实边界 SDF、生产默认值、诊断输出 |
| 99d5dc5 | 皮肤模板：Coons 全四边面封盖，替代 44/28/18 价三角扇 |
| e6b3760 | 文档：指标、工具索引；删除上一份临时交接文件 |
| 3947fb7 | App 线框只画四边面边线（LineSegments），不画三角对角线 |

注：3947fb7 之后 HEAD 上的 `44a8cc3`、`b213cd9`、`658be80`（merge `nedo-feel`）是并行会话的提交，与本任务无关，不要改动。

阶段一指标（旧 → 新）：

| 指标 | 体型 | 旧 | 新 |
| --- | --- | --- | --- |
| 最小角 < 15° 的三角占比 | 0/0 | 3.3% | 0.0% |
| 最小角 < 15° 的三角占比 | 1/1 | 6.5% | 0.2% |
| 最小角 < 15° 的三角占比 | 2/2 | 23.2% | 4.8% |
| p95 二面角 | 2/2 | 86.0° | 35.5° |
| 最长边 (mm) | 2/2 | 255 | 99 |

## 3. 当前未提交的改动（胯部 gusset）

- 文件：`src/anatomy/skinEnvelope.ts`（`git status` 显示 ` M`）。
- 内容：在 perineum 胶囊 smoothMin 之后加入“泪滴形”SDF 平滑并集（`evalTeardropCheekSDF`），形成裆部向下三角过渡。
- 当前生效参数为 **gusset2** 版本：
  ```ts
  gussetRz = 0.060 + fatG * 0.030;
  gussetCy  = hipY - 0.120 - Math.min(fatExtra, 2.0) * 0.002;
  gussetCz  = -0.018 + fatG * 0.012;
  ```
  （Rx/Ry 同一代码块内；gusset3 曾尝试减小高 fat 体型下的深度，效果更差，已回退。）
- fitLab 已用 tag `g2` 对以下体型全部重建并拟合：0,0；0.1,0.1；0.5,0.5；1,1；0,1；1,0；0.5,1.5；1.5,0.5；1.5,1.5；2,2。
- Blender 特写结论：1/1 胯部已形成向下三角过渡，与参考一致；2/2 前侧略鼓，可接受。
- 对比图：`.playwright-cli/blender/compare_quad_wire.html`（阶段一前后对比）；胯部特写 `g2_new_1_1*.png`、`g2_new_2_2*.png`、`crotch_ref_*.png`。

## 4. 下一步（按顺序）

1. App 端截图验证（上次因 429 未执行）。Vite 应已在 :3000 后台运行，未运行则先启动：
   ```bash
   node tools/inspect-sim.mjs --fat 1 --muscle 1 --animation static --region pelvisFront --name gusset_app_11_wire --wireframe --hide-ui
   node tools/inspect-sim.mjs --fat 2 --muscle 2 --animation static --region pelvisFront --name gusset_app_22_wire --wireframe --hide-ui
   node tools/inspect-sim.mjs --fat 0 --muscle 0 --animation static --region pelvisFront --name gusset_app_00_wire --wireframe --hide-ui
   ```
2. `npm run lint`。
3. 提交：`git commit -am "skin envelope: crotch gusset teardrop SDF for downward triangle transition"`。
4. 更新 `docs/skin-topology-plan.md`、`ARCHITECTURE.md`、`INDEX.md`（胯部部分），然后删除本文件并提交。
5. 向用户汇报（简体中文），附前后并排对比图与指标。

## 5. 工具与环境备忘

- Blender：`D:\IDE\Blender\Blender\blender-5.3.1-windows-x64\blender-launcher.exe`（5.3.1）。
- Blender MCP：addon 端口 **9877**（不是默认的 9876），protocol 22；配置在 `C:/Users/fatty/.workbuddy/mcp.json`。
- 命令行桥：`node tools/blender/blender-rpc.mjs ping|info|exec|shot`；脚本 `import_meshes.py`、`import_quads.py`、`focus_view.py`（读 `view_params.json`）。
- Blender GUI 当前打开 `research/body-reference/body-reference-work.blend`，含未保存的临时物体——**不要 Ctrl+S**。参考对象的 Subsurf 已关闭视口显示；参考骨架 `lThighBend`/`rThighBend` 曾被旋转 18° 用于观察。
- fitLab：`tools/skin-topology/fitLab.ts`（缓存 target/field/joints；`--fit` JSON 覆盖、`--rebuild`、`--tag`、`--nosave`）。
- 胯部分析脚本：`.playwright-cli/blender/crotch_slices.mjs`、`crotch_dense.mjs`、`crotch_quality.mjs`、`crotch_pts.mjs`。
- 工作区里有两个与本任务无关的未跟踪项，不要动：`Blender模型生成问题咨询.miora`、`research/SystemUI-Takeover/`。

## 6. 已知未解决问题

- 2/2 体型：参考模型本身在乳头、肚脐、腹股沟处有密集环，拟合结果腋窝处仍歪斜。
- 依赖旧 5,160 顶点模板的基线尚未重新录制。

## 7. 用户偏好

- 回复一律使用**简体中文**。
- 希望看到前后并排对比图和可验证指标。
- 不建分支、不建 PR，直接在 `main` 上提交；不要修改 `AGENTS.md`；不写测试。
- 每个阶段用本地 git commit 作保存点。
