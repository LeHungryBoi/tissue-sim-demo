# 解剖參考使用指南與工作流優化建議 (Agent Workflow Guide)

供後續工程協作者（Agent）快速利用解剖參考與高效開發、調試的經驗總結。

---

## 1. 如何高效利用解剖參考 (`research/anatomy/`)

### 核心原則與座標系
- **0% 基準定位**：Z-Anatomy 僅對應最低設定（0% 脂肪、0% 肌肉），不可外推至中高體型；中高體型依賴 `src/anatomy/skin.ts` 與 `muscles.ts` 的藝術化比例放大。
- **座標系與截斷**：
  - 長度單位為公尺（meters），`+Y` 向上，`+Z` 向前（前側 Anterior），`+X` 為左側（Left），`-X` 為右側（Right）。
  - 模型具備三處截斷：頸部 C4（`y ≈ 1.508m`）、雙腕（`y ≈ 0.848m`）、雙踝（`y ≈ 0.086m`），無頭部、手掌、腳掌。
  - 關鍵高度對照：髂嵴 `y ≈ 0.985m`、股骨大轉子/髖關節 `y ≈ 0.868m`、膝關節 `y ≈ 0.468m`、胸骨下端/劍突 `y ≈ 1.245m`。

### 查詢工具選擇（避免卡死）
- **優先使用純 JSON / Python**：
  - `research/anatomy/z-anatomy-metrics.json` 包含所有 3D 骨骼與肌肉的包圍盒、質心、體積與切片半徑；結構欄位鍵名為 `id`（非 `name`）與 `center`（非 `centroid`），`torsoSlicesX17cm` 使用 `xMin/xMax/zMin/zMax`。
  - `query_anatomy.py` 可用子命令為 `search`、`info`、`slices --y <float>`、`plot-slice`（無 `summary` 與 `--heights`）：
    ```bash
    python3 research/anatomy/tools/query_anatomy.py search "fibularis" --system muscular
    python3 research/anatomy/tools/query_anatomy.py info "deltoid.l" "Clavicle.l" --system skeletal,muscular
    python3 research/anatomy/tools/query_anatomy.py slices --y 1.25
    ```
- **慎用全系統渲染命令**：
  - `node research/anatomy/tools/inspect-anatomy.mjs render` 在無 GPU 容器中跑整套 muscular 系統會耗時數分鐘且佔滿 CPU。
  - 若需渲染，**務必限制部件**（例如 `--parts "pectoralis major.l" --views front,side`），不要跑全系統。

### 肌肉模板參數化規則 (`src/anatomy/musclePresets.ts`)
- 每塊肌肉由 3~4 個 Station 定義：
  - `center`: `[x, y, z]` 質心位置。
  - `frontRef`: `[0, 0, 1]`。
  - `radii`: `[r_front, r_back, r_left, r_right]` 4 向橢圓截面半徑。
- 跨關節肌肉必須顯式指定 `distalBoneId`（如二頭肌 `boneId: 'b_upperArmL', distalBoneId: 'b_forearmL'`），且**站點順序硬性規定**：`stations[0]` 必須錨定於 `boneId` 側，`stations[last]` 必須錨定於 `distalBoneId` 側，避免彎折時反向扭轉與拉伸比失真。

---

## 2. 工作流優化建議 (Workflow Optimizations)

### A. 善用輕量級測試頁面（比主頁面快 10 倍）
- **`visual.html`**：
  - 專門用於檢查網格、材質、筋膜與骨肌對齊，支援 URL 直接傳參與 `window.__somaVisual.setParams(...)` 單頁批次切換（無需重載瀏覽器）：
    - `visual.html?fat=0&muscle=0&view=combined&opacity=0.5`（50% 半透明皮膚檢視骨-肌-筋膜-皮全層對齊）
    - `visual.html?fat=0&muscle=0&view=muscles` 或 `&opacity=0`（隱藏皮膚檢視骨骼與肌肉）
    - `visual.html?fat=1&muscle=1&view=combined&opacity=0.5&fatVoxels=1&pose=1&phase=1.2`（關節彎曲姿態 + 脂肪體素檢視）
  - 避免每次微調都做全套截圖；先完成邏輯批次修改並通過單元測試，再用單次 `playwright-cli run-code` 批次切換體型組合。

### B. 主編輯器自動化橋接 (`window.__somaEditor`)
- 測試高體型或特定圖層時，直接在 `playwright-cli eval` 調用測試橋：
  ```js
  window.__somaEditor?.setParams({ bodyFat: 2.0, muscleMass: 2.0, running: true });
  window.__somaEditor?.rebuild();
  ```
- 配合最新加入的 `latestParamsRef` 防抖保護，多次連續傳參不會導致狀態被舊閉包覆蓋。

### C. 執行順序：單元測試 → 構建檢查 → 瀏覽器視覺
1. **單元測試優先**（約 35 秒）：
   ```bash
   npm test   # tsx --test src/anatomy/anatomy.invariants.test.ts
   ```
   僅包含物理不變量：體重漂移基準（`tests/fixtures/body-weight-reference.json`）、脂肪/肌肉獨立性、大腿與腋下間隙、剛體變換下脂肪無位移。不要新增測試檔。
2. **構建與型別檢查**：
   ```bash
   npm run lint  # tsc --noEmit
   ```
3. **瀏覽器自動化（`playwright-cli`）**：
   - 務必在命令開頭加入 `trap 'playwright-cli close' EXIT`，防止孤立 Chromium 進程佔用內存。
   - 因容器禁用 HMR（`DISABLE_HMR=true`），若修改了前端代碼，確認 Dev Server 正常響應最新代碼後再截圖。
