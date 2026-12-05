# 人體模型研究索引

本資料夾保存人體幾何、表面解剖、人體測量與骨骼形狀模型的研究筆記。來源連結與 DOI 集中記錄，方便 agent 查閱及追溯。

研究基準日期：2026-12-03。

## 外部人體形態與肌肉參考

- **優先閱讀**：[外部人體形態與肌肉參考資料](./EXTERNAL_BODY_REFERENCES.md)。內容包含 Z-Anatomy 互動式 3D atlas 的實際使用方式。
- 本專案聚焦皮膚、皮下脂肪、肌肉、筋膜／結締組織與骨骼；不需要內臟資料。
- Agent 在修改人體幾何或肌肉系統前，必須先閱讀該文件並記錄實際檢查過的參考結構。
- **用途限制**：Z-Anatomy 只用於最低脂肪量／最低肌肉量設定；不得用來外推較大型或高脂肪／高肌肉量體型。大型體型必須有獨立且匹配的研究資料支持。

## 已下載的本地參考資產與離線工具

- `3d-anatomy/public/models/*.glb` + `public/draco/` + `public/data/*.json`：預先匯出的 7 個 Z-Anatomy 系統 GLB 與詞彙資料（約 19 MB），無需執行 `3d-anatomy` 的 `npm build` 或網頁即可直接讀取。
- `z-anatomy-metrics.json`：預先提取之骨骼、肌肉、關節精確 3D 邊界、質心、體積與 16 向水平橫截面切片（純 JSON，免 Draco 解碼即可用 Python 或任何工具讀取）。
- `tools/inspect-anatomy.mjs`：零依賴 Node.js CLI，直接解碼 `.glb` 計算幾何指標、切片並輸出多視角 PNG（無需瀏覽器或 `npm install`）。
- `tools/query_anatomy.py`：零依賴 Python 3 標準庫 CLI，供無 Node 或無網路環境查詢 `z-anatomy-metrics.json` 與繪製橫截面。
- `assets/z-anatomy/Z-Anatomy.zip`：82.71 MiB，Blender Application Template ZIP（供 Blender 開啟）。
- `assets/ASSET_MANIFEST.md` 與 `assets/SHA256SUMS.txt`：檔案來源、授權、用途及 SHA-256 校驗值。
- 本地 Z-Anatomy 資產僅用於最低脂肪量／最低肌肉量設定的參考。

## 對目前 procedural 人體模型最有用的參考

### 1. SMPL — 可學習的人體形狀與姿勢模型

- 論文：Matthew Loper et al., *SMPL: A Skinned Multi-Person Linear Model*, ACM Transactions on Graphics 34(6), 2015.
- DOI：<https://doi.org/10.1145/2816795.2818013>
- 論文：<https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf>
- 專案網站與下載條件：<https://smpl.is.tue.mpg.de/>
- 核心方法：一致拓撲的 rest template、identity-dependent shape blend shapes、pose-dependent corrective blend shapes、vertex-to-joint regressor 與 skinning weights；研究也比較 linear blend skinning 和 dual-quaternion skinning，並加入動態軟組織形變。
- 對本專案的用處：把「體型參數只改幾個截面半徑」升級為區域化 shape deformation；讓骨骼關節位置、肌肉體積與外層皮膚一起協調變化。SMPL 模型檔案需依其網站註冊並遵守對應使用條款；本 repo 只保存論文與方法筆記，不鏡像模型檔。

### 2. ANSUR II — 可公開使用的人體測量資料

- 官方資料入口：<https://www.openlab.psu.edu/datasets/ansur2/>
- 美國陸軍資料說明：<https://ph.health.mil/topics/workplacehealth/ergo/Pages/Anthropometric-Database.aspx>
- 方法與摘要報告：Gordon et al., *2012 Anthropometric Survey of U.S. Army Personnel: Methods and Summary Statistics*, NATICK/TR-15/007 (2015)。入口頁提供資料及 444 頁摘要報告。
- 規模：4,082 名男性、1,986 名女性，共 6,068 名成人；直接測量 93 項人體尺寸。
- 重要限制：樣本是美國軍事人員，不代表一般平民；不應把軍事族群的平均值當作通用人體比例。官方說明指出參與者的全身、足部及頭部 3D 掃描不公開，以保護隱私；可使用的是已公開的人體測量表格。
- 對本專案的用處：建立身高、胸圍、腰圍、臀圍、肩寬、肢段長度與厚度的統計範圍；不要直接將單一百分位轉成全身比例，也不要混淆官方測量與自我申報欄位。資料單位與欄位含義必須依 Measurer's Handbook / Summary Report 解讀。

### 3. CAESAR — 大型全身掃描資料庫

- UMTRI / HumanShape 專案資訊：<https://www.humanshape.org/CAESAR/>
- University of Michigan 入口：<https://biosciweb.umtri.umich.edu/CAESAR/>
- 資料涵蓋美國、荷蘭、義大利 4,000 多名受試者，包含三種姿勢的全身掃描、標準人體測量及人口統計資料。
- 重要限制：CAESAR 是 SAE International 註冊商標，SAE 持有資料智慧財產權；UMTRI 的資料使用依 SAE 授權。來源也提醒原始樣本並非直接代表美國平民總體，做族群推估時需要適當加權。
- 對本專案的用處：作為不同身形的真實表面分布參考，尤其是腹部、胸廓、腰臀轉換及不同體型下的軟組織輪廓。沒有取得授權前不下載、不提交掃描或重建網格。

### 4. UCSC BodyModels — 已配準的對應人體網格

- 資料頁：<https://graphics.soe.ucsc.edu/data/BodyModels/>
- 頁面說明約 1,500 個男女已註冊對應網格，每個網格 12,500 頂點、25,000 面，資料衍生自 CAESAR。頁面明確寫明不得商業使用，且原始掃描、體重、身高等資訊未提供；下載需取得帳號。
- 對本專案的用處：作為一致 vertex correspondence、拓撲密度和形狀空間的學術參考。沒有必要把該資料下載或放入 repo；未確認授權前不直接使用。

### 5. OpenSkeleton — 對應骨骼形狀資料集

- Zenodo record：<https://zenodo.org/records/23592083>
- DOI：<https://doi.org/10.5281/zenodo.23592083>
- 2026-10-23 發布，102 個 CT 受試者（51 女性、51 男性），涵蓋 182 個對應骨骼結構，資料約 3.6 GB，提供 MATLAB 結構與範例程式。
- 授權狀態：目前記錄頁未顯示明確的 license 條款；在取得資料前必須進一步確認原始影像來源及再分發／衍生作品權利。此處僅作研究索引，不把資料下載進 repo。
- 對本專案的用處：未來評估骨盆、股骨、肩胛、鎖骨、肋骨與肢段比例時可作為候選參考，但需要先確認授權與資料處理限制。

## 對目前幾何工作的直接結論

1. Skin cage 的控制站密度與最終 subdivision 密度是兩個不同問題。增加 Catmull-Clark 細分只增加平滑後的頂點，不會讓少數原始截面自動獲得新的可編輯形狀自由度。
2. 躯幹應以解剖區域配置軸向控制站：骨盆／腹股溝、下腹、腰部、下肋廓、胸部、腋窩／肩帶、斜方肌及頸部，不能只做等距圓柱環。
3. 每個橫截面應保留 16 方位的基本解剖分區，但後續要以真實參考評估是否需要在肩胛、胸大肌、腹直肌、背闊肌和髂嵴周圍增加非均勻的周向解析度。
4. 皮膚、肌肉與骨骼的尺度必須共用一致的地標／關節座標系。體脂主要改變皮下厚度與表面輪廓；肌肉量主要改變特定肌群體積及其外層覆蓋；骨骼比例則不能被脂肪或肌肉參數任意推移。
5. 每次拓撲修改都必須通過 watertight / Euler characteristic / degenerate triangle 測試，再透過 Visual Inspector 看 cage 和表面網格。軟體 GPU 的畫面檢查不能替代真實裝置效能測試。

## 待查問題

- 用 ANSUR II 的公開測量建立胸、腰、臀、肩寬、肢段長度的統計基準，並明確處理軍事樣本偏差。
- 查證可合法商用、具有 point correspondence 的人體掃描或 parametric body model。
- 研究肩峰、鎖骨、胸骨、肋弓、髂嵴、髂前上棘、大轉子等地標如何約束表面 cage。
- 評估不同體脂與肌肉量需要的局部拓撲密度，而不是單純把所有部位均勻加密。
