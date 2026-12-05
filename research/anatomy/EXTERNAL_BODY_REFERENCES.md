# 外部人體形態與肌肉參考資料

本文件只涵蓋人體外部形態、骨骼、肌肉、筋膜／結締組織、皮下脂肪與皮膚表面。不研究或建模內臟、消化、呼吸、泌尿、生殖或其他內部器官系統。

目標是為 procedural body generator 提供可靠解剖參考，而不是把第三方人體模型直接變成本專案的基礎網格。

## 本專案的體型適用範圍（硬性限制）

Z-Anatomy 只用於本專案**最低脂肪量／最低肌肉量設定**的解剖形狀參考：幫助判斷低脂肪、低肌肉量狀態下，骨骼地標、肌肉位置／輪廓，以及皮下脂肪層如何構成外部表面。

- 不得用 Z-Anatomy 定義中等或高脂肪量、高肌肉量、肥胖或其他較大型體型。
- 不得把 Z-Anatomy 模型整體放大、加粗或按比例膨脹，當作較大型體型的依據。
- 較大型體型必須另找符合該體型的資料、測量或掃描；不能從這個參考猜測或外推。
- 該模型本身不代表生理學上的最低體脂或最低肌肉量。它只作為專案最低設定的結構參考，不能把來源人物的體型標記成真正的極限值。
- 若某個結構在最低設定下仍不適用，應記錄缺少證據，不要自行把它外推到更大體型。

## 優先順序

1. **Z-Anatomy：主要逐肌肉 3D 解剖參考。** 理解命名肌肉的形狀、層次、走向、起止點與相鄰關係。

---

## 本地參考資產與直接讀取工具（免編譯／離線可用）

本專案已將預先匯出的 Z-Anatomy Draco GLB 與離線讀取工具納入 repo，**不需執行 `npm ci`、`npm run build`、Vite 網頁、Blender 或聯網**：

- `research/anatomy/3d-anatomy/public/models/*.glb`：預先匯出的 7 個系統 GLB（`skeletal.glb`、`muscular.glb`、`joints.glb` 等，座標為公尺、Y 向上、`+X`=左、`+Z`=前）。
- `research/anatomy/3d-anatomy/public/draco/`：內附 `draco_wasm_wrapper.js` 與 `draco_decoder.wasm`，可直接在純 Node.js 解碼。
- `research/anatomy/z-anatomy-metrics.json`：預先提取之純 JSON 指標（所有骨骼、肌肉、關節的包圍盒、質心、體積、三角數與 16 向水平切片，約 448 KB；純 Python/任何語言免解碼即可讀取）。
- `research/anatomy/tools/inspect-anatomy.mjs`：零依賴 Node.js CLI（僅用 Node 內建模組 + 本地 Draco WASM），可直接搜尋、測量、切橫截面與渲染多視角陰影 PNG。
- `research/anatomy/tools/query_anatomy.py`：零依賴 Python 3 標準庫工具（讀 `z-anatomy-metrics.json`），供無 Node 或受限環境（如 ChatGPT sandbox）直接查詢指標與繪製 16 向橫截面圖。
- `assets/z-anatomy/Z-Anatomy.zip`：完整 Blender Application Template（給人類設計師在 Blender 使用，非 agent 必備）。

### Agent 直接讀取與視覺檢查流程

#### 方式 A：Node.js 直接解碼 `.glb` 與渲染多視角 PNG（零依賴，首選）

```bash
# 1. 搜尋結構名稱（Z-Anatomy 以細分部位命名，如 "Acromial part of deltoid muscle.l"）
node research/anatomy/tools/inspect-anatomy.mjs search deltoid --system muscular

# 2. 查詢精確 3D 邊界、質心、體積與切片（支援簡寫如 deltoid.l、排除 fascia/bursa）
node research/anatomy/tools/inspect-anatomy.mjs info "deltoid.l" "Clavicle.l" "Scapula.l" --exclude fascia,bursa --slices 5

# 3. 取得指定高度的 16 向水平橫截面（--x-range 可排除垂於體側的手臂）
node research/anatomy/tools/inspect-anatomy.mjs slice --system skeletal,muscular --y 0.935,1.065,1.245,1.35 --x-range -0.17,0.17

# 4. 軟體光柵化輸出多視角 PNG（Front/Side/Back/Top），不需瀏覽器或 WebGL
node research/anatomy/tools/inspect-anatomy.mjs render --parts "deltoid.l,pectoralis major.l,trapezius.l,Clavicle.l,Scapula.l,Humerus.l" --exclude fascia,bursa --bg-system skeletal --views front,side,back,top --out /tmp/z-shoulder.png
```

#### 方式 B：純 Python 3 讀取預提取 JSON（無 Node / 無 `npm build` 環境適用）

```bash
python3 research/anatomy/tools/query_anatomy.py search deltoid --system muscular
python3 research/anatomy/tools/query_anatomy.py info deltoid.l Clavicle.l --system skeletal,muscular
python3 research/anatomy/tools/query_anatomy.py slices --y 1.245
python3 research/anatomy/tools/query_anatomy.py plot-slice --y 1.245 --out /tmp/z-slice.png
```

- 也可直接讀取 `research/anatomy/z-anatomy-metrics.json` 與 `research/anatomy/3d-anatomy/public/data/{systems,lexicon,definitions}.json`。
- 觀察後仍須把結論轉成文字筆記與獨立幾何規則，不得複製 Z-Anatomy 頂點、面、UV、貼圖或程式碼到 `src/` 或 `public/`。
- 記錄實際查閱的結構名稱、視角／切片高度與觀察結果；不得假裝檢查過未實際查詢或渲染的結構。

## 1. Z-Anatomy — 主要肌肉與骨骼參考

- 互動式 3D atlas：<https://lluisv.itch.io/z-anatomy>
- 專案網站：<https://www.z-anatomy.com/>
- 模型資料與授權：<https://github.com/Z-Anatomy/Models-of-human-anatomy>
- 授權全文：<https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/master/License.txt>
- 模型資料庫主體為 **CC BY-SA 4.0**；`3d-anatomy` 內含之 Wikipedia 定義與少數部件含非商業條款（**CC BY-NC-SA 4.0**）。實際使用或再分發前須核對其來源與授權。

### 人類本地 Blender 安裝方式（選用）

若人類要在 Blender 開啟完整原始檔：選擇 **File → Install Application Template**，選取 `research/anatomy/assets/z-anatomy/Z-Anatomy.zip`（保持 ZIP 原樣勿先解壓），再選 **File → New → Z-Anatomy**。

### 優先檢查的區域

- **肩帶與肩部**：鎖骨、肩胛骨、肩峰、肩胛岡、肱骨頭；三角肌、斜方肌、胸大肌、胸小肌、前鋸肌、背闊肌、岡上肌、岡下肌、小圓肌、大圓肌。重點是肩胛骨如何覆蓋胸廓、三角肌如何包覆肩關節，以及腋窩和上臂的連續過渡。
- **胸廓與背部**：胸大肌、前鋸肌、腹直肌、腹外斜肌／腹內斜肌、腹橫肌、背闊肌、斜方肌、豎脊肌。觀察胸廓曲面、肋弓、胸腹交界與背部肌群層次。
- **骨盆與臀部**：髂嵴、髂前上棘、髂後上棘、薦骨、大轉子；臀大肌、臀中肌、臀小肌、髂腰肌及大腿近端肌群。臀部外形不能只用單一球狀體積代表。
- **上肢**：肱二頭肌、肱三頭肌、肱肌，以及前臂屈肌／伸肌群；觀察肌腹、肌腱化區域與肘部輪廓轉換。
- **下肢**：股四頭肌各肌頭、腿後肌群、內收肌群、腓腸肌、比目魚肌與脛前肌；觀察大腿體積分布及膝、踝附近的肌腱過渡。

### 本專案的使用邊界

Z-Anatomy 只作為**最低脂肪量／最低肌肉量設定**的外部解剖參考。用於觀察低脂肪、低肌肉量狀態下的骨骼地標、肌肉位置與輪廓，以及皮下脂肪層和外部表面的關係。

- 採 clean-room 參考方式：只記錄一般解剖觀察和自行制定的幾何規則。
- 不把 Z-Anatomy 的 Blender 檔、mesh、texture、模型轉檔或程式碼複製到 src、public 或其他應用資產目錄。
- 若未來要再分發任何 Z-Anatomy 模型資料，必須先處理來源歸屬、每個部件的授權，以及 CC BY-SA 對衍生模型的要求；不可把它當作無條件公有領域資產。

---

## 2. 統一研究紀錄格式

每次 agent 真的檢查一個參考來源時，記錄：

- 來源名稱、官方 URL、資料版本與存取日期。
- 身體區域與實際查看的骨骼／肌肉／組織名稱。
- 外形、肌肉腹方向、深淺層次、起止點／附著地標及鄰接關係。
- 哪些是來源直接提供的事實，哪些是 agent 的幾何推論。
- 對應到本專案哪個 cage、SDF、muscle volume、skin envelope 或 deformation rule。
- 對應到本專案的工程用途與幾何決策。

不要把單一男性或女性參考模型當作所有人體的標準比例。先確認解剖結構，再以獨立體型參數處理身高、骨架比例、肌肉量、皮下脂肪和表面輪廓。
