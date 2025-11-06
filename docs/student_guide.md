# YOLO 多目標追蹤學生指南

此指南協助初學者快速理解專案架構、主要模組與實際執行流程。所有說明以台灣常用的 IT 術語撰寫，方便老師課堂示範與學生自學。

---

## 1. 專案概念速覽

- **偵測 (Detection)**：使用 Ultralytics YOLOv8 取得每個影格的人體候選框。
- **追蹤 (Tracking-by-Detection)**：透過 IOU + 匈牙利演算法配對偵測框，配合 Kalman 濾波器管理軌跡生命週期。
- **評估 (Evaluation)**：對照 MOT17 標準標註計算 MOTA、MOTP、IDF1 等多項指標。
- **工具 (Utilities)**：提供檔案讀寫、影片處理、可視化等輔助功能。

---

## 2. 檔案與資料夾結構

```
├── configs/                # YAML 組態
│   └── default_config.yaml
├── data/
│   ├── raw/                # 原始資料 (例：MOT17)
│   ├── processed/          # 預留資料前處理輸出
│   └── results/            # 追蹤與評估輸出
├── docs/                   # 文件
│   └── student_guide.md    # 本指南
├── models/                 # YOLO 權重
├── src/
│   ├── detection/          # 偵測模組
│   ├── tracking/           # 追蹤模組
│   ├── evaluation/         # 評估模組
│   └── utils/              # 公用工具
├── tests/                  # 單元測試
├── main.py                 # CLI 入口
└── pyproject.toml / uv.lock# 相依套件（使用 uv）
```

---

## 3. 模組解說

### 3.1 偵測模組 (`src/detection/`)
- `detector.py`：封裝 Ultralytics YOLO，負責載入權重與執行推論。
- `models.py`：`DetectionResult` 資料結構（外框座標、信心值、類別資訊）。

### 3.2 追蹤模組 (`src/tracking/`)
- `tracker.py`：`MultiObjectTracker` 管理軌跡列表、配對流程與生命週期。
- `algorithms.py`：
  - `IoUAssociation`：計算成本矩陣 (1-IOU) 並用匈牙利演算法配對。
  - `KalmanFilter`：追蹤骨架，方便學生延伸加入實際預測/更新。
- `models.py`：`Track` 資料結構（狀態、歷史軌跡、命中統計）。
- `factory.py`：依 `tracking.implementation` 設定建立追蹤器，可輕鬆改用自訂類別。

### 3.3 評估模組 (`src/evaluation/`)
- `evaluator.py`：讀取標註與預測結果，整合 motmetrics 計算指標。
- `metrics.py`：包裝 motmetrics 的 `MOTAccumulator`，回傳常用統計。
- `mot_dataset.py`：讀取 MOT17 序列資訊與標註檔（`gt.txt`）。

### 3.4 公用工具 (`src/utils/`)
- `video.py`：影片讀寫、小型封裝 OpenCV `VideoCapture`/`VideoWriter`。
- `visualization.py`：在影像上標示偵測框、追蹤軌跡與統計資訊。
- `io.py`：支援 MOT/JSON/CSV 三種結果輸出格式。
- 評分細節（motmetrics 與 TrackEval）請見 `docs/metrics_guide.md`。
- 若要自行撰寫或整合追蹤器，詳見 `docs/tracker_playbook.md`。

---

## 4. 組態與執行流程

### 4.1 `configs/default_config.yaml` 主要欄位
- `detection`: YOLO 權重路徑、信心門檻、推論裝置。
- `tracking`: 軌跡遺失上限 (`max_age`)、成功建立所需命中 (`min_hits`)、IOU 閾值。
- `evaluation`: MOT17 根目錄、資料切分、評估序列清單、IOU 閾值。
- `video`: 是否輸出影片、儲存路徑、顯示與否等。
- `output`: 結果儲存資料夾、格式、是否儲存 metrics。
- `visualization`: 是否顯示偵測框/軌跡、線條粗細、FPS 標籤等。

### 4.2 指令流程
1. **環境初始化**：`uv python install 3.12` → `uv sync --all-extras`
2. **下載權重**：`models/yolov8n.pt`
3. **執行追蹤**：`uv run python main.py --track ...`
4. **執行評估**：`uv run python main.py --evaluate ...`
5. **檢視輸出**：
   - 影片：`data/results/*.mp4`
   - MOT txt：`data/results/*.txt`
   - 指標：`data/results/metrics.json`

### 4.3 切換追蹤器
`tracking.implementation` 預設為 `builtin`（即 `MultiObjectTracker`）。若想快速示範其他策略，可指定：

**選項 1: SimpleTracker（基礎範例）**
```yaml
tracking:
  implementation: "src.tracking.simple_tracker.SimpleTracker"
  custom_args:
    min_confidence: 0.5
```

**選項 2: SORT（經典追蹤演算法）**
```yaml
tracking:
  implementation: "src.tracking.sort_tracker.SORTTracker"
  custom_args:
    max_age: 1
    min_hits: 3
    iou_threshold: 0.3
```

**選項 3: ByteTrack（現代 SOTA 演算法）**
```yaml
tracking:
  implementation: "src.tracking.bytetrack_adapter.ByteTrackAdapter"
  custom_args:
    track_high_thresh: 0.5
    track_low_thresh: 0.1
    new_track_thresh: 0.6
```

或直接使用對應的組態檔：
- `configs/sort_config.yaml` - SORT 追蹤器
- `configs/bytetrack_config.yaml` - ByteTrack 追蹤器

這些實作提供了從簡單到複雜的範例，方便學生觀察不同演算法帶來的指標差異。若要使用自訂類別，請提供完整的 Python 模組路徑，並在 `custom_args` 傳入初始化參數。

---

## 5. 技術堆疊說明

| 元件 | 用途 | 備註 |
|------|------|------|
| Python 3.12 (uv) | 虛擬環境與套件管理 | 使用 uv 確保安裝流程一致 |
| Ultralytics YOLOv8 | 人員偵測 | 可簡易切換不同顆權重 |
| NumPy / SciPy | 矩陣運算、匈牙利演算法 | 配合 IOU 計算與成本矩陣 |
| FilterPy | Kalman 濾波器 | SORT 追蹤器使用的狀態估計 |
| OpenCV | 讀寫影片、影像處理 | 也可擴充為即時顯示 |
| motmetrics | MOT 標準指標 | 計算 MOTA、MOTP、IDF1 等 |
| PyTest | 單元測試框架 | 確保資料模型與追蹤器基本行為正常 |

---

## 6. 建議學習任務

1. **理解追蹤流程**：步驟包含偵測 → 預測 → 配對 → 更新軌跡。
2. **調整超參數**：嘗試改變 `conf_threshold`、`iou_threshold`，觀察 MOTA 與 IDF1 變化。
3. **實作 Kalman Filter**：補上 `predict` 與 `update` 真實運算，降低軌跡抖動。
4. **加入 Re-ID 特徵**：擴充 `Track` 結構存放外觀向量，觀察 ID switch 是否下降。
5. **替換追蹤器**：新增自訂追蹤類別並在 `tracking.implementation` 指定模組路徑，觀察指標變化。
6. **可視化練習**：修改 `visualization.py` 顯示更多統計（例如軌跡長度、平均速度）。

---

## 7. 參考資料

- MOT Challenge 官方網站：https://motchallenge.net/
- Ultralytics YOLO 說明文件：https://docs.ultralytics.com/
- SORT / DeepSORT 論文：適合了解 tracking-by-detection 的核心概念。
- motmetrics GitHub：https://github.com/cheind/py-motmetrics

---

如需課程投影片或延伸教材，可在此指南基礎上加入流程圖、演算法動畫或實驗結果表格，幫助學生更直覺地理解多目標追蹤系統。歡迎依授課需求調整。
