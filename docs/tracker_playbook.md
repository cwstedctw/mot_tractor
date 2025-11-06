# 追蹤器開發指南

本文件針對想要自行實作或整合新追蹤器的學生，整理本專案的檔案結構、資料流程與實作範例，並附上進階資源，協助你從入門版 `SimpleTracker` 逐步邁向 SOTA 演算法。

---

## 1. 專案結構（精簡版）

```
src/
├── detection/                 # YOLO 偵測封裝
├── tracking/                  # 追蹤器、工廠、資料模型
│   ├── tracker.py             # 預設 MultiObjectTracker
│   ├── algorithms.py          # IOU 配對、Kalman skeleton
│   ├── simple_tracker.py      # 教學用示範
│   └── factory.py             # create_tracker，依組態建立追蹤器
├── evaluation/                # motmetrics 評分流程
└── utils/                     # 影片 I/O、視覺化、結果讀寫

data/
├── raw/                       # MOT17 官方資料 (train/test)
└── results/                   # 追蹤結果、metrics.json、輸出影片

mot17_official/
├── trackers/                  # TrackEval 專用輸出 (builtin/simple/.../res/*.txt)
├── stats/                     # TrackEval 報表
├── run_trackeval.py           # 便利呼叫 TrackEval 的腳本
└── README.md                  # 官方評分補充說明
```

更多細節可參考 `docs/student_guide.md` 與 `docs/metrics_guide.md`。

---

## 2. 影格資料管線

1. **偵測 (`src/detection/detector.py`)**
   - 使用 Ultralytics YOLO，將每個影格輸出為 `List[DetectionResult]`。
   - `DetectionResult` 包含外框、信心值、類別 ID 等資訊。

2. **追蹤 (`src/tracking/`)**
   - `create_tracker(config['tracking'])` 會根據 `tracking.implementation` 建立對應追蹤器。
     - `builtin` → `MultiObjectTracker`（IOU + 匈牙利演算法 + Kalman skeleton）
     - 自訂類別 → 以字串指定模組路徑（例如 `my_pkg.tracker.CustomTracker`）
   - 每個影格呼叫 `tracker.update(detections)` 取得 `List[Track]`。
   - `Track` 包含 `track_id`、`bbox`、`state`、`history` 等欄位。

3. **結果儲存 (`src/utils/io.py`)**
   - `save_results(frame_results, path, format='mot')`
   - MOT 格式：`frame,id,x,y,w,h,confidence,-1,-1,-1`
   - 也支援 JSON、CSV（可作為自訂分析使用）。

4. **評估**
   - **教學版**：`uv run python main.py --evaluate ...` → 產生 `metrics.json`
   - **官方版**：使用 TrackEval（詳見 `docs/metrics_guide.md` 與 `mot17_official/README.md`）

管線示意：

```
YOLO → DetectionResult[] → Tracker.update() → Track[] → save_results()
                                                        │
                                                        ├─ main.py --evaluate → motmetrics 指標
                                                        └─ TrackEval → 官方指標
```

---

## 3. 自行撰寫追蹤器

### 3.1 最簡示範：`SimpleTracker`

```python
from src.tracking.models import Track, TrackState
from src.detection.models import DetectionResult

class SimpleTracker:
    def __init__(self, min_confidence: float = 0.0):
        self.min_confidence = min_confidence
        self.next_id = 1

    def update(self, detections: List[DetectionResult]) -> List[Track]:
        tracks = []
        for det in detections:
            if det.confidence < self.min_confidence:
                continue
            track = Track(
                track_id=self.next_id,
                bbox=det.bbox.copy(),
                class_id=det.class_id,
                confidence=det.confidence,
                state=TrackState.CONFIRMED,
                history=[det.bbox.copy()],
            )
            tracks.append(track)
            self.next_id += 1
        return tracks

    def reset(self):
        self.next_id = 1
```

使用方式（組態）：

```yaml
tracking:
  implementation: "src.tracking.simple_tracker.SimpleTracker"
  custom_args:
    min_confidence: 0.5
```

此作法不進行任何配對與預測，是學生理解資料流程的起點。

### 3.2 進階範例：擴充 Kalman / 匈牙利配對

1. 在 `src/tracking/algorithms.py` 補完 `KalmanFilter.predict()`、`update()`。
2. 在 `MultiObjectTracker._predict()`、中追加位置預測與狀態更新。
3. 新增外觀特徵（如 cosine similarity）可減少 ID switch。

亦可參考下列論文或實作作延伸：
- SORT (Simple Online and Realtime Tracking)
- DeepSORT / BoT-SORT（結合 Re-ID）
- ByteTrack (Zhang 2022)
- OC-SORT、StrongSORT/OC-SORT 等開源實作

這些專案多數提供 Python 介面，可在 `factory.py` 透過模組路徑引入。例如：

```yaml
tracking:
  implementation: "third_party.bytetrack.ByteTracker"  # 假設已封裝
  custom_args:
    match_thresh: 0.6
```

你需要編寫一個 wrapper，將 YOLO 的 `DetectionResult` 轉換成該追蹤器需要的輸入格式，再把追蹤輸出轉回 `Track`。

### 3.3 實作建議

1. **定義清楚的介面**：`update(detections) -> List[Track]`、`reset()`。
2. **補齊單元測試**：參考 `tests/test_tracking_factory.py`，新增你的追蹤器測試案例。
3. **檢查實際指標**：先用 `main.py --evaluate` 查看趨勢，再用 TrackEval 驗證官方數值。
4. **記錄參數與結果**：可以把指標與超參數保留下來，方便比較不同策略。

### 3.4 從演算法到指令的「七步驟」

1. **閱讀論文 / Repo**  
   - 確認該追蹤器需要哪些輸入（bbox、mask、Re-ID 特徵…）  
   - 確保授權允許整合至教學專案

2. **定義資料橋接**  
   - 分析我們的 `DetectionResult`、`Track` 欄位  
   - 規劃如何把偵測結果轉換為目標追蹤器的輸入格式，反之亦然

3. **撰寫追蹤類別**  
   - 在 `src/tracking/` 建立 `<MyTracker>.py`  
   - 必備方法：`__init__(...)`、`update(detections)`、`reset()`  
   - 需要外部模型/權重時，記得在 `__init__` 中載入並管理資源

4. **加入 factory 與組態**  
   - `tracking.implementation: "src.tracking.my_tracker.MyTracker"`  
   - `tracking.custom_args` 填入初始化參數（如門檻、檔案路徑）

5. **撰寫測試**  
   - 參考 `tests/test_tracking_factory.py`，建立假資料檢查 update/reset 是否正常  
   - 對於依賴外部套件的追蹤器，可設置 fixture 或 mock

6. **執行追蹤**  
   ```bash
   uv run python main.py --track --config configs/default_config.yaml \
     --video data/raw/MOT17/train/MOT17-xx/img1/%06d.jpg \
     --output data/results/<name>.mp4
   ```

7. **評估指標**  
   - 教學：`uv run python main.py --evaluate --dataset ...` → `metrics.json`  
   - 官方：`python /path/to/TrackEval/scripts/run_mot_challenge.py ...`  
   - 比較數值（MOTA、IDF1…），分析優缺點，調整參數或演算法，重複迭代

完成以上流程後，即可將同一支影片結果與其他追蹤器比較，觀察改進幅度。這也是課程作業或專題報告非常實用的基本套路。

---

## 4. 引入 SOTA 追蹤器示例

專案已提供 `src/tracking/bytetrack_adapter.py`，直接封裝 Ultralytics YOLO 的 BYTETracker。整合與測試步驟如下：

1. **依賴確認**  
   - `ultralytics` 已包含於 `requirements.txt`；若需手動安裝，可執行 `uv pip install ultralytics`

2. **Adapter 重點**  
   - `_ByteTrackDetections` 將 `DetectionResult` 轉成 BYTETracker 需要的 `xyxy/conf/cls`  
   - `ByteTrackAdapter.update()` 呼叫 `BYTETracker.update()` 並回傳 `List[Track]`  
   - 對應測試案例：`tests/test_tracking_bytetrack_adapter.py`

3. **設定 YAML**  
   ```yaml
   tracking:
     implementation: "src.tracking.bytetrack_adapter.ByteTrackAdapter"
     custom_args:
       track_high_thresh: 0.5
       track_low_thresh: 0.1
       new_track_thresh: 0.6
       track_buffer: 30
       match_thresh: 0.8
       fuse_score: true
   ```

4. **執行與評估**  
   ```bash
   uv run python main.py --track \
     --config configs/default_config.yaml \
     --video data/raw/MOT17/train/MOT17-02-DPM/img1/%06d.jpg \
     --output data/results/MOT17-02-DPM-bytetrack.mp4

   uv run python main.py --evaluate \
     --dataset data/raw/MOT17 --results data/results

   python ~/TrackEval/scripts/run_mot_challenge.py \
     --GT_FOLDER data/raw/MOT17/train \
     --TRACKERS_FOLDER mot17_official/trackers \
     --OUTPUT_FOLDER mot17_official/stats/trackeval \
     --TRACKERS_TO_EVAL builtin simple bytetrack \
     --TRACKER_SUB_FOLDER res \
     --SEQ_INFO MOT17-02-DPM \
     --SKIP_SPLIT_FOL True
   ```

完成後可在 `data/results/` 與 `mot17_official/stats/trackeval/bytetrack/` 比較 motmetrics 與 TrackEval 指標。此流程也可套用至其他追蹤器：撰寫對應 adapter、在 `factory.py` 註冊、撰寫測試並更新組態即可。

### 4.2 Ultralytics DeepSort 一步步範例

Ultralytics 的新版 YOLO SDK 已內建 DeepSort，可以快速整合成更完整的 baseline。以下步驟示範如何在本專案導入：

1. 安裝相依套件（建議在 uv 環境執行）：
   ```bash
   uv pip install ultralytics scikit-learn
   ```

2. 新增封裝類別 `src/tracking/deepsort_adapter.py`：

   ```python
   from typing import List
   import numpy as np

   from ultralytics.tracker.trackers import BaseTracker
   from ultralytics.utils.checks import check_yaml

   from ..detection.models import DetectionResult
   from .models import Track, TrackState


   class DeepSortAdapter:
       """
       使用 Ultralytics DeepSort 的追蹤器介面，遵循本專案 Track API。
       """

       def __init__(self, config_path: str = "ultralytics/cfg/trackers/deep_sort.yaml"):
           config_path = check_yaml(config_path)
           self.tracker = BaseTracker(cfg=config_path, tracker=None)

       def update(self, detections: List[DetectionResult]) -> List[Track]:
           if detections:
               bboxes = np.array([det.bbox for det in detections], dtype=float)
               scores = np.array([det.confidence for det in detections], dtype=float)
               classes = np.array([det.class_id for det in detections], dtype=int)
               tracks = self.tracker.update((bboxes, scores, classes), [])
           else:
               tracks = self.tracker.update(None, [])

           results: List[Track] = []
           for t in tracks:
               bbox = np.asarray(t.tlbr, dtype=float)
               results.append(
                   Track(
                       track_id=int(t.id),
                       bbox=bbox,
                       class_id=int(getattr(t, "cls", 0)),
                       confidence=float(getattr(t, "score", 1.0)),
                       state=TrackState.CONFIRMED,
                       history=[bbox.copy()],
                   )
               )
           return results

       def reset(self):
           self.tracker.tracker.reset()
   ```

   > 若 Ultralytics 未公開 `BaseTracker`，可改用其 CLI 或參考官方範例實作自定義邏輯。

3. 調整組態 `configs/default_config.yaml`：
   ```yaml
   tracking:
     implementation: "src.tracking.deepsort_adapter.DeepSortAdapter"
     custom_args:
       config_path: "ultralytics/cfg/trackers/deep_sort.yaml"
   ```
   如需客製參數，可複製該 YAML，修改 `max_age`、`n_init` 等欄位後指向新的檔案。

4. 執行追蹤與評估（與其他追蹤器相同）：
   ```bash
    uv run python main.py --track \
      --video data/raw/MOT17/train/MOT17-02-DPM/img1/%06d.jpg \
      --output data/results/MOT17-02-DPM-deepsort.mp4

    uv run python main.py --evaluate \
      --dataset data/raw/MOT17 --results data/results

    python /Users/你的帳號/TrackEval/scripts/run_mot_challenge.py \
      --GT_FOLDER data/raw/MOT17/train \
      --TRACKERS_FOLDER mot17_official/trackers \
      --OUTPUT_FOLDER mot17_official/stats/trackeval \
      --TRACKERS_TO_EVAL builtin simple deepsort \
      --TRACKER_SUB_FOLDER res \
      --SEQ_INFO MOT17-02-DPM \
      --SKIP_SPLIT_FOL True
   ```

完成後即可在 `mot17_official/stats/trackeval/deepsort/` 看到官方指標報表，方便和其他方法比較。

---

## 5. 物件遮罩與進階議題

- 部分方法（如 Track Anything、Segment Anything）會使用 **mask-based Tracking** 或 **多模態特徵**，相較於單純 bounding box 更能處理遮擋與分割。
- 若要加入此類模組，可以在偵測階段輸出 mask（需替換 YOLO 或加上額外 segmentation 模型），再將 mask 資訊帶入追蹤器。
- 評估時可以依需求轉換為 bounding box（簡化對比）或直接使用支援 mask 的指標（TrackEval 的 segmentation 模組正在發展中）。
- 這部分屬於進階主題，建議先完成 bounding box 追蹤，熟悉流程之後再嘗試加入 mask / Re-ID / GNN 等技術。

---

## 6. 推薦閱讀與資源

- SORT: https://arxiv.org/abs/1602.00763  
- DeepSORT: https://arxiv.org/abs/1703.07402  
- ByteTrack: https://arxiv.org/abs/2110.06864  
- BoT-SORT: https://arxiv.org/abs/2211.09333  
- OC-SORT: https://arxiv.org/abs/2203.14360  
- TrackEval: https://github.com/JonathonLuiten/TrackEval  
- MOTChallenge: https://motchallenge.net/

建議學生以 `SimpleTracker → 自訂改良版 → SOTA 封裝` 的順序練習，結合 `motmetrics` 與 TrackEval 的結果對照，逐步優化軌跡品質與指標表現。祝實作順利！***
