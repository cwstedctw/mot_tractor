# YOLO 多目標追蹤教學專案

這個專案示範如何用 YOLOv8 偵測器、Kalman Filter 與 IOU 配對，完成 MOT17 的多人追蹤與評分流程。內容與指令皆針對台灣學生量身整理，方便自學與課堂展示。

## 快速開始

1. **安裝 uv 與對應 Python**
   ```bash
   brew install uv  # 若已安裝可略過
   uv python install 3.12
   uv sync --all-extras
   ```

2. **取得 YOLO 權重（以輕量 yolov8n 為例）**
   ```bash
   wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -P models/
   ```

3. **跑單元測試確保環境 OK**
   ```bash
   uv run env PYTHONPATH=. pytest
   ```

4. **執行追蹤**
   ```bash
   uv run python main.py --track \
     --video data/raw/MOT17/train/MOT17-02-DPM/img1/%06d.jpg \
     --output data/results/MOT17-02-DPM.mp4
   ```

   預設會把 MOT 格式的結果寫到 `data/results/MOT17-02-DPM.txt`（若是影片檔則用影片檔名）。

5. **執行評估**
   ```bash
   uv run python main.py --evaluate \
     --dataset data/raw/MOT17 \
     --results data/results
   ```

   會輸出包含 MOTA、IDF1 等數值的 `data/results/metrics.json`。

## 常見調整

- `configs/default_config.yaml`：可調整偵測門檻、是否儲存影片、要評估的 MOT17 序列等。
- 想套用自訂追蹤器，可將 `tracking.implementation` 改成 Python 類別路徑；若留 `builtin` 則使用預設 `MultiObjectTracker`。
  ```yaml
  tracking:
    implementation: "src.tracking.simple_tracker.SimpleTracker"
    custom_args:
      min_confidence: 0.5
  ```
- 上方示例使用專案內建的 `SimpleTracker`（每個偵測直接成立新軌跡），學生可據此撰寫自己的追蹤類別，並透過 `custom_args` 傳入設定。
- 若想直接嘗試 SOTA 範例，可將 `implementation` 改為 `src.tracking.bytetrack_adapter.ByteTrackAdapter`，詳細說明見 `docs/tracker_playbook.md`。
- 模型切換：把 `detection.model_path` 改成 `yolov8m.pt`、`yolov8l.pt` 等較大型權重即可。
- 若要顯示即時畫面，可在 `main.py` 中的 TODO 區段加入 OpenCV 視窗程式碼。
- 評分流程包含教學版（motmetrics）與官方版（TrackEval），操作細節請見 `docs/metrics_guide.md`。
- 想要自訂或引入 SOTA 追蹤器，請參考 `docs/tracker_playbook.md`。

## 進一步學習

- 詳細架構、模組解說與技術堆疊整理請見 `docs/student_guide.md`。
- 追蹤器的 Kalman Filter 目前僅保留骨架，歡迎學生延伸實作。
- 建議與 MOT Challenge 官方網站搭配閱讀，熟悉標註格式與評分規則。
