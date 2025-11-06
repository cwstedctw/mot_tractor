# 評分流程總覽

本專案同時提供兩種評分方式：

1. **教學版評分器（motmetrics）**  
   - 位置：`src/evaluation/`  
   - 呼叫方式：`uv run python main.py --evaluate ...`  
   - 特色：程式碼開放，便於了解 MOTA、IDF1 等指標如何計算，適合課堂講解與快速測試。

2. **官方版評分（TrackEval）**  
   - 位置：`mot17_official/`  
   - 特色：完全對齊 MOTChallenge 官方流程，結果與官方排行榜一致，適合正式論文或報告。

以下分別說明使用方法。

---

## 1. 教學版評分器（motmetrics）

### 1.1 概念

- 以 Python + `motmetrics` 手寫的簡化流程，解析 MOT txt、統計 TP/FP/FN、計算 Precision/Recall/F1/MOTA/IDF1 等。
- 適合讓學生閱讀並自行延伸，例如新增更多統計或改寫指標。
- 執行時會讀 `configs/default_config.yaml`，其中 `evaluation.sequences` 指定要評估的序列。

### 1.2 指令

```bash
uv run python main.py --evaluate \
  --dataset data/raw/MOT17 \
  --results data/results
```

輸出說明：
- 指標會印在終端機上。
- JSON 報表存於 `data/results/metrics.json`。
- 使用與教學流程一致的追蹤輸出檔，每個結果可透過 `save_results(... format='mot')` 存成 MOT txt。

---

## 2. 官方版評分（TrackEval）

### 2.1 下載 TrackEval

```bash
git clone https://github.com/JonathonLuiten/TrackEval.git ~/TrackEval
pip install trackeval
```

> `pip install` 用於提供 `import trackeval` 所需的模組，建議在專案的 uv 環境內執行  
> `uv pip install trackeval`

### 2.2 整理追蹤結果

將 MOT 格式的輸出按以下結構放在 `mot17_official/trackers/`：

```
mot17_official/trackers/
├── builtin/
│   └── res/
│       └── MOT17-02-DPM.txt
└── simple/
    └── res/
        └── MOT17-02-DPM.txt
```

- 每個追蹤器建立一個資料夾（例：`builtin`/`simple`）。  
- `res/` 裡為 MOT 序列結果，檔名要與序列一致。  
- 若要評估更多序列，依序放入對應的 txt。

### 2.3 直接呼叫 TrackEval

最簡單方式是使用 TrackEval 的官方腳本：

```bash
python ~/TrackEval/scripts/run_mot_challenge.py \
  --GT_FOLDER data/raw/MOT17/train \
  --TRACKERS_FOLDER mot17_official/trackers \
  --OUTPUT_FOLDER mot17_official/stats/trackeval \
  --TRACKERS_TO_EVAL builtin simple \
  --TRACKER_SUB_FOLDER res \
  --SEQ_INFO MOT17-02-DPM \
  --SKIP_SPLIT_FOL True
```

說明：
- `GT_FOLDER` 指向 MOT17 原始標註。若要評 test split，改成 `data/raw/MOT17/test`。  
- `TRACKERS_FOLDER` 指向整理好的追蹤結果。  
- `OUTPUT_FOLDER` 為官方報表輸出目錄。  
- `TRACKERS_TO_EVAL` 列出要比較的追蹤器名稱。  
- `TRACKER_SUB_FOLDER` 指追蹤結果所在子資料夾，若是 `res` 就填 `res`。  
- `SEQ_INFO` 可指定序列，不另提供 seqmap 時會閱讀對應 `seqinfo.ini`。  
- `SKIP_SPLIT_FOL True` 通知 TrackEval：`GT_FOLDER` 下沒有 `MOT17-train/` 這層資料夾（即直接使用官方原始結構）。

執行完後，`mot17_official/stats/trackeval/<tracker>/` 會產生：
- `pedestrian_summary.txt`（整體指標）
- `pedestrian_detailed.csv`（包含每個項目的完整統計）
- `pedestrian_plot.pdf/.png`（指標曲線圖）

### 2.4 使用專案的便利腳本（可選）

如果想從專案內呼叫 TrackEval，可使用 `mot17_official/run_trackeval.py`，功能等同上方指令：

```bash
uv run python mot17_official/run_trackeval.py \
  --gt-root data/raw/MOT17/train \
  --trackers-folder mot17_official/trackers \
  --output-folder mot17_official/stats/trackeval \
  --trackers builtin simple \
  --tracker-sub-folder res \
  --sequences MOT17-02-DPM
```

若要跨序列，`--sequences` 可接多個名稱，或改用 `--seqmap-file` 指定 TrackEval 原本的 seqmap。  
若你更習慣直接使用官方 `run_mot_challenge.py`，也可以忽略這個腳本。

---

## 3. 指標差異說明

- `motmetrics` 與 TrackEval 計算的數值方向相同，但表示方式稍有不同：  
  - `motmetrics` 的 MOTA、IDF1 會 *乘以 100* 以百分比呈現。  
  - TrackEval 的 `pedestrian_summary.txt` 中 `MOTA`、`IDF1` 是 *小數比例*。  
  - TrackEval 額外提供 `HOTA`、`AssA`、`DetA` 等進階指標。  
  - crowd/ignore 區域的處理也依照官方規範進行。
- 若要交付正式報告或提交到 MOTChallenge，請以 TrackEval 的結果為準。
- 若要快速比較或教學理解指標計算過程，可先用 `main.py --evaluate` 產生 `metrics.json`。

---

## 4. 常見問題

| 問題 | 解法 |
|------|------|
| TrackEval 找不到 `seqinfo.ini` | 確認 `--gt-root` 指向的資料夾是否正確；如使用 `SEQ_INFO`，要保留官方的 `seqinfo.ini`。 |
| 想評估多個序列 | `--sequences MOT17-02-DPM MOT17-04-DPM ...` 或 `--SEQMAP_FILE` 指向 TrackEval 的 seqmap。 |
| 追蹤結果壓縮成 ZIP | 把 `--tracker-sub-folder` 改成 ZIP 名稱（例如 `res.zip`）並設 `--INPUT_AS_ZIP True`。 |
| 只想要官方流程 | 直接呼叫 TrackEval 標準指令；專案內的評分模組可忽略。 |

---

透過上述兩種評分流程，你可以先使用專案內建的計算方式做教學或快速迭代，再用 TrackEval 檢查是否符合 MOTChallenge 官方標準，最終將結果用於正式報告或論文。祝實驗順利！***
