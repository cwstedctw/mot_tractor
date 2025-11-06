# MOT17 官方評分流程補充

這份說明延伸專案主 README，示範如何使用 MOTChallenge 官方評分工具 (`evalMOTchallenge.py`) 比對不同追蹤器輸出，取得與官方一致的 MOTA/MOTP/IDF1 等指標。

---

## 0. 前置準備

1. 下載 MOTChallenge 官方 devkit：  
   https://motchallenge.net/instructions/
2. 安裝其依賴套件（若使用 Python 版本，需可執行 `python tools/evalMOTchallenge.py`）。
3. 將專案輸出的追蹤結果整理到 `mot17_official/trackers/`

---

## 1. 資料夾與檔案結構

```
mot17_official/
├── trackers/
│   ├── builtin/
│   │   └── res/
│   │       └── MOT17-02-DPM.txt
│   └── simple/
│       └── res/
│           └── MOT17-02-DPM.txt
├── stats/              # 官方評分輸出會寫在這裡
└── README.md           # 本文件
```

- `builtin`、`simple` 為兩個追蹤器的名稱，可自行增加資料夾以放置更多結果。
- `res/` 底下的檔名需與 MOT17 序列對應，如 `MOT17-02-DPM.txt`。
- 檔案內容必須符合 MOT 格式：`frame,id,x,y,w,h,confidence,-1,-1,-1`

---

## 2. 生出追蹤結果檔

專案已示範如何產生兩種追蹤輸出：

1. **內建 MultiObjectTracker**
   ```bash
   uv run python main.py --track \
     --video data/raw/MOT17/train/MOT17-02-DPM/img1/%06d.jpg \
     --output data/results/MOT17-02-DPM-builtin.mp4
   ```
   追蹤結果會寫入 `data/results/MOT17-02-DPM.txt`。

2. **示範用 SimpleTracker**
   ```bash
   uv run python - <<'PY'
   from main import load_config, run_tracking
   cfg = load_config('configs/default_config.yaml')
   cfg['tracking']['implementation'] = 'src.tracking.simple_tracker.SimpleTracker'
   cfg['tracking']['custom_args'] = {'min_confidence': 0.3}
   cfg['video']['output_path'] = 'data/results/MOT17-02-DPM-simple.mp4'
   run_tracking(cfg, 'data/raw/MOT17/train/MOT17-02-DPM/img1/%06d.jpg',
                'data/results/MOT17-02-DPM-simple.mp4')
   PY
   ```
   追蹤結果同樣輸出到 `data/results/MOT17-02-DPM.txt`，可另存一份 `MOT17-02-DPM-simple.txt`。

---

## 3. 把預測檔拷貝到 `mot17_official/trackers/`

```bash
cp data/results/MOT17-02-DPM-builtin.txt mot17_official/trackers/builtin/res/MOT17-02-DPM.txt
cp data/results/MOT17-02-DPM-simple.txt  mot17_official/trackers/simple/res/MOT17-02-DPM.txt
```

> 注意：
> - 若檔案名稱不同，請記得改成 MOT 序列的名稱（官方程式會以此尋找對應）。
> - 信心值若有特殊需求，可視需要做正規化，確保在 [0,1] 範圍內。

---

## 4. 執行官方評分程式

假設官方 devkit 放在 `motchallenge-devkit/`，可新增以下 shell 腳本（例如 `mot17_official/eval_official.sh`）：

```bash
#!/usr/bin/env bash
set -euo pipefail

DEVKIT=../motchallenge-devkit    # 請依實際位置調整
GT_ROOT=../data/raw/MOT17/train  # 官方 train split
TRACKERS_ROOT=trackers           # 本資料夾底下的 trackers/
OUTPUT=stats                     # 評分結果輸出

python \"$DEVKIT/tools/evalMOTchallenge.py\" \
  --groundtruth_path \"$GT_ROOT\" \
  --trackers_path \"$TRACKERS_ROOT\" \
  --output_path \"$OUTPUT\" \
  --benchmark MOT17 \
  --eval_official
```

給檔案執行權限後即可評分：
```bash
cd mot17_official
chmod +x eval_official.sh
./eval_official.sh
```

評分完成後，官方 script 會在 `stats/` 底下產生 CSV/TXT 報表，可與專案內的 `metrics-builtin.json`、`metrics-simple.json` 交叉驗證。

### 4.1 使用 TrackEval （官方推薦的新工具）

MOTChallenge 目前改由 **TrackEval** 維護最新評分流程：https://github.com/JonathonLuiten/TrackEval  
操作方式與前述 devkit 類似，下載後可藉由它的 `run_mot_challenge.py` script 評估多個追蹤器。我們提供了 `run_trackeval.py` 範例檔案：

```bash
cd mot17_official
python run_trackeval.py \
  --trackeval-path /path/to/TrackEval \
  --gt-root ../data/raw/MOT17/train \
  --trackers builtin simple
```

跑完後，TrackEval 會在 `stats/trackeval/` 生成官方格式的報表。記得先 `pip install trackeval` 或將 TrackEval 目錄加入 PYTHONPATH。

---

## 5. 比較結果與調整

- 若官方評分與 `motmetrics` 的數值略有差異，通常是因為官方工具自動忽略了某些標註（如 `mark=0`、`class!=1`、ignore 區域等）。可用官方工具輸出的中間統計（例如 FP/FN 細節）來檢查。  
- 調整追蹤器並重新拷貝 `.txt` 檔後，再跑一次腳本即可更新官方指標。
- 若要評估多個序列，可在 `trackers/<tracker_name>/res/` 底下放多個 MOT17 序列的結果檔，官方腳本會一次評所有序列並匯總。

---

## 6. 延伸：提交到 MOTChallenge

若未來要把結果提交到 MOTChallenge 官網的排行榜，流程如下：
1. 改用官方 `test` split 產生追蹤結果。
2. 確保結果檔只包含追蹤欄位（不含任何額外資訊）。
3. 將預測檔壓縮成官方規範的格式後上傳。  
排行榜的評分會由官方伺服器執行，最終指標與本地 `evalMOTchallenge.py --eval_official` 一致。

---

照本指南可快速把專案輸出的追蹤結果餵給官方評分工具，對照我們使用 `motmetrics` 的統計數字，方便教學與研究時交叉檢查與展示。祝實驗順利！***
# MOT17 官方評分流程補充

（更多介紹與比較可參考 `docs/metrics_guide.md`。）
