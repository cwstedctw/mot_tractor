#!/usr/bin/env bash
# 使用 MOTChallenge 官方工具評分追蹤結果
set -euo pipefail

# === 請視環境調整以下路徑 ===
DEVKIT="../motchallenge-devkit"           # 官方 devkit 位置
GT_ROOT="../data/raw/MOT17/train"        # MOT17 官方標註
TRACKERS_ROOT="trackers"                 # 本資料夾底下追蹤器輸出
OUTPUT_DIR="stats"                       # 官方評分結果輸出

python "$DEVKIT/tools/evalMOTchallenge.py" \
  --groundtruth_path "$GT_ROOT" \
  --trackers_path "$TRACKERS_ROOT" \
  --output_path "$OUTPUT_DIR" \
  --benchmark MOT17 \
  --eval_official
