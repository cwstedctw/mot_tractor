#!/bin/bash
# YOLO 追蹤專案初始化腳本

echo "======================================"
echo "YOLO Tracker Project Setup"
echo "======================================"

# 確認 uv 已安裝
if ! command -v uv &> /dev/null; then
    echo "需要先安裝 uv（例如：brew install uv）。"
    exit 1
fi

# 安裝相容的 Python 並同步相依套件
echo -e "\n1. 使用 uv 安裝 Python 並同步套件..."
uv python install 3.11
uv sync --all-extras

# 下載 YOLOv8 權重
echo -e "\n2. 下載 YOLOv8 權重..."
mkdir -p models
if [ ! -f models/yolov8n.pt ]; then
    echo "下載 yolov8n.pt..."
    wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O models/yolov8n.pt
else
    echo "權重已存在，略過下載。"
fi

# 建立資料目錄
echo -e "\n3. 建立資料目錄..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/results

echo -e "\n======================================"
echo "初始化完成！"
echo "======================================"
echo -e "\n開始使用："
echo "1. 透過 uv 執行指令，例如：uv run python main.py --track --video path/to/video.mp4"
echo "2. 下載 MOT17：./scripts/download_mot17.sh"
echo "3. 評估結果：uv run python main.py --evaluate --dataset data/raw/MOT17"
echo -e "\n更多資訊請參考 README.md 與 docs/student_guide.md"
