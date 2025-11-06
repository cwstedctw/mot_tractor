#!/bin/bash
# Setup script for YOLO Tracker Project

echo "======================================"
echo "YOLO Tracker Project Setup"
echo "======================================"

# Create virtual environment
echo -e "\n1. Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo -e "\n2. Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo -e "\n3. Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo -e "\n4. Installing dependencies..."
pip install -r requirements.txt

# Download YOLOv8 model
echo -e "\n5. Downloading YOLOv8 model..."
mkdir -p models
if [ ! -f models/yolov8n.pt ]; then
    echo "Downloading yolov8n.pt..."
    wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -O models/yolov8n.pt
else
    echo "Model already exists, skipping download."
fi

# Create data directories
echo -e "\n6. Creating data directories..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/results

echo -e "\n======================================"
echo "Setup complete!"
echo "======================================"
echo -e "\nTo get started:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Run tracking: python main.py --track --video path/to/video.mp4"
echo "3. Download MOT17: ./scripts/download_mot17.sh"
echo "4. Run evaluation: python main.py --evaluate --dataset data/raw/MOT17"
echo -e "\nFor more information, see README.md"
