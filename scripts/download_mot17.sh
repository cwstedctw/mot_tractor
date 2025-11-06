#!/bin/bash
# Script to download MOT17 dataset

echo "Downloading MOT17 dataset..."

# Create data directory
mkdir -p data/raw

# MOT17 download URL
MOT17_URL="https://motchallenge.net/data/MOT17.zip"

# Download dataset
echo "Downloading from $MOT17_URL"
wget -O data/raw/MOT17.zip $MOT17_URL

# Extract dataset
echo "Extracting dataset..."
cd data/raw
unzip MOT17.zip
rm MOT17.zip

echo "MOT17 dataset downloaded and extracted to data/raw/MOT17/"
echo "Dataset structure:"
ls -la MOT17/train/ | head -n 10
