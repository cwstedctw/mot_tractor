# YOLO Multi-Object Tracker

A modular framework for object detection, tracking, and evaluation on the MOT17 dataset using YOLO models.

## Features

- **Modular Architecture**: Separate modules for detection, tracking, and evaluation
- **YOLO Integration**: Support for YOLOv8 and other YOLO variants via Ultralytics
- **Multi-Object Tracking**: Tracking-by-detection with data association and Kalman filtering
- **MOT17 Evaluation**: Complete evaluation pipeline with standard MOT metrics
- **Visualization**: Real-time visualization of detections and tracks
- **Multiple Output Formats**: Save results in MOT, JSON, or CSV format

## Project Structure

```
yolo_tracker_project/
├── configs/                    # Configuration files
│   └── default_config.yaml
├── data/                       # Data directory
│   ├── raw/                    # Raw datasets (MOT17, etc.)
│   ├── processed/              # Processed data
│   └── results/                # Output results
├── models/                     # Model weights
├── src/                        # Source code
│   ├── detection/              # Detection module
│   │   ├── __init__.py
│   │   ├── detector.py         # YOLO detector
│   │   └── models.py           # Detection data models
│   ├── tracking/               # Tracking module
│   │   ├── __init__.py
│   │   ├── tracker.py          # Multi-object tracker
│   │   ├── models.py           # Track data models
│   │   └── algorithms.py       # Tracking algorithms
│   ├── evaluation/             # Evaluation module
│   │   ├── __init__.py
│   │   ├── evaluator.py        # MOT evaluator
│   │   ├── metrics.py          # MOT metrics
│   │   └── mot_dataset.py      # MOT17 dataset loader
│   └── utils/                  # Utilities
│       ├── __init__.py
│       ├── visualization.py    # Drawing utilities
│       ├── video.py            # Video I/O
│       └── io.py               # Result I/O
├── scripts/                    # Utility scripts
├── tests/                      # Unit tests
├── main.py                     # Main entry point
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Installation

1. Clone the repository:
```bash
cd yolo_tracker_project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download YOLO model weights:
```bash
# YOLOv8 nano model (lightweight)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt -P models/

# Or use a larger model for better accuracy
# YOLOv8 medium: yolov8m.pt
# YOLOv8 large: yolov8l.pt
```

## Usage

### 1. Track Objects in Video

Run tracking on a video file:

```bash
python main.py --track --video path/to/video.mp4 --output data/results/output.mp4
```

Or use the configuration file:

```bash
python main.py --track --config configs/default_config.yaml
```

### 2. Evaluate on MOT17 Dataset

First, download and prepare the MOT17 dataset:

```bash
# Download from: https://motchallenge.net/data/MOT17/
# Extract to: data/raw/MOT17/
```

Then run evaluation:

```bash
python main.py --evaluate --dataset data/raw/MOT17 --results data/results
```

### 3. Custom Configuration

Modify `configs/default_config.yaml` to customize:

- Detection parameters (confidence threshold, model path)
- Tracking parameters (max age, IOU threshold, Kalman filter)
- Evaluation settings (sequences, metrics)
- Visualization options
- Output formats

Example configuration:

```yaml
detection:
  model_path: "models/yolov8m.pt"
  conf_threshold: 0.5
  device: "cuda"  # or 'cpu', 'mps'

tracking:
  max_age: 30
  min_hits: 3
  iou_threshold: 0.3
```

## MOT Metrics

The evaluation module computes standard MOT challenge metrics:

- **MOTA**: Multi-Object Tracking Accuracy
- **MOTP**: Multi-Object Tracking Precision
- **IDF1**: ID F1 Score
- **Precision/Recall**: Detection accuracy
- **FP/FN**: False Positives/Negatives
- **IDs**: ID Switches
- **MT/ML**: Mostly Tracked/Lost trajectories

## Development

### Adding a New Tracker

1. Create a new tracker class in `src/tracking/`:
```python
from .tracker import MultiObjectTracker

class MyCustomTracker(MultiObjectTracker):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Custom initialization

    def update(self, detections):
        # Custom tracking logic
        pass
```

2. Update `src/tracking/__init__.py` to export your tracker

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ tests/
flake8 src/ tests/
```

## TODO

The following components need implementation:

### Detection Module
- [ ] Complete YOLO model loading in `detector.py:_load_model()`
- [ ] Implement detection inference in `detector.py:detect()`
- [ ] Parse YOLO results in `detector.py:_parse_results()`

### Tracking Module
- [ ] Complete Kalman filter implementation in `algorithms.py:KalmanFilter`
- [ ] Add more sophisticated motion models
- [ ] Implement appearance features for Re-ID

### Evaluation Module
- [ ] Complete IDF1 metric calculation in `metrics.py`
- [ ] Add trajectory analysis for MT/ML metrics
- [ ] Implement proper ID switch detection

### Utilities
- [ ] Add video display functionality
- [ ] Implement batch processing for multiple videos
- [ ] Add data augmentation utilities

## Dataset Format

### MOT17 Format

Ground truth and results should follow the MOT challenge format:

```
<frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>
```

Example:
```
1,1,1363,569,163,353,1,-1,-1,-1
1,2,1608,463,140,360,1,-1,-1,-1
```

## References

- [MOT Challenge](https://motchallenge.net/)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [SORT Paper](https://arxiv.org/abs/1602.00763)
- [DeepSORT Paper](https://arxiv.org/abs/1703.07402)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
