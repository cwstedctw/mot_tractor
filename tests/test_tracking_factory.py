"""
追蹤器工廠測試：確認可建立預設與自訂追蹤器。
"""

import numpy as np

from src.tracking import create_tracker, MultiObjectTracker
from src.tracking.simple_tracker import SimpleTracker
from src.detection.models import DetectionResult


def test_create_tracker_builtin():
    """預設 builtin 設定應回傳 MultiObjectTracker。"""
    cfg = {
        'implementation': 'builtin',
        'max_age': 10,
        'min_hits': 2,
        'iou_threshold': 0.4,
        'use_kalman': False,
    }

    tracker = create_tracker(cfg)
    assert isinstance(tracker, MultiObjectTracker)
    assert tracker.max_age == 10
    assert tracker.min_hits == 2
    assert tracker.iou_threshold == 0.4


def test_create_tracker_custom_simple():
    """指定自訂類別路徑時，可建立 SimpleTracker 並正常運作。"""
    cfg = {
        'implementation': 'src.tracking.simple_tracker.SimpleTracker',
        'custom_args': {
            'min_confidence': 0.5
        }
    }

    tracker = create_tracker(cfg)
    assert isinstance(tracker, SimpleTracker)

    detections = [
        DetectionResult(np.array([0, 0, 10, 10], dtype=float), confidence=0.6, class_id=0),
        DetectionResult(np.array([20, 20, 30, 30], dtype=float), confidence=0.4, class_id=0),
    ]

    tracks = tracker.update(detections)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracker.next_id == 2

    tracker.reset()
    assert tracker.next_id == 1
    assert tracker.frame_count == 0
