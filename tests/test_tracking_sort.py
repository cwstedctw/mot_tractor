"""
SORT 追蹤器單元測試。

此測試示範如何驗證新追蹤器的基本功能：
1. 追蹤器初始化
2. 偵測-軌跡關聯
3. 新軌跡建立
4. 軌跡更新與刪除
5. 重置功能
"""

import numpy as np
import pytest

from src.tracking.sort_tracker import (
    SORTTracker,
    KalmanBoxTracker,
    iou_batch,
    convert_bbox_to_z,
    convert_x_to_bbox
)
from src.detection.models import DetectionResult
from src.tracking.models import TrackState


def test_iou_batch():
    """測試 IOU 計算是否正確。"""
    bbox1 = np.array([[0, 0, 10, 10]])
    bbox2 = np.array([[0, 0, 10, 10]])
    iou = iou_batch(bbox1, bbox2)
    assert np.isclose(iou[0, 0], 1.0)

    bbox1 = np.array([[0, 0, 10, 10]])
    bbox2 = np.array([[5, 5, 15, 15]])
    iou = iou_batch(bbox1, bbox2)
    expected_iou = 25.0 / 175.0  # intersection=25, union=175
    assert np.isclose(iou[0, 0], expected_iou, atol=1e-5)

    # 測試空輸入
    bbox_empty = np.array([]).reshape(0, 4)
    iou = iou_batch(bbox_empty, bbox1)
    assert iou.shape == (0, 1)


def test_bbox_conversion():
    """測試 bbox 格式轉換。"""
    bbox = np.array([10.0, 20.0, 50.0, 80.0])
    z = convert_bbox_to_z(bbox)

    # 驗證中心點
    assert np.isclose(z[0], 30.0)  # cx = 10 + (50-10)/2
    assert np.isclose(z[1], 50.0)  # cy = 20 + (80-20)/2

    # 驗證面積
    expected_area = 40.0 * 60.0
    assert np.isclose(z[2], expected_area)

    # 驗證寬高比
    expected_ratio = 40.0 / 60.0
    assert np.isclose(z[3], expected_ratio, atol=1e-5)

    # 測試反向轉換
    bbox_recovered = convert_x_to_bbox(z)
    assert np.allclose(bbox, bbox_recovered, atol=1e-5)


def test_kalman_box_tracker_init():
    """測試 Kalman tracker 初始化。"""
    bbox = np.array([10.0, 20.0, 50.0, 80.0])
    tracker = KalmanBoxTracker(bbox, class_id=0, confidence=0.9)

    assert tracker.id >= 0
    assert tracker.class_id == 0
    assert tracker.confidence == 0.9
    assert tracker.time_since_update == 0
    assert tracker.hits == 0
    assert tracker.hit_streak == 0

    # 驗證初始狀態
    state = tracker.get_state()
    assert state.shape == (4,)


def test_kalman_box_tracker_update():
    """測試 Kalman tracker 更新功能。"""
    bbox1 = np.array([10.0, 20.0, 50.0, 80.0])
    tracker = KalmanBoxTracker(bbox1, class_id=0, confidence=0.9)

    # 更新 tracker
    bbox2 = np.array([12.0, 22.0, 52.0, 82.0])
    tracker.update(bbox2, confidence=0.95)

    assert tracker.hits == 1
    assert tracker.hit_streak == 1
    assert tracker.time_since_update == 0
    assert tracker.confidence == 0.95


def test_kalman_box_tracker_predict():
    """測試 Kalman tracker 預測功能。"""
    bbox = np.array([10.0, 20.0, 50.0, 80.0])
    tracker = KalmanBoxTracker(bbox, class_id=0, confidence=0.9)

    # 進行預測
    pred_bbox = tracker.predict()

    assert pred_bbox.shape == (4,)
    assert tracker.age == 1
    assert tracker.time_since_update == 1
    assert len(tracker.history) == 1


def test_sort_tracker_init():
    """測試 SORT tracker 初始化。"""
    tracker = SORTTracker(max_age=3, min_hits=2, iou_threshold=0.3)

    assert tracker.max_age == 3
    assert tracker.min_hits == 2
    assert tracker.iou_threshold == 0.3
    assert len(tracker.trackers) == 0
    assert tracker.frame_count == 0


def test_sort_tracker_single_detection():
    """測試單一偵測的追蹤。"""
    tracker = SORTTracker(max_age=1, min_hits=1, iou_threshold=0.3)

    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )

    # 第一次更新
    tracks = tracker.update([det])

    # min_hits=1 且 frame_count=1，應該輸出軌跡
    assert len(tracks) == 1
    assert tracks[0].track_id > 0  # ID 應該是正數
    assert tracks[0].class_id == 0
    assert np.allclose(tracks[0].bbox, det.bbox, atol=2.0)


def test_sort_tracker_multiple_detections():
    """測試多個偵測的追蹤。"""
    tracker = SORTTracker(max_age=1, min_hits=1, iou_threshold=0.3)

    dets = [
        DetectionResult(
            bbox=np.array([10.0, 20.0, 50.0, 80.0]),
            confidence=0.9,
            class_id=0
        ),
        DetectionResult(
            bbox=np.array([100.0, 120.0, 150.0, 180.0]),
            confidence=0.85,
            class_id=0
        )
    ]

    tracks = tracker.update(dets)

    # 應該建立兩條軌跡
    assert len(tracks) == 2
    track_ids = [t.track_id for t in tracks]
    assert len(set(track_ids)) == 2  # 確保 ID 唯一


def test_sort_tracker_association():
    """測試偵測與軌跡的關聯。"""
    tracker = SORTTracker(max_age=2, min_hits=1, iou_threshold=0.3)

    # 第一影格：建立軌跡
    det1 = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )
    tracks1 = tracker.update([det1])
    assert len(tracks1) == 1
    track_id = tracks1[0].track_id

    # 第二影格：偵測位置稍微移動（應該關聯到同一軌跡）
    det2 = DetectionResult(
        bbox=np.array([12.0, 22.0, 52.0, 82.0]),
        confidence=0.85,
        class_id=0
    )
    tracks2 = tracker.update([det2])
    assert len(tracks2) == 1
    assert tracks2[0].track_id == track_id  # 應該是同一條軌跡


def test_sort_tracker_track_deletion():
    """測試軌跡刪除機制。"""
    tracker = SORTTracker(max_age=1, min_hits=1, iou_threshold=0.3)

    # 第一影格：建立軌跡
    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )
    tracks1 = tracker.update([det])
    assert len(tracks1) == 1

    # 第二影格：沒有偵測，軌跡應該被刪除（max_age=1）
    tracks2 = tracker.update([])
    assert len(tracks2) == 0


def test_sort_tracker_min_hits():
    """測試 min_hits 過濾機制。"""
    tracker = SORTTracker(max_age=3, min_hits=3, iou_threshold=0.3)

    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )

    # 第一次更新：hit_streak=0，但 frame_count=1 <= min_hits，應輸出
    tracks1 = tracker.update([det])
    assert len(tracks1) == 1

    # 第二次更新：相同位置
    tracks2 = tracker.update([det])
    assert len(tracks2) == 1

    # 第三次更新：相同位置，hit_streak 應該達到 min_hits
    tracks3 = tracker.update([det])
    assert len(tracks3) == 1


def test_sort_tracker_reset():
    """測試重置功能。"""
    tracker = SORTTracker(max_age=1, min_hits=1, iou_threshold=0.3)

    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )

    tracks1 = tracker.update([det])
    assert len(tracks1) == 1
    original_id = tracks1[0].track_id

    # 重置
    tracker.reset()
    assert len(tracker.trackers) == 0
    assert tracker.frame_count == 0

    # 重置後再次追蹤，ID 應該重新開始
    tracks2 = tracker.update([det])
    assert len(tracks2) == 1
    assert tracks2[0].track_id == 1  # ID 從 1 重新開始


def test_sort_tracker_empty_detections():
    """測試空偵測列表的處理。"""
    tracker = SORTTracker(max_age=1, min_hits=1, iou_threshold=0.3)

    # 輸入空列表不應該拋出錯誤
    tracks = tracker.update([])
    assert isinstance(tracks, list)
    assert len(tracks) == 0


def test_sort_tracker_state_consistency():
    """測試軌跡狀態的一致性。"""
    tracker = SORTTracker(max_age=2, min_hits=1, iou_threshold=0.3)

    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0
    )

    tracks = tracker.update([det])
    assert len(tracks) == 1
    track = tracks[0]

    # 驗證軌跡資料結構
    assert track.state == TrackState.CONFIRMED
    assert track.bbox.shape == (4,)
    assert isinstance(track.history, list)
    assert len(track.history) > 0
    assert track.confidence > 0
