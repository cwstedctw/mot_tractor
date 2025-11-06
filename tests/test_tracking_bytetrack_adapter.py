"""
ByteTrackAdapter 單元測試。
"""

import numpy as np

from src.tracking.bytetrack_adapter import ByteTrackAdapter
from src.detection.models import DetectionResult


def test_bytetrack_adapter_creates_track():
    adapter = ByteTrackAdapter(
        track_high_thresh=0.2,
        track_low_thresh=0.05,
        new_track_thresh=0.1,
        match_thresh=0.5,
        fuse_score=False,
    )

    det = DetectionResult(
        bbox=np.array([10.0, 20.0, 50.0, 80.0]),
        confidence=0.9,
        class_id=0,
    )

    tracks = adapter.update([det])
    assert len(tracks) == 1
    track = tracks[0]
    assert track.track_id == 1
    assert np.allclose(track.bbox, det.bbox)

    # Calling update with no detections should not raise errors and can return empty list
    tracks_empty = adapter.update([])
    assert isinstance(tracks_empty, list)

    adapter.reset()
    tracks_after_reset = adapter.update([det])
    assert tracks_after_reset[0].track_id == 1  # ID 重新計算
