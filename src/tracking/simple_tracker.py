"""
簡易示範用追蹤器：每個偵測都直接成立一條新軌跡。

這個類別主要用來教學與測試，可搭配 `tracking.implementation`
指定為 `src.tracking.simple_tracker.SimpleTracker` 來切換。
"""

from typing import List

from .models import Track, TrackState
from ..detection.models import DetectionResult


class SimpleTracker:
    """
    最基礎的追蹤器，只根據偵測結果建立獨立軌跡，不做跨影格匹配。
    """

    def __init__(self, min_confidence: float = 0.0):
        """
        Args:
            min_confidence: 偵測信心值低於此閾值會被忽略
        """
        self.min_confidence = min_confidence
        self.next_id = 1
        self.frame_count = 0

    def update(self, detections: List[DetectionResult]) -> List[Track]:
        """
        根據偵測結果建立新軌跡，每個偵測對應一條軌跡。
        """
        self.frame_count += 1

        tracks: List[Track] = []
        for det in detections:
            if det.confidence < self.min_confidence:
                continue

            track = Track(
                track_id=self.next_id,
                bbox=det.bbox.copy(),
                class_id=det.class_id,
                confidence=det.confidence,
                state=TrackState.CONFIRMED,
                history=[det.bbox.copy()],
                hits=1,
                age=1,
                time_since_update=0,
            )
            tracks.append(track)
            self.next_id += 1

        return tracks

    def reset(self):
        """重置追蹤器狀態。"""
        self.next_id = 1
        self.frame_count = 0
