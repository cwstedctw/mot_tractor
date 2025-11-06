"""
ByteTrack 追蹤器封裝。

使用 Ultralytics YOLOv8 內建的 BYTETracker 演算法，示範如何將 SOTA
追蹤器整合進本專案。
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import List

import numpy as np

from ultralytics.trackers.byte_tracker import BYTETracker

from ..detection.models import DetectionResult
from .models import Track, TrackState


def _xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, w, h]."""
    if xyxy.size == 0:
        return xyxy.reshape(0, 4)
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    cx = xyxy[:, 0] + 0.5 * w
    cy = xyxy[:, 1] + 0.5 * h
    return np.stack([cx, cy, w, h], axis=1)


@dataclass
class _ByteTrackDetections:
    """Minimal結構，提供 BYTETracker 所需的屬性與切片行為。"""

    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    def __post_init__(self):
        self.xyxy = np.asarray(self.xyxy, dtype=float)
        self.conf = np.asarray(self.conf, dtype=float)
        self.cls = np.asarray(self.cls, dtype=float)
        self.xywh = _xyxy_to_xywh(self.xyxy)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> "_ByteTrackDetections":
        return _ByteTrackDetections(self.xyxy[idx], self.conf[idx], self.cls[idx])

    @classmethod
    def empty(cls) -> "_ByteTrackDetections":
        zeros = np.zeros((0, 4), dtype=float)
        return cls(zeros, np.zeros(0, dtype=float), np.zeros(0, dtype=float))


class ByteTrackAdapter:
    """
    透過 BYTETracker 進行追蹤。

    Args:
        track_high_thresh: 高分數門檻，超過者進行一階匹配
        track_low_thresh: 低分數門檻
        new_track_thresh: 建立新軌跡的最低信心值
        track_buffer: 允許遺失的影格數
        match_thresh: IOU 匹配閾值
        fuse_score: 是否融合分數
        frame_rate: 預期輸入影片 FPS
    """

    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
        frame_rate: int = 30,
    ):
        self.args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        self.tracker = BYTETracker(args=self.args, frame_rate=frame_rate)

    def update(self, detections: List[DetectionResult]) -> List[Track]:
        """
        將偵測結果轉換為 BYTETracker 支援的格式並更新，回傳當前有效軌跡。
        """
        if len(detections) == 0:
            bt_dets = _ByteTrackDetections.empty()
        else:
            xyxy = np.vstack([det.bbox for det in detections]).astype(float)
            conf = np.array([det.confidence for det in detections], dtype=float)
            cls = np.array([det.class_id if det.class_id is not None else 0 for det in detections], dtype=float)
            bt_dets = _ByteTrackDetections(xyxy, conf, cls)

        tracks_array = self.tracker.update(bt_dets)
        tracks: List[Track] = []
        for row in tracks_array:
            # row: [x1, y1, x2, y2, track_id, score, cls, det_idx]
            bbox = row[:4].astype(float)
            track_id = int(row[4])
            score = float(row[5])
            cls_id = int(row[6])

            tracks.append(
                Track(
                    track_id=track_id,
                    bbox=bbox,
                    class_id=cls_id,
                    confidence=score,
                    state=TrackState.CONFIRMED,
                    history=[bbox.copy()],
                )
            )
        return tracks

    def reset(self):
        """重置內部 BYTETracker 狀態。"""
        self.tracker.reset()
