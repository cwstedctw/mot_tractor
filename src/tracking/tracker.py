"""
多目標追蹤器實作。
"""

from typing import List, Optional
import numpy as np
from ..detection.models import DetectionResult
from .models import Track, TrackState
from .algorithms import IoUAssociation, KalmanFilter


class MultiObjectTracker:
    """
    以偵測為基礎的多目標追蹤器。

    採用 tracking-by-detection 流程，整合資料關聯與軌跡生命週期管理。
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        use_kalman: bool = True
    ):
        """
        初始化追蹤器。

        Args:
            max_age: 未更新前允許保留的最大影格數
            min_hits: 軌跡確立前需要的命中次數
            iou_threshold: 偵測框與軌跡匹配的 IOU 閾值
            use_kalman: 是否啟用 Kalman 濾波預測
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.use_kalman = use_kalman

        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0

        # Initialize components
        self.associator = IoUAssociation(iou_threshold=iou_threshold)
        if use_kalman:
            self.motion_model = KalmanFilter()
        else:
            self.motion_model = None

    def update(self, detections: List[DetectionResult]) -> List[Track]:
        """
        以新偵測結果更新追蹤狀態。

        Args:
            detections: 當前影格的偵測清單

        Returns:
            已啟動的軌跡列表
        """
        self.frame_count += 1

        # Predict new locations of existing tracks
        self._predict()

        # Associate detections with existing tracks
        matches, unmatched_detections, unmatched_tracks = self._associate(detections)

        # Update matched tracks
        for track_idx, det_idx in matches:
            detection = detections[det_idx]
            self.tracks[track_idx].update(
                detection.bbox,
                detection.confidence
            )

        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            if det_idx < 0 or det_idx >= len(detections):
                continue
            self._create_track(detections[det_idx])

        # Mark unmatched tracks as missed
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed(self.max_age)

        # Remove dead tracks
        self._remove_dead_tracks()

        # Update track ages
        for track in self.tracks:
            track.age += 1

        return self.get_active_tracks()

    def _predict(self):
        """使用動態模型預測軌跡的下一位置。"""
        if self.motion_model is None:
            return

        for track in self.tracks:
            # TODO: Implement Kalman filter prediction
            # predicted_bbox = self.motion_model.predict(track)
            # track.bbox = predicted_bbox
            pass

    def _associate(self, detections: List[DetectionResult]):
        """
        將偵測結果與既有軌跡關聯。

        Args:
            detections: 當前影格偵測

        Returns:
            matches, unmatched_detections, unmatched_tracks
        """
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []

        if len(detections) == 0:
            return [], [], list(range(len(self.tracks)))

        # Compute cost matrix (1 - IOU)
        cost_matrix = np.zeros((len(self.tracks), len(detections)))
        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                iou = self._compute_iou(track.bbox, detection.bbox)
                cost_matrix[i, j] = 1 - iou

        # Perform association
        matches, unmatched_detections, unmatched_tracks = \
            self.associator.associate(cost_matrix, self.iou_threshold)

        return matches, unmatched_detections, unmatched_tracks

    def _compute_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """
        計算兩個外框的 IOU。

        Args:
            bbox1: 第一個外框 [x1, y1, x2, y2]
            bbox2: 第二個外框 [x1, y1, x2, y2]

        Returns:
            IOU 數值
        """
        # Intersection coordinates
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        # Intersection area
        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        # Union area
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def _create_track(self, detection: DetectionResult):
        """
        由偵測結果建立新軌跡。

        Args:
            detection: 用於建立的新偵測
        """
        track = Track(
            track_id=self.next_id,
            bbox=detection.bbox.copy(),
            class_id=detection.class_id,
            confidence=detection.confidence
        )
        self.tracks.append(track)
        self.next_id += 1

    def _remove_dead_tracks(self):
        """清除過期或已遺失的軌跡。"""
        self.tracks = [
            track for track in self.tracks
            if track.time_since_update < self.max_age
        ]

    def get_active_tracks(self) -> List[Track]:
        """
        取得已確認的有效軌跡清單。

        Returns:
            已確認軌跡列表
        """
        return [
            track for track in self.tracks
            if track.is_confirmed
        ]

    def get_all_tracks(self) -> List[Track]:
        """
        取得包含候選軌跡在內的完整軌跡列表。

        Returns:
            所有軌跡
        """
        return self.tracks

    def reset(self):
        """重置追蹤器狀態。"""
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
