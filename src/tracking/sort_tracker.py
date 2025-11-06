"""
SORT (Simple Online and Realtime Tracking) 追蹤器實作。

SORT 是一個經典的多目標追蹤演算法，結合 Kalman 濾波器進行狀態預測
與匈牙利演算法進行資料關聯。此實作示範如何將 SOTA 追蹤演算法整合至專案中。

參考論文: Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter as FilterPyKalmanFilter

from ..detection.models import DetectionResult
from .models import Track, TrackState


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """
    計算兩組 bounding boxes 之間的 IOU 矩陣。

    Args:
        bboxes1: shape (N, 4) - [x1, y1, x2, y2]
        bboxes2: shape (M, 4) - [x1, y1, x2, y2]

    Returns:
        iou_matrix: shape (N, M)
    """
    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.zeros((len(bboxes1), len(bboxes2)), dtype=float)

    # 計算交集面積
    xx1 = np.maximum(bboxes1[:, 0][:, None], bboxes2[:, 0])
    yy1 = np.maximum(bboxes1[:, 1][:, None], bboxes2[:, 1])
    xx2 = np.minimum(bboxes1[:, 2][:, None], bboxes2[:, 2])
    yy2 = np.minimum(bboxes1[:, 3][:, None], bboxes2[:, 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    intersection = w * h

    # 計算聯集面積
    area1 = (bboxes1[:, 2] - bboxes1[:, 0]) * (bboxes1[:, 3] - bboxes1[:, 1])
    area2 = (bboxes2[:, 2] - bboxes2[:, 0]) * (bboxes2[:, 3] - bboxes2[:, 1])
    union = area1[:, None] + area2 - intersection

    iou = intersection / (union + 1e-6)
    return iou


def convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """
    將 bounding box [x1, y1, x2, y2] 轉換為 SORT 使用的格式 [cx, cy, s, r]。

    其中:
        cx, cy: 中心點座標
        s: 面積 (scale)
        r: 寬高比 (aspect ratio)
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / (h + 1e-6)
    return np.array([cx, cy, s, r])


def convert_x_to_bbox(x: np.ndarray) -> np.ndarray:
    """
    將 SORT 格式 [cx, cy, s, r] 轉換回 bounding box [x1, y1, x2, y2]。
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / (w + 1e-6)
    x1 = x[0] - w / 2.0
    y1 = x[1] - h / 2.0
    x2 = x[0] + w / 2.0
    y2 = x[1] + h / 2.0
    return np.array([x1, y1, x2, y2])


class KalmanBoxTracker:
    """
    使用 Kalman 濾波器追蹤單一目標的 bounding box。

    狀態向量: [cx, cy, s, r, vx, vy, vs]
        - cx, cy: 中心點座標
        - s: 面積
        - r: 寬高比 (假設為常數)
        - vx, vy, vs: 速度分量
    """

    count = 0  # 全域計數器，用於產生唯一 track ID

    def __init__(self, bbox: np.ndarray, class_id: int, confidence: float):
        """
        初始化 Kalman 濾波器並設定初始 bounding box。

        Args:
            bbox: [x1, y1, x2, y2]
            class_id: 類別 ID
            confidence: 偵測信心值
        """
        # 定義等速模型 Kalman 濾波器: 7 維狀態, 4 維觀測
        self.kf = FilterPyKalmanFilter(dim_x=7, dim_z=4)

        # 狀態轉移矩陣 (等速模型)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])

        # 觀測矩陣
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        # 觀測雜訊協方差
        self.kf.R[2:, 2:] *= 10.0

        # 狀態協方差
        self.kf.P[4:, 4:] *= 1000.0  # 速度初始不確定性較高
        self.kf.P *= 10.0

        # 過程雜訊協方差
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        # 初始化狀態
        self.kf.x[:4] = convert_bbox_to_z(bbox).reshape((4, 1))

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.class_id = class_id
        self.confidence = confidence

    def update(self, bbox: np.ndarray, confidence: float):
        """
        使用觀測到的 bounding box 更新狀態。

        Args:
            bbox: [x1, y1, x2, y2]
            confidence: 偵測信心值
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.confidence = confidence
        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self) -> np.ndarray:
        """
        預測下一個時間步的狀態並回傳預測的 bounding box。

        Returns:
            predicted_bbox: [x1, y1, x2, y2]
        """
        # 確保面積不會變成負數
        if self.kf.x[2] + self.kf.x[6] <= 0:
            self.kf.x[6] = 0

        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        bbox = convert_x_to_bbox(self.kf.x.flatten())
        self.history.append(bbox)
        return bbox

    def get_state(self) -> np.ndarray:
        """
        回傳當前估計的 bounding box。

        Returns:
            bbox: [x1, y1, x2, y2]
        """
        return convert_x_to_bbox(self.kf.x.flatten())


class SORTTracker:
    """
    SORT 多目標追蹤器。

    此實作展示如何:
    1. 使用 Kalman 濾波器預測目標位置
    2. 透過 IOU + 匈牙利演算法進行資料關聯
    3. 管理軌跡生命週期 (建立、更新、刪除)

    Args:
        max_age: 軌跡最大遺失影格數，超過則刪除
        min_hits: 軌跡需連續命中多少次才會被輸出
        iou_threshold: IOU 匹配閾值
    """

    def __init__(
        self,
        max_age: int = 1,
        min_hits: int = 3,
        iou_threshold: float = 0.3
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

    def update(self, detections: List[DetectionResult]) -> List[Track]:
        """
        使用當前影格的偵測結果更新追蹤器。

        Args:
            detections: 偵測結果列表

        Returns:
            tracks: 當前有效的軌跡列表
        """
        self.frame_count += 1

        # 步驟 1: 為所有現有 trackers 進行預測
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()
            trks[t] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)

        # 刪除無效的 trackers
        for t in reversed(to_del):
            self.trackers.pop(t)
        trks = np.delete(trks, to_del, axis=0)

        # 步驟 2: 準備偵測資料
        if len(detections) > 0:
            dets = np.array([det.bbox for det in detections])
        else:
            dets = np.empty((0, 4))

        # 步驟 3: 使用匈牙利演算法進行關聯
        matched, unmatched_dets, unmatched_trks = self._associate_detections_to_trackers(
            dets, trks
        )

        # 步驟 4: 更新已匹配的 trackers
        for m in matched:
            det_idx, trk_idx = m[0], m[1]
            self.trackers[trk_idx].update(
                detections[det_idx].bbox,
                detections[det_idx].confidence
            )

        # 步驟 5: 為未匹配的偵測建立新 trackers
        for i in unmatched_dets:
            det = detections[i]
            trk = KalmanBoxTracker(
                det.bbox,
                det.class_id if det.class_id is not None else 0,
                det.confidence
            )
            self.trackers.append(trk)

        # 步驟 6: 刪除遺失過久的 trackers 並輸出有效軌跡
        ret: List[Track] = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1

            # 只輸出已建立且持續追蹤的軌跡
            if trk.time_since_update < 1 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                bbox = trk.get_state()
                ret.append(Track(
                    track_id=trk.id + 1,  # SORT track IDs 從 1 開始
                    bbox=bbox,
                    class_id=trk.class_id,
                    confidence=trk.confidence,
                    state=TrackState.CONFIRMED,
                    history=[bbox.copy()]
                ))

            # 刪除遺失過久的軌跡
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return ret

    def _associate_detections_to_trackers(
        self,
        detections: np.ndarray,
        trackers: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        使用匈牙利演算法將偵測與 trackers 進行關聯。

        Args:
            detections: shape (N, 4) - 偵測 bboxes
            trackers: shape (M, 4) - tracker 預測的 bboxes

        Returns:
            matched_indices: shape (K, 2) - 匹配的 (det_idx, trk_idx) 對
            unmatched_detections: shape (P,) - 未匹配的偵測索引
            unmatched_trackers: shape (Q,) - 未匹配的 tracker 索引
        """
        if len(trackers) == 0:
            return (
                np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty((0,), dtype=int)
            )

        # 計算 IOU 矩陣
        iou_matrix = iou_batch(detections, trackers)

        # 轉換為成本矩陣 (1 - IOU)
        cost_matrix = 1 - iou_matrix

        if min(iou_matrix.shape) > 0:
            # 使用匈牙利演算法求解最佳匹配
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_indices = np.stack([row_ind, col_ind], axis=1)
        else:
            matched_indices = np.empty((0, 2), dtype=int)

        # 找出未匹配的偵測
        unmatched_detections = []
        for d in range(len(detections)):
            if d not in matched_indices[:, 0]:
                unmatched_detections.append(d)

        # 找出未匹配的 trackers
        unmatched_trackers = []
        for t in range(len(trackers)):
            if t not in matched_indices[:, 1]:
                unmatched_trackers.append(t)

        # 過濾掉 IOU 過低的匹配
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < self.iou_threshold:
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m.reshape(1, 2))

        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.concatenate(matches, axis=0)

        return (
            matches,
            np.array(unmatched_detections),
            np.array(unmatched_trackers)
        )

    def reset(self):
        """重置追蹤器狀態。"""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0
