"""
追蹤演算法與工具。
"""

from typing import Tuple, List
import numpy as np
from scipy.optimize import linear_sum_assignment


class IoUAssociation:
    """使用 IOU 與匈牙利演算法進行資料關聯。"""

    def __init__(self, iou_threshold: float = 0.3):
        """
        初始化 IOU 配對器。

        Args:
            iou_threshold: 視為有效匹配的最低 IOU
        """
        self.iou_threshold = iou_threshold

    def associate(
        self,
        cost_matrix: np.ndarray,
        min_iou: float
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        使用匈牙利演算法進行資料關聯。

        Args:
            cost_matrix: 成本矩陣 (軌跡 x 偵測)，使用 1 - IOU
            min_iou: 視為有效匹配的最小 IOU

        Returns:
            (matches, unmatched_detections, unmatched_tracks)
        """
        if cost_matrix.size == 0:
            tracks = list(range(cost_matrix.shape[0]))
            detections = list(range(cost_matrix.shape[1]))
            return [], detections, tracks

        # Hungarian algorithm
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        max_cost = 1.0 - min_iou
        matches: List[Tuple[int, int]] = []
        unmatched_tracks = set(range(cost_matrix.shape[0]))
        unmatched_detections = set(range(cost_matrix.shape[1]))

        for row, col in zip(row_indices, col_indices):
            if cost_matrix[row, col] <= max_cost:
                matches.append((row, col))
                unmatched_tracks.discard(row)
                unmatched_detections.discard(col)

        return (
            matches,
            sorted(unmatched_detections),
            sorted(unmatched_tracks)
        )


class KalmanFilter:
    """
    用於外框追蹤的 Kalman 濾波器。

    狀態向量: [x, y, w, h, vx, vy, vw, vh]
    其中 (x, y) 為中心，(w, h) 為尺寸，v* 為速度。
    """

    def __init__(self):
        """初始化 Kalman 濾波器。"""
        self.dt = 1.0  # Time step

        # State transition matrix
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        # Measurement matrix (we only observe position and size)
        self.H = np.zeros((4, 8))
        for i in range(4):
            self.H[i, i] = 1.0

        # Process noise covariance
        self.Q = np.eye(8) * 0.01

        # Measurement noise covariance
        self.R = np.eye(4) * 1.0

        # State covariance
        self.P = np.eye(8) * 10.0

        # State vector
        self.x = np.zeros(8)

    def predict(self, track) -> np.ndarray:
        """
        預測下一個狀態。

        Args:
            track: 含目前狀態的軌跡

        Returns:
            預測外框 [x1, y1, x2, y2]
        """
        # TODO: Implement Kalman prediction
        # For now, just return current bbox
        return track.bbox

    def update(self, measurement: np.ndarray):
        """
        以量測更新狀態。

        Args:
            measurement: 觀測外框 [x, y, w, h]
        """
        # TODO: Implement Kalman update
        pass

    @staticmethod
    def bbox_to_state(bbox: np.ndarray) -> np.ndarray:
        """
        將外框 [x1, y1, x2, y2] 轉為狀態 [x, y, w, h]。

        Args:
            bbox: 外框

        Returns:
            狀態向量 [x, y, w, h]
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2
        y = bbox[1] + h / 2
        return np.array([x, y, w, h])

    @staticmethod
    def state_to_bbox(state: np.ndarray) -> np.ndarray:
        """
        將狀態 [x, y, w, h] 轉為外框 [x1, y1, x2, y2]。

        Args:
            state: 狀態向量

        Returns:
            外框 [x1, y1, x2, y2]
        """
        x, y, w, h = state[:4]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return np.array([x1, y1, x2, y2])
