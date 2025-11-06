"""
Tracking algorithms and utilities.
"""

from typing import Tuple, List
import numpy as np
from scipy.optimize import linear_sum_assignment


class IoUAssociation:
    """Data association using IOU-based matching with Hungarian algorithm."""

    def __init__(self, iou_threshold: float = 0.3):
        """
        Initialize IOU association.

        Args:
            iou_threshold: Minimum IOU for valid match
        """
        self.iou_threshold = iou_threshold

    def associate(
        self,
        cost_matrix: np.ndarray,
        threshold: float
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Perform data association using Hungarian algorithm.

        Args:
            cost_matrix: Cost matrix (tracks x detections)
            threshold: Maximum cost for valid match

        Returns:
            Tuple of (matches, unmatched_detections, unmatched_tracks)
            where matches is list of (track_idx, detection_idx) tuples
        """
        if cost_matrix.size == 0:
            return [], list(range(cost_matrix.shape[1])), list(range(cost_matrix.shape[0]))

        # Hungarian algorithm
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        # Filter matches by threshold
        matches = []
        unmatched_tracks = []
        unmatched_detections = list(range(cost_matrix.shape[1]))

        for row, col in zip(row_indices, col_indices):
            if cost_matrix[row, col] < threshold:
                matches.append((row, col))
                if col in unmatched_detections:
                    unmatched_detections.remove(col)
            else:
                unmatched_tracks.append(row)

        # Add unmatched tracks
        for i in range(cost_matrix.shape[0]):
            if i not in row_indices:
                unmatched_tracks.append(i)

        return matches, unmatched_detections, unmatched_tracks


class KalmanFilter:
    """
    Kalman filter for tracking bounding boxes.

    State vector: [x, y, w, h, vx, vy, vw, vh]
    where (x, y) is center, (w, h) is size, and v* are velocities.
    """

    def __init__(self):
        """Initialize Kalman filter."""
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
        Predict next state.

        Args:
            track: Track object with current state

        Returns:
            Predicted bounding box [x1, y1, x2, y2]
        """
        # TODO: Implement Kalman prediction
        # For now, just return current bbox
        return track.bbox

    def update(self, measurement: np.ndarray):
        """
        Update state with new measurement.

        Args:
            measurement: Observed bounding box [x, y, w, h]
        """
        # TODO: Implement Kalman update
        pass

    @staticmethod
    def bbox_to_state(bbox: np.ndarray) -> np.ndarray:
        """
        Convert bbox [x1, y1, x2, y2] to state [x, y, w, h].

        Args:
            bbox: Bounding box

        Returns:
            State vector [x, y, w, h]
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2
        y = bbox[1] + h / 2
        return np.array([x, y, w, h])

    @staticmethod
    def state_to_bbox(state: np.ndarray) -> np.ndarray:
        """
        Convert state [x, y, w, h] to bbox [x1, y1, x2, y2].

        Args:
            state: State vector

        Returns:
            Bounding box [x1, y1, x2, y2]
        """
        x, y, w, h = state[:4]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return np.array([x1, y1, x2, y2])
