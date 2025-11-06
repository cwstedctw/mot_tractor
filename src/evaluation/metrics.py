"""
MOT metrics computation.
"""

from typing import Dict, List
import numpy as np


class MOTMetrics:
    """
    Computes Multi-Object Tracking metrics.

    Implements standard MOT challenge metrics:
    - MOTA: Multi-Object Tracking Accuracy
    - MOTP: Multi-Object Tracking Precision
    - IDF1: ID F1 Score
    - MT: Mostly Tracked targets
    - ML: Mostly Lost targets
    - FP: False Positives
    - FN: False Negatives
    - IDs: ID Switches
    - Frag: Fragmentations
    """

    def __init__(self):
        """Initialize metric accumulators."""
        self.num_frames = 0
        self.num_gt = 0
        self.num_pred = 0

        # Basic counts
        self.tp = 0  # True Positives (matches)
        self.fp = 0  # False Positives
        self.fn = 0  # False Negatives (misses)
        self.id_switches = 0

        # For MOTP
        self.sum_iou = 0.0

        # For IDF1
        self.idfp = 0  # ID False Positives
        self.idfn = 0  # ID False Negatives
        self.idtp = 0  # ID True Positives

        # Track trajectory analysis
        self.gt_trajectories = {}
        self.pred_trajectories = {}

    def update(self, gt_objects: List[Dict], pred_objects: List[Dict], iou_threshold: float = 0.5):
        """
        Update metrics with frame results.

        Args:
            gt_objects: Ground truth objects in frame
            pred_objects: Predicted objects in frame
            iou_threshold: IOU threshold for matching
        """
        self.num_frames += 1
        self.num_gt += len(gt_objects)
        self.num_pred += len(pred_objects)

        if len(gt_objects) == 0 and len(pred_objects) == 0:
            return

        # Handle edge cases
        if len(gt_objects) == 0:
            self.fp += len(pred_objects)
            return

        if len(pred_objects) == 0:
            self.fn += len(gt_objects)
            return

        # Compute IOU matrix
        iou_matrix = self._compute_iou_matrix(gt_objects, pred_objects)

        # Match predictions to ground truth
        matches, unmatched_gt, unmatched_pred = self._match_detections(
            iou_matrix, iou_threshold
        )

        # Update counts
        self.tp += len(matches)
        self.fp += len(unmatched_pred)
        self.fn += len(unmatched_gt)

        # Update MOTP
        for gt_idx, pred_idx in matches:
            self.sum_iou += iou_matrix[gt_idx, pred_idx]

        # Track ID switches
        self._update_id_switches(gt_objects, pred_objects, matches)

    def compute(self) -> Dict[str, float]:
        """
        Compute final metrics.

        Returns:
            Dictionary of metric names to values
        """
        # Avoid division by zero
        eps = 1e-10

        # MOTA: Multi-Object Tracking Accuracy
        # MOTA = 1 - (FN + FP + IDs) / GT
        mota = 1.0 - (self.fn + self.fp + self.id_switches) / (self.num_gt + eps)

        # MOTP: Multi-Object Tracking Precision
        # Average IOU of matched objects
        motp = self.sum_iou / (self.tp + eps)

        # Precision and Recall
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)

        # F1 Score
        f1 = 2 * precision * recall / (precision + recall + eps)

        # IDF1: ID F1 Score
        # TODO: Implement proper IDF1 calculation with ID matching
        idf1 = 0.0

        # FAR: False Alarm Rate
        far = self.fp / (self.num_frames + eps)

        # MT and ML (need trajectory analysis)
        mt = 0  # Mostly Tracked
        ml = 0  # Mostly Lost

        return {
            'MOTA': mota * 100,  # Convert to percentage
            'MOTP': motp * 100,
            'IDF1': idf1 * 100,
            'Precision': precision * 100,
            'Recall': recall * 100,
            'F1': f1 * 100,
            'FAR': far,
            'MT': mt,
            'ML': ml,
            'FP': self.fp,
            'FN': self.fn,
            'IDs': self.id_switches,
            'TP': self.tp,
            'GT': self.num_gt,
            'Pred': self.num_pred
        }

    def _compute_iou_matrix(self, gt_objects: List[Dict], pred_objects: List[Dict]) -> np.ndarray:
        """
        Compute IOU matrix between ground truth and predictions.

        Args:
            gt_objects: Ground truth objects
            pred_objects: Predicted objects

        Returns:
            IOU matrix of shape (num_gt, num_pred)
        """
        num_gt = len(gt_objects)
        num_pred = len(pred_objects)
        iou_matrix = np.zeros((num_gt, num_pred))

        for i, gt_obj in enumerate(gt_objects):
            for j, pred_obj in enumerate(pred_objects):
                iou_matrix[i, j] = self._compute_iou(gt_obj['bbox'], pred_obj['bbox'])

        return iou_matrix

    def _compute_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """
        Compute IOU between two bounding boxes.

        Args:
            bbox1: First bbox [x1, y1, x2, y2]
            bbox2: Second bbox [x1, y1, x2, y2]

        Returns:
            IOU score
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

    def _match_detections(self, iou_matrix: np.ndarray, threshold: float):
        """
        Match detections to ground truth using greedy matching.

        Args:
            iou_matrix: IOU matrix
            threshold: Minimum IOU for valid match

        Returns:
            Tuple of (matches, unmatched_gt, unmatched_pred)
        """
        matches = []
        matched_gt = set()
        matched_pred = set()

        # Greedy matching: iterate through IOUs in descending order
        iou_flat = iou_matrix.flatten()
        indices = np.argsort(-iou_flat)  # Sort descending

        for idx in indices:
            gt_idx = idx // iou_matrix.shape[1]
            pred_idx = idx % iou_matrix.shape[1]
            iou = iou_matrix[gt_idx, pred_idx]

            if iou < threshold:
                break

            if gt_idx not in matched_gt and pred_idx not in matched_pred:
                matches.append((gt_idx, pred_idx))
                matched_gt.add(gt_idx)
                matched_pred.add(pred_idx)

        unmatched_gt = [i for i in range(iou_matrix.shape[0]) if i not in matched_gt]
        unmatched_pred = [i for i in range(iou_matrix.shape[1]) if i not in matched_pred]

        return matches, unmatched_gt, unmatched_pred

    def _update_id_switches(self, gt_objects: List[Dict], pred_objects: List[Dict], matches: List):
        """
        Update ID switch count.

        Args:
            gt_objects: Ground truth objects
            pred_objects: Predicted objects
            matches: List of (gt_idx, pred_idx) matches
        """
        # TODO: Implement proper ID switch detection
        # For now, this is a placeholder
        pass

    def reset(self):
        """Reset all metric accumulators."""
        self.__init__()
