"""
使用 motmetrics 計算 MOT 指標。
"""

from typing import Dict, List
import numpy as np
import motmetrics as mm


class MOTMetrics:
    """
    封裝 motmetrics，累積並輸出 MOT 指標。
    """

    def __init__(self):
        self.accumulator = mm.MOTAccumulator(auto_id=True)
        self.metrics_handler = mm.metrics.create()

    def update(self, gt_objects: List[Dict], pred_objects: List[Dict], iou_threshold: float = 0.5):
        """
        將單一影格的標註與預測寫入累加器。

        Args:
            gt_objects: 含 'id' 與 'bbox' 的標註物件
            pred_objects: 含 'id' 或 'track_id' 的預測物件
            iou_threshold: 視為匹配的最小 IOU
        """
        gt_ids = [obj['id'] for obj in gt_objects]
        pred_ids = [obj.get('id', obj.get('track_id')) for obj in pred_objects]

        gt_bboxes = [obj['bbox'] for obj in gt_objects]
        pred_bboxes = [obj['bbox'] for obj in pred_objects]

        if gt_bboxes and pred_bboxes:
            distances = mm.distances.iou_matrix(gt_bboxes, pred_bboxes, max_iou=iou_threshold)
        else:
            distances = np.full((len(gt_bboxes), len(pred_bboxes)), np.nan)

        self.accumulator.update(gt_ids, pred_ids, distances)

    def compute(self) -> Dict[str, float]:
        """
        自累積資料計算指標。

        Returns:
            指標名稱與數值的字典
        """
        metrics = [
            'num_frames',
            'num_objects',
            'num_predictions',
            'mota',
            'motp',
            'idf1',
            'precision',
            'recall',
            'mostly_tracked',
            'mostly_lost',
            'num_false_positives',
            'num_misses',
            'num_switches',
            'num_fragmentations'
        ]

        summary = self.metrics_handler.compute(
            self.accumulator,
            metrics=metrics,
            name='accumulator'
        )
        row = summary.loc['accumulator']

        def to_percentage(value: float) -> float:
            return float(value) * 100.0 if not np.isnan(value) else 0.0

        def to_float(value) -> float:
            return float(value) if not np.isnan(value) else 0.0

        frames = to_float(row['num_frames'])
        fp_count = to_float(row['num_false_positives'])
        far = fp_count / frames if frames > 0 else 0.0

        return {
            'MOTA': to_percentage(row['mota']),
            'MOTP': to_percentage(row['motp']),
            'IDF1': to_percentage(row['idf1']),
            'Precision': to_percentage(row['precision']),
            'Recall': to_percentage(row['recall']),
            'FAR': far,
            'MT': to_float(row['mostly_tracked']),
            'ML': to_float(row['mostly_lost']),
            'FP': to_float(row['num_false_positives']),
            'FN': to_float(row['num_misses']),
            'IDs': to_float(row['num_switches']),
            'Frag': to_float(row['num_fragmentations']),
            'GT': to_float(row['num_objects']),
            'Pred': to_float(row['num_predictions']),
            'Frames': to_float(row['num_frames'])
        }

    def reset(self):
        """重置累加器。"""
        self.__init__()
