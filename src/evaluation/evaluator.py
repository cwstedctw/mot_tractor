"""
MOT 評估流程實作。
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np
from .metrics import MOTMetrics


class MOTEvaluator:
    """
    多目標追蹤（MOT）表現評估器。

    支援 MOT17 資料格式並計算 MOTA、MOTP、IDF1 等指標。
    """

    def __init__(
        self,
        gt_path: Union[str, Path],
        pred_path: Union[str, Path],
        iou_threshold: float = 0.5
    ):
        """
        初始化評估器。

        Args:
            gt_path: 標註資料路徑
            pred_path: 預測結果路徑
            iou_threshold: 配對使用的 IOU 閾值
        """
        self.gt_path = Path(gt_path)
        self.pred_path = Path(pred_path)
        self.iou_threshold = iou_threshold

        self.gt_data = None
        self.pred_data = None

    def load_data(self):
        """載入標註與預測資料。"""
        # TODO: Implement data loading
        # Expected format: frame, id, x, y, w, h, conf, class, visibility
        pass

    def evaluate_sequence(self, sequence_name: str, overall_metrics: Optional[MOTMetrics] = None) -> MOTMetrics:
        """
        評估單一序列的追蹤結果。

        Args:
            sequence_name: 序列名稱（例如 'MOT17-02-DPM'）

        Returns:
            MOTMetrics 物件
        """
        # Load sequence data
        gt_file = self.gt_path / sequence_name / "gt" / "gt.txt"
        pred_file = self._get_prediction_file(sequence_name)

        if not gt_file.exists():
            raise FileNotFoundError(f"Ground truth file not found: {gt_file}")
        if not pred_file.exists():
            raise FileNotFoundError(f"Prediction file not found: {pred_file}")

        metrics = MOTMetrics()

        # Parse annotations
        gt_annotations = self._parse_annotations(gt_file)
        pred_annotations = self._parse_annotations(pred_file)

        frame_ids = sorted(set(gt_annotations.keys()) | set(pred_annotations.keys()))

        # Accumulate frame-by-frame metrics
        for frame_id in frame_ids:
            gt_boxes = gt_annotations.get(frame_id, [])
            pred_boxes = pred_annotations.get(frame_id, [])

            metrics.update(gt_boxes, pred_boxes, self.iou_threshold)
            if overall_metrics is not None:
                overall_metrics.update(gt_boxes, pred_boxes, self.iou_threshold)

        return metrics

    def evaluate_dataset(self, sequences: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
        """
        評估多個序列的追蹤結果。

        Args:
            sequences: 要評估的序列名稱清單；None 代表全部

        Returns:
            序列對應的指標字典
        """
        if sequences is None:
            sequences = self._get_all_sequences()

        results: Dict[str, Dict[str, float]] = {}
        overall_metrics = MOTMetrics()

        for seq_name in sequences:
            print(f"Evaluating {seq_name}...")
            seq_metrics = self.evaluate_sequence(seq_name, overall_metrics=overall_metrics)
            results[seq_name] = seq_metrics.compute()

        # Compute overall metrics
        results['OVERALL'] = overall_metrics.compute()

        return results

    def _parse_annotations(self, file_path: Path) -> Dict[int, List[Dict]]:
        """
        解析 MOT 標註格式。

        Args:
            file_path: 標註檔路徑

        Returns:
            frame_id 對應標註清單的字典
        """
        annotations = {}

        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 7:
                    continue

                frame_id = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6]) if len(parts) > 6 else 1.0

                if frame_id not in annotations:
                    annotations[frame_id] = []

                annotations[frame_id].append({
                    'id': track_id,
                    'bbox': np.array([x, y, x + w, y + h]),
                    'conf': conf
                })

        return annotations

    def _get_all_sequences(self) -> List[str]:
        """
        取得標註資料夾中的所有序列名稱。

        Returns:
            序列名稱清單
        """
        sequences = []
        if self.gt_path.exists():
            for seq_dir in self.gt_path.iterdir():
                if seq_dir.is_dir() and seq_dir.name.startswith('MOT17'):
                    sequences.append(seq_dir.name)
        return sorted(sequences)

    def export_results(self, results: Dict, output_path: Union[str, Path]):
        """
        輸出評估結果至檔案。

        Args:
            results: 評估結果
            output_path: 輸出路徑
        """
        import json
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {output_path}")

    def _get_prediction_file(self, sequence_name: str) -> Path:
        """
        找出序列對應的預測結果檔。

        Args:
            sequence_name: MOT 序列名稱

        Returns:
            預測檔案路徑
        """
        if self.pred_path.is_file():
            return self.pred_path

        candidates = [
            self.pred_path / f"{sequence_name}.txt",
            self.pred_path / f"{sequence_name}.mot",
            self.pred_path / f"{sequence_name}.csv",
            self.pred_path / "results.mot"
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        return self.pred_path / f"{sequence_name}.txt"
