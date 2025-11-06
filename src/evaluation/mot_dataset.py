"""
MOT17 資料載入工具。
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class MOT17Dataset:
    """
    MOT17 資料集讀取器。

    資料結構：
    MOT17/
        train/
            MOT17-02-DPM/
                gt/
                    gt.txt
                img1/
                    000001.jpg
                    ...
                seqinfo.ini
            MOT17-02-FRCNN/
            ...
        test/
            ...
    """

    def __init__(self, data_root: Path, split: str = 'train'):
        """
        初始化 MOT17 資料集讀取器。

        Args:
            data_root: MOT17 根目錄
            split: 使用的資料切分 ('train' 或 'test')
        """
        self.data_root = Path(data_root)
        self.split = split
        self.split_dir = self.data_root / split

        if not self.split_dir.exists():
            raise FileNotFoundError(f"Dataset split directory not found: {self.split_dir}")

        self.sequences = self._load_sequences()

    def _load_sequences(self) -> List[str]:
        """
        讀取資料集中所有序列名稱。

        Returns:
            序列名稱清單
        """
        sequences = []
        for seq_dir in self.split_dir.iterdir():
            if seq_dir.is_dir() and seq_dir.name.startswith('MOT17'):
                sequences.append(seq_dir.name)
        return sorted(sequences)

    def get_sequence_info(self, sequence_name: str) -> Dict:
        """
        取得單一序列的中繼資訊。

        Args:
            sequence_name: 序列名稱

        Returns:
            序列資訊字典
        """
        seq_dir = self.split_dir / sequence_name
        seqinfo_path = seq_dir / "seqinfo.ini"

        info = {
            'name': sequence_name,
            'path': seq_dir,
            'img_dir': seq_dir / "img1",
            'gt_path': seq_dir / "gt" / "gt.txt" if self.split == 'train' else None
        }

        # Parse seqinfo.ini if exists
        if seqinfo_path.exists():
            with open(seqinfo_path, 'r') as f:
                for line in f:
                    if '=' in line:
                        key, value = line.strip().split('=')
                        key = key.strip()
                        value = value.strip()
                        if key in ['seqLength', 'imWidth', 'imHeight', 'frameRate']:
                            info[key] = int(value) if key != 'frameRate' else float(value)

        return info

    def load_annotations(self, sequence_name: str) -> Dict[int, List[Dict]]:
        """
        讀取序列的標註資料。

        Args:
            sequence_name: 序列名稱

        Returns:
            frame_id 對應標註清單
        """
        if self.split != 'train':
            raise ValueError("Annotations only available for training split")

        gt_path = self.split_dir / sequence_name / "gt" / "gt.txt"
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {gt_path}")

        return self._parse_gt_file(gt_path)

    def _parse_gt_file(self, gt_path: Path) -> Dict[int, List[Dict]]:
        """
        解析 MOT 標註檔。

        格式: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>

        Args:
            gt_path: gt.txt 路徑

        Returns:
            frame_id 對應標註資料
        """
        annotations = {}

        with open(gt_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 10:
                    continue

                frame_id = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6])
                class_id = int(parts[7])
                visibility = float(parts[8])

                # Filter out non-pedestrian and low visibility objects
                # Class 1 is pedestrian, visibility > 0 means at least partially visible
                if class_id != 1 or visibility <= 0:
                    continue

                if frame_id not in annotations:
                    annotations[frame_id] = []

                annotations[frame_id].append({
                    'id': track_id,
                    'bbox': np.array([x, y, x + w, y + h]),  # Convert to [x1, y1, x2, y2]
                    'conf': conf,
                    'visibility': visibility
                })

        return annotations

    def get_image_path(self, sequence_name: str, frame_id: int) -> Path:
        """
        取得指定影格的影像路徑。

        Args:
            sequence_name: 序列名稱
            frame_id: 影格編號（1 起算）

        Returns:
            影像路徑
        """
        img_dir = self.split_dir / sequence_name / "img1"
        img_path = img_dir / f"{frame_id:06d}.jpg"
        return img_path

    def __len__(self) -> int:
        """回傳序列數量。"""
        return len(self.sequences)

    def __getitem__(self, idx: int) -> str:
        """依索引取得序列名稱。"""
        return self.sequences[idx]
