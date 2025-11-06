"""
MOT17 dataset loader and utilities.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class MOT17Dataset:
    """
    Loader for MOT17 dataset.

    Dataset structure:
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
        Initialize MOT17 dataset.

        Args:
            data_root: Root directory of MOT17 dataset
            split: Dataset split ('train' or 'test')
        """
        self.data_root = Path(data_root)
        self.split = split
        self.split_dir = self.data_root / split

        if not self.split_dir.exists():
            raise FileNotFoundError(f"Dataset split directory not found: {self.split_dir}")

        self.sequences = self._load_sequences()

    def _load_sequences(self) -> List[str]:
        """
        Load all sequence names from dataset.

        Returns:
            List of sequence names
        """
        sequences = []
        for seq_dir in self.split_dir.iterdir():
            if seq_dir.is_dir() and seq_dir.name.startswith('MOT17'):
                sequences.append(seq_dir.name)
        return sorted(sequences)

    def get_sequence_info(self, sequence_name: str) -> Dict:
        """
        Get metadata for a sequence.

        Args:
            sequence_name: Name of sequence

        Returns:
            Dictionary with sequence information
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
        Load ground truth annotations for a sequence.

        Args:
            sequence_name: Name of sequence

        Returns:
            Dictionary mapping frame_id to list of annotations
        """
        if self.split != 'train':
            raise ValueError("Annotations only available for training split")

        gt_path = self.split_dir / sequence_name / "gt" / "gt.txt"
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {gt_path}")

        return self._parse_gt_file(gt_path)

    def _parse_gt_file(self, gt_path: Path) -> Dict[int, List[Dict]]:
        """
        Parse MOT format ground truth file.

        Format: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>

        Args:
            gt_path: Path to gt.txt file

        Returns:
            Dictionary mapping frame_id to annotations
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
        Get path to image for specific frame.

        Args:
            sequence_name: Name of sequence
            frame_id: Frame number (1-indexed)

        Returns:
            Path to image file
        """
        img_dir = self.split_dir / sequence_name / "img1"
        img_path = img_dir / f"{frame_id:06d}.jpg"
        return img_path

    def __len__(self) -> int:
        """Get number of sequences."""
        return len(self.sequences)

    def __getitem__(self, idx: int) -> str:
        """Get sequence name by index."""
        return self.sequences[idx]
