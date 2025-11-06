#!/usr/bin/env python3
"""
Generate baseline MOT17 tracking results using provided detections.

This script runs the project tracker over the official MOT17 detection
files to produce MOT-formatted prediction files that can be evaluated
with `python main.py --evaluate`.
"""

import argparse
import copy
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection.models import DetectionResult
from src.tracking.models import Track, TrackState
from src.tracking.tracker import MultiObjectTracker
from src.utils.io import save_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MOT17 tracking predictions from detection files."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/raw/MOT17",
        help="Path to MOT17 dataset root.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to process (train or test).",
    )
    parser.add_argument(
        "--sequences",
        type=str,
        nargs="*",
        default=None,
        help="Specific sequences to process (default: all MOT17-* in split).",
    )
    parser.add_argument(
        "--results",
        type=str,
        default="data/results",
        help="Directory to store generated MOT result files.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold applied after sigmoid calibration.",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=30,
        help="Maximum age for tracks without updates.",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Minimum hits required to confirm a track.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="IoU threshold for association.",
    )
    return parser.parse_args()


def sigmoid(score: float) -> float:
    """Map raw detector score to [0, 1] confidence."""
    return 1.0 / (1.0 + np.exp(-score))


def load_detections(
    det_file: Path, conf_threshold: float
) -> Dict[int, List[DetectionResult]]:
    """
    Load detections from MOT format file.

    Returns a mapping from frame index to detection list.
    """
    frames: Dict[int, List[DetectionResult]] = defaultdict(list)

    with det_file.open("r") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue

            frame_id = int(parts[0])
            x, y, w, h = map(float, parts[2:6])
            score = float(parts[6])
            confidence = sigmoid(score)

            if confidence < conf_threshold:
                continue

            bbox = np.array([x, y, x + w, y + h], dtype=np.float32)
            detection = DetectionResult(
                bbox=bbox,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                class_id=0,
            )
            frames[frame_id].append(detection)

    return frames


def clone_tracks(tracks: Iterable[Track]) -> List[Track]:
    """Create deep copies of tracks for serialization."""
    return [copy.deepcopy(track) for track in tracks]


def run_sequence(
    sequence_dir: Path,
    results_dir: Path,
    tracker: MultiObjectTracker,
    conf_threshold: float,
) -> None:
    det_file = sequence_dir / "det" / "det.txt"
    if not det_file.exists():
        print(f"[WARN] Detection file missing: {det_file}")
        return

    detections = load_detections(det_file, conf_threshold)
    if not detections:
        print(f"[WARN] No detections found in {det_file}")
        return

    max_frame = max(detections.keys())
    seq_name = sequence_dir.name
    tracker.reset()

    frame_results: Dict[int, List[Track]] = {}
    for frame_id in range(1, max_frame + 1):
        frame_detections = detections.get(frame_id, [])
        tracker.update(frame_detections)

        active_tracks = [
            track
            for track in tracker.get_all_tracks()
            if track.state != TrackState.LOST and track.time_since_update == 0
        ]
        frame_results[frame_id] = clone_tracks(active_tracks)

    output_path = results_dir / f"{seq_name}.txt"
    save_results(frame_results, output_path, format="mot")


def discover_sequences(split_dir: Path) -> List[Path]:
    """Return sorted sequence directories matching MOT17 pattern."""
    sequences = [
        path for path in split_dir.iterdir() if path.is_dir() and path.name.startswith("MOT17")
    ]
    return sorted(sequences, key=lambda p: p.name)


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset)
    split_dir = dataset_root / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    if args.sequences:
        sequence_dirs = [split_dir / name for name in args.sequences]
    else:
        sequence_dirs = discover_sequences(split_dir)

    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    tracker = MultiObjectTracker(
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
        use_kalman=False,
    )

    for seq_dir in sequence_dirs:
        if not seq_dir.exists():
            print(f"[WARN] Sequence directory missing: {seq_dir}")
            continue
        print(f"Processing {seq_dir.name}...")
        run_sequence(seq_dir, results_dir, tracker, args.conf_threshold)


if __name__ == "__main__":
    main()
