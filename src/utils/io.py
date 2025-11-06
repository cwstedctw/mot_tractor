"""
結果儲存與載入的 I/O 工具。
"""

from pathlib import Path
from typing import Dict, List, Union
import json
import csv
import numpy as np
from ..tracking.models import Track


def save_results(
    tracks: Dict[int, List[Track]],
    output_path: Union[str, Path],
    format: str = 'mot'
):
    """
    將追蹤結果寫入檔案。

    Args:
        tracks: frame_id 對應軌跡列表的字典
        output_path: 輸出路徑
        format: 輸出格式 ('mot', 'json', 'csv')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == 'mot':
        save_mot_format(tracks, output_path)
    elif format == 'json':
        save_json_format(tracks, output_path)
    elif format == 'csv':
        save_csv_format(tracks, output_path)
    else:
        raise ValueError(f"Unsupported format: {format}")

    print(f"Results saved to: {output_path}")


def save_mot_format(tracks: Dict[int, List[Track]], output_path: Path):
    """
    以 MOT Challenge 格式輸出結果。

    格式: <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <x>, <y>, <z>

    Args:
        tracks: 影格對軌跡的對應
        output_path: 輸出檔
    """
    with open(output_path, 'w') as f:
        for frame_id in sorted(tracks.keys()):
            for track in tracks[frame_id]:
                x1, y1, x2, y2 = track.bbox
                w = x2 - x1
                h = y2 - y1

                # MOT format: frame, id, x, y, w, h, conf, -1, -1, -1
                line = f"{frame_id},{track.track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f}," \
                       f"{track.confidence:.2f},-1,-1,-1\n"
                f.write(line)


def save_json_format(tracks: Dict[int, List[Track]], output_path: Path):
    """
    以 JSON 格式儲存結果。

    Args:
        tracks: 影格對軌跡的對應
        output_path: 輸出檔案
    """
    results = {}
    for frame_id, frame_tracks in tracks.items():
        results[str(frame_id)] = [track.to_dict() for track in frame_tracks]

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)


def save_csv_format(tracks: Dict[int, List[Track]], output_path: Path):
    """
    以 CSV 格式儲存結果。

    Args:
        tracks: 影格對軌跡的對應
        output_path: 輸出檔案
    """
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'track_id', 'x1', 'y1', 'x2', 'y2', 'confidence', 'state'])

        for frame_id in sorted(tracks.keys()):
            for track in tracks[frame_id]:
                writer.writerow([
                    frame_id,
                    track.track_id,
                    track.bbox[0],
                    track.bbox[1],
                    track.bbox[2],
                    track.bbox[3],
                    track.confidence,
                    track.state.name
                ])


def load_results(file_path: Union[str, Path], format: str = 'mot') -> Dict[int, List[Dict]]:
    """
    從檔案讀取追蹤結果。

    Args:
        file_path: 檔案路徑
        format: 檔案格式 ('mot', 'json', 'csv')

    Returns:
        frame_id 對應軌跡字典清單
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if format == 'mot':
        return load_mot_format(file_path)
    elif format == 'json':
        return load_json_format(file_path)
    elif format == 'csv':
        return load_csv_format(file_path)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_mot_format(file_path: Path) -> Dict[int, List[Dict]]:
    """
    讀取 MOT 格式結果。

    Args:
        file_path: MOT 檔案

    Returns:
        frame_id 對應軌跡資料
    """
    results = {}

    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                continue

            frame_id = int(parts[0])
            track_id = int(parts[1])
            x, y, w, h = map(float, parts[2:6])
            conf = float(parts[6])

            if frame_id not in results:
                results[frame_id] = []

            results[frame_id].append({
                'track_id': track_id,
                'bbox': np.array([x, y, x + w, y + h]),
                'confidence': conf
            })

    return results


def load_json_format(file_path: Path) -> Dict[int, List[Dict]]:
    """
    讀取 JSON 格式結果。

    Args:
        file_path: JSON 檔案

    Returns:
        frame_id 對應軌跡資料
    """
    with open(file_path, 'r') as f:
        data = json.load(f)

    results = {}
    for frame_str, tracks in data.items():
        frame_id = int(frame_str)
        results[frame_id] = tracks

    return results


def load_csv_format(file_path: Path) -> Dict[int, List[Dict]]:
    """
    讀取 CSV 格式結果。

    Args:
        file_path: CSV 檔案

    Returns:
        frame_id 對應軌跡資料
    """
    results = {}

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_id = int(row['frame'])
            track_id = int(row['track_id'])

            if frame_id not in results:
                results[frame_id] = []

            results[frame_id].append({
                'track_id': track_id,
                'bbox': np.array([
                    float(row['x1']),
                    float(row['y1']),
                    float(row['x2']),
                    float(row['y2'])
                ]),
                'confidence': float(row['confidence'])
            })

    return results
