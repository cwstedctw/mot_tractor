"""
用於繪製偵測與追蹤結果的視覺化工具。
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2
from ..detection.models import DetectionResult
from ..tracking.models import Track


def draw_detections(
    image: np.ndarray,
    detections: List[DetectionResult],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_conf: bool = True
) -> np.ndarray:
    """
    在影像上繪製偵測框。

    Args:
        image: 輸入影像
        detections: 偵測清單
        color: 外框的 BGR 顏色
        thickness: 線條粗細
        show_conf: 是否顯示信心值

    Returns:
        已標註的影像
    """
    img = image.copy()

    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox)

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # Draw label
        if show_conf:
            label = f"{det.class_name or det.class_id}: {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                img,
                (x1, y1 - label_size[1] - 5),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                img,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

    return img


def draw_tracks(
    image: np.ndarray,
    tracks: List[Track],
    thickness: int = 2,
    show_id: bool = True,
    show_trajectory: bool = True,
    trajectory_length: int = 30
) -> np.ndarray:
    """
    在影像上繪製追蹤結果。

    Args:
        image: 輸入影像
        tracks: 軌跡清單
        thickness: 線條粗細
        show_id: 是否顯示軌跡 ID
        show_trajectory: 是否繪出歷史軌跡
        trajectory_length: 顯示的歷史點數

    Returns:
        已標註的影像
    """
    img = image.copy()

    for track in tracks:
        # Generate unique color for each track
        color = get_color(track.track_id)

        x1, y1, x2, y2 = map(int, track.bbox)

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # Draw track ID
        if show_id:
            label = f"ID: {track.track_id}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                img,
                (x1, y1 - label_size[1] - 8),
                (x1 + label_size[0] + 5, y1),
                color,
                -1
            )
            cv2.putText(
                img,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # Draw trajectory
        if show_trajectory and len(track.history) > 1:
            points = track.history[-trajectory_length:]
            for i in range(len(points) - 1):
                pt1 = get_bbox_center(points[i])
                pt2 = get_bbox_center(points[i + 1])
                cv2.line(img, tuple(map(int, pt1)), tuple(map(int, pt2)), color, 2)

            # Draw center point
            center = get_bbox_center(track.bbox)
            cv2.circle(img, tuple(map(int, center)), 4, color, -1)

    return img


def get_color(track_id: int) -> Tuple[int, int, int]:
    """
    為軌跡 ID 產生一致的顏色。

    Args:
        track_id: 軌跡識別碼

    Returns:
        BGR 色彩三元組
    """
    # Use HSV for better color distribution
    hue = (track_id * 47) % 180  # Magic number for good distribution
    color_hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
    color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(map(int, color_bgr))


def get_bbox_center(bbox: np.ndarray) -> np.ndarray:
    """
    取得外框中心點。

    Args:
        bbox: 外框 [x1, y1, x2, y2]

    Returns:
        中心座標 [cx, cy]
    """
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])


def create_visualization(
    image: np.ndarray,
    detections: Optional[List[DetectionResult]] = None,
    tracks: Optional[List[Track]] = None,
    fps: Optional[float] = None,
    frame_id: Optional[int] = None
) -> np.ndarray:
    """
    建立包含偵測與追蹤資訊的視覺化畫面。

    Args:
        image: 輸入影像
        detections: 偵測結果（可選）
        tracks: 追蹤結果（可選）
        fps: 顯示的 FPS（可選）
        frame_id: 顯示的影格編號（可選）

    Returns:
        已標註的影像
    """
    img = image.copy()

    # Draw detections if provided
    if detections:
        img = draw_detections(img, detections)

    # Draw tracks if provided
    if tracks:
        img = draw_tracks(img, tracks)

    # Add info overlay
    info_texts = []
    if frame_id is not None:
        info_texts.append(f"Frame: {frame_id}")
    if fps is not None:
        info_texts.append(f"FPS: {fps:.1f}")
    if tracks is not None:
        info_texts.append(f"Tracks: {len(tracks)}")

    # Draw info on image
    y_offset = 30
    for text in info_texts:
        cv2.putText(
            img,
            text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
        y_offset += 30

    return img
