"""
Visualization utilities for drawing detections and tracks.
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
    Draw detection bounding boxes on image.

    Args:
        image: Input image
        detections: List of detections
        color: BGR color for boxes
        thickness: Line thickness
        show_conf: Whether to show confidence scores

    Returns:
        Image with drawn detections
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
    Draw tracking results on image.

    Args:
        image: Input image
        tracks: List of tracks
        thickness: Line thickness
        show_id: Whether to show track IDs
        show_trajectory: Whether to draw trajectory history
        trajectory_length: Maximum number of points in trajectory

    Returns:
        Image with drawn tracks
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
    Generate consistent color for track ID.

    Args:
        track_id: Track identifier

    Returns:
        BGR color tuple
    """
    # Use HSV for better color distribution
    hue = (track_id * 47) % 180  # Magic number for good distribution
    color_hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
    color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(map(int, color_bgr))


def get_bbox_center(bbox: np.ndarray) -> np.ndarray:
    """
    Get center point of bounding box.

    Args:
        bbox: Bounding box [x1, y1, x2, y2]

    Returns:
        Center point [cx, cy]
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
    Create comprehensive visualization with detections and tracks.

    Args:
        image: Input image
        detections: Optional list of detections
        tracks: Optional list of tracks
        fps: Optional FPS to display
        frame_id: Optional frame number to display

    Returns:
        Annotated image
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
