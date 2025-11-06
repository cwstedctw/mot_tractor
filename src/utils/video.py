"""
Video I/O utilities.
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import cv2
import numpy as np


class VideoReader:
    """
    Video reader wrapper for OpenCV VideoCapture.
    """

    def __init__(self, video_path: Union[str, Path]):
        """
        Initialize video reader.

        Args:
            video_path: Path to video file
        """
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))

        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video: {self.video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.current_frame = 0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read next frame.

        Returns:
            Tuple of (success, frame)
        """
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
        return ret, frame

    def seek(self, frame_id: int):
        """
        Seek to specific frame.

        Args:
            frame_id: Frame number to seek to
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        self.current_frame = frame_id

    def __iter__(self):
        """Iterate over frames."""
        return self

    def __next__(self) -> np.ndarray:
        """Get next frame."""
        ret, frame = self.read()
        if not ret:
            raise StopIteration
        return frame

    def __len__(self) -> int:
        """Get total number of frames."""
        return self.frame_count

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()

    def release(self):
        """Release video capture."""
        if self.cap is not None:
            self.cap.release()

    def get_info(self) -> dict:
        """
        Get video information.

        Returns:
            Dictionary with video metadata
        """
        return {
            'path': str(self.video_path),
            'fps': self.fps,
            'frame_count': self.frame_count,
            'width': self.width,
            'height': self.height,
            'current_frame': self.current_frame
        }


class VideoWriter:
    """
    Video writer wrapper for OpenCV VideoWriter.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float,
        frame_size: Tuple[int, int],
        codec: str = 'mp4v'
    ):
        """
        Initialize video writer.

        Args:
            output_path: Path to output video file
            fps: Frames per second
            frame_size: Frame size (width, height)
            codec: Video codec fourcc code
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec

        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            fps,
            frame_size
        )

        if not self.writer.isOpened():
            raise ValueError(f"Failed to create video writer: {self.output_path}")

        self.frame_count = 0

    def write(self, frame: np.ndarray):
        """
        Write frame to video.

        Args:
            frame: Frame to write
        """
        if frame.shape[:2][::-1] != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)

        self.writer.write(frame)
        self.frame_count += 1

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()

    def release(self):
        """Release video writer."""
        if self.writer is not None:
            self.writer.release()
            print(f"Video saved: {self.output_path} ({self.frame_count} frames)")

    def get_info(self) -> dict:
        """
        Get writer information.

        Returns:
            Dictionary with writer metadata
        """
        return {
            'path': str(self.output_path),
            'fps': self.fps,
            'frame_size': self.frame_size,
            'codec': self.codec,
            'frames_written': self.frame_count
        }
