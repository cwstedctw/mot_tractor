"""
影片輸入輸出工具。
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import cv2
import numpy as np


class VideoReader:
    """
    OpenCV VideoCapture 的讀取包裝。
    """

    def __init__(self, video_path: Union[str, Path]):
        """
        初始化影片讀取器。

        Args:
            video_path: 影片檔路徑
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
        讀取下一影格。

        Returns:
            (是否成功, 影格影像)
        """
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
        return ret, frame

    def seek(self, frame_id: int):
        """
        跳轉至指定影格。

        Args:
            frame_id: 目標影格編號
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        self.current_frame = frame_id

    def __iter__(self):
        """逐影格迭代。"""
        return self

    def __next__(self) -> np.ndarray:
        """取得下一影格。"""
        ret, frame = self.read()
        if not ret:
            raise StopIteration
        return frame

    def __len__(self) -> int:
        """回傳影格總數。"""
        return self.frame_count

    def __enter__(self):
        """進入 with 區塊。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """離開 with 區塊。"""
        self.release()

    def release(self):
        """釋放 VideoCapture。"""
        if self.cap is not None:
            self.cap.release()

    def get_info(self) -> dict:
        """
        取得影片資訊。

        Returns:
            影片中繼資料字典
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
    OpenCV VideoWriter 的寫入包裝。
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float,
        frame_size: Tuple[int, int],
        codec: str = 'mp4v'
    ):
        """
        初始化影片寫入器。

        Args:
            output_path: 輸出影片路徑
            fps: 每秒影格數
            frame_size: 影格尺寸 (width, height)
            codec: 四字符編碼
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
        將影格寫入影片。

        Args:
            frame: 欲寫入的影格
        """
        if frame.shape[:2][::-1] != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)

        self.writer.write(frame)
        self.frame_count += 1

    def __enter__(self):
        """進入 with 區塊。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """離開 with 區塊。"""
        self.release()

    def release(self):
        """釋放 VideoWriter。"""
        if self.writer is not None:
            self.writer.release()
            print(f"Video saved: {self.output_path} ({self.frame_count} frames)")

    def get_info(self) -> dict:
        """
        取得寫入器資訊。

        Returns:
            寫入器中繼資料
        """
        return {
            'path': str(self.output_path),
            'fps': self.fps,
            'frame_size': self.frame_size,
            'codec': self.codec,
            'frames_written': self.frame_count
        }
