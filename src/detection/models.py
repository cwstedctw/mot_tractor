"""
偵測結果資料模型。
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class DetectionResult:
    """
    單筆偵測結果。

    Attributes:
        bbox: 外框座標 [x1, y1, x2, y2]
        confidence: 偵測信心值 (0-1)
        class_id: 偵測物件的類別 ID
        class_name: 偵測物件的類別名稱
    """
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: Optional[str] = None

    def __post_init__(self):
        """檢查偵測結果的欄位是否合法。"""
        if self.bbox.shape != (4,):
            raise ValueError(f"Expected bbox shape (4,), got {self.bbox.shape}")
        if not 0 <= self.confidence <= 1:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")

    @property
    def x1(self) -> float:
        """左上角 x 座標。"""
        return float(self.bbox[0])

    @property
    def y1(self) -> float:
        """左上角 y 座標。"""
        return float(self.bbox[1])

    @property
    def x2(self) -> float:
        """右下角 x 座標。"""
        return float(self.bbox[2])

    @property
    def y2(self) -> float:
        """右下角 y 座標。"""
        return float(self.bbox[3])

    @property
    def width(self) -> float:
        """外框寬度。"""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """外框高度。"""
        return self.y2 - self.y1

    @property
    def center(self) -> np.ndarray:
        """外框中心點 [cx, cy]。"""
        return np.array([(self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2])

    @property
    def area(self) -> float:
        """外框面積。"""
        return self.width * self.height

    def to_dict(self) -> dict:
        """轉換為字典格式。"""
        return {
            'bbox': self.bbox.tolist(),
            'confidence': self.confidence,
            'class_id': self.class_id,
            'class_name': self.class_name
        }
