"""
Data models for detection results.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class DetectionResult:
    """
    Represents a single detection result.

    Attributes:
        bbox: Bounding box in format [x1, y1, x2, y2]
        confidence: Detection confidence score (0-1)
        class_id: Class ID of detected object
        class_name: Class name of detected object
    """
    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: Optional[str] = None

    def __post_init__(self):
        """Validate detection result."""
        if self.bbox.shape != (4,):
            raise ValueError(f"Expected bbox shape (4,), got {self.bbox.shape}")
        if not 0 <= self.confidence <= 1:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")

    @property
    def x1(self) -> float:
        """Left x coordinate."""
        return float(self.bbox[0])

    @property
    def y1(self) -> float:
        """Top y coordinate."""
        return float(self.bbox[1])

    @property
    def x2(self) -> float:
        """Right x coordinate."""
        return float(self.bbox[2])

    @property
    def y2(self) -> float:
        """Bottom y coordinate."""
        return float(self.bbox[3])

    @property
    def width(self) -> float:
        """Bounding box width."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Bounding box height."""
        return self.y2 - self.y1

    @property
    def center(self) -> np.ndarray:
        """Bounding box center point [cx, cy]."""
        return np.array([(self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2])

    @property
    def area(self) -> float:
        """Bounding box area."""
        return self.width * self.height

    def to_dict(self) -> dict:
        """Convert to dictionary format."""
        return {
            'bbox': self.bbox.tolist(),
            'confidence': self.confidence,
            'class_id': self.class_id,
            'class_name': self.class_name
        }
