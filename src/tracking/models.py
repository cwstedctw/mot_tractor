"""
Data models for tracking.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np


class TrackState(Enum):
    """Track state enumeration."""
    TENTATIVE = 1  # Track is newly created and not yet confirmed
    CONFIRMED = 2  # Track has been confirmed and is being tracked
    LOST = 3       # Track has been lost but may be recovered


@dataclass
class Track:
    """
    Represents a single object track.

    Attributes:
        track_id: Unique identifier for this track
        bbox: Current bounding box [x1, y1, x2, y2]
        state: Current track state
        class_id: Class ID of tracked object
        confidence: Detection confidence score
        hits: Number of consecutive detections
        age: Total number of frames since track creation
        time_since_update: Frames since last update
        history: Historical bounding boxes
    """
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    state: TrackState = TrackState.TENTATIVE
    class_id: Optional[int] = None
    confidence: float = 0.0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    history: List[np.ndarray] = field(default_factory=list)

    def __post_init__(self):
        """Initialize track history."""
        if len(self.history) == 0:
            self.history.append(self.bbox.copy())

    @property
    def center(self) -> np.ndarray:
        """Get center point of current bounding box."""
        return np.array([
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2
        ])

    @property
    def is_confirmed(self) -> bool:
        """Check if track is confirmed."""
        return self.state == TrackState.CONFIRMED

    @property
    def is_tentative(self) -> bool:
        """Check if track is tentative."""
        return self.state == TrackState.TENTATIVE

    @property
    def is_lost(self) -> bool:
        """Check if track is lost."""
        return self.state == TrackState.LOST

    def update(self, bbox: np.ndarray, confidence: float):
        """
        Update track with new detection.

        Args:
            bbox: New bounding box [x1, y1, x2, y2]
            confidence: Detection confidence
        """
        self.bbox = bbox
        self.confidence = confidence
        self.hits += 1
        self.time_since_update = 0
        self.history.append(bbox.copy())

        # Promote to confirmed state if enough hits
        if self.state == TrackState.TENTATIVE and self.hits >= 3:
            self.state = TrackState.CONFIRMED

    def mark_missed(self):
        """Mark track as missed in current frame."""
        self.time_since_update += 1
        if self.time_since_update > 30:  # Lost after 30 frames
            self.state = TrackState.LOST

    def to_dict(self) -> dict:
        """Convert track to dictionary format."""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox.tolist(),
            'state': self.state.name,
            'class_id': self.class_id,
            'confidence': self.confidence,
            'hits': self.hits,
            'age': self.age
        }
