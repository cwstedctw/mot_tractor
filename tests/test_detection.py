"""
Unit tests for detection module.
"""

import pytest
import numpy as np
from src.detection.models import DetectionResult


class TestDetectionResult:
    """Tests for DetectionResult class."""

    def test_create_detection(self):
        """Test creating a detection result."""
        bbox = np.array([100, 200, 300, 400])
        det = DetectionResult(
            bbox=bbox,
            confidence=0.95,
            class_id=0,
            class_name="person"
        )

        assert det.x1 == 100
        assert det.y1 == 200
        assert det.x2 == 300
        assert det.y2 == 400
        assert det.confidence == 0.95
        assert det.class_id == 0
        assert det.class_name == "person"

    def test_detection_properties(self):
        """Test detection properties."""
        bbox = np.array([10, 20, 110, 120])
        det = DetectionResult(bbox=bbox, confidence=0.8, class_id=1)

        assert det.width == 100
        assert det.height == 100
        assert det.area == 10000
        assert np.allclose(det.center, [60, 70])

    def test_invalid_bbox_shape(self):
        """Test that invalid bbox shape raises error."""
        with pytest.raises(ValueError):
            DetectionResult(
                bbox=np.array([1, 2, 3]),  # Wrong shape
                confidence=0.5,
                class_id=0
            )

    def test_invalid_confidence(self):
        """Test that invalid confidence raises error."""
        with pytest.raises(ValueError):
            DetectionResult(
                bbox=np.array([0, 0, 10, 10]),
                confidence=1.5,  # > 1.0
                class_id=0
            )

    def test_to_dict(self):
        """Test conversion to dictionary."""
        bbox = np.array([1, 2, 3, 4])
        det = DetectionResult(bbox=bbox, confidence=0.7, class_id=2)
        det_dict = det.to_dict()

        assert det_dict['bbox'] == [1, 2, 3, 4]
        assert det_dict['confidence'] == 0.7
        assert det_dict['class_id'] == 2
