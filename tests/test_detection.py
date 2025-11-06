"""
偵測模組單元測試。
"""

import pytest
import numpy as np
from src.detection.models import DetectionResult


class TestDetectionResult:
    """DetectionResult 類別測試。"""

    def test_create_detection(self):
        """檢查建立偵測結果。"""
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
        """檢查偵測屬性。"""
        bbox = np.array([10, 20, 110, 120])
        det = DetectionResult(bbox=bbox, confidence=0.8, class_id=1)

        assert det.width == 100
        assert det.height == 100
        assert det.area == 10000
        assert np.allclose(det.center, [60, 70])

    def test_invalid_bbox_shape(self):
        """外框尺寸錯誤時應拋出例外。"""
        with pytest.raises(ValueError):
            DetectionResult(
                bbox=np.array([1, 2, 3]),  # Wrong shape
                confidence=0.5,
                class_id=0
            )

    def test_invalid_confidence(self):
        """信心值超出範圍時應拋出例外。"""
        with pytest.raises(ValueError):
            DetectionResult(
                bbox=np.array([0, 0, 10, 10]),
                confidence=1.5,  # > 1.0
                class_id=0
            )

    def test_to_dict(self):
        """驗證轉換為字典格式。"""
        bbox = np.array([1, 2, 3, 4])
        det = DetectionResult(bbox=bbox, confidence=0.7, class_id=2)
        det_dict = det.to_dict()

        assert det_dict['bbox'] == [1, 2, 3, 4]
        assert det_dict['confidence'] == 0.7
        assert det_dict['class_id'] == 2
