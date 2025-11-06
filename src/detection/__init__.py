"""
Detection module for YOLO-based object detection.
"""

from .detector import YOLODetector
from .models import DetectionResult

__all__ = ['YOLODetector', 'DetectionResult']
