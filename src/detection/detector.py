"""
YOLO 偵測器實作。
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Union
from .models import DetectionResult


class YOLODetector:
    """
    影像與影片的 YOLO 偵測器。

    負責載入 YOLO 模型並在影像或影格上執行推論。
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = 'cpu',
        classes: Optional[List[int]] = None
    ):
        """
        初始化 YOLO 偵測器。

        Args:
            model_path: YOLO 權重檔路徑
            conf_threshold: 偵測信心閾值
            iou_threshold: NMS 使用的 IOU 閾值
            device: 推論使用裝置 ('cpu', 'cuda', 'mps')
            classes: 限縮推論類別的 ID 清單（選用）
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self.classes = classes

        self._load_model()

    def _load_model(self):
        """從權重檔載入 YOLO 模型。"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.model_path}")

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics package is required for YOLO detection. "
                "Install it via `pip install ultralytics`."
            ) from exc

        self.model = YOLO(str(self.model_path))

    def detect(self, image: np.ndarray) -> List[DetectionResult]:
        """
        對單張影像執行偵測。

        Args:
            image: numpy 陣列格式影像 (H, W, C)

        Returns:
            DetectionResult 物件列表
        """
        if self.model is None:
            raise RuntimeError("YOLO model is not loaded")

        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            classes=self.classes,
            verbose=False
        )

        if not results:
            return []

        return self._parse_results(results[0])

    def detect_batch(self, images: List[np.ndarray]) -> List[List[DetectionResult]]:
        """
        對多張影像批次偵測。

        Args:
            images: 影像陣列清單

        Returns:
            每張影像對應的偵測結果列表
        """
        if self.model is None:
            raise RuntimeError("YOLO model is not loaded")

        if not images:
            return []

        results = self.model.predict(
            images,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            classes=self.classes,
            verbose=False
        )

        detections_per_image: List[List[DetectionResult]] = []
        for result in results:
            detections_per_image.append(self._parse_results(result))
        return detections_per_image

    def _parse_results(self, results) -> List[DetectionResult]:
        """
        解析 YOLO 推論結果為 DetectionResult。

        Args:
            results: YOLO 產出的原始資料

        Returns:
            DetectionResult 物件列表
        """
        detections: List[DetectionResult] = []

        boxes = getattr(results, "boxes", None)
        if boxes is None:
            return detections

        xyxy = boxes.xyxy
        conf = boxes.conf
        cls = boxes.cls

        if xyxy is None or conf is None or cls is None:
            return detections

        xyxy_np = xyxy.cpu().numpy()
        conf_np = conf.cpu().numpy()
        cls_np = cls.cpu().numpy().astype(int)

        names = getattr(results, "names", None)

        for bbox, score, class_id in zip(xyxy_np, conf_np, cls_np):
            class_name = None
            if isinstance(names, (dict, list)):
                try:
                    class_name = names[class_id]
                except (KeyError, IndexError):
                    class_name = None

            detections.append(
                DetectionResult(
                    bbox=bbox.astype(float),
                    confidence=float(score),
                    class_id=int(class_id),
                    class_name=class_name
                )
            )

        return detections
