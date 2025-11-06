"""
追蹤相關資料模型。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import numpy as np


class TrackState(Enum):
    """軌跡狀態列舉。"""
    TENTATIVE = 1  # 新建立，尚未確認
    CONFIRMED = 2  # 已確認並持續追蹤
    LOST = 3       # 已遺失，可能復原


@dataclass
class Track:
    """
    描述一條物件軌跡。

    Attributes:
        track_id: 軌跡識別碼
        bbox: 目前外框 [x1, y1, x2, y2]
        state: 軌跡狀態
        class_id: 物件類別編號
        confidence: 偵測信心值
        hits: 連續命中次數
        age: 軌跡存在的總影格數
        time_since_update: 距離上次更新的影格數
        history: 歷史外框軌跡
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
        """初始化軌跡歷史。"""
        if len(self.history) == 0:
            self.history.append(self.bbox.copy())

    @property
    def center(self) -> np.ndarray:
        """取得當前外框中心點。"""
        return np.array([
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2
        ])

    @property
    def is_confirmed(self) -> bool:
        """軌跡是否已確認。"""
        return self.state == TrackState.CONFIRMED

    @property
    def is_tentative(self) -> bool:
        """軌跡是否為候選狀態。"""
        return self.state == TrackState.TENTATIVE

    @property
    def is_lost(self) -> bool:
        """軌跡是否已遺失。"""
        return self.state == TrackState.LOST

    def update(self, bbox: np.ndarray, confidence: float):
        """
        以新偵測更新軌跡。

        Args:
            bbox: 新外框 [x1, y1, x2, y2]
            confidence: 偵測信心值
        """
        self.bbox = bbox
        self.confidence = confidence
        self.hits += 1
        self.time_since_update = 0
        self.history.append(bbox.copy())

        # Promote to confirmed state if enough hits
        if self.state == TrackState.TENTATIVE and self.hits >= 3:
            self.state = TrackState.CONFIRMED

    def mark_missed(self, max_age: int = 30):
        """標記此影格未命中。"""
        self.time_since_update += 1
        if self.time_since_update >= max_age:
            self.state = TrackState.LOST

    def to_dict(self) -> dict:
        """以 dict 格式輸出軌跡資訊。"""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox.tolist(),
            'state': self.state.name,
            'class_id': self.class_id,
            'confidence': self.confidence,
            'hits': self.hits,
            'age': self.age
        }
