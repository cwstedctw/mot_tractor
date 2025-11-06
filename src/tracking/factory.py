"""
追蹤器工廠：依組態建立對應的追蹤實作。
"""

from importlib import import_module
from typing import Any, Dict

from .tracker import MultiObjectTracker


def create_tracker(tracking_cfg: Dict[str, Any]) -> MultiObjectTracker:
    """
    根據組態建立追蹤器。

    Args:
        tracking_cfg: `configs/default_config.yaml` 中的 tracking 區段

    Returns:
        追蹤器實例
    """
    implementation = tracking_cfg.get('implementation', 'builtin')

    if implementation == 'builtin':
        builtin_kwargs = {
            'max_age': tracking_cfg.get('max_age', 30),
            'min_hits': tracking_cfg.get('min_hits', 3),
            'iou_threshold': tracking_cfg.get('iou_threshold', 0.3),
            'use_kalman': tracking_cfg.get('use_kalman', True),
        }
        return MultiObjectTracker(**builtin_kwargs)

    if isinstance(implementation, str) and '.' in implementation:
        module_name, class_name = implementation.rsplit('.', 1)
        module = import_module(module_name)
        tracker_class = getattr(module, class_name)

        custom_args = tracking_cfg.get('custom_args', {})
        if custom_args is None:
            custom_args = {}
        if not isinstance(custom_args, dict):
            raise ValueError("tracking.custom_args 必須是 dict。")

        return tracker_class(**custom_args)

    raise ValueError(
        f"無法辨識的追蹤器實作設定：{implementation}，"
        "請使用 'builtin' 或提供 Python 模組路徑，例如 'my_pkg.my_tracker.CustomTracker'。"
    )
