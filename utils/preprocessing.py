from __future__ import annotations

from typing import Any

import numpy as np


def resize_frame(frame: Any, max_width: int | None = 960) -> Any:
    if max_width is None or max_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame

    import cv2

    scale = max_width / float(width)
    new_size = (max_width, int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def normalize_frame(frame: Any) -> np.ndarray:
    return frame.astype(np.float32) / 255.0
