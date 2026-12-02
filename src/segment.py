"""Grey-pixel mask used in the video segmentation notebook."""

from __future__ import annotations

import cv2
import numpy as np

# Notebook thresholds: keep low-saturation pixels and drop strong color.
DEFAULT_LOWER = (0, 0, 50)
DEFAULT_UPPER = (179, 45, 200)
# COCO class 74 is "clock". The notebook leaves it out of YOLO.
EXCLUDED_CLASS_ID = 74


def grey_segment(
    bgr: np.ndarray,
    lower: tuple[int, int, int] = DEFAULT_LOWER,
    upper: tuple[int, int, int] = DEFAULT_UPPER,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the HSV mask and the frame with only the kept pixels."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
    segmented = cv2.bitwise_and(bgr, bgr, mask=mask)
    return mask, segmented


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
