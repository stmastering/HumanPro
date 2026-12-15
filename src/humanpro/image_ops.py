from __future__ import annotations

import cv2
import numpy as np


def soften_image(image: np.ndarray, strength: int) -> np.ndarray:
    """Apply a restrained edge-preserving smoothing blend.

    This is a classical baseline, not a learned skin segmentation or retouch model.
    """
    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty array")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    amount = int(np.clip(strength, 0, 100))
    if amount == 0:
        return image.copy()

    smooth = cv2.bilateralFilter(image, d=0, sigmaColor=30 + amount, sigmaSpace=5 + amount // 5)
    alpha = amount / 100.0 * 0.65
    result = cv2.addWeighted(image, 1.0 - alpha, smooth, alpha, 0)
    return np.ascontiguousarray(result)
