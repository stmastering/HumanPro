from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from humanpro.compute_backend import bilateral_filter


def soften_image(
    image: np.ndarray,
    strength: int,
    *,
    tile_size: int = 1024,
    progress: Callable[[int, int], None] | None = None,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Multiscale bilateral-grid-style smoothing with fine texture reinjection.

    The low-frequency skin tone is smoothed at several pyramid scales. Fine
    luminance detail is restored from the source so pores and small features
    are not flattened into a plastic surface. The face mask is applied by the
    caller when compositing, keeping eyes, lips and hair untouched.
    """
    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty array")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    if tile_size < 64:
        raise ValueError("tile_size must be at least 64")
    if mask is not None and (mask.shape != image.shape[:2] or mask.dtype != np.uint8):
        raise ValueError("mask must be a uint8 array matching image height and width")

    amount = int(np.clip(strength, 0, 100))
    if amount == 0:
        if progress:
            progress(1, 1)
        return image.copy()

    height, width = image.shape[:2]
    # Build two low-frequency levels; filtering at reduced resolutions keeps
    # CPU cost bounded even for high-resolution portraits.
    half_size = (max(1, width // 2), max(1, height // 2))
    quarter_size = (max(1, width // 4), max(1, height // 4))
    half = cv2.resize(image, half_size, interpolation=cv2.INTER_AREA)
    quarter = cv2.resize(half, quarter_size, interpolation=cv2.INTER_AREA)
    sigma_color = 18.0 + amount * 0.55
    quarter_base = cv2.bilateralFilter(
        quarter, d=0, sigmaColor=sigma_color, sigmaSpace=7.0 + amount * 0.10
    )
    half_base = cv2.bilateralFilter(
        half, d=0, sigmaColor=sigma_color * 0.72, sigmaSpace=5.0 + amount * 0.07
    )
    quarter_up = cv2.resize(
        quarter_base, half_size, interpolation=cv2.INTER_CUBIC
    )
    half_detail = half.astype(np.float32) - cv2.GaussianBlur(
        half.astype(np.float32), (0, 0), 1.15
    )
    half_mix = (
        half_base.astype(np.float32) * 0.68
        + quarter_up.astype(np.float32) * 0.32
        + half_detail * 0.55
    )
    base = cv2.resize(
        np.clip(half_mix, 0, 255).astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    fine_detail = image.astype(np.float32) - cv2.GaussianBlur(
        image.astype(np.float32), (0, 0), 1.35
    )
    texture_keep = 0.62 + 0.25 * (1.0 - amount / 100.0)
    result = np.clip(
        base.astype(np.float32) + fine_detail * texture_keep, 0, 255
    ).astype(np.uint8)
    if progress:
        progress(1, 1)
    return np.ascontiguousarray(result)
def blend_masked_preview(
    original: np.ndarray,
    smoothed: np.ndarray,
    mask: np.ndarray,
    strength: int,
) -> np.ndarray:
    """Blend a precomputed smooth preview through a soft uint8 mask."""
    if (
        original.dtype != np.uint8
        or smoothed.dtype != np.uint8
        or original.shape != smoothed.shape
        or original.ndim != 3
        or original.shape[2] != 3
    ):
        raise ValueError("original and smoothed must be matching uint8 BGR images")
    if mask.dtype != np.uint8 or mask.shape != original.shape[:2]:
        raise ValueError("mask must be a uint8 array matching the image")
    amount = float(np.clip(strength, 0, 100)) / 100.0 * 0.85
    alpha = (mask.astype(np.float32) / 255.0 * amount)[..., None]
    blended = (
        original.astype(np.float32) * (1.0 - alpha)
        + smoothed.astype(np.float32) * alpha
    )
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def overlay_mask_film(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    color_bgr: tuple[int, int, int] = (220, 105, 55),
    opacity: float = 0.42,
) -> np.ndarray:
    """Render a soft, translucent color film over a grayscale confidence mask."""
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    if mask is None or mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("mask must be a uint8 array matching image height and width")
    if len(color_bgr) != 3 or any(not 0 <= int(channel) <= 255 for channel in color_bgr):
        raise ValueError("color_bgr must contain three values in [0, 255]")
    amount = float(np.clip(opacity, 0.0, 1.0))
    if amount == 0.0 or not np.any(mask):
        return image.copy()
    alpha = (mask.astype(np.float32) / 255.0 * amount)[..., None]
    color = np.asarray(color_bgr, dtype=np.float32).reshape(1, 1, 3)
    blended = image.astype(np.float32) * (1.0 - alpha) + color * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def retouch_image_tiled(
    image: np.ndarray,
    mask: np.ndarray,
    strength: int,
    *,
    tile_size: int = 1024,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Smooth and blend in bounded-memory tiles without a full-size smooth copy."""
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an uint8 BGR image")
    if mask is None or mask.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("mask must be a uint8 array matching the image")
    if tile_size < 64:
        raise ValueError("tile_size must be at least 64")
    amount = float(np.clip(strength, 0, 100)) / 100.0 * 0.85
    if amount == 0.0:
        result = image.copy()
        if progress:
            progress(1, 1)
        return result
    sigma_color, sigma_space = 130, 25
    halo = max(1, int(np.ceil(2 * sigma_space)))
    height, width = image.shape[:2]
    columns = (width + tile_size - 1) // tile_size
    rows = (height + tile_size - 1) // tile_size
    total = rows * columns
    result = np.empty_like(image)
    completed = 0
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        sy0, sy1 = max(0, y0 - halo), min(height, y1 + halo)
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            sx0, sx1 = max(0, x0 - halo), min(width, x1 + halo)
            smooth = bilateral_filter(
                image[sy0:sy1, sx0:sx1],
                sigma_color=sigma_color,
                sigma_space=sigma_space,
            )
            core = smooth[y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0]
            original_core = image[y0:y1, x0:x1]
            alpha = (
                mask[y0:y1, x0:x1].astype(np.float32) * (amount / 255.0)
            )[..., None]
            blended = (
                original_core.astype(np.float32) * (1.0 - alpha)
                + core.astype(np.float32) * alpha
            )
            result[y0:y1, x0:x1] = np.clip(
                np.rint(blended), 0, 255
            ).astype(np.uint8)
            completed += 1
            if progress:
                progress(completed, total)
    return np.ascontiguousarray(result)
