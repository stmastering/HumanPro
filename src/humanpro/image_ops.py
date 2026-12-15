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
    """Apply a globally aligned multiscale edge-aware filter and tile its output.

    The image pyramid is built once in document coordinates. Tiles are used only
    for detail reconstruction and masked output, never for independent resizing;
    changing tile_size therefore cannot change the filter's sampling grid.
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
    if amount == 0 or (mask is not None and not np.any(mask)):
        if progress:
            progress(1, 1)
        return image.copy()

    height, width = image.shape[:2]
    columns = (width + tile_size - 1) // tile_size
    rows = (height + tile_size - 1) // tile_size
    total = rows * columns

    # Build a single image-wide pyramid. Independent per-tile downsampling changes
    # pixel phase and scale at tile boundaries, which cannot be fixed by a halo.
    half_size = (max(1, width // 2), max(1, height // 2))
    quarter_size = (max(1, half_size[0] // 2), max(1, half_size[1] // 2))
    half = cv2.resize(image, half_size, interpolation=cv2.INTER_AREA)
    quarter = cv2.resize(half, quarter_size, interpolation=cv2.INTER_AREA)
    sigma_color = 18.0 + amount * 0.55
    qbase = cv2.bilateralFilter(quarter, 0, sigma_color, 7.0 + amount * 0.10)
    hbase = cv2.bilateralFilter(half, 0, sigma_color * 0.72, 5.0 + amount * 0.07)
    q_up = cv2.resize(qbase, half_size, interpolation=cv2.INTER_CUBIC)
    h_float = half.astype(np.float32)
    h_detail = h_float - cv2.GaussianBlur(h_float, (0, 0), 1.15)
    h_mix = (
        hbase.astype(np.float32) * 0.68
        + q_up.astype(np.float32) * 0.32
        + h_detail * 0.55
    )
    half_base = np.clip(h_mix, 0, 255).astype(np.uint8)
    base = cv2.resize(
        half_base, (width, height), interpolation=cv2.INTER_CUBIC
    )

    # Reintroduce fine texture locally. A 6 px halo covers the Gaussian support,
    # while the base itself is already globally aligned and needs no tile halo.
    halo = 6
    keep = 0.62 + 0.25 * (1.0 - amount / 100.0)
    result = np.empty_like(image)
    completed = 0
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        sy0, sy1 = max(0, y0 - halo), min(height, y1 + halo)
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            sx0, sx1 = max(0, x0 - halo), min(width, x1 + halo)
            source = image[sy0:sy1, sx0:sx1].astype(np.float32)
            fine = source - cv2.GaussianBlur(source, (0, 0), 1.35)
            core = base[y0:y1, x0:x1].astype(np.float32) + fine[
                y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0
            ] * keep
            smooth = np.clip(core, 0, 255).astype(np.uint8)
            if mask is None:
                result[y0:y1, x0:x1] = smooth
            else:
                alpha = (
                    mask[y0:y1, x0:x1].astype(np.float32) / 255.0
                )[..., None]
                original = image[y0:y1, x0:x1].astype(np.float32)
                result[y0:y1, x0:x1] = np.clip(
                    np.rint(original * (1.0 - alpha) + smooth.astype(np.float32) * alpha),
                    0, 255,
                ).astype(np.uint8)
            completed += 1
            if progress:
                progress(completed, total)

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
