from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def moving_least_squares_map(
    shape: tuple[int, int],
    source_points: Sequence[Sequence[float]],
    target_points: Sequence[Sequence[float]],
    *,
    alpha: float = 1.0,
    chunk_rows: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build inverse maps for affine Moving-Least-Squares image deformation.

    Points use pixel coordinates (x, y). Source points are original handle
    positions; target points are their dragged destinations. The maps are
    suitable for cv2.remap and map each output pixel back to the source.
    Processing is chunked by rows to bound temporary memory on large images.
    """
    height, width = map(int, shape)
    p = np.asarray(target_points, dtype=np.float64)
    q = np.asarray(source_points, dtype=np.float64)
    if height < 2 or width < 2:
        raise ValueError("image must be at least 2x2 pixels")
    if p.ndim != 2 or q.ndim != 2 or p.shape != q.shape or p.shape[1] != 2:
        raise ValueError("source_points and target_points must be matching Nx2 arrays")
    if len(p) < 3 or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("MLS requires at least three finite point pairs")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    if np.max(np.abs(p)) > max(width, height) * 4 or np.max(np.abs(q)) > max(width, height) * 4:
        raise ValueError("control points are outside the supported image coordinate range")

    map_x = np.empty((height, width), dtype=np.float32)
    map_y = np.empty((height, width), dtype=np.float32)
    eps = 1e-8
    rows = max(1, int(chunk_rows))
    for y0 in range(0, height, rows):
        y1 = min(height, y0 + rows)
        yy, xx = np.mgrid[y0:y1, 0:width]
        v = np.stack((xx.ravel(), yy.ravel()), axis=1).astype(np.float64)
        delta = v[:, None, :] - p[None, :, :]
        dist2 = np.sum(delta * delta, axis=2)
        weights = 1.0 / np.maximum(dist2, eps) ** alpha
        weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), eps)

        p_star = weights @ p
        q_star = weights @ q
        ph = p[None, :, :] - p_star[:, None, :]
        qh = q[None, :, :] - q_star[:, None, :]
        covariance = np.einsum("nk,nki,nkj->nij", weights, ph, ph)
        cross = np.einsum("nk,nki,nkj->nij", weights, ph, qh)
        covariance += np.eye(2, dtype=np.float64)[None, :, :] * 1e-7
        try:
            affine = np.linalg.solve(covariance, cross)
            mapped = np.einsum("ni,nij->nj", v - p_star, affine) + q_star
        except np.linalg.LinAlgError:
            mapped = v + (q_star - p_star)

        nearest = np.argmin(dist2, axis=1)
        exact = dist2[np.arange(len(v)), nearest] < 1e-8
        mapped[exact] = q[nearest[exact]]
        mapped = np.where(np.isfinite(mapped), mapped, v)
        map_x[y0:y1] = mapped[:, 0].reshape(y1 - y0, width).astype(np.float32)
        map_y[y0:y1] = mapped[:, 1].reshape(y1 - y0, width).astype(np.float32)
    return map_x, map_y


def apply_mls_warp(
    image: np.ndarray,
    source_points: Sequence[Sequence[float]],
    target_points: Sequence[Sequence[float]],
    *,
    alpha: float = 1.0,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Apply a geometric MLS warp to a grayscale or color raster."""
    pixels = np.asarray(image)
    if pixels.ndim not in (2, 3):
        raise ValueError("image must be a grayscale or color raster")
    map_x, map_y = moving_least_squares_map(
        pixels.shape[:2], source_points, target_points, alpha=alpha,
    )
    return cv2.remap(
        pixels, map_x, map_y, interpolation=interpolation,
        borderMode=cv2.BORDER_REPLICATE,
    )


__all__ = ["apply_mls_warp", "moving_least_squares_map"]
