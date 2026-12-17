import numpy as np
import pytest

from humanpro.mesh_warp import apply_mls_warp, moving_least_squares_map


def _pins():
    points = np.array([[8, 8], [31, 8], [8, 31], [31, 31], [20, 20]], dtype=float)
    return points


def test_mls_identity_maps_are_identity():
    points = _pins()
    map_x, map_y = moving_least_squares_map((40, 40), points, points, chunk_rows=7)
    yy, xx = np.mgrid[0:40, 0:40]
    assert np.max(np.abs(map_x - xx)) < 1e-3
    assert np.max(np.abs(map_y - yy)) < 1e-3


def test_mls_drag_moves_control_point_and_returns_finite_maps():
    source = _pins()
    target = source.copy()
    target[-1] += [4, -2]
    map_x, map_y = moving_least_squares_map((40, 40), source, target)
    assert np.isfinite(map_x).all()
    assert np.isfinite(map_y).all()
    assert map_x[18, 24] == pytest.approx(20, abs=1e-3)
    assert map_y[18, 24] == pytest.approx(20, abs=1e-3)


def test_apply_mls_warp_preserves_raster_shape_and_dtype():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[12:28, 12:28] = 255
    source = _pins()
    target = source.copy()
    target[-1] += [3, 0]
    output = apply_mls_warp(image, source, target)
    assert output.shape == image.shape
    assert output.dtype == image.dtype


def test_mls_rejects_too_few_or_mismatched_points():
    with pytest.raises(ValueError):
        moving_least_squares_map((20, 20), [[1, 1], [2, 2]], [[1, 1], [2, 2]])
    with pytest.raises(ValueError):
        moving_least_squares_map((20, 20), [[1, 1], [2, 2], [3, 3]], [[1, 1]])
