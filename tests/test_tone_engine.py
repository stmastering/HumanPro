from __future__ import annotations

import numpy as np
import pytest

from humanpro.tone_engine import (
    apply_tone_curves,
    apply_white_balance,
    monotone_curve_lut,
)


def test_identity_curve_is_identity():
    np.testing.assert_array_equal(monotone_curve_lut([(0, 0), (1, 1)]), np.arange(256, dtype=np.uint8))


def test_monotone_curve_never_reverses_or_overshoots():
    lut = monotone_curve_lut([(0, 0), (.2, .65), (.55, .4), (1, 1)])
    assert np.all(np.diff(lut.astype(int)) >= 0)
    assert lut.min() >= 0 and lut.max() <= 255


def test_channel_curve_only_changes_target_channel():
    image = np.full((2, 2, 3), 100, dtype=np.uint8)
    result = apply_tone_curves(image, {"red": [(0, 0), (1, .5)]})
    assert np.all(result[..., 0] == 100)
    assert np.all(result[..., 1] == 100)
    assert np.all(result[..., 2] < 100)


def test_identity_white_balance_preserves_image():
    image = np.array([[[0, 30, 255], [128, 128, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(apply_white_balance(image), image)


@pytest.mark.parametrize("temperature,tint", [(-100, 0), (100, 0), (0, -100), (0, 100)])
def test_white_balance_keeps_valid_uint8(temperature, tint):
    image = np.full((4, 4, 3), 128, dtype=np.uint8)
    result = apply_white_balance(image, temperature, tint)
    assert result.dtype == np.uint8 and result.shape == image.shape
    assert result.min() >= 0 and result.max() <= 255
