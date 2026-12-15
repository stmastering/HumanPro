import numpy as np
import pytest

from humanpro.image_ops import soften_image


def test_zero_strength_is_identity_copy():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    result = soften_image(image, 0)
    assert np.array_equal(result, image)
    assert result is not image


def test_strength_returns_valid_image():
    image = np.random.default_rng(4).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    result = soften_image(image, 50)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert result.flags.c_contiguous


def test_rejects_invalid_image():
    with pytest.raises(ValueError):
        soften_image(np.zeros((10, 10), dtype=np.uint8), 50)
