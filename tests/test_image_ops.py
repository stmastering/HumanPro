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


def test_tiled_processing_matches_single_tile_result():
    image = np.random.default_rng(12).integers(0, 256, (180, 210, 3), dtype=np.uint8)
    tiled = soften_image(image, 35, tile_size=64)
    reference = soften_image(image, 35, tile_size=512)
    assert np.max(np.abs(tiled.astype(np.int16) - reference.astype(np.int16))) <= 1


def test_progress_reports_all_tiles():
    image = np.zeros((130, 140, 3), dtype=np.uint8)
    updates = []
    soften_image(image, 20, tile_size=64, progress=lambda done, total: updates.append((done, total)))
    assert updates[-1] == (9, 9)


def test_rejects_invalid_image():
    with pytest.raises(ValueError):
        soften_image(np.zeros((10, 10), dtype=np.uint8), 50)


def test_rejects_too_small_tiles():
    with pytest.raises(ValueError):
        soften_image(np.zeros((10, 10, 3), dtype=np.uint8), 50, tile_size=32)


def test_zero_mask_preserves_original_exactly():
    image = np.random.default_rng(21).integers(0, 256, (96, 112, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    result = soften_image(image, 75, mask=mask)
    assert np.array_equal(result, image)


def test_full_mask_matches_unmasked_softening():
    image = np.random.default_rng(22).integers(0, 256, (96, 112, 3), dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    masked = soften_image(image, 45, mask=mask)
    baseline = soften_image(image, 45)
    assert np.max(np.abs(masked.astype(np.int16) - baseline.astype(np.int16))) <= 1


def test_mask_shape_is_validated():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        soften_image(image, 40, mask=np.zeros((16, 16), dtype=np.uint8))
