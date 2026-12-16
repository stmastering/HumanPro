from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from humanpro.retouchformer import RetouchFormerEngine, remove_small_skin_blemishes


class _Input:
    name = "image"


class _Output:
    name = "retouched"


class _WhiteSession:
    def get_inputs(self):
        return [_Input()]

    def get_outputs(self):
        return [_Output()]

    def run(self, _names, feed):
        return [np.ones_like(feed["image"], dtype=np.float32)]


def test_retouchformer_blends_only_inside_skin_mask() -> None:
    engine = RetouchFormerEngine(session=_WhiteSession())
    image = np.full((160, 160, 3), 40, dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[45:125, 45:125] = 255
    result = engine.retouch(image, mask, [(55, 45, 105, 115)], strength=1.0)
    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.array_equal(result[0:20, 0:20], image[0:20, 0:20])
    assert np.array_equal(result[150:160, 150:160], image[150:160, 150:160])
    assert np.max(result[65:105, 65:95]) > 40


def test_retouchformer_strength_zero_is_a_noop() -> None:
    engine = RetouchFormerEngine(session=_WhiteSession())
    image = np.full((96, 96, 3), 73, dtype=np.uint8)
    mask = np.full((96, 96), 255, dtype=np.uint8)
    result = engine.retouch(image, mask, [(20, 15, 75, 80)], strength=0.0)
    assert np.array_equal(result, image)


def test_retouchformer_rejects_mismatched_mask() -> None:
    engine = RetouchFormerEngine(session=_WhiteSession())
    image = np.zeros((80, 90, 3), dtype=np.uint8)
    mask = np.zeros((80, 89), dtype=np.uint8)
    with pytest.raises(ValueError, match="Размер маски"):
        engine.retouch(image, mask, [(10, 10, 60, 60)])



def test_local_blemish_cleanup_reduces_small_spot_inside_skin_mask() -> None:
    image = np.full((80, 80, 3), 150, dtype=np.uint8)
    image[37:42, 37:42] = 45
    mask = np.full((80, 80), 255, dtype=np.uint8)
    result = remove_small_skin_blemishes(image, mask, 1.0)
    assert result[39, 39, 0] > image[39, 39, 0]
    assert np.array_equal(result[5, 5], image[5, 5])


def test_local_blemish_cleanup_does_not_change_outside_skin_mask() -> None:
    image = np.full((80, 80, 3), 150, dtype=np.uint8)
    image[37:42, 37:42] = 45
    mask = np.zeros((80, 80), dtype=np.uint8)
    result = remove_small_skin_blemishes(image, mask, 1.0)
    assert np.array_equal(result, image)
