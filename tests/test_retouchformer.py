from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from humanpro.retouchformer import RetouchFormerEngine


class _WhiteModel:
    def __call__(self, tensor):
        return torch.ones_like(tensor), []


def test_retouchformer_blends_only_inside_skin_mask() -> None:
    engine = RetouchFormerEngine.__new__(RetouchFormerEngine)
    engine.torch = torch
    engine.device = torch.device("cpu")
    engine.model = _WhiteModel()

    image = np.full((160, 160, 3), 40, dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[45:125, 45:125] = 255
    result = engine.retouch(image, mask, [(55, 45, 105, 115)], strength=1.0)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    # Pixels outside the face/skin mask must remain bit-identical.
    assert np.array_equal(result[0:20, 0:20], image[0:20, 0:20])
    assert np.array_equal(result[150:160, 150:160], image[150:160, 150:160])
    # At least part of the parsed skin region receives the generated texture.
    assert np.max(result[65:105, 65:95]) > 40


def test_retouchformer_strength_zero_is_a_noop() -> None:
    engine = RetouchFormerEngine.__new__(RetouchFormerEngine)
    engine.torch = torch
    engine.device = torch.device("cpu")
    engine.model = _WhiteModel()
    image = np.full((96, 96, 3), 73, dtype=np.uint8)
    mask = np.full((96, 96), 255, dtype=np.uint8)

    result = engine.retouch(image, mask, [(20, 15, 75, 80)], strength=0.0)

    assert np.array_equal(result, image)


def test_retouchformer_rejects_mismatched_mask() -> None:
    engine = RetouchFormerEngine.__new__(RetouchFormerEngine)
    image = np.zeros((80, 90, 3), dtype=np.uint8)
    mask = np.zeros((80, 89), dtype=np.uint8)
    with pytest.raises(ValueError, match="Размер маски"):
        engine.retouch(image, mask, [(10, 10, 60, 60)])
