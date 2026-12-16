from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from humanpro.retouchformer import RetouchFormerEngine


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

def test_retouchformer_processes_every_detected_face_and_reports_progress() -> None:
    engine = RetouchFormerEngine(session=_WhiteSession())
    image = np.full((180, 260, 3), 40, dtype=np.uint8)
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    updates: list[tuple[int, int]] = []

    result = engine.retouch(
        image,
        mask,
        [(20, 35, 95, 140), (155, 35, 230, 140)],
        strength=0.7,
        progress=lambda done, total: updates.append((done, total)),
    )

    assert result.shape == image.shape
    assert updates == [(1, 2), (2, 2)]
    assert np.any(result != image)

