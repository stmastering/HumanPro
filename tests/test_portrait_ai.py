import zipfile
from pathlib import Path

import pytest

from humanpro.portrait_ai import SEGMENTATION_FILENAME, import_model_archive


def test_import_model_archive_extracts_only_expected_tflite(tmp_path: Path):
    archive_path = tmp_path / "models.zip"
    payload = b"\x00\x00\x00\x00TFL3" + b"test-model"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"models_bundled/{SEGMENTATION_FILENAME}", payload)
        archive.writestr("models_bundled/unrelated.txt", "ignore me")

    model_dir = tmp_path / "app-models"
    extracted = import_model_archive(archive_path, model_dir)

    assert extracted.name == SEGMENTATION_FILENAME
    assert extracted.read_bytes() == payload
    assert sorted(path.name for path in model_dir.iterdir()) == [SEGMENTATION_FILENAME]


def test_import_model_archive_rejects_non_tflite_payload(tmp_path: Path):
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(SEGMENTATION_FILENAME, b"not a tflite model")

    with pytest.raises(ValueError, match="TFLite"):
        import_model_archive(archive_path, tmp_path / "models")


def test_import_model_archive_rejects_missing_model(tmp_path: Path):
    archive_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("other.tflite", b"no")

    with pytest.raises(ValueError, match="не найдена"):
        import_model_archive(archive_path, tmp_path / "models")


def test_person_mask_is_intersected_with_face_region():
    import numpy as np

    from humanpro.portrait_ai import build_portrait_mask

    class FakeFaceMasker:
        def mask(self, image):
            return np.full(image.shape[:2], 255, dtype=np.uint8)

    class FakeSegmenter:
        def predict(self, image):
            return np.full(image.shape[:2], 0.5, dtype=np.float32)

    image = np.zeros((24, 32, 3), dtype=np.uint8)
    result = build_portrait_mask(image, FakeFaceMasker(), FakeSegmenter())
    assert result.shape == image.shape[:2]
    assert result.dtype == np.uint8
    assert np.all((result > 0) & (result < 255))


def test_face_mesh_runtime_detects_no_face_in_blank_frame():
    import numpy as np

    from humanpro.portrait_ai import FaceMasker

    masker = FaceMasker()
    try:
        mask = masker.mask(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        masker.close()

    assert mask.shape == (64, 64)
    assert mask.dtype == np.uint8
    assert not np.any(mask)


def test_mlkit_two_class_logits_return_person_probability():
    import numpy as np

    from humanpro.portrait_ai import person_probability

    logits = np.array([[[[0.0, 2.0], [2.0, 0.0]]]], dtype=np.float32)
    result = person_probability(logits)

    assert result.shape == (1, 2)
    assert result[0, 0] == pytest.approx(0.880797, rel=1e-5)
    assert result[0, 1] == pytest.approx(0.119203, rel=1e-5)
