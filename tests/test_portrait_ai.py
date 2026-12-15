from pathlib import Path
import zipfile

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
