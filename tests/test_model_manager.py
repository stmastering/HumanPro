from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from humanpro.model_manager import ASSETS, _is_valid, asset_path, sha256_file


def test_asset_paths_are_per_user_and_have_pinned_hashes(tmp_path: Path) -> None:
    path = asset_path("selfie_segmentation", tmp_path)
    assert path == tmp_path / "selfie_segmenter.tflite"
    assert len(ASSETS["selfie_segmentation"]["sha256"]) == 64
    assert len(ASSETS["face_landmarker"]["sha256"]) == 64


def test_unknown_asset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown model asset"):
        asset_path("not-a-model", tmp_path)


def test_invalid_or_partial_model_is_not_accepted(tmp_path: Path) -> None:
    path = tmp_path / "selfie_segmenter.tflite"
    path.write_bytes(b"TFL3" + b"not-the-pinned-model")
    assert not _is_valid(path, ASSETS["selfie_segmentation"])


def test_sha256_streaming_hash(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    payload = b"HumanPro model cache test" * 100
    path.write_bytes(payload)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()
