from __future__ import annotations

import gzip
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from threading import Lock

MODEL_DIR = Path(os.environ.get("APPDATA", Path.home())) / "HumanPro" / "models"
_MODEL_LOCK = Lock()

ASSETS = {
    "abpn_smooth": {
        "filename": "skin-smooth-512-gpu.tflite",
        "url": "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-smooth-512-gpu.tflite.gz",
        "sha256": "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
        "max_bytes": 100 * 1024 * 1024,
        "signature": b"TFL3",
        "gzip": True,
    },
    "abpn_blemish": {
        "filename": "skin-blemish-768-gpu.tflite",
        "url": "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-blemish-768-gpu.tflite.gz",
        "sha256": "8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5",
        "max_bytes": 100 * 1024 * 1024,
        "signature": b"TFL3",
        "gzip": True,
    },
    "retouchformer": {
        "filename": "retouchformer.onnx",
        "url": "https://github.com/stmastering/HumanPro/releases/download/retouchformer-onnx-v1/retouchformer.onnx",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "sha256_url": "https://github.com/stmastering/HumanPro/releases/download/retouchformer-onnx-v1/retouchformer.onnx.sha256",
        "max_bytes": 800 * 1024 * 1024,
        "signature": b"",
    },
    "face_landmarker": {
        "filename": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "max_bytes": 30 * 1024 * 1024,
        "signature": b"PK",
    },
    "selfie_segmentation": {
        "filename": "selfie_segmenter.tflite",
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        "sha256": "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
        "max_bytes": 4 * 1024 * 1024,
        "signature": b"TFL3",
    },
    "face_parsing": {
        "filename": "resnet18_v2.onnx",
        "url": "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx",
        "sha256": "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
        "max_bytes": 60 * 1024 * 1024,
        "signature": b"",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundled_asset(asset: dict[str, object]) -> Path | None:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    candidate = root / "models" / str(asset["filename"])
    return candidate if _is_valid(candidate, asset) else None


def asset_path(asset_id: str, model_dir: Path = MODEL_DIR) -> Path:
    try:
        asset = ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model asset: {asset_id}") from exc
    bundled = _bundled_asset(asset)
    return bundled if bundled is not None else model_dir / str(asset["filename"])


def _expected_sha256(asset: dict[str, object], cache_dir: Path | None = None) -> str:
    expected = str(asset["sha256"])
    if expected.strip("0"):
        return expected.lower()

    cache_file = (
        cache_dir / f'{asset["filename"]}.sha256' if cache_dir is not None else None
    )
    if cache_file is not None and cache_file.is_file():
        cached = cache_file.read_text(encoding="ascii").strip().split()
        if cached and len(cached[0]) == 64 and all(
            char in "0123456789abcdefABCDEF" for char in cached[0]
        ):
            return cached[0].lower()

    checksum_url = asset.get("sha256_url")
    if not checksum_url:
        raise ValueError("No trusted checksum available for model asset")
    request = urllib.request.Request(str(checksum_url), headers={"User-Agent": "HumanPro/0.3"})
    with urllib.request.urlopen(request, timeout=30) as response:
        parts = response.read(4096).decode("ascii", errors="strict").strip().split()
    if not parts or len(parts[0]) != 64 or any(
        char not in "0123456789abcdefABCDEF" for char in parts[0]
    ):
        raise ValueError("Invalid RetouchFormer ONNX checksum manifest")
    digest = parts[0].lower()
    if cache_file is not None:
        cache_file.write_text(f"{digest}  {asset['filename']}\\n", encoding="ascii")
    return digest


def _is_valid(path: Path, asset: dict[str, object]) -> bool:
    if not path.is_file() or path.stat().st_size > int(asset["max_bytes"]):
        return False
    with path.open("rb") as stream:
        signature = stream.read(12)
    expected_signature = bytes(asset["signature"])
    # ONNX is verified by its pinned digest; TFLite/.task additionally carry
    # a format marker near the beginning of the file.
    signature_ok = not expected_signature or 0 <= signature.find(expected_signature) <= 8
    try:
        expected = _expected_sha256(asset, path.parent)
    except (OSError, UnicodeError, ValueError, IndexError):
        return False
    return signature_ok and sha256_file(path) == expected


def download_asset(asset_id: str, model_dir: Path = MODEL_DIR) -> Path:
    """Download a pinned model, decompress when required, and verify its model bytes."""
    try:
        asset = ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model asset: {asset_id}") from exc

    bundled = _bundled_asset(asset)
    if bundled is not None:
        return bundled

    model_dir.mkdir(parents=True, exist_ok=True)
    destination = model_dir / str(asset["filename"])
    if _is_valid(destination, asset):
        return destination
    destination.unlink(missing_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    compressed = temporary.with_suffix(temporary.suffix + ".gz")
    temporary.unlink(missing_ok=True)
    compressed.unlink(missing_ok=True)
    request = urllib.request.Request(
        str(asset["url"]), headers={"User-Agent": "HumanPro/0.4 model-downloader"}
    )
    try:
        total = 0
        with urllib.request.urlopen(request, timeout=90) as response, compressed.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > int(asset["max_bytes"]):
                    raise ValueError(f"Compressed model exceeds size limit: {asset_id}")
                output.write(chunk)
        if asset.get("gzip"):
            expanded = 0
            with gzip.open(compressed, "rb") as source, temporary.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    expanded += len(chunk)
                    if expanded > int(asset["max_bytes"]) * 4:
                        raise ValueError(f"Expanded model exceeds size limit: {asset_id}")
                    output.write(chunk)
        else:
            compressed.replace(temporary)
        if not _is_valid(temporary, asset):
            raise ValueError(f"SHA-256 or model signature mismatch: {asset_id}")
        temporary.replace(destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        compressed.unlink(missing_ok=True)


def ensure_required_models(model_dir: Path = MODEL_DIR) -> dict[str, Path]:
    """Return bundled assets or fetch verified models into the per-user cache."""
    with _MODEL_LOCK:
        return {
            asset_id: download_asset(asset_id, model_dir)
            for asset_id in (
                "face_landmarker", "selfie_segmentation", "face_parsing"
            )
        }
