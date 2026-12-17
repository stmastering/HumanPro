from __future__ import annotations

from pathlib import Path

import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np


PRESET_NAMES = {
    "fuji_classic": "Fuji Classic",
    "kodak_portra": "Kodak Portrait",
    "monochrome": "Monochrome",
    "cinematic": "Cinematic",
    "wedding": "Wedding",
}


def _bundle_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


def _engine_path() -> Path:
    root = _bundle_root()
    candidates = [
        root / "humanpro-agx.exe",
        root / "native" / "agx-bridge" / "target" / "release" / "humanpro-agx.exe",
        root / "native" / "agx-bridge" / "target" / "release" / "humanpro-agx",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "AgX engine is not installed. Rebuild the Windows package with the AgX runtime."
    )


def _preset_path(preset_id: str) -> Path:
    if preset_id not in PRESET_NAMES:
        raise ValueError(f"Unknown AgX preset: {preset_id}")
    path = _bundle_root() / "presets" / "agx" / f"{preset_id}.toml"
    if not path.is_file():
        raise RuntimeError(f"AgX preset file is missing: {path.name}")
    return path


def apply_preset(image: np.ndarray, preset_id: str | None) -> np.ndarray:
    """Apply one AgX TOML look to a BGR uint8 image without mutating its input."""
    if not preset_id:
        return image
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("AgX expects an 8-bit, three-channel BGR image")

    engine = _engine_path()
    preset = _preset_path(preset_id)
    with tempfile.TemporaryDirectory(prefix="humanpro-agx-") as temp_dir:
        temp = Path(temp_dir)
        input_path = temp / "input.png"
        output_path = temp / "output.png"
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Could not encode the preview for AgX")
        encoded.tofile(str(input_path))
        completed = subprocess.run(
            [str(engine), str(input_path), str(preset), str(output_path)],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "unknown AgX error").strip()
            raise RuntimeError(f"AgX processing failed: {detail}")
        if not output_path.is_file():
            raise RuntimeError("AgX completed without producing an output image")
        result = cv2.imdecode(np.fromfile(str(output_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if result is None or result.shape != image.shape:
            raise RuntimeError("AgX returned an invalid image")
        return result
