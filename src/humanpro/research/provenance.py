from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from humanpro.model_manager import ASSETS, sha256_file

from . import ANALYZER_VERSION, RECIPE_SCHEMA


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def record(seed: int = 0, extra: dict | None = None) -> dict:
    versions = {}
    for package in ("numpy", "opencv-python-headless", "mediapipe", "ai-edge-litert",
                    "Pillow", "PyYAML", "torch", "onnxruntime-directml"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    models = []
    for asset_id, spec in ASSETS.items():
        from humanpro.model_manager import asset_path
        path = asset_path(asset_id)
        models.append({
            "id": asset_id,
            "sha256": sha256_file(path) if path.is_file() else spec["sha256"],
            "bundled_or_cached": path.is_file(),
        })
    return {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "humanpro_research_schema": RECIPE_SCHEMA,
        "analyzer": ANALYZER_VERSION,
        "git_commit": _git_commit(),
        "seed": seed,
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "packages": versions,
        "models": models,
        "extra": extra or {},
    }


def write_sidecar(target: Path, seed: int = 0, extra: dict | None = None) -> Path:
    sidecar = target.with_suffix(target.suffix + ".provenance.json")
    sidecar.write_text(
        json.dumps(record(seed, extra), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return sidecar
