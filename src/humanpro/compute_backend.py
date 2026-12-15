from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ComputeBackend:
    name: str
    device: str
    accelerated: bool
    detail: str


def detect_compute_backend(preference: str = "auto") -> ComputeBackend:
    """Select a safe image-processing backend; unsupported GPU paths fall back to CPU."""
    requested = preference.strip().lower()
    if requested not in {"auto", "cpu", "gpu"}:
        raise ValueError("preference must be 'auto', 'cpu', or 'gpu'")
    if requested != "cpu":
        try:
            count = int(cv2.cuda.getCudaEnabledDeviceCount())
            if count > 0 and hasattr(cv2.cuda, "resize"):
                return ComputeBackend(
                    "opencv-cuda", f"CUDA device 0 of {count}", True,
                    "OpenCV CUDA is available for supported image operations; "
                    "model runtimes may still execute on CPU.",
                )
        except (AttributeError, cv2.error, TypeError):
            pass
    if requested == "gpu":
        return ComputeBackend(
            "cpu-fallback", "CPU", False,
            "CUDA is unavailable in this OpenCV build; using CPU safely.",
        )
    return ComputeBackend("cpu", "CPU", False, "CPU processing is available.")


def resize_bgr(
    image: np.ndarray,
    size: tuple[int, int],
    *,
    preference: str = "auto",
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """Resize on CUDA when supported by the installed OpenCV build, else on CPU."""
    if detect_compute_backend(preference).name == "opencv-cuda":
        try:
            gpu = cv2.cuda_GpuMat()
            gpu.upload(np.ascontiguousarray(image))
            return cv2.cuda.resize(gpu, size, interpolation=interpolation).download()
        except (AttributeError, cv2.error):
            pass
    return cv2.resize(image, size, interpolation=interpolation)
