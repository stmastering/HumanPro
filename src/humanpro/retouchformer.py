from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from humanpro.model_manager import download_asset

VENDOR_ROOT = Path(__file__).with_name("retouchformer_vendor")
INPUT_SIZE = 512


class RetouchFormerEngine:
    """Lazy local inference wrapper around the AAAI 2024 RetouchFormer checkpoint."""

    def __init__(self, device: str | None = None) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "RetouchFormer требует PyTorch. Установите HumanPro с extra [retouchformer]."
            ) from exc
        if str(VENDOR_ROOT) not in sys.path:
            sys.path.insert(0, str(VENDOR_ROOT))
        try:
            from model.RetouchFormer import InpaintGenerator
        except Exception as exc:
            raise RuntimeError(f"Не удалось загрузить архитектуру RetouchFormer: {exc}") from exc

        self.torch = torch
        requested_device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.device = torch.device("cpu")
        # Construct and restore on CPU first. Moving the fully restored model to
        # CUDA is attempted afterwards, so a VRAM shortage can fall back cleanly.
        self.model = InpaintGenerator()
        checkpoint = download_asset("retouchformer")
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise RuntimeError("Checkpoint RetouchFormer имеет неизвестный формат")
        self.model.load_state_dict(state, strict=True)
        if requested_device.type == "cuda" and torch.cuda.is_available():
            try:
                self.model = self.model.to(requested_device)
                self.device = requested_device
            except RuntimeError:
                # A GPU may be present but lack enough free VRAM for this model.
                torch.cuda.empty_cache()
                self.model = self.model.to("cpu")
                self.device = torch.device("cpu")
        self.model.eval()

    @staticmethod
    def _square_box(box: tuple[float, float, float, float], width: int, height: int):
        left, top, right, bottom = box
        face_w = max(2.0, right - left)
        face_h = max(2.0, bottom - top)
        side = max(8, round(max(face_w * 1.55, face_h * 1.72)))
        cx = (left + right) * 0.5
        cy = (top + bottom) * 0.5 + face_h * 0.12
        x0 = round(cx - side / 2)
        y0 = round(cy - side / 2)
        return x0, y0, x0+side, y0+side

    def retouch(
        self,
        bgr: np.ndarray,
        face_mask: np.ndarray,
        face_boxes: list[tuple[float, float, float, float]],
        strength: float = 1.0,
    ) -> np.ndarray:
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("RetouchFormer ожидает BGR изображение")
        if face_mask.shape != bgr.shape[:2]:
            raise ValueError("Размер маски лица не совпадает с изображением")
        amount = float(np.clip(strength, 0.0, 1.0))
        if amount <= 0.0 or not face_boxes:
            return bgr.copy()

        result = bgr.astype(np.float32).copy()
        height, width = bgr.shape[:2]
        with self.torch.inference_mode():
            for box in face_boxes:
                x0, y0, x1, y1 = self._square_box(box, width, height)
                pad_l, pad_t = max(0, -x0), max(0, -y0)
                pad_r, pad_b = max(0, x1 - width), max(0, y1 - height)
                padded = cv2.copyMakeBorder(
                    bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
                )
                crop = padded[y0+pad_t:y1+pad_t, x0+pad_l:x1+pad_l]
                if crop.size == 0:
                    continue
                rgb = cv2.cvtColor(
                    cv2.resize(
                        crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA
                    ),
                    cv2.COLOR_BGR2RGB,
                )
                tensor = self.torch.from_numpy(
                    (rgb.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
                ).to(self.device)
                prediction, _ = self.model(tensor)
                predicted = prediction[0].detach().float().cpu().clamp(-1, 1).numpy()
                predicted = (
                    (predicted.transpose(1, 2, 0) + 1.0) * 127.5
                ).clip(0, 255).astype(np.uint8)
                predicted = cv2.cvtColor(
                    cv2.resize(
                        predicted, (crop.shape[1], crop.shape[0]),
                        interpolation=cv2.INTER_CUBIC,
                    ),
                    cv2.COLOR_RGB2BGR,
                )

                dst_x0, dst_y0 = max(0, x0), max(0, y0)
                dst_x1, dst_y1 = min(width, x1), min(height, y1)
                if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                    continue
                src_x0, src_y0 = dst_x0-x0, dst_y0-y0
                src_x1, src_y1 = src_x0+dst_x1-dst_x0, src_y0+dst_y1-dst_y0
                alpha = (
                    face_mask[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32) / 255.0
                )
                alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=1.2)
                alpha = np.clip(alpha * amount, 0.0, 1.0)[..., None]
                original = result[dst_y0:dst_y1, dst_x0:dst_x1]
                generated = predicted[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
                result[dst_y0:dst_y1, dst_x0:dst_x1] = (
                    original * (1.0 - alpha) + generated * alpha
                )

        return np.clip(result, 0, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def get_retouchformer_engine() -> RetouchFormerEngine:
    """Load the large neural network once per process and reuse it for preview/export."""
    return RetouchFormerEngine()
