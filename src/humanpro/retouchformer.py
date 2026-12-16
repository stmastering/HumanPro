from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from humanpro.model_manager import download_asset

INPUT_SIZE = 512


class RetouchFormerEngine:
    """Lazy ONNX Runtime inference wrapper for the AAAI 2024 RetouchFormer model."""

    def __init__(self, device: str | None = None, session=None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Для Retouch-AI требуется ONNX Runtime.") from exc

        self.providers = ["CPUExecutionProvider"]
        if session is None:
            model_path = download_asset("retouchformer")
            available = ort.get_available_providers()
            preferred = []
            if device in ("dml", "directml", "gpu") and "DmlExecutionProvider" in available:
                preferred.append("DmlExecutionProvider")
            if "CPUExecutionProvider" in available:
                preferred.append("CPUExecutionProvider")
            if not preferred:
                preferred = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in available]
            if not preferred:
                raise RuntimeError("Не найден совместимый ONNX Runtime execution provider.")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(model_path), sess_options=options, providers=preferred)
            self.providers = session.get_providers()
        self.session = session
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("Неожиданная структура входов/выходов RetouchFormer ONNX.")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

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
        return x0, y0, x0 + side, y0 + side

    def retouch(self, bgr: np.ndarray, face_mask: np.ndarray,
                face_boxes: list[tuple[float, float, float, float]],
                strength: float = 1.0) -> np.ndarray:
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("RetouchFormer ожидает BGR изображение")
        if face_mask.shape != bgr.shape[:2]:
            raise ValueError("Размер маски лица не совпадает с изображением")
        amount = float(np.clip(strength, 0.0, 1.0))
        if amount <= 0.0 or not face_boxes:
            return bgr.copy()

        result = bgr.astype(np.float32).copy()
        height, width = bgr.shape[:2]
        for box in face_boxes:
            x0, y0, x1, y1 = self._square_box(box, width, height)
            pad_l, pad_t = max(0, -x0), max(0, -y0)
            pad_r, pad_b = max(0, x1 - width), max(0, y1 - height)
            padded = cv2.copyMakeBorder(bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            crop = padded[y0 + pad_t:y1 + pad_t, x0 + pad_l:x1 + pad_l]
            if crop.size == 0:
                continue
            rgb = cv2.cvtColor(
                cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            tensor = ((rgb.astype(np.float32) / 127.5) - 1.0).transpose(2, 0, 1)[None]
            prediction = self.session.run([self.output_name], {self.input_name: tensor})[0]
            predicted = np.asarray(prediction, dtype=np.float32)
            if predicted.shape != (1, 3, INPUT_SIZE, INPUT_SIZE):
                raise RuntimeError(f"Неожиданная форма выхода RetouchFormer: {predicted.shape}")
            predicted = np.clip(predicted[0].transpose(1, 2, 0), -1.0, 1.0)
            predicted = ((predicted + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            predicted = cv2.cvtColor(
                cv2.resize(predicted, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC),
                cv2.COLOR_RGB2BGR,
            )

            dst_x0, dst_y0 = max(0, x0), max(0, y0)
            dst_x1, dst_y1 = min(width, x1), min(height, y1)
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                continue
            src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
            src_x1, src_y1 = src_x0 + dst_x1 - dst_x0, src_y0 + dst_y1 - dst_y0
            alpha = face_mask[dst_y0:dst_y1, dst_x0:dst_x1].astype(np.float32) / 255.0
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=1.2)
            alpha = np.clip(alpha * amount, 0.0, 1.0)[..., None]
            original = result[dst_y0:dst_y1, dst_x0:dst_x1]
            generated = predicted[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
            result[dst_y0:dst_y1, dst_x0:dst_x1] = original * (1.0 - alpha) + generated * alpha

        result_u8 = np.clip(result, 0, 255).astype(np.uint8)
        return remove_small_skin_blemishes(result_u8, face_mask, amount)


def remove_small_skin_blemishes(image: np.ndarray, face_mask: np.ndarray,
                                strength: float) -> np.ndarray:
    """Reduce isolated high-contrast acne spots without smoothing the whole skin."""
    amount = float(np.clip(strength, 0.0, 1.0))
    if amount <= 0.0:
        return image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local = cv2.medianBlur(gray, 7)
    contrast = cv2.absdiff(gray, local)
    threshold = max(13, int(25 - amount * 10))
    candidates = np.uint8(contrast >= threshold) * 255
    skin = np.uint8(face_mask > 96) * 255
    skin = cv2.erode(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    candidates = cv2.bitwise_and(candidates, skin)
    candidates = cv2.morphologyEx(
        candidates, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
    blemishes = np.zeros_like(candidates)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if 2 <= area <= 90 and width <= 14 and height <= 14:
            blemishes[labels == label] = 255
    if not np.any(blemishes):
        return image.copy()
    repaired = cv2.inpaint(image, blemishes, 3, cv2.INPAINT_TELEA)
    alpha = cv2.GaussianBlur(blemishes.astype(np.float32) / 255.0, (0, 0), 1.0)
    alpha = np.clip(alpha * (0.45 + amount * 0.45), 0.0, 0.9)[..., None]
    blended = image.astype(np.float32) * (1.0 - alpha) + repaired.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def get_retouchformer_engine() -> RetouchFormerEngine:
    """Load the ONNX model only when Retouch-AI is first requested."""
    return RetouchFormerEngine()
