from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class LiteRTPersonSegmenter:
    """Local person mask using the pinned Google MediaPipe LiteRT model."""

    def __init__(self, model_path: Path) -> None:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as exc:
            raise RuntimeError(
                "LiteRT не установлен. Переустановите HumanPro или запустите "
                "pip install ai-edge-litert."
            ) from exc
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=4)
        self.interpreter.allocate_tensors()
        self.inputs = self.interpreter.get_input_details()
        self.outputs = self.interpreter.get_output_details()
        if len(self.inputs) != 1 or len(self.outputs) < 1:
            raise RuntimeError("Неожиданная структура входов/выходов модели сегментации")
        shape = self.inputs[0]["shape"]
        if len(shape) != 4 or shape[0] != 1 or shape[-1] != 3:
            raise RuntimeError(f"Неподдерживаемая форма входа модели: {shape}")
        self.input_height, self.input_width = int(shape[1]), int(shape[2])
        probe = self.predict(np.zeros((64, 64, 3), dtype=np.uint8))
        if probe.shape != (64, 64) or not np.isfinite(probe).all():
            raise RuntimeError("Самопроверка сегментационной модели не пройдена")
        self.self_test_passed = True

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_AREA,
        )
        detail = self.inputs[0]
        dtype = detail["dtype"]
        if np.issubdtype(dtype, np.floating):
            tensor = resized.astype(dtype) / 255.0
        else:
            scale, zero_point = detail.get("quantization", (0.0, 0))
            if not scale:
                raise RuntimeError("У входа модели отсутствуют параметры квантования")
            tensor = np.clip(
                np.round(resized.astype(np.float32) / (scale * 255.0) + zero_point),
                np.iinfo(dtype).min, np.iinfo(dtype).max,
            ).astype(dtype)
        self.interpreter.set_tensor(detail["index"], tensor[None, ...])
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.outputs[0]["index"])
        mask = person_probability(output)
        return cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)



def person_probability(output: np.ndarray) -> np.ndarray:
    """Convert person-segmentation logits or probabilities to a foreground mask."""
    tensor = np.asarray(output, dtype=np.float32)
    if tensor.ndim == 4 and tensor.shape[0] == 1 and tensor.shape[-1] == 2:
        logits = tensor[0]
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        return np.clip(probabilities[..., 1], 0.0, 1.0)
    if tensor.ndim == 4 and tensor.shape[0] == 1 and tensor.shape[1] == 2:
        logits = np.moveaxis(tensor[0], 0, -1)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        return np.clip(probabilities[..., 1], 0.0, 1.0)

    mask = np.squeeze(tensor)
    if mask.ndim != 2:
        raise RuntimeError(f"Неожиданная форма маски сегментации: {tensor.shape}")
    if mask.min() < 0.0 or mask.max() > 1.0:
        mask = 1.0 / (1.0 + np.exp(-np.clip(mask, -30, 30)))
    return np.clip(mask, 0.0, 1.0)



def exclude_lip_contours(
    face_mask: np.ndarray,
    lip_polygons: list[np.ndarray],
    guard_width: int,
) -> np.ndarray:
    """Remove lips plus a narrow safety margin from a feathered face mask."""
    if face_mask.ndim != 2:
        raise ValueError("Ожидается одноканальная маска лица")
    guard = np.zeros_like(face_mask, dtype=np.uint8)
    for polygon in lip_polygons:
        points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
        if len(points) >= 3:
            cv2.fillPoly(guard, [cv2.convexHull(points)], 255)
    width = max(3, int(guard_width) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    guard = cv2.dilate(guard, kernel)
    result = face_mask.copy()
    result[guard > 0] = 0
    return result


class FaceMasker:
    """MediaPipe Tasks Face Landmarker -> feathered face-region mask."""

    _OVAL = (
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
        379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109,
    )
    _LEFT_EYE = (33, 160, 158, 133, 153, 144, 145, 163, 7, 246, 161, 159, 157, 173)
    _RIGHT_EYE = (362, 385, 387, 263, 373, 380, 374, 390, 249, 466, 388, 386, 384, 398)
    _LEFT_BROW = (336, 296, 334, 293, 300, 285, 295, 282, 283, 276)
    _RIGHT_BROW = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46)
    _LIPS = (
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318,
        402, 317, 14, 87, 178, 88, 95, 78,
    )

    def __init__(self, model_path: Path) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                "Не удалось импортировать MediaPipe Face Landmarker "
                f"({type(exc).__name__}: {exc}). Проверьте комплектность сборки HumanPro."
            ) from exc
        self._mp = mp
        self._model_path = model_path
        if not self._model_path.is_file():
            raise RuntimeError(
                f"Не найдена модель распознавания лица: {self._model_path}"
            )
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=8,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self._mesh = vision.FaceLandmarker.create_from_options(options)

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        height, width = bgr.shape[:2]
        scale = min(1.0, 1280.0 / max(width, height))
        if scale < 1.0:
            small = cv2.resize(
                bgr, (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self._mesh.detect(mp_image)
        mask = np.zeros(small.shape[:2], dtype=np.uint8)
        if not result.face_landmarks:
            return np.zeros((height, width), dtype=np.uint8)

        h, w = mask.shape
        for face in result.face_landmarks:
            points = np.array(
                [(int(face[i].x * w), int(face[i].y * h)) for i in self._OVAL],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [points], 255)
            for indices in (self._LEFT_EYE, self._RIGHT_EYE, self._LEFT_BROW, self._RIGHT_BROW, self._LIPS):
                feature = np.array(
                    [(int(face[i].x * w), int(face[i].y * h)) for i in indices],
                    dtype=np.int32,
                )
                cv2.fillPoly(mask, [cv2.convexHull(feature)], 0)
        if scale < 1.0:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        feather = max(3, round(min(width, height) * 0.006) | 1)
        mask = cv2.GaussianBlur(mask, (feather, feather), 0)

        # Build the lip exclusion in final-image coordinates, after resizing
        # and feathering the face mask. This keeps the vermilion border crisp
        # and prevents the feather from leaking back over the lips.
        lip_polygons = [
            np.array(
                [(int(face[i].x * width), int(face[i].y * height)) for i in self._LIPS],
                dtype=np.int32,
            )
            for face in result.face_landmarks
        ]
        mask = exclude_lip_contours(
            mask, lip_polygons,
            max(3, round(min(width, height) * 0.012) | 1),
        )
        return mask

    def close(self) -> None:
        self._mesh.close()


def build_portrait_mask(
    bgr: np.ndarray,
    face_masker: FaceMasker,
    segmenter: LiteRTPersonSegmenter | None = None,
) -> np.ndarray:
    face = face_masker.mask(bgr)
    if segmenter is None or not np.any(face):
        return face
    person = segmenter.predict(bgr)
    # Keep only pixels that both belong to the face oval and the detected person.
    person_mask = np.clip((person - 0.12) / 0.55, 0.0, 1.0)
    return np.rint(face.astype(np.float32) * person_mask).astype(np.uint8)
