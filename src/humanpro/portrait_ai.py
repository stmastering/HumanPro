from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

SEGMENTATION_FILENAME = (
    "selfiesegmentation_mlkit-256x256-2021_01_19-v1215.f16.tflite"
)


def import_model_archive(archive_path: Path, model_dir: Path) -> Path:
    """Safely extract the known person-segmentation model from the user's ZIP."""
    model_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        matches = [
            item for item in archive.infolist()
            if Path(item.filename).name == SEGMENTATION_FILENAME and not item.is_dir()
        ]
        if len(matches) != 1:
            raise ValueError(f"В архиве не найдена ровно одна модель {SEGMENTATION_FILENAME}")
        info = matches[0]
        if info.file_size > 32 * 1024 * 1024:
            raise ValueError("Файл модели превышает допустимый размер")
        data = archive.read(info)
    if len(data) < 8 or data[4:8] != b"TFL3":
        raise ValueError("Файл не является корректной TFLite-моделью")
    destination = model_dir / SEGMENTATION_FILENAME
    destination.write_bytes(data)
    return destination


class LiteRTPersonSegmenter:
    """Optional local person mask using the supplied MediaPipe selfie model."""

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
    """Convert ML Kit's background/person logits to foreground probabilities."""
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


class FaceMasker:
    """MediaPipe face landmarks -> feathered face-region mask."""

    _OVAL = (
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
        379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109,
    )

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "Модуль распознавания лица MediaPipe не установлен."
            ) from exc
        self._mp = mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=8,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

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
        result = self._mesh.process(rgb)
        mask = np.zeros(small.shape[:2], dtype=np.uint8)
        if not result.multi_face_landmarks:
            return np.zeros((height, width), dtype=np.uint8)

        h, w = mask.shape
        for face in result.multi_face_landmarks:
            points = np.array(
                [(int(face.landmark[i].x * w), int(face.landmark[i].y * h))
                 for i in self._OVAL],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [points], 255)
            for connection_name in ("FACEMESH_LEFT_EYE", "FACEMESH_RIGHT_EYE", "FACEMESH_LIPS"):
                connections = getattr(self._mp.solutions.face_mesh, connection_name)
                indices = {index for pair in connections for index in pair}
                feature = np.array(
                    [(int(face.landmark[i].x * w), int(face.landmark[i].y * h))
                     for i in indices],
                    dtype=np.int32,
                )
                if len(feature) >= 3:
                    hull = cv2.convexHull(feature)
                    cv2.fillPoly(mask, [hull], 0)
        if scale < 1.0:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
        feather = max(3, round(min(width, height) * 0.006) | 1)
        return cv2.GaussianBlur(mask, (feather, feather), 0)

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
