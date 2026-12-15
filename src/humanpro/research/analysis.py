from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from humanpro.model_manager import ensure_required_models, sha256_file

from . import ANALYZER_VERSION, masks

CACHE_ROOT = Path(__import__("os").environ.get("LOCALAPPDATA", Path.home())) / "HumanPro" / "cache"


@dataclass
class LoadedImage:
    path: Path
    sha256: str
    rgb_full: np.ndarray
    rgb_proxy: np.ndarray
    scale: float

    @property
    def full_hw(self) -> tuple[int, int]:
        return self.rgb_full.shape[:2]

    @property
    def proxy_hw(self) -> tuple[int, int]:
        return self.rgb_proxy.shape[:2]


@dataclass
class Face:
    face_id: int
    bbox_norm: list[float]
    landmarks_norm: list[list[float]]
    pose_deg: dict[str, float]
    face_width_norm: float
    ita_deg: float | None
    skin_lab_median: list[float] | None


@dataclass
class Analysis:
    image_sha256: str
    analyzer_version: str
    image_hw: list[int]
    proxy_hw: list[int]
    scale: float
    faces: list[Face]
    warnings: list[str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: str | Path, proxy_edge: int = 1536) -> LoadedImage:
    source = Path(path)
    digest = _hash_file(source)
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        rgb = np.asarray(image.convert("RGB"))
    longest = max(rgb.shape[:2])
    scale = min(1.0, proxy_edge / longest)
    if scale < 1:
        height, width = rgb.shape[:2]
        proxy = cv2.resize(
            rgb, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        proxy = rgb.copy()
    return LoadedImage(source, digest, rgb, proxy, scale)


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def _pose(matrix: np.ndarray | None) -> dict[str, float]:
    if matrix is None:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    rotation = np.asarray(matrix, np.float64)[:3, :3]
    sy = float(np.hypot(rotation[0, 0], rotation[1, 0]))
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
        yaw = np.degrees(np.arctan2(-rotation[2, 0], sy))
        roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rotation[1, 2], rotation[1, 1]))
        yaw = np.degrees(np.arctan2(-rotation[2, 0], sy))
        roll = 0.0
    return {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll)}


def _ita(rgb: np.ndarray, points_xy: np.ndarray, face_width: float):
    lab = _to_lab(rgb)
    height, width = rgb.shape[:2]
    radius = max(3, round(0.05 * face_width))
    samples = []
    for index in (masks.CHEEK_L, masks.CHEEK_R):
        cx, cy = np.round(points_xy[index]).astype(int)
        x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
        if x1 > x0 and y1 > y0:
            samples.append(lab[y0:y1, x0:x1].reshape(-1, 3))
    if not samples:
        return None
    median = np.median(np.concatenate(samples), axis=0)
    lightness, b_value = float(median[0]), float(median[2])
    angle = float(np.degrees(np.arctan2(lightness - 50, b_value if abs(b_value) > 1e-6 else 1e-6)))
    return angle, [float(value) for value in median]


def _landmarker(num_faces: int):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = ensure_required_models()["face_landmarker"]
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=num_faces,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5,
    )
    return vision.FaceLandmarker.create_from_options(options), mp


def cache_key(image: LoadedImage, num_faces: int, model_hash: str) -> str:
    return f"{image.sha256[:32]}_{ANALYZER_VERSION}_{model_hash[:16]}_nf{num_faces}_p{max(image.proxy_hw)}"


def run(image: LoadedImage, num_faces: int = 4, use_cache: bool = True,
        save_masks: bool = True) -> Analysis:
    if num_faces < 1 or num_faces > 20:
        raise ValueError("num_faces must be in [1, 20]")
    models = ensure_required_models()
    model_hash = sha256_file(models["face_landmarker"])
    key = cache_key(image, num_faces, model_hash)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = CACHE_ROOT / f"{key}.json"
    npz_path = CACHE_ROOT / f"{key}.npz"
    if use_cache and json_path.exists() and (not save_masks or npz_path.exists()):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        warnings = list(data.get("warnings", [])) + ["analysis from cache"]
        return Analysis(**{
            **data, "warnings": warnings, "faces": [Face(**face) for face in data["faces"]]
        })

    warnings = masks.crosscheck_indices()
    landmarker, mp = _landmarker(num_faces)
    try:
        result = landmarker.detect(mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image.rgb_proxy)
        ))
    finally:
        landmarker.close()

    height, width = image.proxy_hw
    faces: list[Face] = []
    mask_bank: dict[str, np.ndarray] = {}
    matrices = getattr(result, "facial_transformation_matrixes", None)
    if matrices is None:
        matrices = []
    for face_id, landmarks in enumerate(result.face_landmarks):
        points = np.asarray([[p.x, p.y, p.z] for p in landmarks], np.float32)
        xy = points[:, :2] * np.array([width, height], np.float32)
        oval = xy[masks.FACE_OVAL]
        x0, y0 = oval.min(axis=0)
        x1, y1 = oval.max(axis=0)
        face_width = float(x1 - x0)
        skin = _ita(image.rgb_proxy, xy, face_width)
        faces.append(Face(
            face_id=face_id,
            bbox_norm=[float(x0 / width), float(y0 / height),
                       float(x1 / width), float(y1 / height)],
            landmarks_norm=points.tolist(),
            pose_deg=_pose(matrices[face_id] if face_id < len(matrices) else None),
            face_width_norm=face_width / width,
            ita_deg=None if skin is None else skin[0],
            skin_lab_median=None if skin is None else skin[1],
        ))
        if save_masks:
            for name, mask in masks.build(points, (height, width)).items():
                mask_bank[f"f{face_id}_{name}"] = mask

    if not faces:
        warnings.append("no faces detected")
    if save_masks and mask_bank:
        np.savez_compressed(npz_path, **mask_bank)
    analysis = Analysis(
        image.sha256, ANALYZER_VERSION, list(image.full_hw), list(image.proxy_hw),
        image.scale, faces, warnings,
    )
    json_path.write_text(analysis.to_json(), encoding="utf-8")
    return analysis


def load_masks(image: LoadedImage, num_faces: int = 4) -> dict[str, np.ndarray]:
    models = ensure_required_models()
    key = cache_key(image, num_faces, sha256_file(models["face_landmarker"]))
    path = CACHE_ROOT / f"{key}.npz"
    if not path.exists():
        return {}
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}
