from __future__ import annotations

import cv2
import numpy as np

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397,
             365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58,
             132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324,
              318, 402, 317, 14, 87, 178, 88, 95]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
NOSE_PTS = [1, 2, 98, 327, 4, 45, 220, 115, 48, 64, 97, 326]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
CHEEK_L, CHEEK_R = 116, 345


def _poly(points: np.ndarray, indices: list[int], shape: tuple[int, int],
          hull: bool = False) -> np.ndarray:
    polygon = np.round(points[indices]).astype(np.int32)
    if hull:
        polygon = cv2.convexHull(polygon)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def _grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1)
    )
    return cv2.dilate(mask, kernel)


def _feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(mask, (0, 0), sigma) if sigma > 0 else mask


def build(points_norm: np.ndarray, hw: tuple[int, int]) -> dict[str, np.ndarray]:
    """Build uint8 facial-region masks from normalized Face Landmarker points."""
    if points_norm.ndim != 2 or points_norm.shape[1] < 2 or len(points_norm) < 478:
        raise ValueError("expected at least 478 normalized landmarks")
    height, width = hw
    xy = points_norm[:, :2] * np.array([width, height], np.float32)
    face_width = float(np.ptp(xy[FACE_OVAL, 0]))
    scale = max(1.0, face_width / 512.0)

    face = _poly(xy, FACE_OVAL, (height, width), hull=True)
    lips = _poly(xy, LIPS_OUTER, (height, width))
    eye_l = _poly(xy, LEFT_EYE, (height, width), hull=True)
    eye_r = _poly(xy, RIGHT_EYE, (height, width), hull=True)
    eyes = cv2.bitwise_or(eye_l, eye_r)
    brows = cv2.bitwise_or(
        _poly(xy, LEFT_BROW, (height, width), hull=True),
        _poly(xy, RIGHT_BROW, (height, width), hull=True),
    )
    nose = _poly(xy, NOSE_PTS, (height, width), hull=True)

    exclude = cv2.bitwise_or(_grow(eyes, round(6 * scale)), _grow(lips, round(5 * scale)))
    exclude = cv2.bitwise_or(exclude, _grow(brows, round(4 * scale)))
    skin = cv2.bitwise_and(face, cv2.bitwise_not(exclude))
    skin = _feather(skin, 2.5 * scale)
    result = {
        "face": _feather(face, 2.0 * scale), "skin": skin,
        "lips": _feather(lips, 1.5 * scale), "eyes": eyes,
        "eye_l": eye_l, "eye_r": eye_r, "brows": brows, "nose": nose,
        "iris_l": _poly(xy, LEFT_IRIS, (height, width), hull=True),
        "iris_r": _poly(xy, RIGHT_IRIS, (height, width), hull=True),
    }
    result["sclera"] = cv2.bitwise_and(
        eyes, cv2.bitwise_not(cv2.bitwise_or(result["iris_l"], result["iris_r"]))
    )
    return result


def crosscheck_indices() -> list[str]:
    """Warn if hard-coded region indices disagree with installed MediaPipe graphs."""
    warnings = []
    try:
        from mediapipe.python.solutions import face_mesh_connections as connections
    except (ImportError, AttributeError):
        return ["MediaPipe connection constants unavailable; landmark indices not cross-checked"]
    groups = (
        ("FACEMESH_FACE_OVAL", FACE_OVAL), ("FACEMESH_LIPS", LIPS_OUTER),
        ("FACEMESH_LEFT_EYE", LEFT_EYE), ("FACEMESH_RIGHT_EYE", RIGHT_EYE),
        ("FACEMESH_LEFT_EYEBROW", LEFT_BROW), ("FACEMESH_RIGHT_EYEBROW", RIGHT_BROW),
    )
    for name, indices in groups:
        edges = getattr(connections, name, None)
        if edges is None:
            warnings.append(f"{name}: constant missing")
            continue
        known = {index for edge in edges for index in edge}
        missing = sorted(set(indices) - known)
        if missing:
            warnings.append(f"{name}: indices absent from graph: {missing}")
    return warnings
