from __future__ import annotations

import cv2
import numpy as np

# Values transcribed from the supplied Lightroom XMP presets. The curve and
# global tone controls are rendered locally; camera-specific profiles are not
# embedded because they require Adobe camera-profile assets.
PRESETS: dict[str, dict[str, object]] = {
    "preset1": {
        "name": "05 — Руж Нуар-2",
        "exposure": 0.22, "contrast": -40, "highlights": -45, "shadows": 7,
        "whites": 27, "blacks": 0, "vibrance": 6, "saturation": -3,
        "hue": [0, 0, 0, 0, 0, -15, 0, 0],
        "sat": [12, -8, -25, -50, -40, -14, -20, 0],
        "lum": [-8, 5, 0, 0, 0, 0, 0, 0],
        "curve": [(0, 0), (35, 22), (100, 92), (185, 195), (255, 250)],
    },
    "preset2": {
        "name": "1-Поляков",
        "exposure": -0.31, "contrast": -2, "highlights": -22, "shadows": 59,
        "whites": 28, "blacks": -10, "vibrance": 0, "saturation": -9,
        "hue": [12, -1, 13, -14, 0, 0, 8, 15],
        "sat": [-13, -23, -68, -20, -87, -42, -54, -10],
        "lum": [2, -9, 36, -50, -4, 8, 17, 5],
        "curve": [(0, 0), (48, 57), (128, 128), (195, 190), (255, 252)],
        "red_curve": [(0, 0), (44, 30), (119, 123), (185, 195), (255, 255)],
        "green_curve": [(0, 0), (43, 32), (119, 125), (184, 197), (255, 255)],
        "blue_curve": [(0, 0), (40, 26), (119, 124), (181, 200), (255, 255)],
    },
    "preset3": {
        "name": "1 Рябков_ z8",
        "exposure": -0.04, "contrast": -30, "highlights": -46, "shadows": 10,
        "whites": -20, "blacks": 0, "vibrance": -15, "saturation": -10,
        "hue": [5, -10, -20, 20, -15, -10, 0, 0],
        "sat": [-5, -10, -20, -35, -30, -25, -15, -10],
        "lum": [0, 8, 5, 0, 0, -10, 0, 0],
        "curve": [(0, 0), (83, 70), (171, 177), (255, 255)],
    },
}

def _curve_lut(points: list[tuple[int, int]]) -> np.ndarray:
    points = sorted((int(x), int(y)) for x, y in points)
    xs = np.asarray([p[0] for p in points], dtype=np.float32)
    ys = np.asarray([p[1] for p in points], dtype=np.float32)
    return np.clip(np.rint(np.interp(np.arange(256), xs, ys)), 0, 255).astype(np.uint8)

def apply_preset(image: np.ndarray, preset_id: str) -> np.ndarray:
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a uint8 BGR image")
    if preset_id not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_id}")
    p = PRESETS[preset_id]
    out = image.astype(np.float32)
    out *= 2.0 ** (float(p["exposure"]))
    # Lightroom-style broad tonal controls, approximated in display-referred RGB.
    y = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    contrast = float(p["contrast"]) / 100.0
    out = (out - 127.5) * (1.0 + contrast) + 127.5
    shadows = float(p["shadows"]) / 100.0
    highlights = float(p["highlights"]) / 100.0
    out += (1.0 - y[..., None]) ** 2 * shadows * 75.0
    out += y[..., None] ** 2 * highlights * 75.0
    out += float(p["whites"]) / 100.0 * (y[..., None] ** 4) * 55.0
    out += float(p["blacks"]) / 100.0 * ((1.0 - y[..., None]) ** 4) * 55.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Curves are authored as RGB in Lightroom; OpenCV images are BGR.
    out = cv2.LUT(out, _curve_lut(p["curve"]))
    for key, channel in (("red_curve", 2), ("green_curve", 1), ("blue_curve", 0)):
        if key in p:
            out[:, :, channel] = cv2.LUT(out[:, :, channel], _curve_lut(p[key]))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= max(0.0, 1.0 + float(p["saturation"]) / 100.0)
    hsv[:, :, 1] *= np.clip(1.0 + float(p["vibrance"]) / 100.0 * (1.0 - hsv[:, :, 1] / 255.0), 0.0, 2.0)
    # HSL color mixer: hue sectors in OpenCV's 0..180 hue domain.
    centers = np.array([0, 15, 30, 60, 90, 120, 145, 165], dtype=np.float32)
    hue = hsv[:, :, 0]
    for i, center in enumerate(centers):
        delta = np.minimum(np.abs(hue - center), 180.0 - np.abs(hue - center))
        weight = np.clip(1.0 - delta / 18.0, 0.0, 1.0)
        hsv[:, :, 0] = (hsv[:, :, 0] + weight * float(p["hue"][i]) * 0.5) % 180.0
        hsv[:, :, 1] *= np.clip(1.0 + weight * float(p["sat"][i]) / 100.0, 0.0, 2.0)
        hsv[:, :, 2] *= np.clip(1.0 + weight * float(p["lum"][i]) / 100.0, 0.0, 2.0)
    return np.ascontiguousarray(cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR))
