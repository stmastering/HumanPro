from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import re
import sys
import numpy as np

def _lut_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "presets" / "luts"
    return Path(__file__).resolve().parents[2] / "presets" / "luts"

def list_lut_presets() -> list[tuple[str, str]]:
    root = _lut_root()
    if not root.is_dir():
        return []
    result = []
    for path in root.glob("*.cube"):
        label = re.sub(r"[_-]+", " ", path.stem).strip()
        result.append((path.stem, label.title()))
    return sorted(result, key=lambda item: item[1].casefold())

@lru_cache(maxsize=64)
def _load_cube(path_text: str):
    path = Path(path_text)
    size = None
    dmin = np.zeros(3, dtype=np.float32)
    dmax = np.ones(3, dtype=np.float32)
    rows = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        p = line.split()
        key = p[0].upper()
        if key == "TITLE":
            continue
        if key == "LUT_1D_SIZE":
            raise ValueError(f"{path.name}: 1D LUTs are unsupported")
        if key == "LUT_3D_SIZE":
            if len(p) != 2:
                raise ValueError(f"{path.name}: invalid LUT_3D_SIZE")
            size = int(p[1])
            if not 2 <= size <= 256:
                raise ValueError(f"{path.name}: unsupported LUT size {size}")
        elif key in ("DOMAIN_MIN", "DOMAIN_MAX"):
            if len(p) != 4:
                raise ValueError(f"{path.name}: invalid {key}")
            (dmin if key == "DOMAIN_MIN" else dmax)[:] = [float(x) for x in p[1:]]
        else:
            if len(p) != 3:
                raise ValueError(f"{path.name}: invalid LUT row")
            rows.append(tuple(float(x) for x in p))
    if size is None:
        raise ValueError(f"{path.name}: missing LUT_3D_SIZE")
    if np.any(dmax <= dmin) or len(rows) != size ** 3:
        raise ValueError(f"{path.name}: invalid domain or LUT entry count")
    table = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(table).all():
        raise ValueError(f"{path.name}: non-finite LUT values")
    table = table.reshape((size, size, size, 3))
    table.setflags(write=False)
    return table, dmin, dmax

def apply_lut(image: np.ndarray, lut_id: str | None) -> np.ndarray:
    """Apply a 3D .cube LUT to BGR uint8 pixels; no additional effects."""
    if not lut_id:
        return image
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("LUT expects an 8-bit, three-channel BGR image")
    if Path(lut_id).name != lut_id:
        raise ValueError("Invalid LUT identifier")
    path = _lut_root() / (lut_id + ".cube")
    if not path.is_file():
        raise FileNotFoundError(f"LUT preset is missing: {path.name}")
    lut, dmin, dmax = _load_cube(str(path.resolve()))
    rgb = image[..., ::-1].astype(np.float32) / 255.0
    pos = np.clip((rgb - dmin) / (dmax - dmin), 0, 1) * (lut.shape[0] - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, lut.shape[0] - 1)
    f = pos - lo
    r0,g0,b0 = lo[...,0],lo[...,1],lo[...,2]
    r1,g1,b1 = hi[...,0],hi[...,1],hi[...,2]
    fr,fg,fb = f[...,0:1],f[...,1:2],f[...,2:3]
    c000,c100 = lut[b0,g0,r0],lut[b0,g0,r1]
    c010,c110 = lut[b0,g1,r0],lut[b0,g1,r1]
    c001,c101 = lut[b1,g0,r0],lut[b1,g0,r1]
    c011,c111 = lut[b1,g1,r0],lut[b1,g1,r1]
    c00,c10 = c000*(1-fr)+c100*fr,c010*(1-fr)+c110*fr
    c01,c11 = c001*(1-fr)+c101*fr,c011*(1-fr)+c111*fr
    c0,c1 = c00*(1-fg)+c10*fg,c01*(1-fg)+c11*fg
    out = c0*(1-fb)+c1*fb
    return np.clip(np.rint(out*255),0,255).astype(np.uint8)[...,::-1].copy()
