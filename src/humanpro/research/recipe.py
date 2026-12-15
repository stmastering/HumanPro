from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

SCHEMA = 1


@dataclass(frozen=True)
class Parameter:
    default: float | int | bool | str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] | None = None


OPS: dict[str, dict[str, Parameter]] = {
    "skin.smooth": {"amount": Parameter(0.60, 0, 1), "texture_keep": Parameter(0.75, 0, 1),
                    "levels": Parameter(5, 1, 7)},
    "skin.blemish": {"amount": Parameter(0.80, 0, 1), "keep_moles": Parameter(True),
                     "sigma_lo": Parameter(1.5, 0.5, 6), "sigma_hi": Parameter(4.0, 1, 12),
                     "delta_e": Parameter(2.5, 0.5, 10)},
    "skin.wrinkle": {"amount": Parameter(0.40, 0, 1), "orientations": Parameter(8, 4, 16)},
    "skin.tone": {"amount": Parameter(0.35, 0, 1)},
    "skin.redness": {"amount": Parameter(0.30, 0, 1)},
    "skin.matte": {"amount": Parameter(0.50, 0, 1)},
    "eyes.whiten": {"amount": Parameter(0.40, 0, 1)},
    "teeth.whiten": {"amount": Parameter(0.50, 0, 1)},
    "warp.face_slim": {"amount": Parameter(0.0, -1, 1)},
    "warp.nose": {"amount": Parameter(0.0, -1, 1)},
    "warp.chin": {"amount": Parameter(0.0, -1, 1)},
    "warp.cheeks": {"amount": Parameter(0.0, -1, 1)},
    "warp.forehead": {"amount": Parameter(0.0, -1, 1)},
    "warp.eye_size": {"amount": Parameter(0.0, -1, 1)},
    "warp.lips": {"amount": Parameter(0.0, -1, 1)},
    "restore.face": {"amount": Parameter(0.45, 0, 1), "fidelity": Parameter(0.5, 0, 1),
                     "model": Parameter("codeformer", choices=("codeformer", "gfpgan"))},
    "sharpen": {"amount": Parameter(0.30, 0, 1), "clarity": Parameter(0.15, 0, 1)},
}
OP_ORDER = [
    "warp.face_slim", "warp.nose", "warp.chin", "warp.cheeks", "warp.forehead",
    "warp.eye_size", "warp.lips", "skin.smooth", "skin.blemish", "skin.wrinkle",
    "skin.tone", "skin.redness", "skin.matte", "eyes.whiten", "teeth.whiten",
    "restore.face", "sharpen",
]
MAX_WARP_FRAC = 0.03


class RecipeError(ValueError):
    """Invalid or unsupported non-destructive edit recipe."""


def default_op(op_id: str) -> dict[str, Any]:
    if op_id not in OPS:
        raise RecipeError(f"unknown op: {op_id}")
    return {"id": op_id, "enabled": True,
            **{key: spec.default for key, spec in OPS[op_id].items()}}


def _check_params(op_id: str, values: dict[str, Any]) -> None:
    for key, value in values.items():
        if key in ("id", "enabled"):
            continue
        spec = OPS[op_id].get(key)
        if spec is None:
            raise RecipeError(f"{op_id}: unknown param {key}")
        if isinstance(spec.default, bool):
            if not isinstance(value, bool):
                raise RecipeError(f"{op_id}.{key}: expected bool")
        elif spec.choices is not None:
            if value not in spec.choices:
                raise RecipeError(f"{op_id}.{key}: allowed {spec.choices}")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RecipeError(f"{op_id}.{key}: expected number")
            if spec.minimum is not None and not spec.minimum <= value <= spec.maximum:
                raise RecipeError(f"{op_id}.{key} outside [{spec.minimum}, {spec.maximum}]")
            if isinstance(spec.default, int) and not float(value).is_integer():
                raise RecipeError(f"{op_id}.{key}: expected integer")


@dataclass
class Recipe:
    source_sha256: str = ""
    schema: int = SCHEMA
    global_intensity: float = 1.0
    faces: list[dict[str, Any]] = field(default_factory=list)
    output: dict[str, Any] = field(default_factory=lambda: {
        "format": "jpeg", "quality": 95, "icc": "sRGB", "keep_exif": True
    })

    def to_json(self) -> str:
        return json.dumps({
            "schema": self.schema, "source_sha256": self.source_sha256,
            "global_intensity": self.global_intensity, "faces": self.faces,
            "output": self.output,
        }, ensure_ascii=False, indent=2, sort_keys=True)

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def from_json(source: str) -> Recipe:
        data = json.loads(source)
        if data.get("schema") != SCHEMA:
            raise RecipeError(f"unsupported schema: {data.get('schema')}")
        recipe = Recipe(
            source_sha256=data.get("source_sha256", ""),
            global_intensity=data.get("global_intensity", 1.0),
            faces=data.get("faces", []),
            output=data.get("output", {}),
        )
        validate(recipe)
        return recipe


def validate(recipe: Recipe) -> None:
    if isinstance(recipe.global_intensity, bool) or not isinstance(
        recipe.global_intensity, (int, float)
    ) or not 0 <= recipe.global_intensity <= 1:
        raise RecipeError("global_intensity must be in [0, 1]")
    face_ids: set[int] = set()
    for face in recipe.faces:
        face_id = face.get("face_id")
        if not isinstance(face_id, int) or isinstance(face_id, bool) or face_id < 0:
            raise RecipeError("face_id must be an integer >= 0")
        if face_id in face_ids:
            raise RecipeError(f"duplicate face_id {face_id}")
        face_ids.add(face_id)
        operations = face.get("ops", [])
        ids = [op.get("id") for op in operations]
        if len(ids) != len(set(ids)):
            raise RecipeError(f"face {face_id}: duplicate operation")
        for op in operations:
            op_id = op.get("id")
            if op_id not in OPS:
                raise RecipeError(f"unknown op: {op_id}")
            if not isinstance(op.get("enabled", True), bool):
                raise RecipeError(f"{op_id}.enabled must be bool")
            _check_params(op_id, op)


def preset(name: str, face_id: int = 0) -> Recipe:
    presets = {
        "natural": {
            "skin.smooth": {"amount": 0.45, "texture_keep": 0.85},
            "skin.blemish": {"amount": 0.7}, "skin.tone": {"amount": 0.25},
            "sharpen": {"amount": 0.25},
        },
        "glam": {
            "skin.smooth": {"amount": 0.75, "texture_keep": 0.6},
            "skin.blemish": {"amount": 0.9}, "skin.wrinkle": {"amount": 0.5},
            "skin.tone": {"amount": 0.45}, "eyes.whiten": {"amount": 0.55},
            "teeth.whiten": {"amount": 0.6}, "warp.face_slim": {"amount": 0.2},
            "sharpen": {"amount": 0.4},
        },
        "studio": {
            "skin.smooth": {"amount": 0.6}, "skin.matte": {"amount": 0.65},
            "skin.redness": {"amount": 0.4}, "restore.face": {"amount": 0.4},
            "sharpen": {"amount": 0.35, "clarity": 0.2},
        },
    }
    if name not in presets:
        raise RecipeError(f"unknown preset {name}; available: {', '.join(presets)}")
    operations = []
    for op_id in OP_ORDER:
        if op_id in presets[name]:
            op = default_op(op_id)
            op.update(presets[name][op_id])
            operations.append(op)
    recipe = Recipe(faces=[{"face_id": face_id, "ops": operations}])
    validate(recipe)
    return recipe
