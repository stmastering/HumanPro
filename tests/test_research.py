import json

import numpy as np
import pytest

from humanpro.research import masks
from humanpro.research.recipe import (
    OPS,
    Recipe,
    RecipeError,
    default_op,
    preset,
    validate,
)


def test_presets_roundtrip():
    for name in ("natural", "glam", "studio"):
        recipe = preset(name)
        validate(recipe)
        restored = Recipe.from_json(recipe.to_json())
        assert restored.digest() == recipe.digest()


def test_recipe_rejects_out_of_range_and_unknown_fields():
    recipe = preset("natural")
    recipe.faces[0]["ops"][0]["amount"] = 1.5
    with pytest.raises(RecipeError):
        validate(recipe)
    op = default_op("skin.smooth")
    op["unknown"] = 1
    with pytest.raises(RecipeError):
        validate(Recipe(faces=[{"face_id": 0, "ops": [op]}]))


def test_recipe_rejects_duplicate_faces_and_ops():
    op = default_op("skin.smooth")
    with pytest.raises(RecipeError):
        validate(Recipe(faces=[{"face_id": 0, "ops": [op, dict(op)]}]))
    with pytest.raises(RecipeError):
        validate(Recipe(faces=[{"face_id": 0, "ops": []},
                               {"face_id": 0, "ops": []}]))


def test_bool_is_not_number():
    op = default_op("skin.blemish")
    op["keep_moles"] = 1
    with pytest.raises(RecipeError):
        validate(Recipe(faces=[{"face_id": 0, "ops": [op]}]))


def test_all_ops_have_defaults():
    for op_id in OPS:
        assert default_op(op_id)["id"] == op_id


def test_region_masks_are_valid():
    rng = np.random.default_rng(0)
    points = np.clip(rng.random((478, 3)).astype(np.float32) * 0.6 + 0.2, 0, 1)
    result = masks.build(points, (256, 256))
    for name in ("face", "skin", "lips", "eyes", "sclera", "iris_l"):
        assert result[name].shape == (256, 256)
        assert result[name].dtype == np.uint8
    assert result["skin"].max() > 0


def test_recipe_rejects_unknown_schema():
    with pytest.raises(RecipeError):
        Recipe.from_json(json.dumps({"schema": 99}))
