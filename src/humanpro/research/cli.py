from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from humanpro.model_manager import ASSETS, ensure_required_models

from .analysis import load, run
from .provenance import record, write_sidecar
from .recipe import Recipe, RecipeError, preset, validate


def _analyze(args) -> int:
    image = load(args.image)
    analysis = run(image, num_faces=args.num_faces, use_cache=not args.no_cache)
    output = Path(args.output) if args.output else Path("out") / f"{Path(args.image).stem}.analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(analysis.to_json(), encoding="utf-8")
    write_sidecar(output, extra={"image": str(image.path), "num_faces": args.num_faces})
    print(f"faces={len(analysis.faces)} -> {output}")
    for face in analysis.faces:
        print(f"face {face.face_id}: width={face.face_width_norm:.3f} "
              f"yaw={face.pose_deg['yaw']:.1f} ITA={face.ita_deg}")
    for warning in analysis.warnings:
        print(f"warning: {warning}")
    return 0


def _recipe_init(args) -> int:
    recipe = preset(args.preset)
    if args.image:
        recipe.source_sha256 = load(args.image).sha256
    validate(recipe)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(recipe.to_json(), encoding="utf-8")
    print(f"{output} digest={recipe.digest()} ops={len(recipe.faces[0]['ops'])}")
    return 0


def _recipe_validate(args) -> int:
    recipe = Recipe.from_json(Path(args.recipe).read_text(encoding="utf-8"))
    print(f"OK schema={recipe.schema} faces={len(recipe.faces)} digest={recipe.digest()}")
    return 0


def _models(args) -> int:
    if args.sync:
        models = ensure_required_models()
        for key, path in models.items():
            print(f"verified {key}: {path}")
    else:
        for key, spec in ASSETS.items():
            print(f"{key:24} {spec['filename']} sha256={spec['sha256']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="humanpro-research")
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("image")
    analyze.add_argument("-o", "--output")
    analyze.add_argument("--num-faces", type=int, default=4)
    analyze.add_argument("--no-cache", action="store_true")
    analyze.set_defaults(func=_analyze)

    recipe = sub.add_parser("recipe").add_subparsers(dest="recipe_command", required=True)
    init = recipe.add_parser("init")
    init.add_argument("--preset", default="natural", choices=("natural", "glam", "studio"))
    init.add_argument("--image")
    init.add_argument("-o", "--output", default="out/recipe.json")
    init.set_defaults(func=_recipe_init)
    check = recipe.add_parser("validate")
    check.add_argument("recipe")
    check.set_defaults(func=_recipe_validate)

    models = sub.add_parser("models")
    models.add_argument("--sync", action="store_true")
    models.set_defaults(func=_models)

    sub.add_parser("info").set_defaults(func=lambda _args: (
        print(json.dumps(record(), ensure_ascii=False, indent=2)) or 0
    ))
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError, RecipeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
