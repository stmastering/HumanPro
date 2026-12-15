# HumanPro

HumanPro is an independent local-first Windows portrait editor and research project. It uses its own UI, processing pipeline, configuration and model adapters.

## Current MVP
- Minimal dark desktop interface; raster import, before/after, zoom/pan, batch queue and export.
- Face-aware mask from MediaPipe Face Landmarker (face detection + dense 478 landmarks).
- LiteRT person segmentation; person mask is intersected with the face mask.
- Research analysis: multi-face landmarks, approximate pose, cheek-patch ITA estimate, geometric region masks, cached JSON/NPZ analysis and provenance sidecar.
- Versioned JSON recipes with Natural, Glam and Studio parameter presets.
- Local image processing; no photo upload.
- Body Reshape tools: brush-based Push, Slim, Size, Width, Tall, Enlarge and local Recovery.
- Person segmentation is separate from the face-retouch mask; Lock Background composites the warped subject over the untouched original background.
- Body edits are stored as ordered normalized-coordinate operations, support local undo/reset, and are applied again at full source resolution on export.

The Body Reshape engine is a classical OpenCV remap/deformation-field implementation, not a neural body parser. Brush placement is manual; segmentation only supplies the subject silhouette. Strong deformations can still expose edge artifacts. Vacated contour pixels receive limited OpenCV Telea inpainting; textured or complex backgrounds may smear. LaMa inpainting is not yet integrated.

The active retouch effect is masked OpenCV bilateral smoothing. The recipe schema is a non-destructive parameter format and is not yet a full renderer for all listed operations. The analysis/recipe CLI is a research tool; it does not claim that every operation is already wired to the GUI.

## Runtime models in the Windows build
The portable Windows build includes exactly two pinned Google MediaPipe model weights:
- `face_landmarker.task` — face detection and 478 landmarks.
- `selfie_segmenter.tflite` — person/background mask through LiteRT.

CI downloads these official assets and verifies SHA-256 before packaging. The app first checks its bundled model directory; source runs fall back to a verified per-user cache at `%APPDATA%\\HumanPro\\models`. Both models work offline after installation.

Separate BlazeFace, FSSD and face-contour files are not included because they duplicate the current Face Landmarker stage or are unused. The supplied `retouch.tflite` is quarantined until its model card, exact input/output tensor contract and license are verified. The Android `Fac.rar` contains Android `.so` native libraries and is not a Windows model pack.

## Research CLI
In the Windows portable build, run these from PowerShell in the HumanPro folder. The result is shown in a dialog. For source installs, use the `humanpro-research` command:

```powershell
HumanPro.exe research models
HumanPro.exe research recipe init --preset natural -o out\\recipe.json
HumanPro.exe research recipe validate out\\recipe.json
HumanPro.exe research analyze photo.jpg -o out\\photo.analysis.json
HumanPro.exe research info
```

Analysis writes JSON, facial region masks to a compressed NPZ cache, and a `.provenance.json` sidecar. Cache keys include source-image hash, analyzer version, model hash, face count and proxy size. If the mask cache is missing, analysis is recomputed rather than returning an incomplete cache hit.

## Build and tests

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev,build]"
ruff check .
pytest -q
```

The GitHub Actions Windows workflow creates a portable onedir package. PySide6 Essentials replaces the full PySide6 meta-package (no Qt WebEngine/PDF addons); OpenCV is supplied by MediaPipe's contrib dependency; the unused FFmpeg video-I/O binary is pruned from the frozen package. PyInstaller excludes unused Matplotlib and tkinter modules and collects only required runtime binaries/modules.

See `models/manifest.yaml`, `THIRD_PARTY_NOTICES.md` and `docs/architecture.md`.
