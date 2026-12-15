# HumanPro

HumanPro is a local-first Windows portrait editor. Images are processed on the user's computer; the application does not upload photos.

## Working application features

- Dark photo-editor workspace with a central preview, zoom/pan and before/after comparison.
- Face detection and 478-point facial landmarks through MediaPipe Face Landmarker.
- Face-aware smoothing through an editable soft mask. Eyes, eyebrows and lips are excluded from the smoothing region.
- Person segmentation through LiteRT, used separately by Body Reshape; it is not a prerequisite for face retouch.
- Body Reshape with a fixed-height frame and left/right width handles.
- Batch grid with asynchronous thumbnails, file drop from Explorer, internal drag-reordering and sequential export.
- Portrait and landscape thumbnails keep their natural orientation.
- Full-resolution export from the original image, not from the display thumbnail.

## Processing limits

The active face-retouch effect is OpenCV bilateral smoothing. Face Landmarker provides geometry, not semantic skin parsing. HumanPro does not yet have a validated face-parsing model or a neural skin-texture restoration model, so this is a practical baseline rather than FaceApp-equivalent retouch.

Body Reshape uses a classical OpenCV deformation field and a person mask. It is not a neural body-shape model. Complex backgrounds may show artifacts after strong deformation.

## Runtime models

The Windows package includes two pinned Google models:

- `face_landmarker.task` — face detection and 478 facial landmarks.
- `selfie_segmenter.tflite` — person/background segmentation through LiteRT.

Face Landmarker is required for face retouch. Person segmentation is optional for face retouch and required only for Body Reshape. Both models are verified against pinned SHA-256 hashes. The application uses bundled copies first and falls back to a verified per-user cache at `%APPDATA%\\HumanPro\\models`.

## Supplied archive review

The supplied model archive contains BlazeFace/FSSD detector variants, face-contour and selfie-segmentation files, and `retouch.tflite`. The latter exposes metadata names such as `image` and `inpainted_image`, so it is treated as an inpainting candidate, not as a skin-retouch model. Its exact model card, tensor contract and redistribution license are not verified; it is not loaded by the application.

The supplied `Fac.rar` contains Android ELF `.so` native libraries. They cannot be used as Windows DLLs. No unverified weights or Android binaries are copied into the Windows package.

## Build and tests

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev,build]"
ruff check .
pytest -q
```

See `models/manifest.yaml`, `THIRD_PARTY_NOTICES.md` and `docs/architecture.md`.
