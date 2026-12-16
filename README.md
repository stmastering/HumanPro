# HumanPro

HumanPro is a local-first Windows portrait editor. Images are processed on the user's computer; the application does not upload photos.

## Working application features

- Dark photo-editor workspace with a central preview, zoom/pan and before/after comparison.
- Face detection and 478-point facial landmarks through MediaPipe Face Landmarker.
- Face-aware smoothing through an editable soft mask. Eyes, eyebrows and lips are excluded from the smoothing region.
- Optional RetouchFormer AAAI 2024 neural retouch engine: processes detected faces independently at 512×512 and blends the generated texture only through the semantic skin mask.
- Person segmentation through LiteRT, used separately by Body Reshape; it is not a prerequisite for face retouch.
- Body Reshape with a fixed-height frame and left/right width handles.
- Batch grid with asynchronous thumbnails, file drop from Explorer, internal drag-reordering and sequential export.
- Portrait and landscape thumbnails keep their natural orientation.
- Full-resolution export from the original image, not from the display thumbnail.

## Processing limits

The default face-retouch effect remains the lightweight OpenCV smoother. The optional RetouchFormer engine provides learned imperfection removal and skin synthesis. HumanPro runs it per detected face and restricts the final blend to the BiSeNet skin mask; eyes, brows, lips and the background are preserved by that mask. This is a research integration, not a claim of equivalence to FaceApp.

Body Reshape uses a classical OpenCV deformation field and a person mask. It is not a neural body-shape model. Complex backgrounds may show artifacts after strong deformation.

## RetouchFormer (optional research engine)

Install the optional runtime with:

```powershell
pip install -e ".[retouchformer]"
```

The portable build prepares the checkpoint alongside the other verified runtime assets; development installs or builds without bundled assets download `gen_best.pth` (690,249,970 bytes) into `%APPDATA%\\HumanPro\\models` on first activation and verify SHA-256 `b377844b8109cbc936274e34e07db38624d8d84cbb7e6becfdbcea98f4c27805`. The checkpoint is not embedded in the source repository or ordinary application archive. PyTorch uses CUDA when available and otherwise falls back to CPU; CPU inference is substantially slower. The RetouchFormer checkbox activates the neural preview and full-resolution export. The strength slider controls the final blend amount.

The inference path uses the official AAAI 2024 model architecture with PyTorch-native upsampling/activation operations instead of compiling the upstream NVIDIA CUDA extensions. See `THIRD_PARTY_NOTICES.md` for authorship, permission and model provenance.

## Runtime models

The Windows package includes two pinned Google models:

- `face_landmarker.task` — face detection and 478 facial landmarks.
- `selfie_segmenter.tflite` — person/background segmentation through LiteRT.

Face Landmarker is required for face retouch. Person segmentation is optional for face retouch and required only for Body Reshape. All downloaded models are verified against pinned SHA-256 hashes. The application uses bundled copies first and falls back to a verified per-user cache at `%APPDATA%\\HumanPro\\models`.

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
