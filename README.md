# HumanPro

HumanPro is an independent Windows desktop portrait editor and research project. It uses its own UI, processing pipeline, configuration and model adapters. It does not reuse FaceApp source code, assets, branding, model weights or proprietary implementation.

## Current MVP
- Minimal dark graphite desktop interface inspired by the restrained visual language of photo editors; no Lightroom assets or branding.
- Open and save common raster formats: PNG, JPEG, BMP, WebP and TIFF.
- Multi-file batch queue, output-folder selection and sequential batch export.
- Original-resolution export; preview proxy capped at 1536 px on the longest edge.
- Tiled CPU processing for large images, with bounded working memory.
- Face-aware retouch mask from MediaPipe Tasks Face Landmarker (BlazeFace detector + 478 facial landmarks): facial oval with eye and lip exclusion zones; the smoothing effect is blended only inside the mask.
- Optional LiteRT person-segmentation model imported from the user's ZIP archive and intersected with the face mask.
- Mouse-wheel zoom (10%–800%) and Space + left mouse drag to pan the preview.
- Before/after preview and one global retouch-strength control.
- Local processing; images are not uploaded.

The retouch pipeline now detects facial landmarks locally with MediaPipe Tasks Face Landmarker, constructs a feathered face-region mask, excludes eye and lip regions, and blends the classical OpenCV smoothing only inside that mask. The optional user-supplied LiteRT selfie-segmentation model refines the mask by intersecting it with the person mask. This is face-region smoothing, not semantic skin parsing: it does not yet distinguish skin from eyebrows, facial hair, or every hairline pixel. The supplied model weights are imported locally from the ZIP and are not redistributed in the public repository or Windows installer. Batch jobs run immediately when started; persistent scheduled jobs, pause/resume and cancellation controls remain planned.

## AI model setup\n\nThe Windows installer includes Google's MediaPipe Face Landmarker task model (downloaded from the official model host and SHA-256 verified during the build). Use **Подключить AI-модель** and select the original `models_bundled.zip` supplied with the project. HumanPro extracts only the named selfie-segmentation TFLite model into `%APPDATA%\\HumanPro\\models`, then loads it through Google's LiteRT CPU interpreter. Face detection and landmark extraction work without importing that archive. The other supplied FSSD, BlazeFace, contours and retouch files are not activated yet: their tensor contracts, preprocessing/postprocessing and licensing still require independent validation.\n\nThe installer includes the LiteRT and MediaPipe runtimes, but does not contain user-supplied model weights.\n\n## 24–45 MP photographs
The editor does not downscale the source for final export. It processes the full-resolution image in tiles and displays a reduced preview. A 45 MP decoded 8-bit BGR image is approximately 129 MiB before output and temporary buffers. Ensure sufficient system RAM and free disk space for large TIFF/PNG exports.

## Nikon and Canon RAW
Direct RAW decoding is not enabled yet. The next RAW milestone targets Nikon NEF/NRW and Canon CR2/CR3 through a separately validated decoder adapter. Compatibility must be verified by camera model and compression mode; Nikon HE/HE* and Canon camera-specific RAW variants must not be assumed supported without fixtures. For now, develop RAW files in the camera manufacturer's software and export TIFF or JPEG before opening them in HumanPro.

## Run from source (Windows)

Download the official Face Landmarker task model into the repository root before starting the app:

    Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile face_landmarker.task

Verify its SHA-256 against `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e ".[dev]"
    python -m humanpro

## Build
    pip install -e ".[build]"
    pyinstaller --noconfirm --clean --windowed --name HumanPro --collect-all cv2 --collect-all PySide6 --collect-all mediapipe --collect-all ai_edge_litert --add-data "face_landmarker.task;." src/humanpro/__main__.py

The executable is written to dist/HumanPro/HumanPro.exe.

## Tests
    pytest

See docs/architecture.md, docs/product-scope.md and models/manifest.yaml.
