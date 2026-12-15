# HumanPro

HumanPro is an independent Windows desktop portrait editor and research project. It uses its own UI, processing pipeline, configuration and model adapters. It does not reuse FaceApp source code, assets, branding, model weights or proprietary implementation.

## Current MVP

- Minimal dark graphite desktop interface.
- Open and save common raster formats: PNG, JPEG, BMP, WebP and TIFF.
- Multi-file batch queue, output-folder selection and sequential batch export.
- Original-resolution export and reduced preview proxy.
- Face-aware mask from MediaPipe Face Landmarker (face detection + 478 landmarks), with eye and lip exclusion zones.
- LiteRT person segmentation; person mask is intersected with the face mask.
- Mouse-wheel zoom, drag-to-pan, before/after preview and retouch-strength control.
- Local processing; images are not uploaded.

The current effect is masked OpenCV bilateral smoothing. It is not yet semantic skin parsing or neural inpainting: it does not distinguish every skin/hair/eyebrow region and does not claim to restore lost texture. Texture-preserving retouch and detailed skin maps are the next algorithm stage.

## AI model setup

**The Windows installer contains no model weights.** On the first explicit AI-model download or first photo analysis, HumanPro downloads two pinned Google MediaPipe assets over HTTPS into `%APPDATA%\\HumanPro\\models`:

- Face Landmarker task model — face detection and dense facial landmarks.
- Selfie Segmenter LiteRT model — person/background mask.

Each asset is checked against a pinned SHA-256 digest and file signature. Downloads use a temporary `.part` file and are atomically moved into the model cache only after verification. Once downloaded, the models work offline. The **Загрузить AI-модели** button performs this work in a background thread.

The supplied `models_bundled.zip` is no longer required. Separate BlazeFace and FSSD files are redundant for the current pipeline; `contours.tfl` is superseded by Face Landmarker landmarks. `retouch.tflite` remains disabled until its model card, license, input/output tensor contract and inpainting behavior are independently verified. These unverified files are neither copied into the installer nor downloaded by HumanPro.

LiteRT runs locally on the CPU in this stage. See `models/manifest.yaml` for source URLs, licenses, hashes and activation status.

## Run from source (Windows)

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m humanpro
```

## Build

```powershell
pip install -e ".[build]"
pyinstaller --noconfirm --clean --windowed --name HumanPro --collect-all cv2 --collect-all PySide6 --collect-all mediapipe --collect-all ai_edge_litert src/humanpro/__main__.py
```

The executable is written to `dist/HumanPro/HumanPro.exe`. The build does not download or bundle model weights.

## 24–45 MP photographs

The source is retained for final export; preview and AI analysis use reduced proxies. A 45 MP decoded 8-bit BGR image is approximately 129 MiB before output and temporary buffers. Ensure sufficient system RAM and free disk space for large TIFF/PNG exports.

## Nikon and Canon RAW

Direct RAW decoding is not enabled yet. The next RAW milestone targets Nikon NEF/NRW and Canon CR2/CR3 through a separately validated decoder adapter. Compatibility must be verified by camera model and compression mode. For now, develop RAW files in the camera manufacturer's software and export TIFF or JPEG before opening them in HumanPro.

## Tests

```powershell
pytest
ruff check .
```

See `docs/architecture.md`, `docs/product-scope.md` and `models/manifest.yaml`.
