# HumanPro

HumanPro is an independent Windows desktop portrait editor and research project. It uses its own UI, processing pipeline, configuration and model adapters. It does not reuse FaceApp source code, assets, branding, model weights or proprietary implementation.

## Current MVP
- Minimal dark graphite desktop interface inspired by the restrained visual language of photo editors; no Lightroom assets or branding.
- Open and save common raster formats: PNG, JPEG, BMP, WebP and TIFF.
- Multi-file batch queue, output-folder selection and sequential batch export.
- Original-resolution export; preview proxy capped at 1536 px on the longest edge.
- Tiled CPU processing for large images, with bounded working memory.
- Before/after preview and one global softening control.
- Local processing; images are not uploaded.

The current effect is a classical OpenCV baseline, not a neural retouch model, and affects the full image rather than a skin-only mask. Batch jobs currently run immediately when started; persistent scheduled jobs, pause/resume and cancellation controls remain planned.

## 24–45 MP photographs
The editor does not downscale the source for final export. It processes the full-resolution image in tiles and displays a reduced preview. A 45 MP decoded 8-bit BGR image is approximately 129 MiB before output and temporary buffers. Ensure sufficient system RAM and free disk space for large TIFF/PNG exports.

## Nikon and Canon RAW
Direct RAW decoding is not enabled yet. The next RAW milestone targets Nikon NEF/NRW and Canon CR2/CR3 through a separately validated decoder adapter. Compatibility must be verified by camera model and compression mode; Nikon HE/HE* and Canon camera-specific RAW variants must not be assumed supported without fixtures. For now, develop RAW files in the camera manufacturer's software and export TIFF or JPEG before opening them in HumanPro.

## Run from source (Windows)
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e ".[dev]"
    python -m humanpro

## Build
    pip install -e ".[build]"
    pyinstaller --noconfirm --clean --windowed --name HumanPro --collect-all cv2 --collect-all PySide6 src/humanpro/__main__.py

The executable is written to dist/HumanPro/HumanPro.exe.

## Tests
    pytest

See docs/architecture.md, docs/product-scope.md and models/manifest.yaml.
