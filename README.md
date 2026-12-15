# HumanPro

HumanPro is an independent Windows desktop portrait editor and research project. It uses its own UI, processing pipeline, configuration and model adapters. It does not reuse FaceApp source code, assets, branding, model weights or proprietary implementation.

## Current MVP
- Open and save common raster image formats: PNG, JPEG, BMP, WebP and TIFF.
- Keep the decoded original resolution for export; the preview uses a proxy capped at 1536 px on the longest edge.
- Apply the classical edge-preserving softening baseline in overlapping-context tiles for bounded processing memory.
- Before/after preview toggle.
- Local processing; images are not uploaded.
- Windows x64 build through GitHub Actions.

The current MVP effect is a classical OpenCV baseline, not a neural retouch model, and currently affects the full image rather than a skin-only mask. Large-image export currently runs synchronously; background worker, cancellation and progress UI are still planned.

## 24–45 MP photographs
The editor does not downscale the source for final export. It processes the full-resolution image in tiles and displays a reduced preview. A 45 MP decoded 8-bit BGR image is approximately 129 MiB before output and temporary buffers. Ensure sufficient system RAM and free disk space for large TIFF/PNG exports.

## Nikon RAW
Nikon NEF is not enabled in this MVP. RAW decoding and development will be added through a separately validated LibRaw adapter. Support will be verified by camera model and compression mode; Nikon HE/HE* must be treated separately rather than assumed to work. Use a rendered TIFF/JPEG from Nikon NX Studio for now. Nikon's current compatibility guidance notes that Microsoft's Raw Image Extension does not support HE/HE* NEF files:
https://www.nikonimgsupport.com/eu/BV_article?articleNo=000050775&configured=1&lang=en_GB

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

See docs/architecture.md and models/manifest.yaml.
