# HumanPro

HumanPro is an independent Windows desktop portrait editor and research project. It uses its own UI, processing pipeline, configuration and model adapters. It does not reuse FaceApp source code, assets, branding, model weights or proprietary implementation.

## Current MVP
- Open and save common image formats.
- Non-destructive preview of an adjustable edge-preserving portrait-softening baseline (currently applied to the full image, not a skin-only mask).
- Before/after preview toggle.
- Local processing; images are not uploaded.
- Windows x64 build through GitHub Actions.

The current MVP effect is a classical OpenCV baseline, not a neural retouch model. Bundled research models are not enabled until their input/output contracts and provenance are verified.

## Run from source (Windows)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m humanpro
```

## Build
```powershell
pip install -e ".[build]"
pyinstaller --noconfirm --clean --windowed --name HumanPro --collect-all cv2 --collect-all PySide6 src/humanpro/__main__.py
```
The executable is written to `dist/HumanPro/HumanPro.exe`.

## Tests
```powershell
pytest
```

See [docs/architecture.md](docs/architecture.md) and [models/manifest.yaml](models/manifest.yaml).
