# HumanPro architecture

## Product direction
Independent local-first Windows portrait editor. FaceApp is used only as a public feature-category benchmark; no proprietary code, visual assets, branding or weights are reused.

## Layers
- UI (PySide6): file open/save, preview, effect controls, before/after.
- Application services: image document lifecycle and non-destructive edit state.
- Processing: deterministic OpenCV operations now; model backends behind interfaces later.
- Model registry: manifest, file hashes, input/output contracts, runtime and license metadata.
- Research: reproducible metrics, fixed test sets with consent, benchmark CSVs.

## High-resolution image pipeline (24–45 MP target)
- Keep the decoded source immutable; do not resize the document for final export.
- Generate a display proxy with a maximum edge of 1536 px. Interactive controls operate on this proxy.
- Full-resolution CPU effects run in bounded tiles (currently 1024 px cores) with a context halo. The halo is cropped away before writing each core, preventing tile-boundary seams without retaining multiple full-frame intermediates.
- Export always re-runs the selected recipe against the original-resolution pixels.
- Estimate and display source dimensions and decoded memory footprint. A 45 MP 8-bit BGR source alone occupies about 129 MiB; source, output and codec buffers add to peak RAM.
- The current export path is synchronous. A cancellable worker, memory-budget manager, disk-backed tile cache and progress UI are required before calling the large-file workflow production-ready.
- RAW import is a separate decode/develop stage. Never silently treat a camera RAW as an ordinary 8-bit image.

## RAW and Nikon
- Target NEF import through a separately packaged LibRaw-based adapter after camera/codec validation.
- Standard Nikon NEF support must be tested by camera model and compression mode. Nikon HE/HE* files are a separate compatibility case; do not claim support without fixtures and decoder verification.
- Preserve the original RAW file and record develop parameters/output profile as part of the edit recipe.
- Nikon documents that HE/HE* NEF files are not supported by Microsoft's Raw Image Extension; camera-specific compatibility must therefore be explicit in HumanPro.
- RAW decoder, wrapper and redistributed binaries each require a license and packaging review before release.

## MVP vertical slice
1. Load a still image.
2. Keep the original pixels immutable.
3. Produce an adjustable edge-preserving smoothing preview (baseline only; not skin-selective).
4. Toggle original/result.
5. Export the processed image at original dimensions using tiled processing.

## Planned stages
- M0: repo, architecture, packaging and CI.
- M1: image document, UI, classical retouch, tests.
- M1.5: high-resolution tiled processing and image proxy preview.
- M2: model inspection and TFLite/ONNX adapter contracts; no model is activated until tensor metadata is validated.
- M3: face detection, landmarks and semantic masks.
- M4: skin retouch, eye/teeth tools, presets, undo/redo and recipe JSON.
- M5: RAW develop adapter, Windows release, benchmark suite and installer/portable package.

## Model policy
Every model entry must record source, code license, weight license, training dataset, pinned revision, SHA-256, runtime, input/output tensor contract and usage verdict. Unknown fields remain TODO(verify). Android ELF .so files are not treated as Windows libraries.

## Non-destructive document model
Original pixels are retained. Effect parameters are stored separately and re-rendered from the original. Future recipe schema uses normalized coordinates [0,1], versioned operations and deterministic parameters.

## Quality and reproducibility
Record app version, model/runtime versions, model hashes, seed, device and processing parameters. Evaluate identity similarity, LPIPS/SSIM, perceptual quality and landmark stability when suitable reference implementations and permissions are established.
