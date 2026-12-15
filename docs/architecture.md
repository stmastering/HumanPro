# HumanPro architecture

## Product direction
Independent local-first Windows portrait editor. FaceApp is used only as a public feature-category benchmark; no proprietary code, visual assets, branding or weights are reused.

## Layers
- UI (PySide6): file open/save, preview, effect controls, before/after.
- Application services: image document lifecycle and non-destructive edit state.
- Processing: deterministic OpenCV operations now; model backends behind interfaces later.
- Model registry: manifest, file hashes, input/output contracts, runtime and license metadata.
- Research: reproducible metrics, fixed test sets with consent, benchmark CSVs.

## MVP vertical slice
1. Load a still image.
2. Keep the original immutable in memory.
3. Produce an adjustable edge-preserving full-image smoothing preview (baseline only; not skin-selective).
4. Toggle original/result.
5. Export the processed image.

## Planned stages
- M0: repo, architecture, packaging and CI.
- M1: image document, UI, classical retouch, tests.
- M2: model inspection and TFLite/ONNX adapter contracts; no model is activated until tensor metadata is validated.
- M3: face detection, landmarks and semantic masks.
- M4: skin retouch, eye/teeth tools, presets, undo/redo and recipe JSON.
- M5: Windows release, benchmark suite and installer/portable package.

## Model policy
Every model entry must record source, code license, weight license, training dataset, pinned revision, SHA-256, runtime, input/output tensor contract and usage verdict. Unknown fields remain TODO(verify). Android ELF .so files are not treated as Windows libraries.

## Non-destructive document model
Original pixels are retained. Effect parameters are stored separately and re-rendered from the original. Future recipe schema uses normalized coordinates [0,1], versioned operations and deterministic parameters.

## Quality and reproducibility
Record app version, model/runtime versions, model hashes, seed, device and processing parameters. Evaluate identity similarity, LPIPS/SSIM, perceptual quality and landmark stability when suitable reference implementations and permissions are established.
