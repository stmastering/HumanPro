# HumanPro Rust migration map

Audit baseline: `feature/rust-native-rewrite` at `f971117db73b02ace32a2f8f41996c34f9491280`.

## Current implementation inventory

| Python module | Responsibility | Migration direction |
|---|---|---|
| `app.py` | PySide6 editor, preview, export, batch UI | Replace with Rust desktop UI; preserve interaction semantics |
| `image_ops.py` | OpenCV raster transforms and tiled processing | Port algorithms with reference-image parity tests |
| `compute_backend.py` | CPU/CUDA backend selection | Replace with explicit CPU/GPU capability layer |
| `batch_grid.py` | Batch queue, thumbnails, ordering and progress | Rust application service + background worker |
| `body_warp.py` | Person-mask-guided classical deformation | Port only after mask and geometry parity tests |
| `portrait_ai.py` | Face landmarks, face parsing and segmentation adapters | Keep model contracts; move inference to native runtimes |
| `abpn.py` | ABPN smoothing and blemish inference/compositing | Preserve exact tensor preprocessing/postprocessing; LiteRT C API or validated ONNX conversion |
| `onnx_runtime.py` | ONNX Runtime provider setup and inference serialization | Rust `ort` or `rten`, validated against reference tensors |
| `model_manager.py` | Model downloads, hashes and cache | Rust model registry with pinned hashes and atomic downloads |

The active model manifest is `models/manifest.yaml`. It lists Face Landmarker, Selfie Segmenter, BiSeNet ResNet18 v2, and the two ABPN LiteRT models. Several user-supplied assets are explicitly quarantined because their preprocessing, decoder, provenance, or license is unverified. RetouchFormer and its export helper are absent from this branch's current tree; the previous checkpoint/export implementation was removed before this baseline. Do not silently substitute another model and claim parity.

## AgX experiment

The separate `feature/agx-color-engine` branch contains `native/agx-bridge`, a small Rust CLI that calls the upstream `agx-photo` crate, plus five TOML presets (Fuji Classic, Kodak Portrait, Monochrome, Cinematic, Wedding). The bridge currently reads a file, applies one preset and writes a file. Its test parses/renders synthetic 4×4 images only. This is a useful integration spike, not a production color pipeline. The Git dependency is not pinned to a revision, and the preset files contain only basic tone/white-balance parameters; they have not been validated on photographic reference sets. Import only after pinning the dependency and adding color/parity tests.

## Target Rust workspace

- `humanpro-core`: immutable image document, color-managed pixel pipeline, edit recipe and deterministic rendering.
- `humanpro-io`: raster/RAW decode, metadata, ICC profiles and export.
- `humanpro-ai`: model registry, tensor contracts, ONNX/LiteRT inference adapters.
- `humanpro-batch`: bounded worker pool, cancellation, progress and deterministic export.
- `humanpro-app`: desktop GUI and application orchestration.

Initial implementation uses `image` + `rayon` for a testable CPU raster core and `eframe/egui` for the native editor shell. It intentionally does not yet claim RAW, ICC, GPU, AI, retouch, body reshape, presets, or batch parity. Those are separate migration stages.

## Validation gates

1. Establish golden inputs and reference outputs from the Python implementation.
2. Port each operation with documented color space, channel order, alpha handling, edge behavior and numeric tolerances.
3. Validate model input/output tensor shapes, normalization, resize/crop policy, coordinate transforms and blending against the existing runtime.
4. Benchmark peak memory and throughput on 24–45 MP images and long batch queues.
5. Test the packaged Windows binary offline with all required runtime assets.
6. Remove Python from the release only after feature and quality parity gates pass.

## First Rust milestone

The initial shell opens common SDR raster formats, shows a preview, provides exposure/contrast/saturation adjustments, and exports PNG/JPEG. Adjustments are non-destructive and always render from the retained original pixels. It is a foundation, not a replacement for the existing Python feature set.
