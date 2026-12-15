# HumanPro architecture

## Product direction
Independent local-first Windows portrait editor. FaceApp is used only as a public feature-category benchmark; no proprietary code, visual assets, branding or weights are reused. Visual direction: restrained dark graphite photo-editor workspace, with only essential controls.

## Layers
- UI (PySide6): image preview, single-image controls, batch queue and export.
- Application services: image document lifecycle, batch job orchestration and non-destructive edit state.
- Processing: deterministic OpenCV operations now; model backends behind interfaces later.
- Model registry: manifest, file hashes, input/output contracts, runtime and license metadata.
- Research: reproducible metrics, fixed test sets with consent, benchmark CSVs.

## High-resolution image pipeline (24–45 MP target)
- Keep the decoded source immutable; do not resize the document for final export.
- Generate a display proxy with a maximum edge of 1536 px. Interactive controls operate on this proxy.
- Full-resolution CPU effects run in bounded tiles (currently 1024 px cores) with a context halo.
- Export re-runs the selected parameters against original-resolution pixels.
- A 45 MP 8-bit BGR source alone occupies about 129 MiB; source, output and codec buffers add to peak RAM.
- Batch processing is sequential and uses one source/output pair at a time to bound memory.
- Current export and batch items run synchronously inside a worker thread. Persistent schedules, pause/resume, cancellation UI, job recovery and a disk-backed tile cache remain planned.
- RAW import is a separate decode/develop stage. Never silently treat camera RAW as an ordinary 8-bit image.

## RAW and camera compatibility
- Planned RAW adapter targets Nikon NEF/NRW and Canon CR2/CR3. Decoder selection and redistribution require license review.
- Test by exact camera body, firmware, RAW compression mode, bit depth and sample files. No broad compatibility claim until tested.
- Nikon HE/HE* is a distinct compatibility case; do not infer support from standard NEF.
- Preserve the original RAW file and record develop parameters, white balance and output color profile in the edit recipe.
- RAW decoder, wrapper and redistributed binaries each require license and packaging review before release.

## Current UI and batch workflow
- Single-photo open, preview, before/after, effect strength and full-resolution export.
- Multi-select raster photo import into a batch queue, output-folder selection and sequential PNG export.
- The current batch queue is an immediate job queue, not yet a persistent calendar/clock scheduler.
- UI uses a dark neutral palette and essential buttons only; Lightroom is a visual mood reference, not a source of assets or copied UI.

## Planned stages
- M0: repo, architecture, packaging and CI.
- M1: image document, UI, classical retouch, tests.
- M1.5: high-resolution tiled processing and image proxy preview.
- M1.6: worker-based batch queue and persistent scheduled-task definitions.
- M2: model inspection and TFLite/ONNX adapter contracts; no model is activated until tensor metadata is validated.
- M3: face detection, landmarks and semantic masks.
- M4: skin retouch, eye/teeth tools, presets, undo/redo and recipe JSON.
- M5: Nikon/Canon RAW develop adapter, Windows release, benchmark suite and installer/portable package.

## Model policy
Every model entry must record source, code license, weight license, training dataset, pinned revision, SHA-256, runtime, input/output tensor contract and usage verdict. Unknown fields remain TODO(verify). Android ELF .so files are not treated as Windows libraries.

## Non-destructive document model
Original pixels are retained. Effect parameters are stored separately and re-rendered from the original. Future recipe schema uses normalized coordinates [0,1], versioned operations and deterministic parameters.

## Quality and reproducibility
Record app version, model/runtime versions, model hashes, seed, device and processing parameters. Evaluate identity similarity, LPIPS/SSIM, perceptual quality and landmark stability when suitable reference implementations and permissions are established.


## Face-aware retouch and viewport

- MediaPipe Tasks Face Landmarker runs locally on a maximum 1280 px analysis proxy. The bundled official task model includes face detection and 478 facial landmarks; the adapter returns a feathered face-oval mask.
- Eye and lip landmark regions are removed from the smoothing mask. The mask is resized to source resolution for full-resolution tiled export.
- OpenCV bilateral smoothing is blended per tile using the mask, so pixels outside the detected face region remain unchanged.
- Optional person segmentation is provided by the user's ML Kit selfie-segmentation TFLite file through LiteRT's Python Interpreter. Its model card specifies RGB float input normalized to [0,1] and two output channels (background/person); the adapter applies softmax and selects the person channel. The person mask is intersected with the face mask. Model import extracts only the known filename from the selected ZIP and checks the TFLite magic header. The official ML Kit model card states Apache 2.0 licensing.
- Mouse wheel scales the preview from 10% to 800%; holding Space while dragging with the left mouse button pans the image.
- The model weights are user-imported at runtime and are not committed or included in the distributable installer. The archive's remaining models are still inspect-only pending independent tensor-contract, accuracy and license validation.


## Responsive preview pipeline

- The selected photo is decoded into a bounded preview proxy (maximum edge 1024 px) and shown immediately.
- Face detection, mask construction, and one maximum-strength bilateral preview are computed by a dedicated QThread worker. Older preview jobs are cancelled when a newer image is selected; generation IDs prevent stale results from replacing the current photo.
- The strength slider uses a 25 ms single-shot timer and blends the cached original/smoothed preview through the cached soft mask. It does not rerun face detection or bilateral filtering while the slider moves.
- The same masked blend function is used for preview, batch, and full-resolution export so the strength setting remains consistent.
- The image viewport caches its scaled QPixmap. Mouse panning only changes the draw offset and blits the cached bitmap; wheel zoom and viewport resize regenerate the scaled bitmap.
- Selecting an item in the batch queue loads that photo into the editor; adding a new batch selection automatically opens its first newly added photo.
