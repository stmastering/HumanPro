# HumanPro architecture

## Product direction
Independent local-first Windows portrait editor. FaceApp is used only as a public feature-category benchmark; no proprietary code, visual assets, branding or weights are reused. Visual direction: restrained dark graphite photo-editor workspace, with only essential controls.

## Layers
- UI (PySide6): image preview, single-image controls, batch queue and export.
- Application services: image document lifecycle, batch job orchestration and non-destructive edit state.
- Processing: MediaPipe Face Landmarker + LiteRT inference, with OpenCV retouch and deformation operations.
- Model registry: manifest, file hashes, input/output contracts, runtime and license metadata.
- Research: reproducible metrics, fixed test sets with consent, benchmark CSVs.

## High-resolution image pipeline (24–45 MP target)
- Keep the decoded source immutable; do not resize the document for final export.
- Generate a display proxy with a maximum edge of 1536 px. Interactive controls operate on this proxy.
- Full-resolution CPU effects run in bounded tiles (currently 1024 px cores) with a context halo.
- Export re-runs the selected parameters against original-resolution pixels.
- A 45 MP 8-bit BGR source alone occupies about 129 MiB; source, output and codec buffers add to peak RAM.
- Batch processing is sequential and uses one source/output pair at a time to bound memory.
- Batch export runs in a worker thread and processes one source/output pair at a time. Single-photo full-resolution export currently runs synchronously in the UI thread and should be moved to a worker. Persistent schedules, pause/resume, job recovery and a disk-backed tile cache remain planned.
- RAW import is a separate decode/develop stage. Never silently treat camera RAW as an ordinary 8-bit image.

## RAW and camera compatibility
- Planned RAW adapter targets Nikon NEF/NRW and Canon CR2/CR3. Decoder selection and redistribution require license review.
- Test by exact camera body, firmware, RAW compression mode, bit depth and sample files. No broad compatibility claim until tested.
- Nikon HE/HE* is a distinct compatibility case; do not infer support from standard NEF.
- Preserve the original RAW file and record develop parameters, white balance and output color profile in the edit recipe.
- RAW decoder, wrapper and redistributed binaries each require license and packaging review before release.

## Current UI and batch workflow
- Single-photo open, preview, before/after, effect strength and full-resolution export.
- Multi-select raster photo import into an orientation-aware thumbnail grid, file drop from Explorer, internal drag-reordering, output-folder selection and sequential export.
- The current batch queue is an immediate job queue, not yet a persistent calendar/clock scheduler.
- UI uses a dark neutral palette and essential buttons only; Lightroom is a visual mood reference, not a source of assets or copied UI.

## Planned stages
- M0–M1.6: application foundation, UI, classical masked retouch, proxy preview and batch queue.
- M2: pinned model registry and LiteRT runtime integration (face detection/landmarks + person segmentation are now active).
- M3: semantic face parsing, defect maps and region-specific masks.
- M4: texture-preserving skin retouch, presets, undo/redo and recipe JSON.
- M5: validated Nikon/Canon RAW adapter, benchmark suite and Windows release.

## Model policy
Every model entry must record source, code license, weight license, training dataset, pinned revision, SHA-256, runtime, input/output tensor contract and usage verdict. Unknown fields remain TODO(verify). Android ELF .so files are not treated as Windows libraries.

## Non-destructive document model
Original pixels are retained. Effect parameters are stored separately and re-rendered from the original. Future recipe schema uses normalized coordinates [0,1], versioned operations and deterministic parameters.

## Quality and reproducibility
Record app version, model/runtime versions, model hashes, seed, device and processing parameters. Evaluate identity similarity, LPIPS/SSIM, perceptual quality and landmark stability when suitable reference implementations and permissions are established.


## Face-aware retouch and viewport

- MediaPipe Tasks Face Landmarker runs locally on a maximum 1280 px analysis proxy. Its task bundle includes face detection and 478 facial landmarks; the adapter returns a feathered face-oval mask.
- Eye, eyebrow and lip landmark regions are removed from the smoothing mask. The mask is resized to source resolution for full-resolution export.
- The Google MediaPipe Selfie Segmenter is executed through LiteRT for person segmentation. It is optional for face retouch and required only for Body Reshape; face smoothing does not fail if person segmentation is unavailable.
- The current effect is OpenCV bilateral smoothing blended through the mask. This is not semantic skin parsing or neural inpainting.
- Both model assets are bundled in the Windows package and verified against pinned SHA-256 hashes. Source runs can download missing assets into `%APPDATA%\\HumanPro\\models`.
- Separate BlazeFace/FSSD files are not needed by the current pipeline. `contours.tfl` is superseded by Face Landmarker landmarks. `retouch.tflite` remains disabled until its model card, license and tensor contract are verified.
- Mouse wheel scales the preview from 10% to 800%; left-drag pans the image.


## Responsive preview pipeline

- The selected photo is decoded into a bounded preview proxy (maximum edge 1024 px) and shown immediately.
- Face detection, mask construction, and one maximum-strength bilateral preview are computed by a dedicated QThread worker. Older preview jobs are cancelled when a newer image is selected; generation IDs prevent stale results from replacing the current photo.
- The strength slider uses a 25 ms single-shot timer and blends the cached original/smoothed preview through the cached soft mask. It does not rerun face detection or bilateral filtering while the slider moves.
- The same masked blend function is used for preview, batch, and full-resolution export so the strength setting remains consistent.
- The image viewport caches its scaled QPixmap. Mouse panning only changes the draw offset and blits the cached bitmap; wheel zoom and viewport resize regenerate the scaled bitmap.
- Selecting an item in the batch queue loads that photo into the editor; adding a new batch selection automatically opens its first newly added photo.


## Research analysis and recipes

- `humanpro.research.analysis` loads an EXIF-oriented RGB proxy and computes a streaming SHA-256 for the original file.
- MediaPipe Face Landmarker returns up to 20 faces with normalized 478-point landmarks, a normalized face box, approximate yaw/pitch/roll and an exploratory ITA estimate from cheek patches.
- `humanpro.research.masks` builds separate face, skin, lip, eye, brow, nose, iris and sclera masks from landmark polygons. These geometric masks are a research baseline and require validation against annotated portraits.
- Analysis is cached as JSON and compressed NPZ. Cache identity includes image SHA-256, analyzer version, model SHA-256, face count and proxy size. A JSON-only cache hit is rejected when masks were requested but the NPZ is absent.
- Versioned JSON recipes define parameter ranges and operation order for natural/glam/studio presets. The schema is a parameter container; the UI renderer for every operation is not yet implemented.
- Each analysis output can include a provenance sidecar with app/analyzer version, Git commit, Python/platform, dependency versions and active model hashes.
- CLI entry point: `humanpro-research`. Commands: `models`, `analyze`, `recipe init`, `recipe validate`, `info`.

## Windows package size strategy

- Use PySide6 Essentials, not the full PySide6 meta-package; Qt WebEngine and PDF add-ons are not needed by this editor.
- Use MediaPipe's OpenCV contrib dependency; prune the unused FFmpeg video-I/O binary because Qt renders the UI.
- Avoid collecting every module/data file from OpenCV and MediaPipe. Collect runtime binaries and MediaPipe Tasks modules only.
- Exclude unused Matplotlib and tkinter from the frozen executable.
- Bundle only the two active, pinned MediaPipe runtime models. Duplicate/unused BlazeFace, FSSD and contour models are omitted. Unverified archive weights are not loaded or packaged.
- ZIP compression is applied after PyInstaller onedir packaging. A future installer can use LZMA/solid compression, but extraction time and antivirus false positives should be measured before changing format.
