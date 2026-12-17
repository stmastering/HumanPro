# Retouch and UI preservation plan

## Non-negotiable migration constraints

HumanPro's existing skin-retouch quality and established user interface are product requirements, not optional features to recreate later. The Rust rewrite must not replace the known-good workflow with a lower-quality approximation.

- Keep the existing Python implementation and its history available as the behavioral reference until Rust parity is demonstrated.
- Do not remove, silently change, or route users away from the working retouch path during incremental migration.
- Preserve the established UI information architecture and interaction behavior. A native toolkit is an implementation detail, not a reason to redesign the product.
- Ship no claim of retouch parity based only on successful compilation or unit tests.

## Phase 0 — establish the reference

Before porting skin retouch, identify the exact implementation and its dependencies in the reference revision. Document the complete processing graph, model files and hashes, preprocessing, inference outputs, masks, blending, defaults, and user-visible controls.

Create a legally and securely stored golden portrait set with representative lighting, skin tones, ages, facial hair, makeup, glasses, occlusions, hair boundaries, and image resolutions. For each case, record:
- original input and reference output;
- all retouch settings and model/runtime versions;
- intermediate face/skin/protection masks where available;
- expected behavior around eyes, eyebrows, lips, nostrils, hair, and face contours.

Do not commit private portrait data to the public repository. Commit only test harnesses, synthetic fixtures, hashes/metadata where appropriate, and documented procedures.

## Phase 1 — parity harness

Build deterministic comparisons between the reference implementation and the Rust implementation. Compare intermediate masks as well as final images. Use suitable metrics (pixel error, SSIM/perceptual comparison, mask overlap) together with mandatory visual review; metrics alone cannot certify natural-looking skin.

Record tolerances per stage. Differences caused by nondeterministic inference must be characterized rather than hidden by loose thresholds. A regression blocks promotion of that stage.

## Phase 2 — incremental Rust ports

Port one independently testable stage at a time:
1. image color/geometry conventions and input normalization;
2. face detection/landmarks and coordinate transforms;
3. skin-region segmentation and protection masks;
4. retouch/inference model execution with verified preprocessing and postprocessing;
5. texture/detail restoration, edge-aware blending, and final compositing.

Keep the reference route available behind an explicit compatibility path while the corresponding Rust stage is validated. Do not substitute a generic blur or a different model and call it equivalent skin retouch.

Model weights, licenses, provenance, tensor layouts, normalization, color order, and output decoding must be verified before integration. Quarantined or undocumented assets are not production-ready.

## Phase 3 — preserve the interface

Inventory the existing screens, panels, tools, labels, shortcuts, slider ranges/defaults, preview behavior, zoom/pan, before/after comparison, undo/reset, batch flows, and export behavior. Capture reference screenshots and interaction notes.

Recreate the same information architecture and workflows in the native UI. Validate side-by-side against the reference at common window sizes and DPI scales. Avoid redesign during the engine migration; improvements can be proposed separately after parity.

## Release gates

A Rust retouch path is eligible to become the default only when:
- golden portrait tests pass and visual review finds no material quality regression;
- protected facial features and hair boundaries remain intact;
- settings and defaults behave consistently with the reference;
- UI workflows required for the release are present and validated;
- Windows CI builds and tests pass on the target architecture.

Until then, the Rust app is an incremental foundation/prototype, not a replacement for the established HumanPro workflow.
