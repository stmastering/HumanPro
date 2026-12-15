# Product scope and feature roadmap

## Reference benchmark: FaceApp public feature descriptions
The public FaceApp product pages describe portrait retouching, skin tone and blemish correction, wrinkle smoothing, makeup, hair color/style/volume, beard styles, facial feature sizing, eye color, light effects, background/effect filters, presets and before/after comparison. Store listings also describe age/gender transformations and style transfer. This is a feature-category benchmark only, not a specification to reproduce its implementation or assets.

## HumanPro scope

| Capability | Target | Planned implementation |
|---|---|---|
| Open/save portrait | MVP | OpenCV + Qt |
| Before/after | MVP | Original buffer + rendered preview |
| General softening baseline | MVP | OpenCV bilateral filter; full-frame only |
| Skin-only retouch | M2/M3 | Face/skin mask + retouch backend |
| Face detection | M2 | Validated BlazeFace or FSSD model |
| Face contours/landmarks | M2 | Validated contours model or independent replacement |
| Person/background mask | M2 | Validated selfie segmentation model |
| Blemish/wrinkle cleanup | M3 | Mask-aware classical tools, then validated model |
| Face geometry adjustments | M3 | Landmark-guided local warps with limits |
| Eyes/teeth tools | M3 | Region masks and controlled color/contrast operations |
| Presets and recipe JSON | M3 | Versioned non-destructive operation graph |
| Makeup and hair styling | M4 | Requires dedicated permitted models and assets |
| Background replacement, lighting looks | M4 | Segmentation + independent image operations |
| Batch export and upscale/restoration | M4 | Separate backends, individually validated |

## Explicit exclusions
- Face swap, identity transfer or borrowing another person's identity.
- Reuse of FaceApp source code, models, weights, visual assets, names, icons or proprietary implementation.
- Shipping an unverified model or Android native library as a Windows dependency.
- Claims of skin-specific editing until a face/skin mask is actually applied.

## Product principles
- Local-first processing; no image upload by default.
- Original pixels remain available; effects are editable and reversible.
- Every model has a manifest entry and SHA-256.
- Unsupported or unverified features are labelled as such.
