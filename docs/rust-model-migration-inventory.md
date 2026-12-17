# Rust migration: active model inventory

Reference: feature/ai-retouch-clean-ui, commit f971117db73b02ace32a2f8f41996c34f9491280.
Scope: only models used by the control branch. RetouchFormer and unrelated research assets are excluded.

## Active model weights

| Role | Model file | Runtime / format | SHA-256 |
|---|---|---|---|
| Face detection + 478 landmarks | face_landmarker.task | MediaPipe Tasks | 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff |
| Face semantic parsing | resnet18_v2.onnx (BiSeNet ResNet18 v2) | ONNX Runtime | e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16 |
| Neural skin smoothing | skin-smooth-512-gpu.tflite (ABPN) | LiteRT / TFLite | c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043 |
| Blemish localization | skin-blemish-768-gpu.tflite (ABPN companion) | LiteRT / TFLite | 8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5 |
| Person mask for Body Reshape only | selfie_segmenter.tflite | LiteRT / TFLite | 191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b |

## Original weight sources

- Face Landmarker: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- Selfie Segmenter: https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite
- BiSeNet: https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx
- ABPN converted models: https://huggingface.co/ellyxeo/skin-retouch-gpu. The control branch downloads gzip archives and validates the SHA-256 of the decompressed model file.

## Tensor contracts and processing semantics

### BiSeNet ResNet18 v2
- RGB input resized to 512x512, float32, normalized with ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225], NCHW [1,3,512,512].
- Output logits [1,19,H,W]; class map is channel argmax.
- Skin mask uses classes 1 (skin), 10 (nose), 14 (neck); ears 7 and 8 are included at alpha 0.28. Eye, brow, lip and mouth classes are protected/excluded.

### ABPN smoothing
- RGB face crop resized to 512x512 using OpenCV INTER_AREA, float32 divided by 255, NHWC.
- Output expected [1,512,512,3]. The reference interprets it as a blend-layer map and applies its existing quadratic source/model blend. Preserve the exact equation and rounding in src/humanpro/abpn.py.

### ABPN blemish detector
- RGB face crop resized to 768x768 using INTER_AREA, float32 divided by 255, NHWC.
- Output expected [1,768,768,1]. Probability map is resized linearly; threshold >0.35 with a soft transition through 0.50. OpenCV Telea inpainting radius 3 is applied by the reference. This is classical inpainting, not a separate neural inpainting model.

### Face landmarks and mask
- Face Landmarker is configured for up to 50 faces, detection and presence confidence 0.18.
- Dense landmarks support face crop localization and feature-protection regions. BiSeNet parsing and landmark guards are both essential; do not replace them with a simple oval or person mask.
- Preserve crop geometry, edge padding, multi-face behavior, landmark exclusions, lip contour guards, mask feathering and original-resolution compositing from src/humanpro/portrait_ai.py.

### Selfie Segmenter
- Used for person segmentation in Body Reshape, not as the face-retouch skin mask. Keep these paths separate.

## Rust port strategy

1. Keep exact weight files and SHA-256 pins; do not silently substitute newer checkpoints.
2. Implement model loading and tensor-contract validation in Rust first, without changing the existing Python product path.
3. Use ONNX Runtime via a Rust binding or stable native FFI for BiSeNet; use LiteRT/TFLite C API or a verified Rust binding for the TFLite models. Do not re-export or retrain weights.
4. Port preprocessing, crop/landmark logic, mask construction, postprocessing and blending as separate testable stages. Runtime compatibility alone is not parity.
5. Compare intermediate tensors, masks and final images against the control-branch Python implementation on a private golden portrait set. Never commit private portraits to the public repository.
6. Do not make Rust the default until visual quality, feature protection, multi-face behavior and UI parity pass review.

## Explicit exclusions

RetouchFormer and its checkpoints are excluded. The experimental mask-guided retouch.tflite, ML Kit/FSSD/BlazeFace assets, unidentified .emd files and unrelated research weights are not active control-branch dependencies; do not add them to the Rust runtime.