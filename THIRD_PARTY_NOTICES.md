# Third-party notices

HumanPro is configured here as a personal research build. The license of the application code does not override the license of a model checkpoint or its training dataset. This notice records the status supplied with the research specification; entries marked unverified are not represented as cleared.

## Models bundled in the Windows build

### MediaPipe Face Landmarker
- File: `face_landmarker.task`
- Source: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- SHA-256: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
- License: Apache-2.0
- Use: face detection and dense facial landmarks.

### MediaPipe Selfie Segmenter
- File: `selfie_segmenter.tflite`
- Source: https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite
- SHA-256: `191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b`
- License: Apache-2.0 (Google model card)
- Use: person/background segmentation.

The MediaPipe weights and BiSeNet ONNX parser are downloaded and hash-verified during CI, then bundled in the application. No network connection is required after installation.

### BiSeNet Face Parsing — ResNet18 v2 ONNX
- File: `resnet18_v2.onnx`
- Source: https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx
- SHA-256: `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`
- Code license: MIT (yakhyo/face-parsing).
- Weight terms: non-commercial research only; trained on CelebAMask-HQ, whose dataset terms are non-commercial.
- Use: semantic face parsing; HumanPro combines skin (1), nose (10), neck (14) and softly weighted outer ears (7, 8), while protecting brows, eyes, lips and mouth.
- Runtime: ONNX Runtime CPU (MIT; Microsoft); its license text is included in `LICENSES/ONNX-Runtime-MIT.txt`. The BiSeNet repository MIT license is included in `LICENSES/BiSeNet-MIT.txt`.
- The checkpoint remains non-commercial research-only regardless of the permissive code license; do not use this build commercially.

## Research-only models not bundled

| Model | Code license | Weight / dataset terms in supplied specification | Status |
|---|---|---|---|
| CodeFormer | S-Lab-1.0 | non-commercial | Not bundled: source URL, exact checkpoint and SHA-256 not pinned; license not independently verified. |
| GFPGAN v1.4 | Apache-2.0 | non-commercial (StyleGAN2-NC + FFHQ) | Not bundled: source URL, exact checkpoint and SHA-256 not pinned; license not independently verified. |
| Real-ESRGAN x2 | BSD-3-Clause | unknown | Blocked until checkpoint terms are verified. |
| InsightFace ArcFace | MIT | non-commercial (model zoo) | Not bundled: exact model, source URL and SHA-256 not pinned. |

The remaining unbundled entries have not been independently cleared; the table above is a research inventory, not a legal clearance. Personal/non-commercial use does not turn an unknown license into a permission.

### User-supplied Google ML Kit Face Detector V2 model assets (not bundled)
The supplied archive contains a coordinated ML Kit face-detector asset set, not a self-contained Python face-recognition module:
- blazeface.tfl — detector network (input [1, 224, 128, 3], outputs [1, 564, 16] and [1, 564, 1]).
- contours.tfl — contour/landmark network (input [1, 192, 192, 3], outputs [1, 1, 1, 266] and [1, 1, 1, 1]).
- fssd_25_8bit_*.tflite and fssd_medium_8bit_*.tflite — alternate quantized detector networks, paired with fssd_anchors_v2.pb or fssd_anchors_v5.pb.
- LMprec_600.emd, BCLjoy_200.emd, BCLlefteyeclosed_200.emd, BCLrighteyeclosed_200.emd and MFT_fssd_*.pb are associated auxiliary assets in the same archive.

The supplied tensor shapes were inspected from the FlatBuffer metadata; this does not establish image preprocessing, output decoding, anchor generation, landmark coordinate semantics, or detection quality. Public ML Kit runtime logs show these model files being loaded by libface_detector_v2_jni.so; the archive does not contain that native engine. Therefore the assets cannot be activated by simply copying them into HumanPro or passing them to the existing LiteRT segmentation wrapper.

License/redistribution terms for these exact model weights and auxiliary files are not verified. They remain research-only and are not included in the Windows installer. HumanPro continues to use the independently pinned Apache-2.0 MediaPipe Face Landmarker for face detection and landmarks.

### RetouchFormer — AAAI 2024

- Architecture source: https://github.com/Davidcoach/RetouchFormer_AAAI_24
- Authors: Wen Xue, Lianxin Xie, Le Jiang, Tianyi Chen, Chen Liu, Si Wu, Hau-San Wong.
- Checkpoint: `gen_best.pth`, downloaded on demand from https://huggingface.co/Davidscut/RetouchFormer
- SHA-256: `b377844b8109cbc936274e34e07db38624d8d84cbb7e6becfdbcea98f4c27805`
- Checkpoint size: 690,249,970 bytes.
- Hugging Face model card identifies the checkpoint license as MIT. This does not automatically license the upstream architecture source or training data.
- The HumanPro maintainer confirms that permission from the authors has been obtained for this non-commercial research integration. Keep that permission record with the research project; do not infer commercial redistribution rights.
- HumanPro vendors the inference architecture and replaces the upstream CUDA extension path with equivalent PyTorch tensor operations. NVIDIA StyleGAN2-NC CUDA kernel source files are intentionally not copied.
- Runtime: optional PyTorch + torchvision + einops. The model is loaded lazily; its checkpoint is stored in the verified per-user model cache.
- Research use: per-face 512×512 inference, then blending through HumanPro's semantic skin mask to protect eyes, eyebrows, lips and non-skin areas.

## Runtime libraries
- MediaPipe: https://github.com/google-ai-edge/mediapipe — Apache-2.0.
- LiteRT: https://github.com/google-ai-edge/LiteRT — Apache-2.0.
- OpenCV: https://github.com/opencv/opencv — Apache-2.0.
- Pillow: https://github.com/python-pillow/Pillow — HPND.
- PySide6 Essentials: https://www.qt.io/licensing/ — LGPLv3/GPLv3/commercial terms; this build must ship the corresponding Qt notices and comply with the applicable LGPL obligations.
