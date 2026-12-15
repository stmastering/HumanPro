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

Both weights are downloaded and hash-verified during CI, then bundled in the application. No network connection is required to use these two models after installation.

## Research-only models not bundled

| Model | Code license | Weight / dataset terms in supplied specification | Status |
|---|---|---|---|
| CodeFormer | S-Lab-1.0 | non-commercial | Not bundled: source URL, exact checkpoint and SHA-256 not pinned; license not independently verified. |
| GFPGAN v1.4 | Apache-2.0 | non-commercial (StyleGAN2-NC + FFHQ) | Not bundled: source URL, exact checkpoint and SHA-256 not pinned; license not independently verified. |
| Real-ESRGAN x2 | BSD-3-Clause | unknown | Blocked until checkpoint terms are verified. |
| BiSeNet face parsing | unknown | non-commercial (CelebAMask-HQ) | Blocked until exact checkpoint and code license are verified. |
| InsightFace ArcFace | MIT | non-commercial (model zoo) | Not bundled: exact model, source URL and SHA-256 not pinned. |

The supplied specification marks all of these entries `verified: false`; therefore the table above is a research inventory, not a legal clearance. Personal/non-commercial use does not turn an unknown license into a permission.

## Runtime libraries
- MediaPipe: https://github.com/google-ai-edge/mediapipe — Apache-2.0.
- LiteRT: https://github.com/google-ai-edge/LiteRT — Apache-2.0.
- OpenCV: https://github.com/opencv/opencv — Apache-2.0.
- Pillow: https://github.com/python-pillow/Pillow — HPND.
- PySide6 Essentials: https://www.qt.io/licensing/ — LGPLv3/GPLv3/commercial terms; this build must ship the corresponding Qt notices and comply with the applicable LGPL obligations.
