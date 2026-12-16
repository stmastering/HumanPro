# Vendored RetouchFormer components

The files in this directory are adapted from the RetouchFormer AAAI 2024
research implementation:

- Upstream: https://github.com/Davidcoach/RetouchFormer_AAAI_24
- Publication: RetouchFormer, AAAI 2024 (see the upstream repository for the paper citation).
- The project maintainer has confirmed that permission from the authors was
  obtained for this non-commercial research integration. The permission record
  should be retained with the research project.

The Hugging Face model card for the `gen_best.pth` checkpoint identifies that
checkpoint as MIT-licensed. That statement is specific to the checkpoint and
does not by itself establish the license of every upstream source file or
training dataset.

HumanPro changes the original implementation to:
- remove unused command-line and dataset/training entry points;
- replace the StyleGAN2 fused activation and upfirdn CUDA extension calls with
  PyTorch tensor operations;
- load model parameters on CPU first and optionally move the model to CUDA;
- perform inference on per-face crops and composite through HumanPro's skin mask.

The NVIDIA CUDA extension sources are not included. Other third-party
components retain their upstream attribution in the project-level
`THIRD_PARTY_NOTICES.md`.
