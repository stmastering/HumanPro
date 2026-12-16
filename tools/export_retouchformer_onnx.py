from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "humanpro" / "retouchformer_vendor"
sys.path.insert(0, str(VENDOR))


class PredictionOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        prediction, _attention = self.model(image)
        return prediction


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the official RetouchFormer checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from model.RetouchFormer import InpaintGenerator

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError("Unsupported RetouchFormer checkpoint structure")

    model = InpaintGenerator()
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    export_model = PredictionOnly(model).eval()
    sample = torch.linspace(-1.0, 1.0, 3 * 512 * 512, dtype=torch.float32).reshape(1, 3, 512, 512)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        (sample,),
        str(args.output),
        input_names=["image"],
        output_names=["retouched"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        reference = export_model(sample).cpu().numpy()
    actual = session.run(["retouched"], {"image": sample.numpy()})[0]
    if actual.shape != reference.shape:
        raise RuntimeError(f"ONNX output shape mismatch: {actual.shape} != {reference.shape}")
    max_error = float(np.max(np.abs(actual - reference)))
    mean_error = float(np.mean(np.abs(actual - reference)))
    if not np.allclose(actual, reference, rtol=2e-3, atol=2e-3):
        raise RuntimeError(
            f"ONNX numerical parity failed: max_abs={max_error:.6g}, mean_abs={mean_error:.6g}"
        )
    print(
        f"ONNX export passed: {args.output.stat().st_size} bytes; "
        f"max_abs={max_error:.6g}; mean_abs={mean_error:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
