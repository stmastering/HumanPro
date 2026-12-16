from __future__ import annotations

from typing import Any


def session_configuration(ort: Any, prefer_gpu: bool = True):
    """Build conservative ONNX Runtime options with DirectML-first selection."""
    available = ort.get_available_providers()
    providers: list[str] = []
    if prefer_gpu and "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    if not providers:
        raise RuntimeError("Не найден совместимый ONNX Runtime execution provider.")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if providers[0] == "DmlExecutionProvider":
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
    else:
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
    return options, providers


def create_session(ort: Any, model_path, prefer_gpu: bool = True):
    """Create a DirectML-first session and retry on CPU if DML cannot initialize."""
    options, providers = session_configuration(ort, prefer_gpu=prefer_gpu)
    try:
        return ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    except Exception:
        if providers[0] != "DmlExecutionProvider" or "CPUExecutionProvider" not in providers:
            raise
        cpu_options, cpu_providers = session_configuration(ort, prefer_gpu=False)
        return ort.InferenceSession(
            str(model_path), sess_options=cpu_options, providers=cpu_providers
        )
