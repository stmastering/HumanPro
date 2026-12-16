from __future__ import annotations

from types import SimpleNamespace

from humanpro.onnx_runtime import create_session, session_configuration


class _Options:
    pass


class _FakeOrt:
    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = "all"

    class ExecutionMode:
        ORT_SEQUENTIAL = "sequential"

    SessionOptions = _Options

    def __init__(self, providers, fail_directml=False):
        self._providers = providers
        self.fail_directml = fail_directml
        self.calls = []

    def get_available_providers(self):
        return self._providers

    def InferenceSession(self, path, sess_options, providers):
        self.calls.append(providers)
        if self.fail_directml and providers[0] == "DmlExecutionProvider":
            raise RuntimeError("DirectML device unavailable")
        return SimpleNamespace(get_providers=lambda: providers)


def test_directml_is_preferred_and_uses_safe_session_options():
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    options, providers = session_configuration(ort)

    assert providers == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert options.execution_mode == "sequential"
    assert options.enable_mem_pattern is False
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1


def test_cpu_is_used_when_directml_is_not_available():
    ort = _FakeOrt(["CPUExecutionProvider"])
    options, providers = session_configuration(ort)

    assert providers == ["CPUExecutionProvider"]
    assert options.intra_op_num_threads == 4


def test_session_retries_on_cpu_when_directml_initialization_fails():
    ort = _FakeOrt(
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        fail_directml=True,
    )
    session = create_session(ort, "model.onnx")

    assert ort.calls == [
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert session.get_providers() == ["CPUExecutionProvider"]
