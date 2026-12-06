"""Tests for backend reporting and timing of the synthetic MLP only."""

import torch

from src.optimization.benchmark import benchmark_synthetic_model
from src.optimization.model_export import export_synthetic_model
from src.optimization.synthetic_model import SyntheticMLP, make_synthetic_inputs


def test_benchmark_reports_cpu_and_onnx_runtime_measurements(tmp_path):
    model = SyntheticMLP().eval()
    inputs = make_synthetic_inputs(4)
    onnx_path = export_synthetic_model(tmp_path / "toy.onnx", model=model)
    report = benchmark_synthetic_model(
        model, inputs, onnx_path, warmup_runs=1, measured_runs=3, include_mps=False
    )
    measurements = {item.backend: item for item in report.measurements}
    for backend in ("PyTorch CPU", "ONNX Runtime CPUExecutionProvider"):
        item = measurements[backend]
        assert item.status == "measured"
        assert item.average_latency_ms > 0
        assert item.median_latency_ms > 0
        assert item.throughput_samples_per_second > 0
    assert measurements["PyTorch MPS"].status == "unavailable"


def test_mps_is_skipped_when_runtime_reports_unavailable(tmp_path, monkeypatch):
    model = SyntheticMLP().eval()
    inputs = make_synthetic_inputs(2)
    path = export_synthetic_model(tmp_path / "toy.onnx", model=model)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    report = benchmark_synthetic_model(model, inputs, path, warmup_runs=0, measured_runs=1)
    mps = next(item for item in report.measurements if item.backend == "PyTorch MPS")
    assert mps.status == "unavailable"
    assert "returned False" in mps.reason
