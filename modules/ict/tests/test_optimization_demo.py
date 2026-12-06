"""Tests for the end-to-end local synthetic optimization demonstration."""

import json

from src.demo.optimization_demo import run_optimization_demo


def test_demo_creates_onnx_and_summary_artifacts(tmp_path):
    result = run_optimization_demo(
        tmp_path, warmup_runs=1, measured_runs=2
    )
    model_path = tmp_path / "synthetic_mlp.onnx"
    summary_path = tmp_path / "optimization_summary.json"
    assert model_path.is_file() and model_path.stat().st_size > 0
    assert result.model_size_bytes == model_path.stat().st_size
    assert result.numerical_comparison["passed"]
    assert summary_path.is_file()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["model_path"] == str(model_path)
    assert saved["tensorrt_capability"]["supported"] is False
