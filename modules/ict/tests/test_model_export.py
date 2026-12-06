"""Tests for exporting the synthetic network to ONNX."""

import onnx
import pytest

from src.optimization.model_export import ModelExportError, export_synthetic_model
from src.optimization.synthetic_model import SyntheticMLP


def test_exports_checked_onnx_with_expected_signature(tmp_path):
    path = export_synthetic_model(tmp_path / "toy.onnx", model=SyntheticMLP(seed=3))
    assert path.is_file()
    assert path.stat().st_size > 0
    graph = onnx.load(str(path)).graph
    assert [item.name for item in graph.input] == ["features"]
    assert [item.name for item in graph.output] == ["scores"]
    onnx.checker.check_model(onnx.load(str(path)))


def test_export_rejects_bad_path_and_opset(tmp_path):
    with pytest.raises(ValueError, match=".onnx extension"):
        export_synthetic_model(tmp_path / "toy.bin")
    with pytest.raises(ValueError, match="opset_version"):
        export_synthetic_model(tmp_path / "toy.onnx", opset_version=1)


def test_export_failure_is_reported_clearly(tmp_path, monkeypatch):
    import torch.onnx

    def fail_export(*args, **kwargs):
        raise RuntimeError("synthetic export failure")

    monkeypatch.setattr(torch.onnx, "export", fail_export)
    with pytest.raises(ModelExportError, match="synthetic export failure"):
        export_synthetic_model(tmp_path / "broken.onnx")
