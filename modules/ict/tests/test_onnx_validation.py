"""Structural and numerical validation tests for the synthetic ONNX model."""

import numpy as np
import pytest

from src.optimization.model_export import export_synthetic_model
from src.optimization.onnx_validation import (
    OnnxValidationError,
    compare_torch_and_onnx,
    inspect_onnx_model,
)
from src.optimization.synthetic_model import SyntheticMLP, make_synthetic_inputs


def test_structural_validation_reports_input_and_output_signature(tmp_path):
    path = export_synthetic_model(tmp_path / "toy.onnx")
    info = inspect_onnx_model(path)
    assert info.input_names == ("features",)
    assert info.input_shapes == (("batch_size", SyntheticMLP.input_dim),)
    assert info.output_names == ("scores",)
    assert info.output_shapes == (("batch_size", SyntheticMLP.output_dim),)
    assert info.opset_version == 18


def test_runtime_outputs_match_torch_within_tolerance(tmp_path):
    model = SyntheticMLP(seed=7).eval()
    inputs = make_synthetic_inputs(5, seed=12)
    path = export_synthetic_model(tmp_path / "toy.onnx", model=model)
    comparison = compare_torch_and_onnx(path, model, inputs)
    assert comparison.passed
    assert comparison.max_absolute_difference < 1e-5
    assert "CPUExecutionProvider" in comparison.execution_providers


def test_structure_and_input_errors_are_reported(tmp_path):
    with pytest.raises(OnnxValidationError, match="structural validation"):
        inspect_onnx_model(tmp_path / "missing.onnx")
    path = export_synthetic_model(tmp_path / "toy.onnx")
    with pytest.raises(TypeError, match="inputs must be a torch.Tensor"):
        compare_torch_and_onnx(
            path, SyntheticMLP(), np.zeros((2, SyntheticMLP.input_dim), dtype=np.float32)
        )
