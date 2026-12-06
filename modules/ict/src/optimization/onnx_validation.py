"""ONNX structural checks and separate PyTorch/ONNX Runtime parity testing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .synthetic_model import SyntheticMLP, make_synthetic_inputs


class OnnxValidationError(RuntimeError):
    """Raised when an ONNX file cannot be loaded, checked, or executed."""


@dataclass(frozen=True)
class OnnxModelInfo:
    """Model structure reported by the ONNX graph after checker validation."""

    path: str
    input_names: tuple[str, ...]
    input_shapes: tuple[tuple[int | str | None, ...], ...]
    output_names: tuple[str, ...]
    output_shapes: tuple[tuple[int | str | None, ...], ...]
    opset_version: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumericalComparison:
    """Numerical output comparison for the explicit CPU execution path."""

    max_absolute_difference: float
    mean_absolute_difference: float
    atol: float
    rtol: float
    passed: bool
    execution_providers: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _value_shape(value_info: onnx.ValueInfoProto) -> tuple[int | str | None, ...]:
    shape = value_info.type.tensor_type.shape
    dimensions: list[int | str | None] = []
    for dimension in shape.dim:
        if dimension.dim_param:
            dimensions.append(dimension.dim_param)
        elif dimension.HasField("dim_value"):
            dimensions.append(int(dimension.dim_value))
        else:
            dimensions.append(None)
    return tuple(dimensions)


def inspect_onnx_model(model_path: str | Path) -> OnnxModelInfo:
    """Load a model, run ``onnx.checker``, and return its tensor signature.

    This checks graph structure only. It does not compare inference results.
    """
    path = Path(model_path)
    try:
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
    except Exception as exc:
        raise OnnxValidationError(f"ONNX structural validation failed for {path}: {exc}") from exc

    graph_inputs = tuple(item for item in model.graph.input if item.name not in {
        initializer.name for initializer in model.graph.initializer
    })
    opsets = [item.version for item in model.opset_import if item.domain in {"", "ai.onnx"}]
    if not opsets:
        raise OnnxValidationError(f"ONNX model {path} does not declare a standard opset.")
    return OnnxModelInfo(
        path=str(path),
        input_names=tuple(item.name for item in graph_inputs),
        input_shapes=tuple(_value_shape(item) for item in graph_inputs),
        output_names=tuple(item.name for item in model.graph.output),
        output_shapes=tuple(_value_shape(item) for item in model.graph.output),
        opset_version=int(opsets[0]),
    )


def compare_torch_and_onnx(
    model_path: str | Path,
    model: SyntheticMLP,
    inputs: torch.Tensor | None = None,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> NumericalComparison:
    """Run CPU inference in PyTorch and ONNX Runtime and compare outputs.

    Structural checking is performed first, but reported separately by
    :func:`inspect_onnx_model`. ONNX Runtime is explicitly restricted to its
    CPU provider; this function makes no claim about CoreML execution.
    """
    if not isinstance(model, SyntheticMLP):
        raise TypeError("model must be a SyntheticMLP instance.")
    if inputs is not None and not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0
           for value in (atol, rtol)):
        raise ValueError("atol and rtol must be non-negative numbers.")
    if not np.isfinite([atol, rtol]).all():
        raise ValueError("atol and rtol must be finite.")

    info = inspect_onnx_model(model_path)
    if info.input_names != ("features",) or info.output_names != ("scores",):
        raise OnnxValidationError("ONNX model input/output names do not match the toy model contract.")
    sample = make_synthetic_inputs(4, seed=1618) if inputs is None else inputs
    if sample.ndim != 2 or sample.shape[1] != model.input_dim:
        raise ValueError(f"inputs must have shape [batch_size, {model.input_dim}].")
    sample_cpu = sample.detach().to(device="cpu", dtype=torch.float32).contiguous()

    try:
        source_model = SyntheticMLP()
        source_model.load_state_dict(model.state_dict())
        source_model.eval()
        with torch.inference_mode():
            torch_output = source_model(sample_cpu).cpu().numpy()

        session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        providers = tuple(session.get_providers())
        ort_output = session.run(
            ["scores"], {"features": sample_cpu.numpy()}
        )[0]
    except Exception as exc:
        raise OnnxValidationError(f"Could not compare PyTorch and ONNX Runtime outputs: {exc}") from exc

    difference = np.abs(torch_output - ort_output)
    return NumericalComparison(
        max_absolute_difference=float(difference.max()) if difference.size else 0.0,
        mean_absolute_difference=float(difference.mean()) if difference.size else 0.0,
        atol=float(atol),
        rtol=float(rtol),
        passed=bool(np.allclose(torch_output, ort_output, atol=atol, rtol=rtol)),
        execution_providers=providers,
    )
