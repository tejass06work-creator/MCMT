"""Export the synthetic PyTorch model to a reproducible ONNX file."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from .synthetic_model import SyntheticMLP, make_synthetic_inputs


DEFAULT_OPSET = 18


class ModelExportError(RuntimeError):
    """Raised when the synthetic model cannot be exported to ONNX."""


def export_synthetic_model(
    output_path: str | Path,
    *,
    model: SyntheticMLP | None = None,
    opset_version: int = DEFAULT_OPSET,
    example_batch_size: int = 2,
) -> Path:
    """Export a CPU copy of the toy model with a dynamic batch dimension.

    ONNX inputs are named ``features`` with shape ``[batch_size, 8]``; outputs
    are named ``scores`` with shape ``[batch_size, 4]``. No external model or
    weights are loaded.
    """
    if isinstance(opset_version, bool) or not isinstance(opset_version, int) or opset_version < 12:
        raise ValueError("opset_version must be an integer >= 12.")
    target = Path(output_path)
    if target.suffix.lower() != ".onnx":
        raise ValueError("output_path must have a .onnx extension.")
    target.parent.mkdir(parents=True, exist_ok=True)
    source_model = SyntheticMLP() if model is None else model
    if not isinstance(source_model, SyntheticMLP):
        raise TypeError("model must be a SyntheticMLP instance.")
    export_model = copy.deepcopy(source_model).to("cpu").eval()
    example = make_synthetic_inputs(example_batch_size, seed=31415)

    try:
        with torch.inference_mode():
            torch.onnx.export(
                export_model,
                (example,),
                f=target,
                input_names=["features"],
                output_names=["scores"],
                opset_version=opset_version,
                dynamic_axes={
                    "features": {0: "batch_size"},
                    "scores": {0: "batch_size"},
                },
                dynamo=False,
                export_params=True,
                do_constant_folding=True,
            )
    except Exception as exc:
        raise ModelExportError(f"Could not export synthetic model to {target}: {exc}") from exc

    if not target.is_file() or target.stat().st_size == 0:
        raise ModelExportError(f"ONNX exporter did not produce a non-empty file: {target}")
    return target
