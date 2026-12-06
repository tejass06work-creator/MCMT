"""Run the synthetic PyTorch-to-ONNX workflow and local backend benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from ..optimization.benchmark import BenchmarkReport, benchmark_synthetic_model
from ..optimization.build_engine import TensorRTCapability, check_tensorrt_capability
from ..optimization.model_export import export_synthetic_model
from ..optimization.onnx_validation import (
    compare_torch_and_onnx,
    inspect_onnx_model,
)
from ..optimization.synthetic_model import SyntheticMLP, make_synthetic_inputs


@dataclass(frozen=True)
class OptimizationDemoResult:
    """Summary of the synthetic export, validation, benchmark, and TRT check."""

    model_path: str
    model_size_bytes: int
    structural_validation: dict[str, Any]
    numerical_comparison: dict[str, Any]
    benchmark: dict[str, Any]
    tensorrt_capability: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_output_directory() -> Path:
    """Return the Task A artifact directory inside this module."""
    module_root = Path(__file__).resolve().parents[2]
    return module_root / "artifacts" / "optimization"


def run_optimization_demo(
    output_directory: str | Path | None = None,
    *,
    warmup_runs: int = 5,
    measured_runs: int = 30,
) -> OptimizationDemoResult:
    """Export, validate, compare, benchmark, and report the synthetic MLP."""
    output_dir = default_output_directory() if output_directory is None else Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "synthetic_mlp.onnx"
    model = SyntheticMLP(seed=1729).eval()
    inputs = make_synthetic_inputs(batch_size=32, seed=2718)

    exported_path = export_synthetic_model(model_path, model=model)
    structural = inspect_onnx_model(exported_path)
    comparison = compare_torch_and_onnx(exported_path, model, inputs)
    benchmark: BenchmarkReport = benchmark_synthetic_model(
        model,
        inputs,
        exported_path,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
    )
    capability: TensorRTCapability = check_tensorrt_capability()

    result = OptimizationDemoResult(
        model_path=str(exported_path),
        model_size_bytes=exported_path.stat().st_size,
        structural_validation=structural.as_dict(),
        numerical_comparison=comparison.as_dict(),
        benchmark=benchmark.as_dict(),
        tensorrt_capability=capability.as_dict(),
    )
    summary_path = output_dir / "optimization_summary.json"
    summary_path.write_text(
        json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    """Run the demo from either the module root or repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--measured-runs", type=int, default=30)
    args = parser.parse_args()
    try:
        result = run_optimization_demo(
            args.output_dir,
            warmup_runs=args.warmup_runs,
            measured_runs=args.measured_runs,
        )
    except Exception as exc:
        parser.exit(1, f"Optimization demo failed: {type(exc).__name__}: {exc}\n")
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
