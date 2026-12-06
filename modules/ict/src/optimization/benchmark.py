"""Repeatable microbenchmarks for the synthetic MLP on local runtimes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
from pathlib import Path
import statistics
from time import perf_counter
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch

from .synthetic_model import SyntheticMLP


@dataclass(frozen=True)
class BackendMeasurement:
    """Latency and status for one specific execution backend."""

    backend: str
    status: str
    average_latency_ms: float | None
    median_latency_ms: float | None
    throughput_samples_per_second: float | None
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkReport:
    """Benchmark settings and measurements for all attempted backends."""

    warmup_runs: int
    measured_runs: int
    batch_size: int
    methodology: str
    measurements: tuple[BackendMeasurement, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "warmup_runs": self.warmup_runs,
            "measured_runs": self.measured_runs,
            "batch_size": self.batch_size,
            "methodology": self.methodology,
            "measurements": [item.as_dict() for item in self.measurements],
        }


def _measure(
    backend: str,
    run_once: Callable[[], object],
    *,
    warmup_runs: int,
    measured_runs: int,
    batch_size: int,
    synchronize: Callable[[], None] | None = None,
) -> BackendMeasurement:
    try:
        for _ in range(warmup_runs):
            run_once()
        if synchronize is not None:
            synchronize()

        durations: list[float] = []
        for _ in range(measured_runs):
            start = perf_counter()
            run_once()
            if synchronize is not None:
                synchronize()
            durations.append((perf_counter() - start) * 1_000.0)
        average = statistics.fmean(durations)
        median = statistics.median(durations)
        throughput = batch_size / (average / 1_000.0) if average > 0 else None
        return BackendMeasurement(
            backend, "measured", average, median, throughput
        )
    except Exception as exc:
        return BackendMeasurement(
            backend, "failed", None, None, None,
            reason=f"{type(exc).__name__}: {exc}",
        )


def benchmark_synthetic_model(
    model: SyntheticMLP,
    inputs: torch.Tensor,
    onnx_path: str | Path,
    *,
    warmup_runs: int = 5,
    measured_runs: int = 30,
    include_mps: bool = True,
) -> BenchmarkReport:
    """Benchmark PyTorch CPU, optional MPS, and ONNX Runtime CPU inference.

    Each backend receives warmup calls followed by repeated ``perf_counter``
    timings. MPS runs synchronize around measurements to account for async GPU
    execution. Throughput is samples/second for this batch size. These local
    microbenchmarks are illustrative, not universal performance claims.
    """
    if not isinstance(model, SyntheticMLP):
        raise TypeError("model must be a SyntheticMLP instance.")
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor.")
    if inputs.ndim != 2 or inputs.shape[1] != model.input_dim or inputs.shape[0] <= 0:
        raise ValueError(f"inputs must have shape [positive_batch_size, {model.input_dim}].")
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError("warmup_runs must be a non-negative integer.")
    if isinstance(measured_runs, bool) or not isinstance(measured_runs, int) or measured_runs <= 0:
        raise ValueError("measured_runs must be a positive integer.")

    batch_size = int(inputs.shape[0])
    measurements: list[BackendMeasurement] = []
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    cpu_inputs = inputs.detach().to(device="cpu", dtype=torch.float32).contiguous()
    with torch.inference_mode():
        measurements.append(_measure(
            "PyTorch CPU",
            lambda: cpu_model(cpu_inputs),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            batch_size=batch_size,
        ))

    if include_mps and torch.backends.mps.is_available():
        try:
            mps_model = copy.deepcopy(model).to("mps").eval()
            mps_inputs = cpu_inputs.to("mps")
            with torch.inference_mode():
                measurements.append(_measure(
                    "PyTorch MPS",
                    lambda: mps_model(mps_inputs),
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                    batch_size=batch_size,
                    synchronize=torch.mps.synchronize,
                ))
        except Exception as exc:
            measurements.append(BackendMeasurement(
                "PyTorch MPS", "unavailable", None, None, None,
                reason=f"{type(exc).__name__}: {exc}",
            ))
    else:
        reason = (
            "MPS was not requested."
            if not include_mps
            else "torch.backends.mps.is_available() returned False."
        )
        measurements.append(BackendMeasurement(
            "PyTorch MPS", "unavailable", None, None, None, reason=reason
        ))

    try:
        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        providers = session.get_providers()
        if "CPUExecutionProvider" not in providers:
            raise RuntimeError(f"CPUExecutionProvider not active: {providers}")
        input_array = np.ascontiguousarray(cpu_inputs.numpy())
        run_ort = lambda: session.run(["scores"], {"features": input_array})
        measurements.append(_measure(
            "ONNX Runtime CPUExecutionProvider",
            run_ort,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            batch_size=batch_size,
        ))
    except Exception as exc:
        measurements.append(BackendMeasurement(
            "ONNX Runtime CPUExecutionProvider", "failed", None, None, None,
            reason=f"{type(exc).__name__}: {exc}",
        ))

    return BenchmarkReport(
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        batch_size=batch_size,
        methodology=(
            "Warmup calls are excluded. Each measured call is timed with "
            "time.perf_counter; MPS is synchronized after each call. "
            "Throughput is batch samples divided by mean call duration."
        ),
        measurements=tuple(measurements),
    )
