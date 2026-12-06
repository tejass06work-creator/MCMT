"""Safe TensorRT capability check and non-building interface placeholder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import importlib.util
import platform
from pathlib import Path
from typing import Any


class TensorRTEnvironmentError(RuntimeError):
    """Raised when TensorRT engine construction is unavailable or unimplemented."""


@dataclass(frozen=True)
class TensorRTCapability:
    """Result of a platform/package capability check; no engine is built."""

    supported: bool
    system: str
    machine: str
    tensorrt_version: str | None
    message: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_tensorrt_capability() -> TensorRTCapability:
    """Check for a supported Linux x86_64 TensorRT/CUDA environment.

    On macOS the function returns immediately without importing TensorRT or
    querying CUDA. This module intentionally contains no engine-building code.
    """
    system = platform.system()
    machine = platform.machine()
    if system == "Darwin":
        return TensorRTCapability(
            False, system, machine, None,
            "TensorRT engine construction is unsupported on macOS/Apple Silicon; "
            "no TensorRT import or CUDA check was attempted.",
        )
    if system != "Linux" or machine.lower() not in {"x86_64", "amd64"}:
        return TensorRTCapability(
            False, system, machine, None,
            "This placeholder supports capability checks only for Linux x86_64 "
            "NVIDIA environments.",
        )
    if importlib.util.find_spec("tensorrt") is None:
        return TensorRTCapability(
            False, system, machine, None,
            "TensorRT Python bindings are not installed in this environment.",
        )

    try:
        tensorrt = importlib.import_module("tensorrt")
        import torch
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        return TensorRTCapability(
            False, system, machine, None,
            f"Could not verify TensorRT/CUDA availability: {type(exc).__name__}: {exc}",
        )
    if not cuda_available:
        return TensorRTCapability(
            False, system, machine, str(getattr(tensorrt, "__version__", "unknown")),
            "TensorRT is importable, but PyTorch does not report CUDA availability.",
        )
    return TensorRTCapability(
        True, system, machine, str(getattr(tensorrt, "__version__", "unknown")),
        "TensorRT and CUDA appear available. This project placeholder still does "
        "not implement engine construction.",
    )


def build_engine(onnx_path: str | Path, output_path: str | Path) -> None:
    """Refuse to create an engine until a supported builder is implemented.

    The arguments document the future interface. This safe placeholder never
    creates an engine and is intentionally limited to the synthetic toy scope.
    """
    capability = check_tensorrt_capability()
    if not capability.supported:
        raise TensorRTEnvironmentError(capability.message)
    raise TensorRTEnvironmentError(
        "A TensorRT builder is not implemented. No engine was created. "
        f"Requested input={Path(onnx_path)}, output={Path(output_path)}. "
        "Engine work must be implemented and verified on the intended NVIDIA target."
    )
