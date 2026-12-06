"""Tests for safe TensorRT capability reporting and unsupported-platform guard."""

import importlib
import platform

import pytest

from src.optimization.build_engine import (
    TensorRTEnvironmentError,
    build_engine,
    check_tensorrt_capability,
)


def test_macos_guard_does_not_import_tensorrt_or_check_cuda(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")

    def unexpected_import(name):
        if name == "tensorrt":
            raise AssertionError("TensorRT import should not occur on macOS")
        return importlib.import_module(name)

    monkeypatch.setattr(importlib, "import_module", unexpected_import)
    capability = check_tensorrt_capability()
    assert not capability.supported
    assert capability.tensorrt_version is None
    assert "macOS/Apple Silicon" in capability.message


def test_build_engine_refuses_to_claim_or_create_engine_on_macos(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    output_path = tmp_path / "not-created.engine"
    with pytest.raises(TensorRTEnvironmentError, match="unsupported on macOS"):
        build_engine(tmp_path / "toy.onnx", output_path)
    assert not output_path.exists()
