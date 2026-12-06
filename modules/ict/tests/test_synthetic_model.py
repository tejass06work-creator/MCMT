"""Tests for deterministic synthetic model construction and inputs."""

import torch

from src.optimization.synthetic_model import (
    SyntheticMLP,
    available_torch_devices,
    make_synthetic_inputs,
)


def test_model_initialization_is_deterministic():
    first = SyntheticMLP(seed=41)
    second = SyntheticMLP(seed=41)
    for first_value, second_value in zip(first.state_dict().values(), second.state_dict().values()):
        torch.testing.assert_close(first_value, second_value)


def test_model_forward_has_documented_shapes():
    model = SyntheticMLP().eval()
    inputs = make_synthetic_inputs(batch_size=7)
    with torch.inference_mode():
        output = model(inputs)
    assert inputs.shape == (7, SyntheticMLP.input_dim)
    assert output.shape == (7, SyntheticMLP.output_dim)
    assert available_torch_devices()[0] == "cpu"


def test_synthetic_inputs_are_reproducible_and_seeded():
    first = make_synthetic_inputs(3, seed=88)
    second = make_synthetic_inputs(3, seed=88)
    different = make_synthetic_inputs(3, seed=89)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first, different)


def test_mps_request_is_conditional_on_actual_availability():
    if torch.backends.mps.is_available():
        values = make_synthetic_inputs(2, device="mps")
        assert values.device.type == "mps"
    else:
        import pytest

        with pytest.raises(RuntimeError, match="MPS was requested"):
            make_synthetic_inputs(2, device="mps")
