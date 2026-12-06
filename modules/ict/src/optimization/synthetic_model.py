"""A deterministic toy network and reproducible numerical input generator."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


class SyntheticMLP(nn.Module):
    """Small fully connected network for synthetic optimization examples.

    The input is a float tensor shaped ``[batch_size, 8]`` and the output is a
    float tensor shaped ``[batch_size, 4]``. Weights are initialized from a
    fixed seed without changing the caller's global random-number state.
    """

    input_dim = 8
    hidden_dim = 16
    output_dim = 4

    def __init__(self, *, seed: int = 1729) -> None:
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer.")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layers = nn.Sequential(
                nn.Linear(self.input_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.output_dim),
            )

    def forward(self, features: Tensor) -> Tensor:
        """Map an eight-value synthetic feature row to four output values."""
        return self.layers(features)


def make_synthetic_inputs(
    batch_size: int = 4,
    *,
    seed: int = 2718,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Generate repeatable ``[batch_size, 8]`` standard-normal inputs.

    Values are generated on CPU with a local generator, then moved to the
    requested device. This keeps samples reproducible without relying on MPS
    random-number generation.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    target = torch.device(device)
    if target.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available in this environment.")
    if target.type not in {"cpu", "mps"}:
        raise ValueError("device must be 'cpu' or 'mps'.")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randn((batch_size, SyntheticMLP.input_dim), generator=generator)
    return values.to(device=target)


def available_torch_devices() -> Sequence[str]:
    """Return supported demo devices, including MPS only when usable."""
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    return tuple(devices)
