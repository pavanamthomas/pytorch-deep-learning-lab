"""Seed helpers for Python, NumPy, and PyTorch, and a CPU determinism check.

Make a tiny CPU forward pass repeatable given a documented seed, and state what that
does *not* buy on a GPU.

Two successive ``seed_everything(2026)`` CPU forwards of a tiny MLP match."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from dllab._rng import DEFAULT_SEED


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Seed ``random``, NumPy's global RNG, and PyTorch (CPU and CUDA if present).

    This does not call ``torch.use_deterministic_algorithms``. On GPU, some
    kernels remain nondeterministic unless extra environment variables are
    set, and even then some operations are disallowed. CI for this repository
    is CPU.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class ReproducibilityNote:
    cpu_forwards_match: bool
    cuda_available: bool
    warning: str


GPU_WARNING = (
    "CUDA convolutions, atomic reductions, and cuDNN autotune can disagree "
    "across runs with the same seed. torch.use_deterministic_algorithms(True) "
    "reduces the set of allowed kernels; it is not enabled here because CI is CPU."
)


def run_reproducibility_check(seed: int = DEFAULT_SEED) -> ReproducibilityNote:
    from dllab.torch_net.mlp import TorchMLP

    def _forward() -> torch.Tensor:
        seed_everything(seed)
        model = TorchMLP([3, 4, 2], activation="tanh")
        x = torch.randn(5, 3)
        model.eval()
        with torch.no_grad():
            return model(x)

    a = _forward()
    b = _forward()
    return ReproducibilityNote(
        cpu_forwards_match=bool(torch.equal(a, b)),
        cuda_available=bool(torch.cuda.is_available()),
        warning=GPU_WARNING,
    )
