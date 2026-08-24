"""Weight-initialisation schemes for the NumPy affine layers.

Draw W so that hidden activations neither collapse to a constant nor explode at the
start of training."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dllab._rng import get_rng


def zeros(in_features: int, out_features: int) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    if in_features < 1 or out_features < 1:
        raise ValueError("in_features and out_features must be positive")
    return np.zeros((in_features, out_features), dtype=float), np.zeros(out_features, dtype=float)


def gaussian(
    in_features: int,
    out_features: int,
    scale: float,
    seed: int | np.random.Generator | None = 2026,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    if in_features < 1 or out_features < 1:
        raise ValueError("in_features and out_features must be positive")
    if scale < 0.0:
        raise ValueError("scale must be non-negative")
    rng = get_rng(seed)
    w = rng.normal(0.0, scale, size=(in_features, out_features))
    b = np.zeros(out_features, dtype=float)
    return w, b


def xavier_uniform(
    in_features: int,
    out_features: int,
    seed: int | np.random.Generator | None = 2026,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Glorot uniform: U(-a, a) with a = sqrt(6 / (fan_in + fan_out)).

    Variance is 2 / (fan_in + fan_out), the tanh-oriented choice.
    """
    if in_features < 1 or out_features < 1:
        raise ValueError("in_features and out_features must be positive")
    rng = get_rng(seed)
    bound = np.sqrt(6.0 / (in_features + out_features))
    w = rng.uniform(-bound, bound, size=(in_features, out_features))
    b = np.zeros(out_features, dtype=float)
    return w, b


def he_normal(
    in_features: int,
    out_features: int,
    seed: int | np.random.Generator | None = 2026,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """He normal: N(0, 2 / fan_in). Intended for ReLU."""
    if in_features < 1 or out_features < 1:
        raise ValueError("in_features and out_features must be positive")
    rng = get_rng(seed)
    std = np.sqrt(2.0 / in_features)
    w = rng.normal(0.0, std, size=(in_features, out_features))
    b = np.zeros(out_features, dtype=float)
    return w, b


def init_affine(
    in_features: int,
    out_features: int,
    scheme: str,
    seed: int | np.random.Generator | None = 2026,
    scale: float = 1.0,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    name = scheme.lower()
    if name == "zeros":
        return zeros(in_features, out_features)
    if name in {"gaussian", "large"}:
        return gaussian(in_features, out_features, scale=scale, seed=seed)
    if name in {"xavier", "glorot", "xavier_uniform"}:
        return xavier_uniform(in_features, out_features, seed=seed)
    if name in {"he", "he_normal", "kaiming"}:
        return he_normal(in_features, out_features, seed=seed)
    raise ValueError(f"unknown init scheme {scheme!r}")
