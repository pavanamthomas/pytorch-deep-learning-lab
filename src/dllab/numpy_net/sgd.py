"""SGD on explicit parameter arrays. No momentum, no autograd.

Take a list of parameters and a matching list of gradients and apply w <- w - lr * (g +
weight_decay * w)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def sgd_step(
    params: list[NDArray[np.floating]],
    grads: list[NDArray[np.floating]],
    lr: float,
    weight_decay: float = 0.0,
) -> None:
    """In-place SGD. ``weight_decay`` is coupled L2: g <- g + wd * p."""
    if lr <= 0.0:
        raise ValueError("lr must be positive")
    if weight_decay < 0.0:
        raise ValueError("weight_decay must be non-negative")
    if len(params) != len(grads):
        raise ValueError("params and grads must have the same length")
    for p, g in zip(params, grads, strict=True):
        if p.shape != g.shape:
            raise ValueError(f"param shape {p.shape} does not match grad shape {g.shape}")
        update = np.asarray(g, dtype=float)
        if weight_decay != 0.0:
            update = update + weight_decay * p
        p -= lr * update


def clip_grad_norm(
    grads: list[NDArray[np.floating]],
    max_norm: float,
    eps: float = 1e-12,
) -> float:
    """Scale all grads so that the concatenated Euclidean norm is at most ``max_norm``.

    Returns the global norm before clipping. This is the same contract as
    ``torch.nn.utils.clip_grad_norm_`` with ``norm_type=2``.
    """
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive")
    total_sq = 0.0
    for g in grads:
        total_sq += float(np.sum(np.asarray(g, dtype=float) ** 2))
    total_norm = float(np.sqrt(total_sq))
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for g in grads:
            g *= clip_coef
    return total_norm
