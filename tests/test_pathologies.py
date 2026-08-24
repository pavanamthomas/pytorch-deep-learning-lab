"""Activation and depth pathologies that are easy to confuse with optimiser bugs."""

from __future__ import annotations

from dllab.experiments.activations import run_activation_study
from dllab.experiments.gradients import run_vanishing_study


def test_dead_relu_zeros_hidden_and_incoming_weight_grad() -> None:
    study = run_activation_study(seed=2026)
    assert study.dead_relu_fraction_zero == 1.0
    assert study.dead_relu_weight_grad_abs_max == 0.0
    assert study.sigmoid_grad_at_scale_8 < study.sigmoid_grad_at_scale_1
    assert study.tanh_grad_at_scale_8 < study.tanh_grad_at_scale_1


def test_deep_sigmoid_first_layer_grad_shrinks_relative_to_last() -> None:
    shallow = run_vanishing_study(depth=3, seed=2026)
    deep = run_vanishing_study(depth=8, seed=2026)
    assert deep.ratio_first_to_last < shallow.ratio_first_to_last
    assert deep.first_layer_grad_norm < deep.last_layer_grad_norm
