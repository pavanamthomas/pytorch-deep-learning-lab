# pytorch-deep-learning-lab

[![CI](https://github.com/pavanamthomas/pytorch-deep-learning-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/pavanamthomas/pytorch-deep-learning-lab/actions)

Hand-written affine maps, activations, losses, and SGD. Checked against
finite differences and against PyTorch autograd on synthetic maps. No
pretrained wrapper, no leaderboard.

Algebra of the three-way check:
[`AUTOGRAD_VS_FINITE_DIFFERENCES.md`](AUTOGRAD_VS_FINITE_DIFFERENCES.md)
(chain rule, central differences, autograd, ReLU at 0, ill-scaled softmax).
NumPy MLP with no autograd: [`src/dllab/numpy_net/`](src/dllab/numpy_net/).
Same init, same batch, NumPy vs PyTorch:
[`src/dllab/torch_net/compare.py`](src/dllab/torch_net/compare.py).
Kinks the tests have to keep visible:
[`docs/failures_and_corrections.md`](docs/failures_and_corrections.md).

Agreement on one MLP does not audit every PyTorch operator. At a ReLU kink
the hand derivative and a central difference are allowed to disagree.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pytest
python scripts/run_all.py
```

Python 3.11+. CPU torch is enough. CI is CPU.

## Implementation notes

NumPy weights are `(in, out)` so `x @ W` is the map on the page. PyTorch
`nn.Linear` is `(out, in)`. Comparison code transposes; it does not hope
that two RNGs coincide.

Softmax and cross-entropy are fused. The Jacobian is `(p - y)/N`. A
separate softmax layer is an avoidable source of overflow.

Gradient checking uses central differences and an ε sweep. A single ε is
not a proof. ReLU at 0 is excluded from the "smooth map" claim.

Adam with `weight_decay` is coupled L2. AdamW is decoupled. I compare them
on a two-parameter quadratic so the difference is a path, not a slogan.

The 1-D conv ([`src/dllab/torch_net/cnn.py`](src/dllab/torch_net/cnn.py))
is a Toeplitz map on a planted-motif DGP. Weight sharing, local receptive
field. Not an image classifier.

Seeds go through `get_rng` / `seed_everything`. GPU nondeterminism is
documented rather than "fixed" with a flag CI never exercises.

## Pathologies in the tree

- Zero initialisation: hidden units remain identical.
- Large initialisation: sigmoid local derivatives collapse; deep tanh
  gradients explode.
- Deep sigmoid stack: first-layer gradient norm shrinks with depth.
- Dead ReLU: a large negative bias zeros the incoming-weight gradient.
- BatchNorm: train-mode output on a size-4 batch is not eval-mode output.
- Unweighted CE on a 5%/95% Gaussian DGP: accuracy can look fine while
  minority recall does not.
- Finite differences: ε too large (truncation) and too small (cancellation);
  ReLU kink (not a \(C^2\) point).

Write-ups: [`docs/failure_modes.md`](docs/failure_modes.md). Tests cover
the closed-form affine+ReLU+MSE, the ε sweep, CE decrease on a linearly
separable toy, BatchNorm train≠eval, clip of `(3, 4)` to `(0.6, 0.8)`,
disjoint train/test indices, `state_dict` round-trip.

`scripts/run_all.py` writes figures under `outputs/figures/` and a numeric
summary to `outputs/tables/run_summary.csv`. Regenerable. Code plus tests
are the source of truth.

## Limits

Every DGP is stylised. Two-moons accuracy is not a result about a natural
dataset. Tiny epoch counts are for CI time. Matching autograd on one MLP
does not audit every operator. Weighted CE changes the finite-sample
objective; it is not a sampling-design correction. GPU bitwise
reproducibility is not claimed — [`docs/reproducibility.md`](docs/reproducibility.md).
Complex-step derivatives are not implemented. Residual nets, LayerNorm,
and LR schedules are out of this MLP stack. [`ROADMAP.md`](ROADMAP.md).

Coverage/SE arguments this derivative work relies on:
[statistical-reasoning-validation](https://github.com/pavanamthomas/statistical-reasoning-validation).
Identification language that must not be borrowed from a gradient identity:
[econometrics-causal-inference-lab](https://github.com/pavanamthomas/econometrics-causal-inference-lab).

Pavanam Thomas
