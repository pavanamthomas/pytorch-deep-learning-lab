# Data policy

No pretrained checkpoints from the internet. Arrays are synthetic maps in `dllab.data.synthetic` so derivatives can be checked against a known function.

## What is used

All arrays are **simulated** in `dllab.data.synthetic`: two-moons,
Gaussian mixtures, a linearly separable blob DGP, a 5%/95% imbalanced
Gaussian, and 1-D sequences with a planted motif. Randomness is
controlled through `numpy.random.Generator` with documented seeds
(default `2026`).

No file in `data/` is required. No download script is required.
HuggingFace is not a dependency.

## What is not claimed

In-sample accuracy, recall, and training-loss decrease describe the
behaviour of a procedure under a known DGP. They are not estimates for
a real population, a published empirical study, or a deployed model.

## Regeneration

Gradient-check figures under `outputs/` are rebuilt from `scripts/run_all.py` and should not be cited as model cards.

## Third-party code

The package depends on NumPy, pandas, matplotlib, pytest, and PyTorch
under their respective licences. This repository does not copy textbook
prose, exam questions, or copyrighted worked examples into `docs/`.
