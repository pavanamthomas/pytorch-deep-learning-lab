# Contributing to the PyTorch lab

Useful work is a derivative identity that fails at a kink, a BatchNorm train/eval mismatch, or a finite-difference ε that actually shows the U-shape.

1. Open an issue naming the map, the check (hand, central difference, autograd), and the mismatch.
2. Add a failing test before a numerical change.
3. Keep commits to one identity or one designed pathology.
4. Comment kinks, saturation, and eval-mode behaviour, not obvious tensor shapes.

See `AUTOGRAD_VS_FINITE_DIFFERENCES.md`, `docs/failures_and_corrections.md`, `ROADMAP.md`, and `.github/workflows/ci.yml`.
