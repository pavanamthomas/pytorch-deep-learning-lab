# Failures and corrections

Notes from the derivative checks. A passing test often means the wrong
procedure still misbehaves, or that a kink is not a \(C^2\) point.

**ReLU at 0 (20 Aug).** Central differences of ReLU at 0 give 1/2 for any
ε>0; autograd uses 0. Do not treat a kink as a smooth-map check; probe
away from 0. `tests/test_finite_diff.py::test_relu_kink_central_difference_is_half`.
Other kinks (abs, max-pool ties) are not in the sweep.

**ε sweep on tanh+MSE.** ε=0.1 and ε=1e-10 both inflate relative error
versus ε=1e-5. U-shape. Choose ε from the sweep; do not trust a single ε.
`tests/test_finite_diff.py::test_epsilon_sweep_u_shape`. Complex-step
derivatives are not implemented.

**Zero init.** All hidden units compute the same (zero) map. Draw
breaking symmetry (He/Xavier). Init study in `scripts/run_all.py`.
Whether a particular draw trains on a new DGP is a different question.

**Large Gaussian init into sigmoid.** Mean local derivative collapses.
Scale weights; avoid saturating starts. Depth at which even He fails is
not mapped here.

**Dead ReLU.** Large negative bias → \(\|dW\|\approx 0\) while targets
are nonzero. Change bias/init or the activation. Leaky-ReLU variants are
not in the package.

**Deep sigmoid MLP.** \(\|g_{\mathrm{first}}\|/\|g_{\mathrm{last}}\|\)
shrinks with depth. Different activation, residual maps, or less depth.
Residual nets are not in this package.

**Large-init deep tanh.** Global grad norm explodes. Clip, or do not
start there. `tests/test_clip.py`. Which clip threshold is "right" is
not a result of this lab.

**BatchNorm (locked 24 Aug).** After a short training loop, train-mode
output on a size-4 probe is not eval-mode output. Call `eval()` at
evaluation; do not treat the gap as a bug. `tests/test_batchnorm.py`.
Running-stat bias at other momenta untested.

**Unweighted CE on 5%/95% Gaussians.** Minority recall can stay poor
while accuracy is high. Inverse-prevalence weights, or a different
utility. Cost-sensitive thresholds in an application are out of scope.

**Naive softmax without max-shift.** Non-finite probabilities at huge
logits. Stable log-softmax / fused CE. Temperature scaling as
calibration is a different object.

**Shared `lr=0.05` for SGD and Adam on the 2-D quadratic.** Adam's
function value stayed above SGD's after 40 steps (bias-corrected first
moment; small shared step). Give Adam its own step size (`lr_adam=0.2`);
do not rank methods at one lr.
`tests/test_optimizers.py::test_shared_lr_is_not_a_method_ranking`.

**Overlapping index split.** Would leak labels into training.
`split_indices` is a partition. `tests/test_no_leakage.py`. Grouped or
temporal splits are not offered.

Process: `docs/lab_process.md`. Algebra:
`AUTOGRAD_VS_FINITE_DIFFERENCES.md`.
