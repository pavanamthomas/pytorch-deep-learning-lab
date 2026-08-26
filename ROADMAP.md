# Later / not this MLP

Checkpoint reload and the pathology tests are in. Remaining:

Complex-step derivatives — I still use real central differences.

ResNets, LayerNorm, learning-rate schedules: out of the current stack.

`split_indices` is an iid partition. No grouped or temporal split helper here.

Early stopping at seed 2026 on the current toy split never produced a validation rise. Last epoch can be the best epoch. Allowed, not locked as a required overfit.

Not claiming GPU bitwise reproducibility. Two-moons in-sample accuracy is not an empirical finding. No pretrained-model numbers.

`docs/failures_and_corrections.md` has the kinks I keep.
