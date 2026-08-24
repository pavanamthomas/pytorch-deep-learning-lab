# How this lab records work

Derivative claims here are claims about a stated map and a stated check. Write whether disagreement is analytical (ReLU subgradient), numerical (ε too large or too small), or an implementation bug before changing code.

If the claim is numerical, add a test that would fail if `model.eval()` were ignored for BatchNorm, or if a trained `state_dict` failed to reload. CI on `main` means pytest still passes on the synthetic maps. It is not a pretrained-model audit and not a production trainer.

Issues are the public queue. `ROADMAP.md` is the bound. A green badge is not agreement on every PyTorch operator.
