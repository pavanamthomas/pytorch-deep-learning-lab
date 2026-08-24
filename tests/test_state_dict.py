"""Save and load of a TorchMLP state_dict preserves parameters and forward values."""

from __future__ import annotations

from pathlib import Path

import torch

from dllab.torch_net.mlp import TorchMLP


def test_state_dict_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    model = TorchMLP([3, 5, 2], activation="tanh")
    x = torch.randn(4, 3)
    model.eval()
    with torch.no_grad():
        before = model(x).clone()
    path = tmp_path / "mlp.pt"
    torch.save(model.state_dict(), path)

    restored = TorchMLP([3, 5, 2], activation="tanh")
    state = torch.load(path, map_location="cpu", weights_only=True)
    restored.load_state_dict(state)
    restored.eval()
    with torch.no_grad():
        after = restored(x)
    assert torch.allclose(before, after)
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(a, b)


def test_trained_checkpoint_reload_matches_eval_logits(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    model = TorchMLP([4, 8, 3], activation="tanh")
    x = torch.randn(20, 4)
    y = torch.randint(0, 3, (20,))
    opt = torch.optim.SGD(model.parameters(), lr=0.25)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        trained = model(x).clone()
    path = tmp_path / "trained.pt"
    torch.save(model.state_dict(), path)

    restored = TorchMLP([4, 8, 3], activation="tanh")
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    restored.eval()
    with torch.no_grad():
        reloaded = restored(x)
    assert torch.allclose(reloaded, trained, atol=0.0, rtol=0.0)
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(a, b)
