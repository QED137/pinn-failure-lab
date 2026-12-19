"""diagnose / GradMonitor / balance_weights on a plain PyTorch model."""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pinnlab import GradMonitor, balance_weights, diagnose, term_grad_norms  # noqa: E402


def _setup():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    x = torch.linspace(0, 1, 16).reshape(-1, 1).requires_grad_(True)

    def losses(scale=1.0):
        u = m(x)
        du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        return {"residual": scale * ((du - 1) ** 2).mean(), "boundary": (m(torch.zeros(1, 1)) ** 2).mean()}
    return m, losses


def test_norms_match_manual_backward():
    m, losses = _setup()
    L = losses()
    norms = term_grad_norms(m, L)
    m.zero_grad()
    L["boundary"].backward()
    manual = sum(float((p.grad ** 2).sum()) for p in m.parameters()) ** 0.5
    assert abs(norms["boundary"] - manual) < 1e-6 * max(1, manual)


def test_does_not_touch_grad_or_break_backward():
    m, losses = _setup()
    L = losses()
    diagnose(m, L, verbose=False)
    assert all(p.grad is None for p in m.parameters())
    sum(L.values()).backward()  # graph still intact


def test_warns_on_imbalance_only_when_present():
    m, losses = _setup()
    assert diagnose(m, losses(scale=1e6), verbose=False).warnings
    d = diagnose(m, {"a": losses()["boundary"], "b": losses()["boundary"]}, verbose=False)
    assert d.imbalance < 1.01 and not d.warnings


def test_dead_term_flagged():
    m, losses = _setup()
    d = diagnose(m, {"residual": losses()["residual"], "const": torch.tensor(3.0)}, verbose=False)
    assert any("zero gradient" in w for w in d.warnings)


def test_monitor_and_balance(tmp_path):
    m, losses = _setup()
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    mon, w = GradMonitor(m), None
    for step in range(30):
        L = losses(scale=1e3)
        mon.log(step, L, every=10, error=1.0 / (step + 1))
        w = balance_weights(m, L, w)
        opt.zero_grad()
        sum(w[n] * L[n] for n in L).backward()
        opt.step()
    assert mon.step == [0, 10, 20] and len(mon.error) == 3
    assert w["boundary"] > w["residual"]
    assert "imbalance" in mon.report()
    mon.plot(str(tmp_path / "d.png"))
    assert (tmp_path / "d.png").exists()
