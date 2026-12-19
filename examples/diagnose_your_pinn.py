"""A plain PyTorch PINN, written the way you probably wrote yours, plus a few lines of pinnlab.

Problem: u'' = f on [0, 1], u(0) = 1, u(1) = -2, exact u = sin(4 pi x) + 1 - 3x.
Nothing here uses pinnlab's problem classes; only the lines marked  # <-- pinnlab.
Runs in ~20 s on a laptop CPU.
"""
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pinnlab import GradMonitor, balance_weights, diagnose  # noqa: E402  # <-- pinnlab

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
x = torch.linspace(0, 1, 256).reshape(-1, 1).requires_grad_(True)
xb, ub = torch.tensor([[0.0], [1.0]]), torch.tensor([[1.0], [-2.0]])
f = -(4 * math.pi) ** 2 * torch.sin(4 * math.pi * x.detach())
x_test = torch.linspace(0, 1, 1001).reshape(-1, 1)
u_test = torch.sin(4 * math.pi * x_test) + 1 - 3 * x_test


def make_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(),
                               torch.nn.Linear(32, 32), torch.nn.Tanh(),
                               torch.nn.Linear(32, 1))


def losses(model):
    u = model(x)
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
    return {"residual": ((d2u - f) ** 2).mean(), "boundary": ((model(xb) - ub) ** 2).mean()}


def run(balanced: bool, steps: int = 3000):
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mon = GradMonitor(model)                                        # <-- pinnlab
    w = None
    for step in range(steps + 1):
        L = losses(model)
        with torch.no_grad():
            err = float((model(x_test) - u_test).norm() / u_test.norm())
        mon.log(step, L, every=50, error=err)                       # <-- pinnlab
        if balanced and step % 100 == 0:
            w = balance_weights(model, L, w)                        # <-- pinnlab (the fix)
        opt.zero_grad()
        sum((w[n] if w else 1.0) * L[n] for n in L).backward()
        opt.step()
    return model, mon, err


# 1. Check at initialisation: one line.
m0 = make_model()
diagnose(m0, losses(m0))                                            # <-- pinnlab
print()

# 2. Train as usual, with the monitor attached.
m_plain, mon_plain, err_plain = run(balanced=False)
print(f"plain training: final relative error {err_plain:.1%}")
mon_plain.report()                                                  # <-- pinnlab
mon_plain.plot(str(FIG / "diagnose_example.png"))                   # <-- pinnlab
print()

# 3. Apply the suggested fix and compare.
m_bal, mon_bal, err_bal = run(balanced=True)
print(f"with balance_weights: final relative error {err_bal:.2%}")

with torch.no_grad():
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(x_test, u_test, color="#222", lw=2.5, label="exact")
    ax.plot(x_test, m_plain(x_test), color="#d1495b", ls="--", lw=2, label=f"plain ({err_plain:.0%} err)")
    ax.plot(x_test, m_bal(x_test), color="#00798c", ls="-.", lw=2, label=f"balanced ({err_bal:.2%} err)")
    ax.legend(frameon=False)
    ax.set_xlabel("x")
    ax.set_title("same network, same steps")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "diagnose_fix.png", dpi=150)
    print(f"saved {FIG / 'diagnose_fix.png'}")
