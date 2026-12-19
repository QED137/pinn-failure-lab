"""Shared machinery: a small MLP, a trainer that records *why* training goes wrong.

Every problem exposes ``losses(model) -> dict[str, Tensor]`` (one scalar per loss
term) and ``error(model) -> float`` (relative L2 error against the exact solution).
The trainer logs, per term, both the loss value and the norm of that term's
gradient with respect to the network parameters. The gradient norms are the main
diagnostic: when one term's gradient is orders of magnitude larger than the
others, the optimiser effectively ignores the small ones.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch import nn


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int = 1, width: int = 32, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """dy/dx for pointwise outputs, keeping the graph for higher derivatives."""
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


@dataclass
class History:
    step: list[int] = field(default_factory=list)
    loss: dict[str, list[float]] = field(default_factory=dict)
    grad_norm: dict[str, list[float]] = field(default_factory=dict)
    weight: dict[str, list[float]] = field(default_factory=dict)
    error: list[float] = field(default_factory=list)
    seconds: float = 0.0

    def imbalance(self) -> list[float]:
        """max/min per-term gradient norm at each logged step."""
        names = list(self.grad_norm)
        out = []
        for i in range(len(self.step)):
            g = [self.grad_norm[n][i] for n in names]
            out.append(max(g) / max(min(g), 1e-30))
        return out


def _term_grad_norms(terms: dict[str, torch.Tensor], params) -> dict[str, float]:
    out = {}
    for name, val in terms.items():
        gs = torch.autograd.grad(val, params, retain_graph=True, allow_unused=True)
        sq = sum((g.detach() ** 2).sum() for g in gs if g is not None)
        out[name] = float(torch.sqrt(sq))
    return out


def train(
    problem,
    model: nn.Module,
    steps: int = 3000,
    lr: float = 1e-3,
    weights: dict[str, float] | None = None,
    balance: str = "none",
    log_every: int = 50,
    alpha: float = 0.9,
    verbose: bool = False,
) -> History:
    """Adam training with diagnostics.

    balance="none"     fixed weights (default 1 for every term)
    balance="gradnorm" gradient-norm balancing (Wang et al. 2023, "An expert's guide
                       to training PINNs"): every 100 steps, set
                       w_i = sum_j ||grad L_j|| / ||grad L_i||, smoothed with an EMA,
                       so that every term pulls on the parameters equally hard.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    hist = History()
    w = dict(weights or {})
    t0 = time.time()
    for step in range(steps + 1):
        terms = problem.losses(model)
        for n in terms:
            w.setdefault(n, 1.0)

        log_now = step % log_every == 0 or step == steps
        if balance == "gradnorm" and step % 100 == 0:
            gn_now = _term_grad_norms(terms, params)
            total_norm = sum(gn_now.values())
            for n in terms:
                target = total_norm / (gn_now[n] + 1e-12)
                w[n] = target if step == 0 else alpha * w[n] + (1 - alpha) * target

        if log_now:
            gn = _term_grad_norms(terms, params)
            hist.step.append(step)
            for n, val in terms.items():
                hist.loss.setdefault(n, []).append(float(val.detach()))
                hist.grad_norm.setdefault(n, []).append(gn[n] * w[n])
                hist.weight.setdefault(n, []).append(w[n])
            hist.error.append(problem.error(model))
            if verbose:
                parts = " ".join(f"{n}={float(v):.2e}" for n, v in terms.items())
                print(f"step {step:5d}  {parts}  rel_err={hist.error[-1]:.3f}")

        if step == steps:
            break
        total = sum(w[n] * v for n, v in terms.items())
        opt.zero_grad()
        total.backward()
        opt.step()
    hist.seconds = time.time() - t0
    return hist


def lbfgs(problem, model: nn.Module, iters: int = 300, weights: dict[str, float] | None = None) -> float:
    """Second-order polish with L-BFGS (strong Wolfe line search). Returns the final loss."""
    w = weights or {}
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=iters, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        total = sum(w.get(n, 1.0) * v for n, v in problem.losses(model).items())
        total.backward()
        return total

    return float(opt.step(closure).detach())
