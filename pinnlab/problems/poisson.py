"""Lab 3 — badly scaled loss terms in a 1D Poisson problem.

    u''(x) = f(x),   x in [0, 1],   u(0) = a,  u(1) = b

with the exact solution  u(x) = A * sin(k pi x) + a + (b - a) x.

The forcing f = -A (k pi)^2 sin(k pi x) is large, so the residual loss is
~ (k pi)^4 times larger than the boundary loss at initialisation. The gradient of
the residual dominates, and the optimiser fits the curvature while largely
ignoring the boundary values. The network then gets the shape right but sits on
the wrong straight-line offset. Note that u'' cannot see a linear term at all:
the boundary loss is the *only* thing that pins it down.

Mitigation shown: learning-rate annealing (Wang, Teng & Perdikaris, 2021). It
re-weights the boundary term so that its gradient is comparable to the residual's.
The diagnostic that tells you to reach for this is the per-term gradient norm.
"""
from __future__ import annotations

import math

import torch

from ..core import MLP, grad


class Poisson1D:
    residual_term = "residual"

    def __init__(self, k: int = 4, A: float = 1.0, a: float = 1.0, b: float = -2.0, n_col: int = 256):
        self.k, self.A, self.a, self.b = k, A, a, b
        self.x = torch.linspace(0, 1, n_col).reshape(-1, 1).requires_grad_(True)
        self.xb = torch.tensor([[0.0], [1.0]])
        self.ub = torch.tensor([[a], [b]])
        self.x_eval = torch.linspace(0, 1, 2001).reshape(-1, 1)

    def exact(self, x):
        return self.A * torch.sin(self.k * math.pi * x) + self.a + (self.b - self.a) * x

    def f(self, x):
        return -self.A * (self.k * math.pi) ** 2 * torch.sin(self.k * math.pi * x)

    def make_model(self, **kw) -> MLP:
        return MLP(1, 1, **kw)

    def losses(self, model):
        x = self.x
        u = model(x)
        res = grad(grad(u, x), x) - self.f(x)
        bc = model(self.xb) - self.ub
        return {"residual": (res ** 2).mean(), "boundary": (bc ** 2).mean()}

    @torch.no_grad()
    def error(self, model) -> float:
        u, ue = model(self.x_eval), self.exact(self.x_eval)
        return float(torch.linalg.norm(u - ue) / torch.linalg.norm(ue))

    @torch.no_grad()
    def predict(self, model):
        return self.x_eval.squeeze().numpy(), model(self.x_eval).squeeze().numpy(), \
            self.exact(self.x_eval).squeeze().numpy()
