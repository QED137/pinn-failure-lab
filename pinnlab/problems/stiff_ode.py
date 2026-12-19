"""Lab 1 — a stiff linear ODE.

    u'(t) = -lam * (u - cos t) - sin t,     u(0) = u0,    t in [0, T]

Exact solution:  u(t) = cos t + (u0 - 1) * exp(-lam * t)

For large ``lam`` the solution has a boundary layer of width ~1/lam at t = 0
and then follows the slow manifold u ~ cos t. The residual is O(lam) while the
initial-condition loss is O(1), so with equal weights the optimiser serves the
residual and lets the initial condition drift: the network learns a smooth curve
that satisfies the ODE almost everywhere but starts in the wrong place.

Mitigation shown: analytic decomposition. Write

    u(t) = (u0 - N(0)) * exp(-lam * t) + N(t)

The fast mode is carried analytically, the initial condition holds exactly by
construction, and the network only has to learn the slow part N. Substituting,
the exp terms cancel and the residual for N is N' + lam (N - cos t) + sin t,
which we also divide by lam so every term is O(1).
"""
from __future__ import annotations

import math

import torch

from ..core import MLP, grad


class StiffODE:
    residual_term = "residual"

    def __init__(self, lam: float = 200.0, u0: float = 3.0, T: float = 2.0, n_col: int = 256,
                 decomposed: bool = False):
        self.lam, self.u0, self.T = lam, u0, T
        self.decomposed = decomposed
        # uniform collocation points (deliberately *not* refined in the boundary layer —
        # that is what a first attempt usually looks like)
        self.t = torch.linspace(0, T, n_col).reshape(-1, 1).requires_grad_(True)
        self.t_eval = torch.linspace(0, T, 2001).reshape(-1, 1)

    def exact(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(t) + (self.u0 - 1.0) * torch.exp(-self.lam * t)

    def make_model(self, **kw) -> MLP:
        return MLP(1, 1, **kw)

    def u(self, model, t):
        t_in = t / self.T
        if not self.decomposed:
            return model(t_in)
        n0 = model(torch.zeros(1, 1))
        return (self.u0 - n0) * torch.exp(-self.lam * t) + model(t_in)

    def losses(self, model):
        t = self.t
        if self.decomposed:
            n = model(t / self.T)
            res = (grad(n, t) + self.lam * (n - torch.cos(t)) + torch.sin(t)) / self.lam
            return {"residual": (res ** 2).mean()}
        u = self.u(model, t)
        res = grad(u, t) + self.lam * (u - torch.cos(t)) + torch.sin(t)
        ic = self.u(model, torch.zeros(1, 1)) - self.u0
        return {"residual": (res ** 2).mean(), "initial": (ic ** 2).mean()}

    @torch.no_grad()
    def error(self, model) -> float:
        u = self.u(model, self.t_eval)
        ue = self.exact(self.t_eval)
        return float(torch.linalg.norm(u - ue) / torch.linalg.norm(ue))

    @torch.no_grad()
    def predict(self, model):
        return self.t_eval.squeeze().numpy(), self.u(model, self.t_eval).squeeze().numpy(), \
            self.exact(self.t_eval).squeeze().numpy()

    def stiffness_ratio(self) -> float:
        """lam * T: how many boundary-layer widths fit in the domain."""
        return self.lam * self.T


__all__ = ["StiffODE", "math"]
