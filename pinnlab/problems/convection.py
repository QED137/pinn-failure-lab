"""Lab 2 — 1D convection with a large wave speed.

    u_t + beta * u_x = 0,    x in [0, 2pi], t in [0, 1],
    u(x, 0) = sin x,         periodic in x

Exact solution: u(x, t) = sin(x - beta t).

This is the example Krishnapriyan et al. (NeurIPS 2021) use to show that the
PINN loss landscape becomes hard to optimise as beta grows. For beta ~ 30 a
plain PINN typically converges to a near-trivial solution: the initial
condition is fitted at t = 0 and the field decays to a nearly flat state
for t > 0. The residual is *small* there, because a flat field satisfies the PDE.
That is the trap: a low loss does not mean the right answer.

Mitigation shown: curriculum regularisation (from the same paper). Train at a
small beta, then warm-start at progressively larger beta.
"""
from __future__ import annotations

import math

import torch

from ..core import MLP, grad


class Convection:
    residual_term = "residual"

    def __init__(self, beta: float = 30.0, n_col: int = 2000, n_ic: int = 256, n_bc: int = 128, seed: int = 0):
        self.beta = beta
        g = torch.Generator().manual_seed(seed)
        L = 2 * math.pi
        self.x = (torch.rand(n_col, 1, generator=g) * L).requires_grad_(True)
        self.t = torch.rand(n_col, 1, generator=g).requires_grad_(True)
        self.x_ic = torch.linspace(0, L, n_ic).reshape(-1, 1)
        self.t_bc = torch.linspace(0, 1, n_bc).reshape(-1, 1)
        xs = torch.linspace(0, L, 128)
        ts = torch.linspace(0, 1, 100)
        T, X = torch.meshgrid(ts, xs, indexing="ij")
        self.grid_shape = T.shape
        self.X_eval = torch.stack([X.flatten(), T.flatten()], 1)

    def make_model(self, **kw) -> MLP:
        kw.setdefault("width", 50)
        kw.setdefault("depth", 4)
        return MLP(2, 1, **kw)

    def _u(self, model, x, t):
        # scale inputs to roughly [-1, 1]
        return model(torch.cat([x / math.pi - 1.0, 2 * t - 1.0], 1))

    def exact(self, x, t):
        return torch.sin(x - self.beta * t)

    def losses(self, model):
        u = self._u(model, self.x, self.t)
        res = grad(u, self.t) + self.beta * grad(u, self.x)
        ic = self._u(model, self.x_ic, torch.zeros_like(self.x_ic)) - torch.sin(self.x_ic)
        bc = self._u(model, torch.zeros_like(self.t_bc), self.t_bc) - \
            self._u(model, torch.full_like(self.t_bc, 2 * math.pi), self.t_bc)
        return {"residual": (res ** 2).mean(), "initial": (ic ** 2).mean(), "periodic": (bc ** 2).mean()}

    @torch.no_grad()
    def error(self, model) -> float:
        x, t = self.X_eval[:, :1], self.X_eval[:, 1:]
        u = self._u(model, x, t)
        ue = self.exact(x, t)
        return float(torch.linalg.norm(u - ue) / torch.linalg.norm(ue))

    @torch.no_grad()
    def predict(self, model):
        x, t = self.X_eval[:, :1], self.X_eval[:, 1:]
        return (self._u(model, x, t).reshape(self.grid_shape).numpy(),
                self.exact(x, t).reshape(self.grid_shape).numpy())


def curriculum(betas, steps_per_stage, model=None, lr=1e-3, **train_kw):
    """Train through a sequence of beta values, warm-starting each stage."""
    from ..core import train
    hists = []
    prob = None
    for b in betas:
        prob = Convection(beta=b)
        if model is None:
            model = prob.make_model()
        hists.append(train(prob, model, steps=steps_per_stage, lr=lr, **train_kw))
    return model, prob, hists
