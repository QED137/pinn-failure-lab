"""Fast checks (<20 s): each problem builds, trains a few steps, and logs diagnostics."""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pinnlab.core import lbfgs, set_seed, train  # noqa: E402
from pinnlab.problems.convection import Convection  # noqa: E402
from pinnlab.problems.poisson import Poisson1D  # noqa: E402
from pinnlab.problems.stiff_ode import StiffODE  # noqa: E402


def _run(prob, **kw):
    set_seed(0)
    m = prob.make_model()
    h = train(prob, m, steps=20, log_every=10, **kw)
    assert len(h.step) == 3
    assert all(math.isfinite(e) for e in h.error)
    assert set(h.grad_norm) == set(prob.losses(m))
    return m, h


def test_exact_solutions_satisfy_equations():
    p = StiffODE(lam=50.0)
    t = torch.linspace(0, 1, 50).reshape(-1, 1).requires_grad_(True)
    u = p.exact(t)
    du = torch.autograd.grad(u.sum(), t)[0]
    assert torch.allclose(du, -p.lam * (u - torch.cos(t)) - torch.sin(t), atol=1e-3)
    assert abs(float(p.exact(torch.zeros(1, 1))) - p.u0) < 1e-6


def test_decomposition_satisfies_ic_exactly():
    p = StiffODE(lam=200.0, decomposed=True)
    m = p.make_model()
    with torch.no_grad():
        assert abs(float(p.u(m, torch.zeros(1, 1))) - p.u0) < 1e-5


def test_all_problems_train():
    _run(StiffODE())
    _run(StiffODE(decomposed=True))
    _run(Poisson1D(), balance="gradnorm")
    m, _ = _run(Convection(beta=5, n_col=200))
    lbfgs(Convection(beta=5, n_col=200), m, iters=5)
