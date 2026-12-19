# %% [markdown]
# # Lab 2 — Convection: low loss, wrong answer
#
# u_t + β u_x = 0,  u(x, 0) = sin x,  periodic,  β = 40
#
# This reproduces the failure mode from Krishnapriyan et al., *Characterizing possible
# failure modes in physics-informed neural networks* (NeurIPS 2021) at laptop scale.
# About 2–3 minutes on a laptop CPU.

# %%
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pinnlab.core import lbfgs, set_seed, train  # noqa: E402
from pinnlab.plots import grad_norm_panel, save  # noqa: E402
from pinnlab.problems.convection import Convection  # noqa: E402

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
BETA = 40.0
STAGES = [1, 10, 15, 20, 25, 30, 35, 40]
ADAM, LBFGS = 300, 600  # per stage; the vanilla run gets the same total budget

# %% [markdown]
# ## 1. The symptom
# Plain PINN at β = 40, Adam warm-up then L-BFGS, the standard recipe.

# %%
t0 = time.time()
set_seed(0)
prob = Convection(beta=BETA)
m_van = prob.make_model()
h_van = train(prob, m_van, steps=ADAM * len(STAGES), log_every=100)
for _ in range(len(STAGES) * LBFGS // 300):
    lbfgs(prob, m_van, 300)
loss_van = {k: float(v.detach()) for k, v in prob.losses(m_van).items()}
err_van = prob.error(m_van)
print(f"vanilla β={BETA:.0f}: rel. L2 error {err_van:.2f}, losses {loss_van}  ({time.time() - t0:.0f}s)")

# %% [markdown]
# ## 2. The diagnosis
# The residual loss is ~1e-4. By the loss alone, training "converged". But the error
# is huge: the network found a field that is nearly constant along characteristics
# in the wrong direction, or simply damped. A flat field satisfies u_t + βu_x = 0
# perfectly, so the residual cannot tell it apart from the true travelling wave.
#
# **Lesson: never judge a PINN by its loss.** Check against an exact solution, a
# conserved quantity, or a reference solver. Here the L2 norm of u should stay
# constant in time (pure advection); the vanilla solution's norm decays.

# %%
u_van, u_ex = prob.predict(m_van)
norm_t_van = np.sqrt((u_van ** 2).mean(1))
norm_t_ex = np.sqrt((u_ex ** 2).mean(1))
print(f"‖u(·,t=1)‖ / ‖u(·,0)‖: exact {norm_t_ex[-1] / norm_t_ex[0]:.2f}, vanilla {norm_t_van[-1] / norm_t_van[0]:.2f}")

# %% [markdown]
# ## 3. The fix: curriculum on β
# Solve at β = 1, warm-start at β = 10, 15, … 40. Each stage starts near a good
# solution, so the optimiser never has to find the travelling wave from scratch.

# %%
t0 = time.time()
set_seed(0)
m_cur = None
for b in STAGES:
    p = Convection(beta=b)
    m_cur = m_cur or p.make_model()
    train(p, m_cur, steps=ADAM, log_every=ADAM)
    for _ in range(LBFGS // 300):
        lbfgs(p, m_cur, 300)
    print(f"  stage β={b:>2}: rel. L2 error {p.error(m_cur):.3f}")
err_cur = prob.error(m_cur)
loss_cur = {k: float(v.detach()) for k, v in prob.losses(m_cur).items()}
u_cur, _ = prob.predict(m_cur)
print(f"curriculum: rel. L2 error {err_cur:.3f}  ({time.time() - t0:.0f}s)")

# %%
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
kw = dict(origin="lower", aspect="auto", extent=[0, 2 * np.pi, 0, 1], cmap="RdBu_r", vmin=-1, vmax=1)
ax[0].imshow(u_ex, **kw)
ax[0].set_title(f"exact, β = {BETA:.0f}")
ax[1].imshow(u_van, **kw)
ax[1].set_title(f"vanilla PINN: {err_van:.0%} error\nresidual loss {loss_van['residual']:.0e}")
ax[2].imshow(u_cur, **kw)
ax[2].set_title(f"curriculum: {err_cur:.1%} error\nresidual loss {loss_cur['residual']:.0e}")
for a in ax[:3]:
    a.set_xlabel("x")
    a.set_ylabel("t")
    a.grid(False)
tt = np.linspace(0, 1, len(norm_t_ex))
ax[3].plot(tt, norm_t_ex, color="#222", lw=2.5, label="exact")
ax[3].plot(tt, norm_t_van, color="#d1495b", ls="--", lw=2, label="vanilla")
ax[3].plot(tt, np.sqrt((u_cur ** 2).mean(1)), color="#00798c", ls="-.", lw=2, label="curriculum")
ax[3].set_xlabel("t")
ax[3].set_title("‖u(·, t)‖ — should be conserved")
ax[3].legend(frameon=False)
save(fig, FIG / "lab2_convection.png")

fig, ax = plt.subplots(figsize=(5, 3.5))
grad_norm_panel(ax, h_van, "vanilla: per-term gradient norm (Adam phase)")
save(fig, FIG / "lab2_gradnorms.png")

json.dump({"lab": 2, "beta": BETA, "vanilla": err_van, "curriculum": err_cur,
           "vanilla_residual_loss": loss_van["residual"], "curriculum_residual_loss": loss_cur["residual"],
           "norm_ratio_vanilla": float(norm_t_van[-1] / norm_t_van[0])},
          open(FIG / "lab2_results.json", "w"), indent=1)
