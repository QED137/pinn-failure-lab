# %% [markdown]
# # Lab 1 — Stiff ODE: the PINN starts in the wrong place
#
# u'(t) = -λ (u − cos t) − sin t,  u(0) = 3,  λ = 200
#
# Run as a script (`python labs/lab1_stiff_ode.py`) or open it in VS Code / Jupyter
# (the `# %%` markers make it a notebook). About 20 s on a laptop CPU.

# %%
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

from pinnlab.core import set_seed, train  # noqa: E402
from pinnlab.plots import COLORS, EXACT, error_panel, grad_norm_panel, save  # noqa: E402
from pinnlab.problems.stiff_ode import StiffODE  # noqa: E402

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
LAM, STEPS = 200.0, 3000

# %% [markdown]
# ## 1. The symptom
# A plain PINN, equal weights on the residual and the initial condition.

# %%
set_seed(0)
vanilla = StiffODE(lam=LAM)
m_van = vanilla.make_model()
h_van = train(vanilla, m_van, steps=STEPS, log_every=25)
t, u_van, u_ex = vanilla.predict(m_van)
print(f"vanilla: rel. L2 error {h_van.error[-1]:.3f},  u(0) = {u_van[0]:.2f}  (should be 3.00)")

# %% [markdown]
# ## 2. The diagnosis
# At step 0 the residual's gradient is thousands of times larger than the initial
# condition's. Adam follows the residual: it learns the slow manifold u ≈ cos t,
# which satisfies the ODE almost everywhere, and never builds the boundary layer.
# The stiffness ratio λT tells you in advance that this will happen: the layer is
# 1/λ = 0.005 wide, *narrower than the collocation spacing* (2/255 ≈ 0.008).

# %%
imb = h_van.imbalance()
print(f"stiffness ratio λT = {vanilla.stiffness_ratio():.0f}")
print(f"gradient-norm imbalance at step 0: {imb[0]:.0f}x")

# %% [markdown]
# ## 3. The generic fix: re-weight the loss terms
# Balancing the per-term gradient norms forces the optimiser to respect the initial
# condition. It helps, but slowly: the network still has to build a 0.005-wide
# layer out of tanh units on a grid that barely resolves it, and the error curve
# shows it grinding down for thousands of steps.

# %%
set_seed(0)
bal = StiffODE(lam=LAM)
m_bal = bal.make_model()
h_bal = train(bal, m_bal, steps=STEPS, log_every=25, balance="gradnorm")
_, u_bal, _ = bal.predict(m_bal)
print(f"gradient-balanced: rel. L2 error {h_bal.error[-1]:.3f}")

# %% [markdown]
# ## 4. The structural fix: take the stiff part away from the network
# u(t) = (u0 − N(0)) e^{−λt} + N(t). The fast mode is analytic, the initial
# condition is exact by construction, and N only learns the smooth part.

# %%
set_seed(0)
dec = StiffODE(lam=LAM, decomposed=True)
m_dec = dec.make_model()
h_dec = train(dec, m_dec, steps=STEPS, log_every=25)
_, u_dec, _ = dec.predict(m_dec)
print(f"decomposed: rel. L2 error {h_dec.error[-1]:.4f}")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(t, u_ex, color=EXACT, lw=2.5, label="exact")
ax[0].plot(t, u_van, color=COLORS["vanilla"], ls="--", lw=2, label=f"vanilla PINN ({h_van.error[-1]:.0%} err)")
ax[0].plot(t, u_bal, color=COLORS["balanced"], ls=":", lw=2, label=f"loss re-weighted ({h_bal.error[-1]:.0%} err)")
ax[0].plot(t, u_dec, color=COLORS["fixed"], ls="-.", lw=2, label=f"decomposed ({h_dec.error[-1]:.1%} err)")
ax[0].set_xlim(-0.003, 0.12)
ax[0].set_ylim(-1, 4)
ax[0].set_xlabel("t (zoomed on boundary layer)")
ax[0].set_title(f"stiff ODE, λ = {LAM:.0f}")
ax[0].legend(frameon=False, fontsize=8)
grad_norm_panel(ax[1], h_van, f"vanilla: per-term gradient norm ({imb[0]:.0f}x apart at start)")
error_panel(ax[2], {"vanilla": h_van, "balanced (re-weighted)": h_bal, "fixed (decomposed)": h_dec})
save(fig, FIG / "lab1_stiff_ode.png")

json.dump({"lab": 1, "lambda": LAM, "vanilla": h_van.error[-1], "reweighted": h_bal.error[-1],
           "decomposed": h_dec.error[-1], "imbalance_step0": imb[0], "u0_vanilla": float(u_van[0]),
           "seconds": h_van.seconds + h_bal.seconds + h_dec.seconds},
          open(FIG / "lab1_results.json", "w"), indent=1)
