# %% [markdown]
# # Lab 3 — Poisson: right shape, wrong offset
#
# u'' = f on [0, 1],  u(0) = 1,  u(1) = −2,  exact u = sin(4πx) + 1 − 3x
#
# The idea follows Wang, Teng & Perdikaris, *Understanding and mitigating gradient
# flow pathologies in PINNs* (SIAM J. Sci. Comput. 2021). About 30 s on a laptop CPU.

# %%
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

from pinnlab.core import lbfgs, set_seed, train  # noqa: E402
from pinnlab.plots import COLORS, EXACT, grad_norm_panel, save  # noqa: E402
from pinnlab.problems.poisson import Poisson1D  # noqa: E402

FIG = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
K, STEPS, POLISH = 4, 4000, 500

# %% [markdown]
# ## 1. The symptom
# Equal weights. Adam, then L-BFGS.

# %%
set_seed(0)
prob = Poisson1D(k=K)
m_van = prob.make_model()
h_van = train(prob, m_van, steps=STEPS, log_every=50)
err_van_adam = h_van.error[-1]
_, u_van_adam, _ = prob.predict(m_van)
lbfgs(prob, m_van, POLISH)
x, u_van, u_ex = prob.predict(m_van)
err_van = prob.error(m_van)
print(f"vanilla: rel. L2 error {err_van_adam:.3f} after Adam, {err_van:.4f} after L-BFGS")
print(f"   boundary values: u(0) = {u_van[0]:.3f} (want 1),  u(1) = {u_van[-1]:.3f} (want -2)")

# %% [markdown]
# ## 2. The diagnosis
# The forcing is O((kπ)²) ≈ 160, so the residual loss is O(10⁴) at initialisation
# and its gradient swamps the boundary term. u'' is blind to any linear function
# a + bx, so the boundary loss is the only thing fixing the offset, and it is being
# drowned out. In the gradient-norm panel the residual's gradient sits 10–100x above
# the boundary's for the first few hundred steps and keeps spiking after that, which
# is when the offset gets fixed in the wrong place.

# %%
print(f"gradient-norm imbalance at step 0: {h_van.imbalance()[0]:.0f}x;"
      f" after 1000 steps: {h_van.imbalance()[20]:.0f}x")

# %% [markdown]
# ## 3. The fix: balance the gradient norms
# Every 100 steps set w_i = Σ_j‖∇L_j‖ / ‖∇L_i‖ (EMA-smoothed), as recommended in
# Wang et al., *An expert's guide to training PINNs* (2023). Same optimiser, same budget.

# %%
set_seed(0)
m_bal = prob.make_model()
h_bal = train(prob, m_bal, steps=STEPS, log_every=50, balance="gradnorm")
err_bal_adam = h_bal.error[-1]
_, u_bal_adam, _ = prob.predict(m_bal)
w_final = {n: v[-1] for n, v in h_bal.weight.items()}
lbfgs(prob, m_bal, POLISH, weights=w_final)
_, u_bal, _ = prob.predict(m_bal)
err_bal = prob.error(m_bal)
print(f"balanced: rel. L2 error {err_bal_adam:.3f} after Adam, {err_bal:.5f} after L-BFGS;"
      f" boundary weight learned: {w_final['boundary']:.0f}")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(x, u_ex, color=EXACT, lw=2.5, label="exact")
ax[0].plot(x, u_van_adam, color=COLORS["vanilla"], ls="--", lw=2,
           label=f"equal weights: {err_van_adam:.0%} → {err_van:.1%} after L-BFGS")
ax[0].plot(x, u_bal_adam, color=COLORS["fixed"], ls="-.", lw=2,
           label=f"balanced: {err_bal_adam:.1%} → {err_bal:.2%} after L-BFGS")
ax[0].set_xlabel("x")
ax[0].set_title("1D Poisson, u = sin(4πx) + 1 − 3x  (curves: after Adam)")
ax[0].legend(frameon=False, fontsize=8)
grad_norm_panel(ax[1], h_van, "equal weights: per-term gradient norm")
grad_norm_panel(ax[2], h_bal, "balanced: per-term gradient norm")
save(fig, FIG / "lab3_poisson.png")

json.dump({"lab": 3, "k": K, "vanilla_adam": err_van_adam, "vanilla": err_van,
           "balanced_adam": err_bal_adam, "balanced": err_bal, "imbalance_step0": h_van.imbalance()[0],
           "boundary_weight": w_final["boundary"]},
          open(FIG / "lab3_results.json", "w"), indent=1)
