# pinn-failure-lab

**Your PINN's loss went down and the answer is still wrong? Find out why in two lines, then watch the same failure reproduced, diagnosed and fixed — on a laptop CPU.**

![A plain PINN at β = 40 reaches a residual loss of 3e-4 and is still 62% wrong; the field decays to zero. A curriculum on β recovers the travelling wave at 2.5% error.](figures/lab2_convection.png)

*Lab 2. The plain PINN (second panel) reports a residual loss of 3·10⁻⁴ and is 62% wrong: the wave
dies out, because a flat field satisfies u_t + βu_x = 0 just as well as the true one. Its L2 norm, which
pure advection conserves, falls to 6% of the initial value (right panel).*

## Diagnose your own PINN

No rewrite needed. Install it next to your project:

```bash
pip install git+https://github.com/<you>/pinn-failure-lab
```

then pass your loss terms as a dict of scalar tensors:

```python
from pinnlab import diagnose

diagnose(model, {"residual": loss_pde, "boundary": loss_bc, "initial": loss_ic})
```
```
term            loss      |grad|
residual   1.242e+04   3.765e+01
boundary   2.792e+00   4.297e+00
gradient imbalance (max/min): 8.8x
WARNING: 'residual' pulls 9x harder than 'boundary'. This is enough to under-fit 'boundary'. Try, in order: ...
```

Or watch it during training, in your own loop:

```python
from pinnlab import GradMonitor, balance_weights

mon, w = GradMonitor(model), None
for step in range(n_steps):
    L = {"residual": loss_pde, "boundary": loss_bc}
    mon.log(step, L, every=100)                    # before backward()
    # w = balance_weights(model, L, w)             # the fix, if mon.report() asks for it
    loss = sum((w[n] if w else 1) * L[n] for n in L)
    opt.zero_grad(); loss.backward(); opt.step()

mon.report()                     # imbalance over time + what to try
mon.plot("pinn_diagnostics.png") # loss, gradient norm per term (and error, if you log it)
```

[`examples/diagnose_your_pinn.py`](examples/diagnose_your_pinn.py) does exactly this on a plain PyTorch PINN.
The monitor flags a 115× gradient imbalance and warns that the loss fell 7,700× while the error fell only about 2×.
Uncommenting the one `balance_weights` line takes the error from **46% to 0.02%**:

<img src="figures/diagnose_fix.png" width="480" alt="Plain training misses the boundary values by about 1; with balance_weights the PINN matches the exact solution">

`GradMonitor.log` also takes `error=` (any validation error you can compute). With it, the report warns when
the loss keeps falling but the error doesn't, which is the most common sign of a PINN that has converged to the
wrong answer.

## The labs

If your PINN "converges" and the answer is wrong, you are probably looking at one of the failures below.
Each lab is a single script that reproduces the failure, shows the diagnostic that exposes it, then applies
a fix and re-runs.

| Lab | Problem | What goes wrong | Diagnostic | Fix | Error before → after |
|---|---|---|---|---|---|
| [1](labs/lab1_stiff_ode.py) | Stiff ODE, λ = 200 | Network learns the slow manifold and starts at u(0) = 1.01 instead of 3 | Stiffness ratio λT = 400; residual gradient 5,700× the IC gradient at step 0 | Carry the fast mode analytically: u = (u₀ − N(0))e^{−λt} + N(t) | 11.9% → 0.38% |
| [2](labs/lab2_convection.py) | Convection, β = 40 | Low loss, wrong answer: the wave decays to zero | Check a conserved quantity, not the loss | Curriculum on β (1 → 40), warm-started | 62% → 2.5% |
| [3](labs/lab3_poisson.py) | 1D Poisson, sin(4πx) + linear | Right shape, wrong offset: boundary values ignored | Per-term gradient norms: residual 10–100× the boundary term, with spikes | Gradient-norm loss balancing | 2.2% → 0.009% (after Adam: 25% → 5.5%) |

Numbers are from the committed runs (`figures/lab*_results.json`, seed 0, PyTorch 2.15 on CPU).
Your exact digits will vary with hardware and library version; the qualitative picture should not.

## Run it

```bash
git clone https://github.com/<you>/pinn-failure-lab && cd pinn-failure-lab
pip install -r requirements.txt
python labs/lab1_stiff_ode.py      # ~20 s
python labs/lab3_poisson.py        # ~30 s
python labs/lab2_convection.py     # ~2 min
python examples/diagnose_your_pinn.py   # ~20 s: the diagnose/fix example above
```

Each lab is also a notebook: the `# %%` cell markers open as cells in VS Code and in Jupyter (via jupytext).

## Inside the labs

The labs train through `pinnlab.train`, which records **per loss term**:

- the loss value,
- the norm of that term's gradient with respect to the network parameters, and
- the relative L2 error against the exact solution.

The gradient norms answer the question the total loss hides: *which term is the optimiser actually
listening to?* `History.imbalance()` returns the max/min ratio over time.

```python
from pinnlab import train
from pinnlab.problems.stiff_ode import StiffODE

prob = StiffODE(lam=200)
hist = train(prob, prob.make_model(), steps=3000)
print(hist.imbalance()[0])          # ~5700: the residual is drowning out the initial condition
```

Adding a problem means writing a class with `losses(model) -> dict[str, Tensor]`, `error(model) -> float`
and `make_model()`. See [`pinnlab/problems/`](pinnlab/problems).

## What the labs teach

1. **The loss is not the error.** Lab 2's failed run has a residual loss of 3·10⁻⁴. Always validate against
   something independent: an exact solution, a conserved quantity, a reference solver.
2. **Re-weighting helps imbalance; it does not add resolution.** In Lab 1, gradient balancing gets the error
   down to 1.6%, but slowly. Removing the stiff part from what the network has to learn gets to 0.4% in a
   few hundred steps. When you know the structure of the stiffness, build it into the ansatz.
3. **Look at gradients per term before you tune anything.** Lab 3's failure is visible in the first 100 steps
   of the gradient-norm plot.

## Prior art

None of these failure modes are new, and this repo does not claim they are. What is missing elsewhere is a
small, runnable place to *watch them happen* and practise the diagnosis. The ideas come from:

- A. S. Krishnapriyan, A. Gholami, S. Zhe, R. M. Kirby, M. W. Mahoney. *Characterizing possible failure modes
  in physics-informed neural networks.* NeurIPS 2021. [arXiv:2109.01050](https://arxiv.org/abs/2109.01050)
  (convection failure and curriculum regularisation, Lab 2)
- S. Wang, Y. Teng, P. Perdikaris. *Understanding and mitigating gradient flow pathologies in
  physics-informed neural networks.* SIAM J. Sci. Comput. 43 (2021). [arXiv:2001.04536](https://arxiv.org/abs/2001.04536)
  (loss-term imbalance, Lab 3)
- S. Wang, S. Sankaran, H. Wang, P. Perdikaris. *An expert's guide to training physics-informed neural
  networks.* 2023. [arXiv:2308.08468](https://arxiv.org/abs/2308.08468)
  (the gradient-norm weighting used in `train(balance="gradnorm")`)
- M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks.* J. Comput. Phys. 378 (2019).

## Contributing

A new lab is welcome if it (a) reproduces a failure someone actually hits, (b) runs on a CPU in a few minutes,
and (c) comes with the diagnostic, not just the fix. Open an issue with the symptom first.

## License

MIT
