"""Diagnose your own PINN in two lines, without rewriting it for pinnlab.

One-off check, at any point (initialisation is the most telling):

    from pinnlab import diagnose
    diagnose(model, {"residual": loss_r, "boundary": loss_b})

Inside your own training loop:

    from pinnlab import GradMonitor
    mon = GradMonitor(model)
    for step in range(n_steps):
        losses = {"residual": loss_r, "boundary": loss_b}   # your scalar tensors
        mon.log(step, losses, every=100)                     # before backward()
        sum(losses.values()).backward(); opt.step(); opt.zero_grad()
    mon.report(); mon.plot("pinn_diagnostics.png")

The quantity that matters is the norm of each loss term's gradient with respect to
the parameters. When one term's gradient is orders of magnitude larger than another's,
the optimiser follows the large one and the small one is effectively ignored, however
much it matters physically (boundary and initial conditions usually lose).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

DOMINANCE_NOTE = 5.0     # max/min gradient-norm ratio worth flagging
DOMINANCE_WARN = 100.0   # ratio at which the small term is effectively switched off
DEAD_TERM = 1e-8         # gradient norm below which a term does nothing


def term_grad_norms(model: nn.Module, losses: dict[str, torch.Tensor]) -> dict[str, float]:
    """||d L_i / d theta|| for each loss term. Leaves .grad untouched."""
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for name, val in losses.items():
        if not torch.is_tensor(val) or val.dim() != 0:
            raise ValueError(f"loss '{name}' must be a scalar tensor; got {type(val).__name__}"
                             f"{'' if not torch.is_tensor(val) else tuple(val.shape)}")
        if not val.requires_grad:
            out[name] = 0.0
            continue
        gs = torch.autograd.grad(val, params, retain_graph=True, allow_unused=True)
        sq = sum(float((g.detach() ** 2).sum()) for g in gs if g is not None)
        out[name] = sq ** 0.5
    return out


def _advice(norms: dict[str, float]) -> list[str]:
    msgs = []
    live = {n: g for n, g in norms.items() if g > DEAD_TERM}
    for n in norms.keys() - live.keys():
        msgs.append(f"'{n}' has ~zero gradient: it cannot influence training "
                    f"(detached from the graph, or already satisfied exactly).")
    if len(live) >= 2:
        big = max(live, key=live.get)
        small = min(live, key=live.get)
        ratio = live[big] / live[small]
        if ratio > DOMINANCE_NOTE:
            severity = ("The optimiser will effectively ignore" if ratio > DOMINANCE_WARN
                        else "This is enough to under-fit")
            msgs.append(
                f"'{big}' pulls {ratio:,.0f}x harder than '{small}'. {severity} '{small}'. Try, in order: non-dimensionalise the equation so terms are "
                f"O(1); balance the weights (pinnlab.balance_weights in your loop, or "
                f"w_i = sum_j|g_j| / |g_i|); if the imbalance comes from a known stiff or "
                f"boundary-layer structure, build it into the ansatz (see labs/lab1_stiff_ode.py).")
    return msgs


@dataclass
class Diagnosis:
    grad_norms: dict[str, float]
    loss_values: dict[str, float]
    imbalance: float
    warnings: list[str]

    def __str__(self) -> str:
        w = max(len(n) for n in self.grad_norms)
        lines = [f"{'term':<{w}}  {'loss':>10}  {'|grad|':>10}"]
        for n in self.grad_norms:
            lines.append(f"{n:<{w}}  {self.loss_values[n]:>10.3e}  {self.grad_norms[n]:>10.3e}")
        lines.append(f"gradient imbalance (max/min): {self.imbalance:,.1f}x")
        lines += [f"WARNING: {m}" for m in self.warnings] or ["no obvious imbalance"]
        return "\n".join(lines)


def diagnose(model: nn.Module, losses: dict[str, torch.Tensor], verbose: bool = True) -> Diagnosis:
    """One-shot check of how hard each loss term pulls on the parameters."""
    norms = term_grad_norms(model, losses)
    live = [g for g in norms.values() if g > DEAD_TERM]
    imb = max(live) / min(live) if len(live) >= 2 else 1.0
    d = Diagnosis(norms, {n: float(v.detach()) for n, v in losses.items()}, imb, _advice(norms))
    if verbose:
        print(d)
    return d


@dataclass
class GradMonitor:
    """Records per-term loss and gradient norm during your own training loop."""
    model: nn.Module
    step: list[int] = field(default_factory=list)
    loss: dict[str, list[float]] = field(default_factory=dict)
    grad_norm: dict[str, list[float]] = field(default_factory=dict)
    error: list[float] = field(default_factory=list)

    def log(self, step: int, losses: dict[str, torch.Tensor], every: int = 100,
            error: float | None = None) -> None:
        """Call before backward(). `error` (optional): your validation error at this step."""
        if step % every:
            return
        norms = term_grad_norms(self.model, losses)
        self.step.append(step)
        for n, v in losses.items():
            self.loss.setdefault(n, []).append(float(v.detach()))
            self.grad_norm.setdefault(n, []).append(norms[n])
        if error is not None:
            self.error.append(error)

    def imbalance(self) -> list[float]:
        out = []
        for i in range(len(self.step)):
            g = [v[i] for v in self.grad_norm.values() if v[i] > DEAD_TERM]
            out.append(max(g) / min(g) if len(g) >= 2 else 1.0)
        return out

    def report(self) -> str:
        if not self.step:
            return "GradMonitor: nothing logged"
        imb = self.imbalance()
        peak = max(range(len(imb)), key=imb.__getitem__)
        at_peak = {n: v[peak] for n, v in self.grad_norm.items()}
        lines = [f"logged {len(self.step)} points, steps {self.step[0]}-{self.step[-1]}",
                 f"gradient imbalance: {imb[0]:,.0f}x at start, peak {imb[peak]:,.0f}x "
                 f"(step {self.step[peak]}), {imb[-1]:,.0f}x at end"]
        warn = _advice(at_peak)
        lines += [f"WARNING: {m}" for m in warn]
        if len(self.error) == len(self.step) and len(self.step) > 3:
            loss_drop = sum(v[0] for v in self.loss.values()) / max(sum(v[-1] for v in self.loss.values()), 1e-30)
            err_drop = self.error[0] / max(self.error[-1], 1e-30)
            if loss_drop > 100 and err_drop < 3:
                lines.append(f"WARNING: total loss fell {loss_drop:,.0f}x but error only {err_drop:.1f}x. "
                             f"Low loss is not a correct answer; see labs/lab2_convection.py.")
        text = "\n".join(lines)
        print(text)
        return text

    def plot(self, path: str | None = None):
        import matplotlib

        if path:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = 3 if self.error else 2
        fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 3.6))
        for name in self.loss:
            ax[0].semilogy(self.step, self.loss[name], label=name)
            ax[1].semilogy(self.step, self.grad_norm[name], label=name)
        ax[0].set_title("loss per term")
        ax[1].set_title("gradient norm per term")
        if self.error:
            ax[2].semilogy(self.step[:len(self.error)], self.error, color="k")
            ax[2].set_title("validation error")
        for a in ax:
            a.set_xlabel("step")
            a.grid(alpha=0.25)
        ax[0].legend(frameon=False)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"saved {path}")
        return fig


def balance_weights(model: nn.Module, losses: dict[str, torch.Tensor],
                    weights: dict[str, float] | None = None, alpha: float = 0.9) -> dict[str, float]:
    """Gradient-norm loss balancing for your own loop (Wang et al. 2023, arXiv:2308.08468).

        w = None
        for step in ...:
            L = my_losses()
            if step % 100 == 0:
                w = balance_weights(model, L, w)
            sum(w[n] * L[n] for n in L).backward()

    Sets w_i = sum_j ||grad L_j|| / ||grad L_i||, smoothed with an EMA (alpha) after the
    first call, so every term pulls on the parameters equally hard.
    """
    norms = term_grad_norms(model, losses)
    total = sum(norms.values())
    new = {n: total / (g + 1e-12) for n, g in norms.items()}
    if weights is None:
        return new
    return {n: alpha * weights.get(n, new[n]) + (1 - alpha) * new[n] for n in new}
