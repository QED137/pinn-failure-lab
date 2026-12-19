"""Plot helpers shared by the labs."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXACT = "#222222"
COLORS = {"vanilla": "#d1495b", "balanced": "#edae49", "fixed": "#00798c", "curriculum": "#00798c"}
TERM_COLORS = ["#30638e", "#d1495b", "#edae49", "#00798c"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
})


def grad_norm_panel(ax, hist, title="per-term gradient norm (weighted)"):
    for c, (name, vals) in zip(TERM_COLORS, hist.grad_norm.items()):
        ax.semilogy(hist.step, vals, color=c, label=name)
    ax.set_xlabel("Adam step")
    ax.set_title(title)
    ax.legend(frameon=False)


def error_panel(ax, runs: dict):
    for label, hist in runs.items():
        ax.semilogy(hist.step, hist.error, color=COLORS.get(label.split()[0], None), label=label)
    ax.set_xlabel("Adam step")
    ax.set_title("relative L2 error vs exact")
    ax.legend(frameon=False)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
