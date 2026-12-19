"""pinn-failure-lab: reproduce, diagnose and fix common PINN failure modes."""
from .core import MLP, History, lbfgs, set_seed, train
from .diagnose import Diagnosis, GradMonitor, balance_weights, diagnose, term_grad_norms

__all__ = ["MLP", "History", "lbfgs", "set_seed", "train",
           "Diagnosis", "GradMonitor", "balance_weights", "diagnose", "term_grad_norms"]
__version__ = "0.1.0"
