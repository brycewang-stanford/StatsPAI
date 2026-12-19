"""
Small tabular and linear tools for learning and evaluating policies from
logged data.

None of them corrects for an unobserved confounder, and none implements an
algorithm of the papers below, which are cited as related work. Each
docstring states what the function computes.

Related work
------------
* Li, Zhang & Bareinboim (2025), arXiv 2510.21110. Confounding Robust Deep
  Reinforcement Learning. [@li2025confounding]
* Cunha, Liu, French & Mian (2025), arXiv 2512.18135. Unifying Causal
  Reinforcement Learning (a survey). [@cunha2025unifying]
* Chemingui, Deshwal, Fern, Nguyen-Tang & Doppa (2025), arXiv 2510.22027.
  Online Optimization for Offline Safe RL. [@chemingui2025online]
"""

from .benchmarks import BanditBenchmarkResult, causal_rl_benchmark
from .causal_dqn import CausalDQNResult, causal_dqn
from .core import (
    CausalBanditResult,
    CFPolicyResult,
    StructuralMDPResult,
    causal_bandit,
    counterfactual_policy_optimization,
    structural_mdp,
)
from .offline_safe import OfflineSafeResult, offline_safe_policy

__all__ = [
    "causal_dqn",
    "CausalDQNResult",
    "causal_rl_benchmark",
    "BanditBenchmarkResult",
    "offline_safe_policy",
    "OfflineSafeResult",
    "causal_bandit",
    "counterfactual_policy_optimization",
    "structural_mdp",
    "CausalBanditResult",
    "CFPolicyResult",
    "StructuralMDPResult",
]
