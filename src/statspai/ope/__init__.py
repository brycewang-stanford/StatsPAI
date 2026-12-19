"""
Off-Policy Evaluation (``sp.ope``): estimate the value of a target
policy from data collected under a different behaviour policy. Covers
contextual bandits and off-policy reinforcement learning evaluation.

Implemented: DM, IPS, SNIPS, DR, Switch-DR, box bounds on the policy
value under unobserved confounding (wider than the sharp bounds of Heß,
Frauen, Melnychuk & Feuerriegel 2025, arXiv:2502.13022)
[@hess2025efficient], causal-policy forest (Kato 2025, arXiv:2512.22846).
"""

from typing import Any

from .estimators import (
    OPEResult,
    direct_method,
    doubly_robust,
    evaluate,
    ips,
    snips,
    switch_dr,
)
from .mdp import (
    MarginalPolicyEffectResult,
    MDPPolicyValueResult,
    marginal_policy_effect,
    mdp_policy_value,
)

__all__ = [
    "direct_method",
    "ips",
    "snips",
    "doubly_robust",
    "switch_dr",
    "evaluate",
    "OPEResult",
    "mdp_policy_value",
    "MDPPolicyValueResult",
    "marginal_policy_effect",
    "MarginalPolicyEffectResult",
    "sharp_ope_unobserved",
    "causal_policy_forest",
    "SharpOPEResult",
    "CausalPolicyForestResult",
]

_SHARP_EXPORTS = {
    "sharp_ope_unobserved",
    "causal_policy_forest",
    "SharpOPEResult",
    "CausalPolicyForestResult",
}


def __getattr__(name: str) -> Any:
    """Load the sklearn-backed OPE extensions only on first use."""
    if name in _SHARP_EXPORTS:
        from . import sharp_confounding as _sharp

        obj = getattr(_sharp, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'statspai.ope' has no attribute {name!r}")
