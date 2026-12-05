"""Kalbfleisch-Prentice baseline survival after a Cox fit.

Stata's ``predict, basesurv`` after ``stcox``: at each distinct failure
time ``t_j`` the conditional survival ``alpha_j`` solves

    sum_{i in D_j} r_i / (1 - alpha_j ** r_i) = sum_{l in R_j} r_l,

with ``r = exp(x b)``, ``D_j`` the failures and ``R_j`` the risk set; the
baseline survival is the running product of the ``alpha_j``. With one
failure at ``t_j`` this is ``(1 - r_i / sum_R r) ** (1 / r_i)``.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize


def kp_baseline_survival(
    beta: np.ndarray, X: np.ndarray, T: np.ndarray, E: np.ndarray
) -> tuple:
    """Distinct failure times and the KP baseline survival at them."""
    r = np.exp(np.asarray(X, dtype=float) @ np.asarray(beta, dtype=float))
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=float)
    times = np.unique(T[E == 1])
    alphas = np.empty(times.size)
    for j, t in enumerate(times):
        at_risk = float(r[T >= t].sum())
        d = r[(T == t) & (E == 1)]
        if d.size == 1:
            ratio = d[0] / at_risk
            alphas[j] = (1.0 - ratio) ** (1.0 / d[0]) if ratio < 1 else 0.0
            continue
        if np.isclose(d.sum(), at_risk, rtol=1e-12, atol=0.0):
            alphas[j] = 0.0  # everyone at risk fails
            continue

        def gap(a: float) -> float:
            return float(np.sum(d / -np.expm1(d * np.log(a)))) - at_risk

        # the left side rises from sum(d) < at_risk at a -> 0 to +inf as
        # a -> 1, so the root is bracketed
        alphas[j] = optimize.brentq(gap, 1e-300, 1.0 - 1e-15, xtol=1e-15, rtol=1e-14)
    return times, np.cumprod(alphas)
