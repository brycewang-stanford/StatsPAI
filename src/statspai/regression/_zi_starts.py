"""Several starting points for the zero-inflated likelihoods.

The zero-inflated likelihood is not concave and can have more than one
local maximum: on McNulty's absenteeism data a ZINB started from OLS on
``log(y + 1)`` with no inflation stops at log-likelihood -2811.613
(inflation constant -0.95), while Stata ``zinb`` reports the higher
maximum -2811.329 (inflation constant 2.48), which a start at the
negative binomial fit reaches. ``minimize_from_starts`` runs the
optimiser from each start and keeps the best; the first start wins
unless another is better by more than rounding, so a fit whose usual
start already finds the maximum is unchanged.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional

import numpy as np
from scipy import optimize, special

__all__ = ["minimize_from_starts", "logit_start"]


def minimize_from_starts(
    neg_loglik: Callable[[np.ndarray], float],
    starts: List[Optional[np.ndarray]],
    maxiter: int,
    tol: float,
) -> Any:
    """BFGS from each finite start; the result with the lowest objective.

    ``starts[0]`` is the reference: another start replaces it only when
    its objective is lower by more than ``1e-8 * (1 + |f|)``.
    """
    best: Any = None
    for i, t0 in enumerate(starts):
        if t0 is None or not np.all(np.isfinite(t0)):
            continue
        with np.errstate(all="ignore"):
            res = optimize.minimize(
                neg_loglik,
                np.asarray(t0, dtype=float),
                method="BFGS",
                options={"maxiter": maxiter, "gtol": tol},
            )
        if not np.isfinite(res.fun):
            continue
        if best is None or res.fun < best.fun - 1e-8 * (1.0 + abs(best.fun)):
            best = res
    if best is None:
        # every start failed: let the caller see the reference attempt
        best = optimize.minimize(
            neg_loglik,
            np.asarray(starts[0], dtype=float),
            method="BFGS",
            options={"maxiter": maxiter, "gtol": tol},
        )
    return best


def logit_start(y01: np.ndarray, Z: np.ndarray, maxiter: int = 25) -> np.ndarray:
    """Logit coefficients of the 0/1 vector ``y01`` on ``Z`` (Newton), or
    NaN when they do not settle (separation); a start, not an estimate."""
    g = np.zeros(Z.shape[1])
    for _ in range(maxiter):
        p = special.expit(Z @ g)
        w = p * (1.0 - p)
        try:
            step = np.linalg.solve((Z * w[:, None]).T @ Z, Z.T @ (y01 - p))
        except np.linalg.LinAlgError:
            return np.full(Z.shape[1], np.nan)
        g = g + step
        if not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 30:
            return np.full(Z.shape[1], np.nan)
        if np.max(np.abs(step)) < 1e-8:
            break
    return g
