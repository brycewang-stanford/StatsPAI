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

from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy import optimize, special

__all__ = ["minimize_from_starts", "logit_start"]


def minimize_from_starts(
    neg_loglik: Callable[[np.ndarray], float],
    starts: Sequence[Optional[np.ndarray]],
    maxiter: int,
    tol: float,
    units: Optional[np.ndarray] = None,
) -> Any:
    """BFGS from each finite start; the result with the lowest objective.

    ``starts[0]`` is the reference: another start replaces it only when
    its objective is lower by more than ``1e-8 * (1 + |f|)``.

    ``units`` holds one scale per parameter (:func:`~statspai.core._units.
    column_scales`, 1 for a regressor of ordinary size): the search runs on
    ``theta * units``. Its finite-difference gradient and stopping rule are
    absolute numbers, and with an inflation regressor in the thousands it
    ended on a flat stretch far below the maximum.
    """
    scale = np.ones(len(np.asarray(starts[0]))) if units is None else units

    def objective(t: np.ndarray) -> float:
        return neg_loglik(t / scale)

    best: Any = None
    for i, t0 in enumerate(starts):
        if t0 is None or not np.all(np.isfinite(t0)):
            continue
        with np.errstate(all="ignore"):
            res = optimize.minimize(
                objective,
                np.asarray(t0, dtype=float) * scale,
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
            objective,
            np.asarray(starts[0], dtype=float) * scale,
            method="BFGS",
            options={"maxiter": maxiter, "gtol": tol},
        )
    best.x = best.x / scale
    return best


def logit_start(y01: np.ndarray, Z: np.ndarray, maxiter: int = 25) -> np.ndarray:
    """Logit coefficients of the 0/1 vector ``y01`` on ``Z`` (Newton); a
    start, not an estimate. When they do not settle (separation), those of a
    logit with a unit ridge penalty on regressors scaled to a largest value
    of one, which always exist."""
    g = _logit_newton(y01, Z, maxiter, 0.0)
    if np.all(np.isfinite(g)):
        return g
    top = np.max(np.abs(Z), axis=0)
    top = np.where(top > 0, top, 1.0)
    return np.asarray(_logit_newton(y01, Z / top, 2 * maxiter, 1.0) / top)


def _logit_newton(
    y01: np.ndarray, Z: np.ndarray, maxiter: int, ridge: float
) -> np.ndarray:
    k = Z.shape[1]
    g = np.zeros(k)
    failed = np.full(k, np.nan)
    for _ in range(maxiter):
        p = special.expit(Z @ g)
        w = p * (1.0 - p)
        info, score = (Z * w[:, None]).T @ Z, Z.T @ (y01 - p)
        if ridge:
            info, score = info + ridge * np.eye(k), score - ridge * g
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            return failed
        g = g + step
        if not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 30:
            return failed
        if np.max(np.abs(step)) < 1e-8:
            break
    return g
