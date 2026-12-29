"""Converged L1 fits for the Highly Adaptive Lasso.

On a step-function basis with hundreds of correlated columns, first-order
solvers stop well short of the optimum at their default tolerances, and
running them to convergence takes far longer than the rest of the estimator.
Both fits below let the solver find the support and then solve the
first-order conditions on it, which are smooth there. The result is accepted
only if it keeps the signs and satisfies the optimality conditions of the
columns left out, so it is the solution and not an approximation to it.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning

_PATH_POINTS = 30
_TOL = 1e-10
_MAX_SWEEPS = 200_000


def lasso_fit(B: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    """``min (1/2n)||y - b0 - B b||^2 + alpha ||b||_1``: ``(b, b0)``."""
    from ..selection._lasso_cd import lasso_path

    mu, ybar = B.mean(axis=0), float(np.mean(y))
    X, z = np.ascontiguousarray(B - mu), y - ybar
    top = float(np.max(np.abs(X.T @ z))) / len(z)
    if top <= alpha:
        return np.zeros(B.shape[1]), ybar
    if alpha <= 0:
        # no penalty: least squares, of minimum norm when not unique
        beta = _lstsq(X, z, rcond=None)[0]
        return beta, ybar - float(mu @ beta)
    # warm start from the empty model down to the penalty asked for
    grid = np.geomspace(top, alpha, _PATH_POINTS)
    path, _ = lasso_path(X, z, grid[:-1], _MAX_SWEEPS, 1e-5)
    last, short = lasso_path(X, z, grid[-1:], _MAX_SWEEPS, _TOL, start=path[-1:])
    if short:
        warnings.warn(
            "HALRegressor: the lasso did not converge.",
            ConvergenceWarning,
            stacklevel=3,
        )
    beta = last[-1]
    return beta, ybar - float(mu @ beta)


def _logit_on_support(
    Z: np.ndarray,
    t: np.ndarray,
    C: Any,
    theta: np.ndarray,
    free_last: bool = False,
) -> Optional[np.ndarray]:
    """Newton's method on the support of ``theta``; ``None`` unless the
    result solves ``min ||theta||_1 + C sum log(1 + exp(-y z'theta))``.
    ``C`` may differ by row; ``free_last`` takes the last coefficient out of
    the penalty."""
    in_model = theta != 0
    if free_last:  # also when the start has it at zero: it is not selected
        in_model[-1] = True
    active = np.flatnonzero(in_model)
    s, Za = np.sign(theta[active]), Z[:, active]
    penalised = np.ones(len(active), dtype=bool)
    if free_last:
        penalised = active != len(theta) - 1
        s = np.where(penalised, s, 0.0)
    b = theta[active].copy()
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(Za @ b)))
        grad = Za.T @ (C * (p - t)) + s
        hess = (Za * (C * p * (1.0 - p))[:, None]).T @ Za
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return None
        b = b - step
        if not np.all((np.sign(b) == s)[penalised]):
            return None
        # an empty support (a balanced outcome under a strong penalty) is solved
        size = np.max(np.abs(b), initial=1.0)
        if np.max(np.abs(step), initial=0.0) <= 1e-12 * size:
            break
    else:
        return None
    out = np.zeros_like(theta)
    out[active] = b
    score = Z.T @ (C * (1.0 / (1.0 + np.exp(-(Za @ b))) - t))
    score[active] = 0.0
    return out if np.max(np.abs(score), initial=0.0) <= 1.0 + 1e-9 else None


def polish_l1_logit(make: Any, B: np.ndarray, y: np.ndarray, C: float) -> Any:
    """Fit ``make(tol)`` (liblinear's L1 logit, intercept penalised) and take
    its coefficients to the optimum. Tightens the solver's own tolerance until
    it has the right support."""
    Z = np.column_stack([B, np.ones(B.shape[0])])
    tol = 1e-4
    while True:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = make(tol).fit(B, y)
        t = (np.asarray(y) == model.classes_[1]).astype(float)
        theta = np.append(model.coef_[0], model.intercept_[0])
        exact = _logit_on_support(Z, t, C, theta)
        if exact is not None:
            model.coef_ = exact[None, :-1]
            model.intercept_ = exact[-1:]
            return model
        if tol <= 1e-10:
            # the solver's own solution at its tightest rule (columns that
            # are collinear on the support have no unique coefficients)
            return model
        tol /= 100.0
