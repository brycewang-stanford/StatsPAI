"""Coordinate descent for the lassopack scheme of :func:`statspai.rlasso`.

Minimises ``||y - X b||^2 + sum_j lam_j |b_j|`` by cyclic coordinate descent
from a ridge start, as lassopack does ("the algorithm requires an initial
beta estimate for which the Ridge estimate is used", ``help lasso2``). The
start decides which minimiser is returned when the lasso solution is not
unique, which happens with proportional or otherwise linearly dependent
columns: the wage design of the CausalML book holds two pairs of them, and
from any other start the coefficients of the pairs are split differently,
``tolzero`` then drops a different one, and the refreshed loadings follow.

The ridge penalty was found from outputs (lassopack's source was not read):
``(X'X + lambda0 / 2 * diag(Ups_j^2)) b = X'y`` with ``Ups`` the loadings of
the same fit. With it the coefficients agree with Stata to 5e-10 and the
number of sweeps is the one Stata prints; twenty-eight other scalings of the
penalty do not (the closest is 3e-3 away).

numba is imported on first use, not at ``import statspai``.
"""

from __future__ import annotations

import numpy as np

from ..core._linalg import lstsq as _lstsq

try:  # numba is a core dependency; the fallback keeps imports safe.
    from numba import njit  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - numba missing
    from ..selection._lasso_cd import njit


@njit(cache=True)
def _sweeps(
    XX: np.ndarray,
    Xy: np.ndarray,
    half: np.ndarray,
    beta: np.ndarray,
    scale: np.ndarray,
    tol: float,
    max_iter: int,
) -> int:
    """Cyclic updates of ``beta`` in place until a sweep moves the scaled
    coefficients by less than ``tol`` in total; returns the sweep count."""
    p = beta.shape[0]
    grad = Xy - XX @ beta
    for m in range(max_iter):
        moved = 0.0
        for j in range(p):
            d = XX[j, j]
            old = beta[j]
            if d <= 0.0:
                new = 0.0
            else:
                z = grad[j] + d * old
                if z > half[j]:
                    new = (z - half[j]) / d
                elif z < -half[j]:
                    new = (z + half[j]) / d
                else:
                    new = 0.0
            delta = new - old
            if delta != 0.0:
                for k in range(p):
                    grad[k] -= XX[j, k] * delta
                beta[j] = new
                moved += abs(delta) * scale[j]
        if moved < tol:
            return m + 1
    return max_iter


def ridge_start(
    XX: np.ndarray, Xy: np.ndarray, lam: np.ndarray, lambda0: float
) -> np.ndarray:
    """``(X'X + lambda0 / 2 diag(Ups^2))^-1 X'y`` with ``Ups = lam /
    lambda0``; columns without variation or loading start at zero."""
    beta = np.zeros(len(Xy))
    if not lambda0 > 0:
        return beta
    use = np.flatnonzero((np.diag(XX) > 0) & (lam > 0))
    if use.size == 0:
        return beta
    A = XX[np.ix_(use, use)].copy()
    A[np.diag_indices(use.size)] += lam[use] ** 2 / (2.0 * lambda0)
    try:
        sol = np.linalg.solve(A, Xy[use])
    except np.linalg.LinAlgError:
        sol = _lstsq(A, Xy[use], rcond=None)[0]
    if np.all(np.isfinite(sol)):
        beta[use] = sol
    return beta


def lasso_from_ridge(
    XX: np.ndarray,
    Xy: np.ndarray,
    lam: np.ndarray,
    lambda0: float,
    scale: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> np.ndarray:
    """The lasso solution reached from :func:`ridge_start`; ``scale``
    multiplies the coefficient changes in the stopping rule."""
    beta = ridge_start(XX, Xy, lam, lambda0)
    _sweeps(
        np.ascontiguousarray(XX, dtype=float),
        np.ascontiguousarray(Xy, dtype=float),
        np.ascontiguousarray(lam, dtype=float) / 2.0,
        beta,
        np.ascontiguousarray(scale, dtype=float),
        float(tol),
        int(max_iter),
    )
    return beta
