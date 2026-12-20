"""Compiled coordinate descent for :func:`statspai.lasso_select`.

Cyclic coordinate descent on ``(1/2n)||y - Xb||^2 + lam ||b||_1``, warm
started along the penalty path, finds which coefficients are non-zero; those
are then solved for exactly. The residual is kept up to date (``O(n)`` per
coordinate; with fewer regressors than rows its inner products with the
regressors, through the Gram matrix), and the loops are compiled.

numba is imported here, not at ``import statspai`` (this module is loaded
on the first lasso fit).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

try:  # numba is a core dependency; the fallback keeps imports safe.
    from numba import njit  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - numba missing

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        def wrap(fn: Any) -> Any:
            return fn

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return wrap


@njit(cache=True)
def _sweeps(
    X: np.ndarray,
    resid: np.ndarray,
    beta: np.ndarray,
    col_norm_sq: np.ndarray,
    lam: float,
    max_iter: int,
    tol: float,
) -> bool:
    """Cyclic coordinate descent for one penalty; updates ``beta`` and
    ``resid = y - X beta`` in place and returns whether it converged."""
    n, p = X.shape
    for _ in range(max_iter):
        biggest = 0.0
        for j in range(p):
            denom = col_norm_sq[j] / n
            old = beta[j]
            if denom == 0.0:
                new = 0.0
            else:
                z = 0.0
                for i in range(n):
                    z += X[i, j] * resid[i]
                z = z / n + denom * old
                if z > lam:
                    new = (z - lam) / denom
                elif z < -lam:
                    new = (z + lam) / denom
                else:
                    new = 0.0
            delta = new - old
            if delta != 0.0:
                for i in range(n):
                    resid[i] -= X[i, j] * delta
                beta[j] = new
            if abs(delta) > biggest:
                biggest = abs(delta)
        if biggest <= tol:
            return True
    return False


@njit(cache=True)
def _gram_sweeps(
    G: np.ndarray,
    q: np.ndarray,
    beta: np.ndarray,
    n: int,
    lam: float,
    max_iter: int,
    tol: float,
) -> bool:
    """The same sweeps written with the Gram matrix ``G = X'X``: ``q``
    holds ``X' (y - X beta)``, so a coordinate costs ``O(1)`` and a moved
    coefficient ``O(p)`` instead of ``O(n)`` each."""
    p = G.shape[0]
    for _ in range(max_iter):
        biggest = 0.0
        for j in range(p):
            denom = G[j, j] / n
            old = beta[j]
            if denom == 0.0:
                new = 0.0
            else:
                z = q[j] / n + denom * old
                if z > lam:
                    new = (z - lam) / denom
                elif z < -lam:
                    new = (z + lam) / denom
                else:
                    new = 0.0
            delta = new - old
            if delta != 0.0:
                for k in range(p):
                    q[k] -= G[k, j] * delta
                beta[j] = new
            if abs(delta) > biggest:
                biggest = abs(delta)
        if biggest <= tol:
            return True
    return False


def _exact_on_support(
    X: np.ndarray, y: np.ndarray, beta: np.ndarray, lam: float, col_sq: np.ndarray
) -> Optional[np.ndarray]:
    """The lasso solution, if ``beta`` has its support and signs.

    On a known support with known signs ``s`` the first-order conditions are
    linear, ``X_A'(y - X_A b) / n = lam s``. The solution of that system is
    the lasso solution exactly when it keeps the signs and no other column
    has a correlation with the residual above ``lam``. ``None`` otherwise.
    """
    n = X.shape[0]
    active = np.flatnonzero(beta)
    out = np.zeros_like(beta)
    if active.size > n:
        return None
    if active.size:
        Xa, s = X[:, active], np.sign(beta[active])
        try:
            L = np.linalg.cholesky(Xa.T @ Xa)
        except np.linalg.LinAlgError:
            return None
        pivots = np.diag(L) ** 2 / col_sq[active]
        if np.min(pivots) < 1e-10:
            return None
        b = np.linalg.solve(L.T, np.linalg.solve(L, Xa.T @ y - n * lam * s))
        # one step of refinement takes out the rounding of the normal equations
        b += np.linalg.solve(L.T, np.linalg.solve(L, Xa.T @ (y - Xa @ b) - n * lam * s))
        if not np.all(np.sign(b) == s):
            return None
        out[active] = b
        resid = y - Xa @ b
    else:
        resid = y
    slack = np.abs(X.T @ resid) / n - lam
    slack[active] = 0.0
    if np.max(slack, initial=0.0) > 1e-9 * max(lam, float(np.std(y)) * 1e-9):
        return None
    return out


def lasso_path(
    X: np.ndarray,
    y: np.ndarray,
    lambdas: np.ndarray,
    max_iter: int,
    tol: float,
    start: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Coefficients at every penalty of ``lambdas`` (in the order given),
    shape ``(len(lambdas), p)``, and the number of penalties at which the
    solution was not reached.

    Coordinate descent, warm started along the path, finds the support; the
    coefficients on it are then solved for (:func:`_exact_on_support`). Where
    that fails, the descent goes on under a rule a hundred times tighter,
    down to ``tol`` standard deviations of ``y``; ``max_iter`` bounds the
    sweeps at one penalty. ``start`` is the coefficient vector to begin from
    (zero by default).
    """
    n, p = X.shape
    scale = float(np.std(y))
    out = np.zeros((lambdas.shape[0], p))
    beta = np.zeros(p) if start is None else np.array(start, dtype=float).ravel()
    col_sq = np.einsum("ij,ij->j", X, X)
    gram = p <= n
    G = X.T @ X if gram else np.empty((0, 0))
    short = 0
    for k, lam in enumerate(lambdas):
        state = X.T @ (y - X @ beta) if gram else y - X @ beta
        rule, left = max(1e-5, tol), int(max_iter)
        while True:
            # the last round may use everything that is left
            budget = min(left, 1000) if rule > tol else left
            if gram:
                done = _gram_sweeps(G, state, beta, n, lam, budget, rule * scale)
            else:
                done = _sweeps(X, state, beta, col_sq, lam, budget, rule * scale)
            left -= budget
            exact = _exact_on_support(X, y, beta, float(lam), col_sq)
            if exact is not None:
                beta = exact
                break
            if rule <= tol and done:
                break
            if left <= 0:
                short += 1
                break
            rule = max(rule / 100.0, tol)
        out[k] = beta
    return out, short
