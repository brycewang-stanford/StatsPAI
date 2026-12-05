"""Compiled coordinate descent for :func:`statspai.lasso_select`.

The algorithm is the one ``lasso_select`` always ran (formerly in pure
Python in ``stepwise.py``): cyclic coordinate descent on
``(1/2n)||y - Xb||^2 + lam ||b||_1``, warm started along the penalty path,
stopping when no coefficient moved by ``tol`` or more in a full sweep. Two
things changed: the residual is kept up to date (``O(n)`` per coordinate
instead of a fresh ``y - X b``, which is ``O(n p)``; with fewer regressors
than rows its inner products with the regressors, through the Gram matrix),
and the loops are compiled. The iterates are the same up to rounding, so
the selected models are too.

numba is imported here, not at ``import statspai`` (this module is loaded
on the first lasso fit).
"""

from __future__ import annotations

from typing import Any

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
) -> None:
    """Cyclic coordinate descent for one penalty; updates ``beta`` and
    ``resid = y - X beta`` in place."""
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
        if biggest < tol:
            break


@njit(cache=True)
def _gram_sweeps(
    G: np.ndarray,
    q: np.ndarray,
    beta: np.ndarray,
    n: int,
    lam: float,
    max_iter: int,
    tol: float,
) -> None:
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
        if biggest < tol:
            break


@njit(cache=True)
def lasso_path_gram(
    X: np.ndarray,
    y: np.ndarray,
    lambdas: np.ndarray,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """:func:`lasso_path_cd` through the Gram matrix, for ``p <= n``."""
    n, p = X.shape
    out = np.zeros((lambdas.shape[0], p))
    beta = np.zeros(p)
    G = X.T @ X
    q = X.T @ y
    for k in range(lambdas.shape[0]):
        _gram_sweeps(G, q, beta, n, lambdas[k], max_iter, tol)
        out[k] = beta
    return out


@njit(cache=True)
def lasso_path_cd(
    X: np.ndarray,
    y: np.ndarray,
    lambdas: np.ndarray,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """Coefficients at every penalty of ``lambdas`` (in the order given),
    each fit warm started at the previous one; shape ``(len(lambdas), p)``."""
    n, p = X.shape
    out = np.zeros((lambdas.shape[0], p))
    beta = np.zeros(p)
    resid = y.copy()
    col_norm_sq = np.zeros(p)
    for j in range(p):
        s = 0.0
        for i in range(n):
            s += X[i, j] * X[i, j]
        col_norm_sq[j] = s
    for k in range(lambdas.shape[0]):
        _sweeps(X, resid, beta, col_norm_sq, lambdas[k], max_iter, tol)
        out[k] = beta
    return out
