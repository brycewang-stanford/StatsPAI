"""Compiled coordinate descent on a Gram matrix with one penalty per column.

``min b'Gb/2 - b'c + sum_j l1_j |b_j| + sum_j l2_j b_j^2 / 2``, the problem
shared by :func:`statspai.lasso_linear`, :func:`statspai.gamma_lasso` and the
multinomial and Poisson lassos of this package. Full sweeps alternate with
sweeps over the columns in the model, and the stop is taken on a full sweep.

numba is imported here, not at ``import statspai``.
"""

from __future__ import annotations

import numpy as np

from ._lasso_cd import njit

__all__ = ["gram_lasso"]


@njit(cache=True)
def gram_lasso(
    G: np.ndarray,
    grad: np.ndarray,
    b: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    tol: float,
    max_iter: int,
) -> int:
    """Update ``b`` and ``grad = c - G b`` in place; returns the number of
    sweeps, or ``-1`` when ``max_iter`` was reached. The stop is on the
    largest ``G_jj * (change in b_j)^2`` of a full sweep."""
    p = b.shape[0]
    full = True
    for it in range(max_iter):
        dmax = 0.0
        for j in range(p):
            old = b[j]
            if not full and old == 0.0:
                continue
            d = G[j, j]
            if d <= 0.0:
                continue
            z = grad[j] + d * old
            if z > l1[j]:
                new = (z - l1[j]) / (d + l2[j])
            elif z < -l1[j]:
                new = (z + l1[j]) / (d + l2[j])
            else:
                new = 0.0
            delta = new - old
            if delta != 0.0:
                b[j] = new
                for k in range(p):
                    grad[k] -= G[j, k] * delta
                moved = d * delta * delta
                if moved > dmax:
                    dmax = moved
        if dmax < tol:
            if full:
                return it + 1
            full = True
        else:
            full = False
    return -1
