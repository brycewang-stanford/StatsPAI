"""Compiled coordinate-descent loops of ``_sparse_glm`` (loads numba)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ._lasso_cd import njit


@njit(cache=True)
def _moments(
    indptr: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    w: np.ndarray,
    center: bool,
    m: np.ndarray,
    h: np.ndarray,
) -> float:
    """Weighted column means and centred sums of squares, in place."""
    sw = 0.0
    for i in range(w.shape[0]):
        sw += w[i]
    for j in range(m.shape[0]):
        a = 0.0
        q = 0.0
        for k in range(indptr[j], indptr[j + 1]):
            v = w[indices[k]] * values[k]
            a += v
            q += v * values[k]
        m[j] = a / sw if center else 0.0
        h[j] = q - sw * m[j] * m[j]
    return sw


@njit(cache=True)
def _cd_csc(
    indptr: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    w: np.ndarray,
    sw: float,
    m: np.ndarray,
    h: np.ndarray,
    r: np.ndarray,
    b: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    tol: float,
    max_iter: int,
) -> Tuple[float, int]:
    """Weighted least squares with penalties ``l1``, ``l2`` (both on the
    scale of the weighted sum of squares / 2). ``r`` is the working residual
    with ``sum(w r) = 0`` (when the means ``m`` are in use). Updates ``b``
    and ``r``; returns the drop in the intercept and the number of sweeps
    (``-1`` at the cap)."""
    c = 0.0
    full = True
    done = -1
    for it in range(max_iter):
        dmax = 0.0
        for j in range(b.shape[0]):
            old = b[j]
            if (not full and old == 0.0) or h[j] <= 0.0:
                continue
            g = c * sw * m[j]
            for k in range(indptr[j], indptr[j + 1]):
                i = indices[k]
                g += w[i] * values[k] * r[i]
            z = g + h[j] * old
            if z > l1[j]:
                new = (z - l1[j]) / (h[j] + l2[j])
            elif z < -l1[j]:
                new = (z + l1[j]) / (h[j] + l2[j])
            else:
                new = 0.0
            delta = new - old
            if delta != 0.0:
                b[j] = new
                for k in range(indptr[j], indptr[j + 1]):
                    r[indices[k]] -= values[k] * delta
                c += m[j] * delta
                moved = h[j] * delta * delta
                if moved > dmax:
                    dmax = moved
        if dmax < tol:
            if full:
                done = it + 1
                break
            full = True
        else:
            full = False
    for i in range(r.shape[0]):
        r[i] += c
    return c, done
