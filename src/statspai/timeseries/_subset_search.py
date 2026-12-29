"""Best subsets of regressors by branch and bound.

Every subset of a set of columns has a residual sum of squares at least as
large as the whole set, so a branch that starts from a set already worse than
the best subset found at the sizes it can still reach is skipped (Furnival and
Wilson, 1974; bib key ``furnival1974regressions``). A node holds the
triangular factor of an ordered list of columns, from which the residual sum
of squares of every leading sublist is read off; dropping a column updates the
factor by plane rotations.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from numba import njit

from ..core._linalg import lstsq as _lstsq

#: subsets are held as bits of a 64-bit integer
MAX_COLUMNS = 60


@njit(cache=True)
def _record(
    rss: float, mask: int, size: int, best: np.ndarray, masks: np.ndarray
) -> None:
    """Insert into the sorted list of the best subsets of this size."""
    nb = best.shape[1]
    if not rss < best[size, nb - 1]:
        return
    i = nb - 1
    while i > 0 and best[size, i - 1] > rss:
        best[size, i] = best[size, i - 1]
        masks[size, i] = masks[size, i - 1]
        i -= 1
    best[size, i] = rss
    masks[size, i] = mask


@njit(cache=True)
def _search(
    R0: np.ndarray, rss0: float, max_size: int, n_best: int
) -> Tuple[np.ndarray, np.ndarray, int]:
    """``R0`` is p x (p + 1), the triangular factor with the rotated response
    as last column; ``rss0`` the residual sum of squares of all columns."""
    p = R0.shape[0]
    best = np.full((max_size + 1, n_best), np.inf)
    masks = np.zeros((max_size + 1, n_best), dtype=np.int64)
    R = np.zeros((p + 1, p, p + 1))
    rss = np.zeros(p + 1)
    var = np.zeros((p + 1, p), dtype=np.int64)
    size = np.zeros(p + 1, dtype=np.int64)
    fixed = np.zeros(p + 1, dtype=np.int64)
    drop = np.zeros(p + 1, dtype=np.int64)
    R[0] = R0
    rss[0] = rss0
    var[0] = np.arange(p)
    size[0] = p
    nodes = 0
    d = 0
    fresh = True
    while d >= 0:
        s = size[d]
        if fresh:
            nodes += 1
            tail = rss[d]
            mask = 0
            for i in range(s):
                mask |= 1 << var[d, i]
            for j in range(s, fixed[d], -1):
                if j <= max_size:
                    _record(tail, mask, j, best, masks)
                tail += R[d, j - 1, p] ** 2
                mask ^= 1 << var[d, j - 1]
            drop[d] = fixed[d]
            fresh = False
        # the next column to drop; the first j stay in every descendant, whose
        # new subsets have between j + 1 and s - 1 columns
        j = drop[d]
        if j > s - 2 or j + 1 > max_size:
            d -= 1
            continue
        drop[d] = j + 1
        if rss[d] >= best[j + 1, n_best - 1]:
            continue
        A, B = R[d], R[d + 1]
        for row in range(s):
            for col in range(j):
                B[row, col] = A[row, col]
            for col in range(j, s - 1):
                B[row, col] = A[row, col + 1]
            B[row, p] = A[row, p]
        for i in range(j, s - 1):
            a, b = B[i, i], B[i + 1, i]
            h = np.hypot(a, b)
            if h > 0.0:
                c, g = a / h, b / h
                for col in range(i, s - 1):
                    t = c * B[i, col] + g * B[i + 1, col]
                    B[i + 1, col] = c * B[i + 1, col] - g * B[i, col]
                    B[i, col] = t
                t = c * B[i, p] + g * B[i + 1, p]
                B[i + 1, p] = c * B[i + 1, p] - g * B[i, p]
                B[i, p] = t
        rss[d + 1] = rss[d] + B[s - 1, p] ** 2
        for i in range(j):
            var[d + 1, i] = var[d, i]
        for i in range(j, s - 1):
            var[d + 1, i] = var[d, i + 1]
        size[d + 1] = s - 1
        fixed[d + 1] = j
        d += 1
        fresh = True
    return best, masks, nodes


def best_subsets(
    X: np.ndarray, y: np.ndarray, max_size: int, n_best: int = 1
) -> Tuple[List[List[Tuple[float, List[int]]]], float, float]:
    """Best subsets of the columns of ``X``, with an intercept in every model.

    Returns ``(subsets, tss, rss_all)``; ``subsets[k]`` lists up to ``n_best``
    pairs (residual sum of squares, column numbers) of size ``k``.
    """
    n, p = X.shape
    Z = X - X.mean(axis=0)
    u = y - y.mean()
    scale = np.sqrt((Z**2).sum(axis=0))
    Z = Z / scale
    # strong columns first: the good subsets are then met early
    coef = _lstsq(Z, u, rcond=None)[0]
    inv = np.linalg.inv(np.linalg.qr(Z, mode="r"))
    order = np.argsort(-np.abs(coef) / np.sqrt((inv**2).sum(axis=1)), kind="stable")
    Q, R = np.linalg.qr(Z[:, order])
    z = Q.T @ u
    e = u - Q @ z
    rss_all = float(e @ e)
    top = min(max_size, p)
    best, masks, _ = _search(np.column_stack([R, z]), rss_all, top, n_best)
    out: List[List[Tuple[float, List[int]]]] = [[(float(u @ u), [])]]
    for k in range(1, top + 1):
        level = []
        for r in range(n_best):
            if np.isfinite(best[k, r]):
                m = int(masks[k, r])
                cols = sorted(int(order[i]) for i in range(p) if m >> i & 1)
                level.append((float(best[k, r]), cols))
        out.append(level)
    return out, float(u @ u), rss_all
