"""Search and simulation kernels of the two-regime threshold
autoregression (``sp.tar``, ``sp.tar_test``).

For observations sorted by the threshold variable, the cross products of
the lower regime at every candidate threshold are cumulative sums, and a
Cholesky factor of the augmented cross product gives the residual sum of
squares of *every* nested lag order at once (the order-``k`` fit uses the
leading block). The search over thresholds and orders is therefore one
batch of small Cholesky factorisations; the fit that is reported is
recomputed by QR least squares.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _nested_rss_from_products(S: np.ndarray) -> np.ndarray:
    """``S`` (m x q x q): cross products of ``[X, y]``. Returns the m x q
    table of residual sums of squares using the first ``0 .. q-1``
    regressors."""
    q = S.shape[-1]
    scale = np.sqrt(np.einsum("mii->mi", S))
    scale = np.where(scale > 0, scale, 1.0)
    R = S / scale[:, :, None] / scale[:, None, :]
    L = np.linalg.cholesky(R)
    last = L[:, -1, :] * scale[:, -1][:, None]  # row of y
    sq = last**2
    # rss_k = sum_{j >= k} l_{yj}^2, the part of y'y not explained
    out = np.cumsum(sq[:, ::-1], axis=1)[:, ::-1]
    assert out.shape[1] == q
    return np.asarray(out)


def _nested_rss_direct(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The same table for one regime by QR (used when a cross product is
    not numerically positive definite)."""
    Q, R = np.linalg.qr(X)
    proj = Q.T @ y
    d = np.abs(np.diag(R))
    ok = d > 1e-10 * max(float(d.max()) if d.size else 0.0, 1e-300)
    gain = np.where(ok, proj**2, 0.0)
    total = float(y @ y)
    return np.maximum(total - np.concatenate([[0.0], np.cumsum(gain)]), 0.0)


def nested_rss(X: np.ndarray, y: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Residual sums of squares of the leading ``sizes`` rows, for every
    nested order.

    Parameters
    ----------
    X : (n, k) regressors, rows sorted by the threshold variable, columns
        in nesting order. Pass the arrays reversed for the upper regime:
        its cross products are then summed from its own end and not found
        as a difference of large numbers.
    y : (n,) response in the same order.
    sizes : numbers of leading rows; each must be at least ``k + 1``.

    Returns
    -------
    (len(sizes), k + 1) array; column ``j`` uses the first ``j``
    regressors.
    """
    Z = np.column_stack([X, y])
    n, q = Z.shape
    cum = np.cumsum(np.einsum("ti,tj->tij", Z, Z).reshape(n, q * q), axis=0)
    try:
        return _nested_rss_from_products(cum[sizes - 1].reshape(-1, q, q))
    except np.linalg.LinAlgError:
        return np.vstack([_nested_rss_direct(X[:c], y[:c]) for c in sizes])


def candidate_cuts(
    z_sorted: np.ndarray, lower: float, upper: float, min_low: int, min_high: int
) -> np.ndarray:
    """Lower-regime sizes ``i`` such that ``z_(i)`` is a candidate.

    ``i`` runs from ``floor(lower n)`` to ``ceil(upper n)`` (the range of
    ``TSA::tar`` and ``TSA::tlrt``), each regime keeps the minimum number
    of observations, and within a run of ties only its last element splits
    the sample at that value.
    """
    n = z_sorted.size
    first = max(int(np.floor(lower * n + 1e-9)), min_low, 1)
    last = min(int(np.ceil(upper * n - 1e-9)), n - min_high, n - 1)
    if last < first:
        return np.empty(0, dtype=int)
    i = np.arange(first, last + 1)
    return np.asarray(i[z_sorted[i - 1] < z_sorted[i]])


def simulate_tar(
    coef_low: np.ndarray,
    coef_high: np.ndarray,
    sigma: Tuple[float, float],
    threshold: float,
    delay: int,
    start: np.ndarray,
    shocks: np.ndarray,
    regime_path: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Iterate the model for many paths at once.

    ``coef_*`` hold the constant followed by the lag coefficients;
    ``start`` the last ``m`` values (oldest first) common to all paths, or
    one row per path; ``shocks`` is (paths, steps) of standardised errors.
    ``regime_path`` (steps,) gives an external threshold variable.
    """
    paths, steps = shocks.shape
    start = np.atleast_2d(start)
    m = start.shape[1]
    y = np.empty((paths, m + steps))
    y[:, :m] = start
    p1, p2 = coef_low.size - 1, coef_high.size - 1
    for t in range(m, m + steps):
        mean1 = np.full(paths, coef_low[0])
        for j in range(1, p1 + 1):
            mean1 += coef_low[j] * y[:, t - j]
        mean2 = np.full(paths, coef_high[0])
        for j in range(1, p2 + 1):
            mean2 += coef_high[j] * y[:, t - j]
        z = y[:, t - delay] if regime_path is None else regime_path[t - m]
        low = z <= threshold
        e = shocks[:, t - m]
        y[:, t] = np.where(low, mean1 + sigma[0] * e, mean2 + sigma[1] * e)
    return y[:, m:]
