"""Compiled kernels of the exact ARFIMA likelihood (``sp.arfima``).

The Durbin-Levinson recursion gives the one-step prediction errors of a
stationary series from its autocovariances in ``O(n^2)`` operations and
``O(n)`` memory. Written as a NumPy loop it spends most of its time in
interpreter overhead: on 9,845 daily returns one likelihood took seconds,
and an ARFIMA(1, d, 1) fit did not finish in an hour. Compiled, the same
recursion takes a few tens of milliseconds.

Imported lazily by ``arfima.py``: ``import statspai`` must not import numba.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def durbin_levinson_errors(
    gamma: np.ndarray, Z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """One-step prediction errors of each column of ``Z`` and their
    variances relative to the innovation variance.

    Parameters
    ----------
    gamma : numpy.ndarray, shape (n,)
        Autocovariances at lags ``0 .. n-1`` (unit innovation variance).
    Z : numpy.ndarray, shape (n, k)
        Series in time order, one per column.

    Returns
    -------
    E : numpy.ndarray, shape (n, k)
        ``Z[t] - sum_j phi_{t,j} Z[t-j]``, the error of the best linear
        predictor given the past.
    r : numpy.ndarray, shape (n,)
        The prediction-error variances; a non-positive entry means the
        autocovariances are not positive definite (the caller rejects it).
    """
    n = gamma.shape[0]
    k = Z.shape[1]
    ZT = np.ascontiguousarray(Z.T)
    E = np.empty((n, k))
    r = np.empty(n)
    # The predictor coefficients phi_{t,1..t} are stored reversed,
    # rev[n - j] = phi_{t,j}, so that every inner loop runs forward over
    # contiguous memory (and vectorises).
    rev = np.zeros(n)
    tmp = np.empty(n)
    for c in range(k):
        E[0, c] = ZT[c, 0]
    r[0] = gamma[0]
    for t in range(1, n):
        if r[t - 1] <= 0.0:
            for s in range(t, n):
                r[s] = -1.0
                for c in range(k):
                    E[s, c] = np.nan
            return E, r
        # kappa = (gamma_t - sum_{j<t} phi_{t-1,j} gamma_{t-j}) / r_{t-1}
        base = n + 1 - t  # rev[base + i] = phi_{t-1, t-1-i}
        acc = gamma[t]
        for i in range(t - 1):
            acc -= rev[base + i] * gamma[i + 1]
        kappa = acc / r[t - 1]
        # phi_{t,j} = phi_{t-1,j} - kappa phi_{t-1,t-j}: pairs (j, t - j)
        m = t - 1
        for i in range(m):
            tmp[i] = rev[base + i]
        for i in range(m):
            rev[base + i] = tmp[i] - kappa * tmp[m - 1 - i]
        rev[base - 1] = kappa  # phi_{t,t}
        r[t] = r[t - 1] * (1.0 - kappa * kappa)
        # E_t = Z_t - sum_{i<t} phi_{t,t-i} Z_i
        start = n - t  # rev[start + i] = phi_{t, t-i}
        for c in range(k):
            acc = ZT[c, t]
            for i in range(t):
                acc -= rev[start + i] * ZT[c, i]
            E[t, c] = acc
    return E, r
