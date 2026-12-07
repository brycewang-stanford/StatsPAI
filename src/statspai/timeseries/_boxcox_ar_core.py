"""Compiled exact Gaussian log likelihood of a stationary AR(p) with an
unknown mean, used by ``sp.boxcox_ar(method='mle')``.

Imported lazily: ``import statspai`` must not import numba.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit


@njit(cache=True)
def ar_profile(x: np.ndarray, a: np.ndarray) -> Tuple[float, float]:
    """Profile log likelihood and innovation variance of an AR(p) whose
    partial autocorrelations are ``a``; the mean and the variance are
    profiled out. ``(-inf, nan)`` outside the stationary region.

    The Durbin-Levinson recursion run from the partial autocorrelations
    gives the one-step predictors of the first ``p`` observations, with
    variances (innovation variance 1) ``v_k = 1 / prod_{j >= k} (1 - a_j^2)``
    for ``k = 0 .. p - 1`` (0-based). The innovations of ``x - mu`` are
    ``e_x - mu e_1``, ``e_1`` those of a column of ones, so the GLS mean
    and the variance have closed forms.
    """
    n = x.shape[0]
    p = a.shape[0]
    w = np.ones(p + 1)
    for k in range(p - 1, -1, -1):
        s = 1.0 - a[k] * a[k]
        if not s > 0.0:
            return -np.inf, np.nan
        w[k] = w[k + 1] * s
    phi = np.zeros(p)
    tmp = np.zeros(p)
    sxx = 0.0
    sx1 = 0.0
    s11 = 0.0
    logw = 0.0
    for k in range(p):
        ex = x[k]
        e1 = 1.0
        for j in range(k):
            ex -= phi[j] * x[k - 1 - j]
            e1 -= phi[j]
        sxx += w[k] * ex * ex
        sx1 += w[k] * ex * e1
        s11 += w[k] * e1 * e1
        logw += np.log(w[k])
        # step up to order k + 1
        for j in range(k):
            tmp[j] = phi[j] - a[k] * phi[k - 1 - j]
        for j in range(k):
            phi[j] = tmp[j]
        phi[k] = a[k]
    e1 = 1.0
    for j in range(p):
        e1 -= phi[j]
    for t in range(p, n):
        ex = x[t]
        for j in range(p):
            ex -= phi[j] * x[t - 1 - j]
        sxx += ex * ex
        sx1 += ex * e1
        s11 += e1 * e1
    sigma2 = (sxx - sx1 * sx1 / s11) / n
    if not sigma2 > 0.0:
        return -np.inf, np.nan
    ll = -0.5 * n * (np.log(2.0 * np.pi * sigma2) + 1.0) + 0.5 * logw
    return ll, sigma2
