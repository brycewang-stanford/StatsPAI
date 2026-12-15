"""Standard errors of kernel regressions and of their sample averages.

For given bandwidths a local fit at ``x0`` is a weighted least squares
estimate, so the influence of observation ``j`` on it is ``l_j r_j`` with
``l_j`` its weight in the estimate and ``r_j`` its residual *from that local
fit*. Because ``r_j`` includes the curvature that
the local fit misses, the variance also covers the sampling of the
regressors, as a bootstrap of pairs does. For a fit at one point the
leave-one-out factor ``1 / (1 - h_j)`` is applied (the jackknife, HC3): few
observations identify it and without the factor the variance is too small.

The sample average of such estimates has the influence values ``theta_j -
theta`` (the regressors at which it is evaluated are a sample) plus the sum
over the points of the influences of observation ``j``, without that
factor (an average is far from any single observation; with it the standard
errors were 10 to 75% too large in simulations, without it within 10% of the
Monte Carlo standard deviation).

The bandwidths are treated as fixed and the smoothing bias is not removed.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ._np_locfit import LocalPolynomial

__all__ = [
    "average_influence",
    "bootstrap_counts",
    "bootstrap_fit",
    "pointwise_variance",
    "sum_by_cluster",
]


def sum_by_cluster(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Column sums of ``a`` (rows = observations) within ``groups``."""
    out = np.zeros((int(groups.max()) + 1,) + a.shape[1:])
    np.add.at(out, groups, a)
    return out


def pointwise_variance(
    lp: LocalPolynomial,
    x0: np.ndarray,
    c0: np.ndarray,
    bw: np.ndarray,
    groups: Optional[np.ndarray] = None,
    deriv: bool = False,
) -> np.ndarray:
    """Variance of the fit (first column) and, with ``deriv``, the slopes."""
    k = 1 + (lp.q if deriv else 0)
    out = np.full((x0.shape[0], k), np.nan)
    for sl in lp._chunks(x0.shape[0]):
        for s, (_, e) in enumerate(lp.influence(x0[sl], c0[sl], bw, deriv)):
            if groups is None:
                out[sl, s] = np.einsum("mn,mn->m", e, e)
            else:
                t = sum_by_cluster(e.T, groups)
                g = t.shape[0]
                out[sl, s] = np.einsum("gm,gm->m", t, t) * g / (g - 1.0)
    return out


def average_influence(
    lp: LocalPolynomial,
    x0: np.ndarray,
    c0: np.ndarray,
    bw: np.ndarray,
    deriv: bool = False,
    minus: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(theta, influence, values)`` of the sample averages of the fit at
    ``(x0, c0)``, one point per observation, and with ``deriv`` of its
    slopes: one column each. ``minus`` (codes) gives the average difference
    from the fit at ``(x0, minus)`` instead. Points without an identified
    fit are left out of the averages."""
    n = lp.n
    k = 1 + (lp.q if deriv else 0)
    value = np.full((n, k), np.nan)
    total = np.zeros((n, k))
    for sl in lp._chunks(n):
        parts = lp.influence(x0[sl], c0[sl], bw, deriv, loo=False)
        if minus is not None:
            base = lp.influence(x0[sl], minus[sl], bw, deriv, loo=False)
            parts = [(v - v0, e - e0) for (v, e), (v0, e0) in zip(parts, base)]
        for s, (v, e) in enumerate(parts):
            value[sl, s] = v
            good = np.isfinite(v)
            total[:, s] += e[good].sum(axis=0)
    ok = np.isfinite(value)
    m = ok.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(m > 0, np.where(ok, value, 0.0).sum(axis=0) / m, np.nan)
        own = np.where(ok, np.where(ok, value, 0.0) - theta, 0.0)
        psi = (own + total) * (n / m)
    return theta, np.asarray(psi), value


def bootstrap_counts(
    n: int, reps: int, rng: np.random.Generator, groups: Optional[np.ndarray]
) -> np.ndarray:
    """``(n, reps)`` numbers of times each row is drawn (rows or clusters
    resampled with replacement)."""
    if groups is None:
        return rng.multinomial(n, np.full(n, 1.0 / n), size=reps).T.astype(float)
    g = int(groups.max()) + 1
    draws = rng.multinomial(g, np.full(g, 1.0 / g), size=reps).T.astype(float)
    return np.asarray(draws[groups])


def bootstrap_fit(
    lp: LocalPolynomial,
    x0: np.ndarray,
    c0: np.ndarray,
    bw: np.ndarray,
    counts: np.ndarray,
    deriv: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Fits at fixed points in every bootstrap sample: ``(m, reps)`` values
    and, with ``deriv``, ``(m, reps, q)`` slopes. The kernel weights are the
    same in every sample, so each sample only changes sums."""
    m, R = x0.shape[0], counts.shape[1]
    W = lp.kernel.weights(x0, c0, lp.x, lp.c, bw)
    if lp.p == 1:
        s = W @ counts
        s = np.where(np.abs(s) <= 1e-300, np.nan, s)
        my = counts * lp.y[:, None]
        g = (W @ my) / s
        if not deriv:
            return g, None
        d = np.empty((m, R, lp.q))
        for j in range(lp.q):
            dW = lp._dweight_dx0(x0, c0, bw, j, W)
            d[:, :, j] = ((dW @ my) - g * (dW @ counts)) / s
        return g, d
    Z = lp._design(x0, c0, bw)
    p = lp.p
    A = np.empty((m, R, p, p))
    b = np.empty((m, R, p))
    my = counts * lp.y[:, None]
    for r in range(p):
        WZ = W * Z[:, :, r]
        b[:, :, r] = WZ @ my
        for s_ in range(r, p):
            A[:, :, r, s_] = A[:, :, s_, r] = (WZ * Z[:, :, s_]) @ counts
    inv = lp._invert(A.reshape(m * R, p, p)).reshape(m, R, p, p)
    beta = np.einsum("mrpq,mrq->mrp", inv, b)
    g = beta[:, :, 0]
    if not deriv:
        return g, None
    return g, beta[:, :, 1 : 1 + lp.q] / lp._units(bw)


def bootstrap_chunks(lp: LocalPolynomial, m: int, reps: int) -> List[slice]:
    """Rows handled together in :func:`bootstrap_fit` (memory bound)."""
    per = lp.n * (lp.p + 2) + reps * (lp.p + 1) ** 2 * 2
    step = max(1, int(12_000_000 // per))
    return [slice(i, min(m, i + step)) for i in range(0, m, step)]
