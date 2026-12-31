"""Small-sample reference distribution for the Newey-West t of ``sp.rdit``.

The Newey-West variance of one coefficient is a quadratic form ``e'Qe`` in
the regression errors. If their covariance is ``S``, it has mean ``tr(QS)``
and (for normal errors) variance ``2 tr(QSQS)``, while the coefficient has
variance ``a'Sa``. That gives, as in Satterthwaite's approximation and in
Bell and McCaffrey's degrees of freedom for clustered errors
[@bell2002bias], a factor that removes the bias and the degrees of freedom of
a t distribution. ``S`` is the AR(1) correlation matrix here. Its coefficient
is the one under which the residuals of this very regression have, in
expectation, the first autocorrelation that was observed, so the shrinkage of
the residual autocorrelation in a short window is undone.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .._deferred import optimize, stats
from ..core._linalg import pinv as _pinv

#: the reference needs products of n x n matrices
MAX_ROWS = 5000


class HacReference(NamedTuple):
    rho: float  #: AR(1) coefficient of the errors
    scale: float  #: true over expected variance, multiplies the HAC variance
    df: float  #: degrees of freedom of the t reference

    def coverage(self, critical: float) -> float:
        """Approximate coverage of ``estimate +- critical * HAC se``."""
        return float(2 * stats.t.cdf(critical / np.sqrt(self.scale), self.df) - 1)


def ar1_reference(
    X: np.ndarray,
    weights: np.ndarray,
    residuals: np.ndarray,
    column: int,
    max_lag: int,
) -> HacReference:
    """Scale and degrees of freedom for the HAC t of ``column``.

    Rows are in time order. Lags are counted in rows, as in the Newey-West
    sum itself.
    """
    used = weights > 0
    X, w, e = X[used], weights[used], residuals[used]
    n = len(w)
    root = np.sqrt(w)
    solve = _pinv(X * root[:, None]) * root  # (X'WX)^-1 X'W
    maker = np.eye(n) - X @ solve
    a = solve[column]
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))

    # e'A e has mean sum_k rho^k d_k, d_k the sum of A over |i - j| = k
    def by_distance(A: np.ndarray) -> np.ndarray:
        return np.bincount(distance.ravel(), weights=A.ravel(), minlength=n)

    lag_one = by_distance(maker[1:].T @ maker[:-1])
    lag_zero = by_distance(maker.T @ maker)
    observed = float(e[1:] @ e[:-1]) / float(e @ e)
    powers = np.arange(n)

    def gap(rho: float) -> float:
        r = rho**powers
        return float(lag_one @ r) / float(lag_zero @ r) - observed

    lo, hi = -0.95, 0.99
    if gap(lo) >= 0:
        rho = lo
    elif gap(hi) <= 0:
        rho = hi
    else:
        rho = float(optimize.brentq(gap, lo, hi, xtol=1e-10))

    S = rho**distance
    bartlett = np.clip(1.0 - distance / (max_lag + 1), 0.0, None)
    scores = a[:, None] * maker
    QS = (scores.T @ (bartlett @ scores)) @ S
    expected = float(np.trace(QS))
    variance = 2.0 * float((QS * QS.T).sum())
    return HacReference(
        rho=rho,
        scale=float(a @ S @ a) / expected,
        df=max(2.0 * expected**2 / variance, 1.0),
    )
