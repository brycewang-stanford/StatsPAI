"""Multivariate portmanteau and ARCH tests for an arbitrary series
(Tsay's ``MTS::mq`` and ``MTS::MarchTest``).

:meth:`VARResult.portmanteau` tests the residuals of a fitted VAR; these
take any ``T x K`` array (residuals of another model, squared returns).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["mq", "march_test"]


def _matrix(x: Any, who: str) -> np.ndarray:
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if isinstance(x, pd.DataFrame):
        from ._forecast_common import require_time_order

        require_time_order(x.index, fn=who)
        x = x.select_dtypes(include=[np.number])
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise MethodIncompatibility(
            f"{who}: x must be a T x K array or a DataFrame of numeric columns.",
            recovery_hint="Pass one column per series, one row per period.",
        )
    if not np.all(np.isfinite(arr)):
        raise MethodIncompatibility(
            f"{who}: x has missing or infinite values.",
            recovery_hint="Drop the incomplete rows at the ends first; a gap "
            "inside the sample breaks the lag structure.",
        )
    return arr


def _lags_arg(lags: Any, T: int, who: str) -> int:
    if isinstance(lags, (bool, np.bool_)) or int(lags) != lags or lags < 1:
        raise MethodIncompatibility(
            f"{who}: lags must be a positive integer, got {lags!r}.",
            recovery_hint="Use lags=10.",
        )
    if lags >= T - 1:
        raise DataInsufficient(
            f"{who}: lags={lags} needs more than {lags + 1} observations "
            f"(have {T}).",
            recovery_hint="Lower lags.",
        )
    return int(lags)


def _qk_terms(x: np.ndarray, lags: int) -> np.ndarray:
    """``T^2 tr(G_l' G_0^{-1} G_l G_0^{-1}) / (T - l)`` for ``l = 1 ..
    lags``, with ``MTS::mq``'s cross-covariances (each block centred on its
    own mean)."""
    T = x.shape[0]
    g0_inv = np.linalg.inv(np.cov(x, rowvar=False, ddof=1).reshape(x.shape[1], -1))
    out = np.empty(lags)
    for lag in range(1, lags + 1):
        a = x[lag:] - x[lag:].mean(axis=0)
        b = x[:-lag] - x[:-lag].mean(axis=0)
        g = a.T @ b / (T - 1)
        out[lag - 1] = T * T * np.trace(g.T @ g0_inv @ g @ g0_inv) / (T - lag)
    return out


def _raw_terms(x: np.ndarray, lags: int) -> np.ndarray:
    """``T (T + 2) tr(C_l' C_0^{-1} C_l C_0^{-1}) / (T - l)`` with the
    uncentred ``C_l = sum_t x_t x_{t-l}' / T`` (Stata ``wntstmvq``)."""
    T = x.shape[0]
    c0_inv = np.linalg.inv(x.T @ x / T)
    out = np.empty(lags)
    for lag in range(1, lags + 1):
        c = x[lag:].T @ x[:-lag] / T
        out[lag - 1] = T * (T + 2) * np.trace(c.T @ c0_inv @ c @ c0_inv) / (T - lag)
    return out


def mq(
    x: Any,
    lags: int = 24,
    adj: int = 0,
    *,
    variant: Literal["mts", "ljung_box"] = "mts",
) -> pd.DataFrame:
    """Multivariate Ljung-Box statistics ``Q_k(m)``, ``m = 1 .. lags``
    (Tsay's ``MTS::mq``; Hosking 1980, Li and McLeod 1981).

    ``Q_k(m) = T^2 sum_{l=1}^m tr(G_l' G_0^{-1} G_l G_0^{-1}) / (T - l)``
    with ``G_l`` the lag-``l`` cross-covariance matrix, referred to
    ``chi2(K^2 m - adj)``.

    Parameters
    ----------
    x : DataFrame or array, T x K
        The series (one column per component), e.g. the residuals of a
        fitted model or squared returns. A single series gives the
        univariate Ljung-Box statistic.
    lags : int, default 24
        Largest ``m``.
    adj : int, default 0
        Degrees of freedom to subtract for estimated parameters (``K^2
        p`` for the residuals of a VAR(p), ``K^2 (p + q)`` for a
        VARMA(p, q)).
    variant : {'mts', 'ljung_box'}, default 'mts'
        ``'mts'`` is the statistic above. ``'ljung_box'`` replaces ``T^2``
        by ``T (T + 2)`` and does not centre the series, so it is meant for
        mean-zero residuals (Stata ``wntstmvq``).

    Returns
    -------
    pandas.DataFrame
        One row per ``m`` with ``Q``, ``df`` and ``p``. As in ``mq``, the
        p-value is reported only where ``df`` exceeds ``K^2 - 1`` (1
        elsewhere: too few degrees of freedom for the approximation).

    Notes
    -----
    ``G_0`` is the sample covariance (divisor ``T - 1``) and ``G_l`` is
    ``MTS``'s: the two blocks ``x[l:]`` and ``x[:-l]`` are each centred
    on their own means and the cross-product is divided by ``T - 1``,
    which differs from the full-sample-mean version in the third or
    fourth digit. :meth:`VARResult.portmanteau` is the test of R's
    ``vars`` for the residuals of a fitted VAR (uncentred residuals,
    divisor ``T``).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> q = sp.mq(rng.normal(size=(200, 2)), lags=4)
    >>> list(q.columns)
    ['Q', 'df', 'p']
    >>> int(q.loc[4, "df"])
    16
    """
    X = _matrix(x, "mq")
    T, k = X.shape
    h = _lags_arg(lags, T, "mq")
    adj = int(adj)
    if variant not in ("mts", "ljung_box"):
        raise MethodIncompatibility(
            f"mq: variant must be 'mts' or 'ljung_box', got {variant!r}.",
            recovery_hint="variant='mts' is R MTS::mq, 'ljung_box' Stata wntstmvq.",
        )
    Q = np.cumsum((_qk_terms if variant == "mts" else _raw_terms)(X, h))
    m = np.arange(1, h + 1)
    df = k * k * m - adj
    p = np.where(df > k * k - 1, stats.chi2.sf(Q, np.maximum(df, 1)), 1.0)
    return pd.DataFrame(
        {"Q": Q, "df": df.astype(int), "p": p}, index=pd.Index(m, name="m")
    )


def _acf(z: np.ndarray, lags: int) -> np.ndarray:
    """R's ``acf``: full-sample mean, divisor ``T``."""
    d = z - z.mean()
    c0 = float(d @ d)
    return np.array([float(d[j:] @ d[:-j]) / c0 for j in range(1, lags + 1)])


def march_test(x: Any, lags: int = 10) -> pd.DataFrame:
    """Multivariate conditional-heteroskedasticity tests of Tsay's
    ``MTS::MarchTest``: four tests that ``x`` has no ARCH effects.

    * ``Q(m)``: Ljung-Box statistic of ``e_t = a_t' S^{-1} a_t - K`` (``a_t``
      the demeaned series, ``S`` its covariance), ``chi2(m)``;
    * ``rank``: the rank-based version (Dufour and Roy) on the ranks of
      ``e_t``, ``chi2(m)``;
    * ``Q_k(m)``: the multivariate Ljung-Box statistic of the squared
      series ``x_t^2`` (:func:`mq`), ``chi2(K^2 m)``;
    * ``robust``: ``Q_k(m)`` after dropping the observations whose ``e_t``
      is above its 95th percentile, ``chi2(K^2 m)``.

    Parameters
    ----------
    x : DataFrame or array, T x K
        The series, typically returns or the residuals of a mean model.
        The squared-series tests (``Q_k(m)`` and ``robust``) square ``x``
        as given, so pass a series with mean near zero.
    lags : int, default 10
        ``m``.

    Returns
    -------
    pandas.DataFrame
        Index ``Q(m)``, ``rank``, ``Q_k(m)``, ``robust``; columns
        ``statistic``, ``df`` and ``p``.

    Notes
    -----
    The robust test keeps the observations with ``e_t`` at or below the
    95th percentile (R's default ``quantile`` type 7) and treats them as
    consecutive, as ``MarchTest`` does.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> t = sp.march_test(rng.normal(size=(300, 2)), lags=5)
    >>> list(t.index)
    ['Q(m)', 'rank', 'Q_k(m)', 'robust']
    >>> int(t.loc["Q_k(m)", "df"])
    20
    """
    X = _matrix(x, "march_test")
    T, k = X.shape
    h = _lags_arg(lags, T, "march_test")
    c0 = np.cov(X, rowvar=False, ddof=1).reshape(k, k)
    a = X - X.mean(axis=0)
    e = np.einsum("ij,jk,ik->i", a, np.linalg.inv(c0), a) - k
    lag = np.arange(1, h + 1)
    r = _acf(e, h)
    q1 = float(T * (T + 2) * np.sum(r**2 / (T - lag)))
    ranks = stats.rankdata(e)
    rr = _acf(ranks, h)
    mu = -(T - lag) / (T * (T - 1))
    v1 = (
        5 * T**4
        - (5 * lag + 9) * T**3
        + 9 * (lag - 2) * T**2
        + 2 * lag * (5 * lag + 8) * T
        + 16 * lag**2
    ) / (5 * (T - 1) ** 2 * T**2 * (T + 1))
    q2 = float(np.sum((rr - mu) ** 2 / v1))
    sq = X**2
    q3 = float(np.sum(_qk_terms(sq, h)))
    cut = np.quantile(e, 0.95)
    kept = sq[e <= cut]
    if kept.shape[0] <= h + 1:
        raise DataInsufficient(
            "march_test: too few observations remain for the robust test.",
            recovery_hint="Lower lags or use a longer series.",
        )
    q4 = float(np.sum(_qk_terms(kept, h)))
    df_k = k * k * h
    rows = {
        "Q(m)": (q1, h),
        "rank": (q2, h),
        "Q_k(m)": (q3, df_k),
        "robust": (q4, df_k),
    }
    table = pd.DataFrame(
        {
            "statistic": [v[0] for v in rows.values()],
            "df": [int(v[1]) for v in rows.values()],
            "p": [float(stats.chi2.sf(v[0], v[1])) for v in rows.values()],
        },
        index=list(rows),
    )
    table.attrs["lags"] = h
    return table
