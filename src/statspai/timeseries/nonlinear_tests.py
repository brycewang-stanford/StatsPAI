"""Keenan and Tsay tests of linearity of a time series.

Both fit a linear autoregression of order ``m`` by least squares and ask
whether a nonlinear function of the lags explains what it leaves:

* Keenan's test adds the square of the fitted value, a one-degree-of-
  freedom F test (Tukey's one-degree test of nonadditivity carried over
  to time series);
* Tsay's test adds every product ``y_{t-i} y_{t-j}``, ``1 <= i <= j <=
  m``, an F test with ``m (m + 1) / 2`` numerator degrees of freedom.

Both statistics are computed as the R package TSA's ``Keenan.test`` and
``Tsay.test`` compute them (checked as black boxes), and the order is by
default chosen as R's ``ar()`` chooses it: the Akaike criterion of the
Yule-Walker fits up to ``floor(10 log10 n)`` lags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["keenan_test", "tsay_test", "NonlinearityTestResult"]


@dataclass
class NonlinearityTestResult(ResultProtocolMixin):
    """Outcome of :func:`keenan_test` or :func:`tsay_test`.

    Attributes
    ----------
    test : str
        ``'Keenan'`` or ``'Tsay'``.
    statistic : float
        The F statistic.
    pvalue : float
        Upper-tail probability of ``F(df[0], df[1])``.
    df : tuple of int
        Numerator and denominator degrees of freedom.
    order : int
        Order ``m`` of the autoregression.
    order_selected : bool
        Whether ``order`` was chosen by the Akaike criterion.
    constant : bool
        Whether the regressions have an intercept.
    n_obs : int
        Observations in the regressions (``n - m``).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> res = sp.tsay_test(rng.standard_normal(300), order=2)
    >>> res.df
    (3, 292)
    """

    test: str
    statistic: float
    pvalue: float
    df: Tuple[int, int]
    order: int
    order_selected: bool
    constant: bool
    n_obs: int

    def summary(self) -> str:
        return (
            f"{self.test} test of linearity (AR order {self.order}"
            f"{', chosen by AIC' if self.order_selected else ''})\n"
            f"F({self.df[0]}, {self.df[1]}) = {self.statistic:.4f}, "
            f"p = {self.pvalue:.4g}, n = {self.n_obs}"
        )

    def __repr__(self) -> str:
        return self.summary()


def _ar_order_aic(y: Any, max_order: Optional[int] = None) -> int:
    """Order of the autoregression with the smallest Akaike criterion among
    the Yule-Walker fits of orders ``0..max_order`` (R's ``ar()``
    default).

    Parameters
    ----------
    y : array-like
        The series.
    max_order : int, optional
        Largest order tried; default ``min(n - 1, floor(10 log10 n))``.

    Returns
    -------
    int
        The order minimising ``n log(sigma2_k) + 2 k`` with ``sigma2_k``
        the Durbin-Levinson innovation variance of the demeaned series
        (autocovariances with divisor ``n``).

    Examples
    --------
    >>> import numpy as np
    >>> from statspai.timeseries.nonlinear_tests import _ar_order_aic
    >>> rng = np.random.default_rng(1)
    >>> e = rng.standard_normal(500)
    >>> y = np.zeros(500)
    >>> for t in range(1, 500):
    ...     y[t] = 0.6 * y[t - 1] + e[t]
    >>> _ar_order_aic(y)
    1
    """
    x = np.asarray(y, float).ravel()
    n = x.size
    if n < 3:
        raise DataInsufficient(
            "keenan_test / tsay_test: fewer than three observations."
        )
    top = min(n - 1, int(np.floor(10.0 * np.log10(n))))
    if max_order is not None:
        top = min(top, int(max_order))
    xc = x - x.mean()
    acov = np.array([xc[: n - k] @ xc[k:] / n for k in range(top + 1)])
    if not acov[0] > 0:
        raise DataInsufficient("keenan_test / tsay_test: the series is constant.")
    var = [float(acov[0])]
    phi = np.zeros(0)
    for k in range(1, top + 1):
        a = (acov[k] - phi @ acov[1:k][::-1]) / var[-1]
        phi = np.concatenate([phi - a * phi[::-1], [a]])
        var.append(var[-1] * (1.0 - a * a))
    aic = n * np.log(np.asarray(var)) + 2.0 * np.arange(top + 1)
    return int(np.argmin(aic))


def _prepare(y: Any, order: Optional[int], who: str) -> Tuple[np.ndarray, int, bool]:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise MethodIncompatibility(f"{who}: pass one series, not a frame.")
        y = y.iloc[:, 0]
    x = np.asarray(y, float).ravel()
    if not np.all(np.isfinite(x)):
        raise MethodIncompatibility(
            f"{who}: the series has missing or infinite values.",
            recovery_hint="Drop or fill them first; the test needs a "
            "contiguous series.",
        )
    selected = order is None
    if order is None:
        order = max(_ar_order_aic(x), 1)
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise MethodIncompatibility(
            f"{who}: order={order!r} must be a positive integer."
        )
    m = int(order)
    return x, m, selected


def _lag_matrix(x: np.ndarray, m: int, constant: bool) -> Tuple[np.ndarray, np.ndarray]:
    n = x.size
    cols = [x[m - k : n - k] for k in range(1, m + 1)]
    if constant:
        cols = [np.ones(n - m)] + cols
    return np.column_stack(cols), x[m:]


def _resid(X: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coef = np.linalg.lstsq(X, v, rcond=None)[0]
    fit = X @ coef
    return v - fit, fit


def keenan_test(
    y: Any, order: Optional[int] = None, constant: bool = True
) -> NonlinearityTestResult:
    """Keenan's one-degree-of-freedom test of linearity.

    Parameters
    ----------
    y : array-like or pandas.Series
        The series, in time order, without gaps.
    order : int, optional
        Order ``m`` of the autoregression. Default: the AIC choice of
        :func:`_ar_order_aic` (at least 1).
    constant : bool, default True
        Include an intercept in the regressions. ``False`` reproduces R's
        ``TSA::Keenan.test``, which fits the autoregression without one
        (and keeps the denominator degrees of freedom ``n - 2m - 2``).

    Returns
    -------
    NonlinearityTestResult
        ``statistic = eta^2 (n - 2m - 2) / (RSS - eta^2)`` with ``RSS`` the
        residual sum of squares of the autoregression and ``eta`` the
        normalised projection of its residuals on the residuals of the
        squared fitted values regressed on the same lags; F(1, n - 2m - 2)
        under linearity (``n`` the length of the series).

    Notes
    -----
    With ``constant=True`` the statistic is the F test of adding the
    squared fitted value to the autoregression. The test has power
    against nonlinearity in the conditional mean; ARCH effects in the
    variance alone leave it near its null distribution.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.standard_normal(400)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     y[t] = 0.5 * y[t - 1] + 0.4 * y[t - 1] * e[t - 1] + e[t]
    >>> res = sp.keenan_test(y, order=1)
    >>> bool(res.pvalue < 0.05)
    True
    """
    x, m, selected = _prepare(y, order, "keenan_test")
    n = x.size
    df2 = n - 2 * m - 2
    if df2 < 1:
        raise DataInsufficient(
            f"keenan_test: {n} observations are too few for order {m}."
        )
    X, target = _lag_matrix(x, m, constant)
    e, fit = _resid(X, target)
    xi, _ = _resid(X, fit * fit)
    sxx = float(xi @ xi)
    if not sxx > 1e-14 * float(fit @ fit):
        raise MethodIncompatibility(
            "keenan_test: the squared fitted values are a linear function "
            "of the lags; the test is not defined.",
        )
    eta = float(e @ xi) / np.sqrt(sxx)
    rss = float(e @ e)
    stat = eta * eta * df2 / (rss - eta * eta)
    return NonlinearityTestResult(
        test="Keenan",
        statistic=float(stat),
        pvalue=float(stats.f.sf(stat, 1, df2)),
        df=(1, int(df2)),
        order=m,
        order_selected=selected,
        constant=bool(constant),
        n_obs=int(n - m),
    )


def tsay_test(
    y: Any, order: Optional[int] = None, constant: bool = True
) -> NonlinearityTestResult:
    """Tsay's F test of linearity against quadratic terms in the lags.

    Parameters
    ----------
    y : array-like or pandas.Series
        The series, in time order, without gaps.
    order : int, optional
        Order ``m`` of the autoregression. Default: the AIC choice of
        :func:`_ar_order_aic` (at least 1).
    constant : bool, default True
        Include an intercept (R's ``TSA::Tsay.test`` does).

    Returns
    -------
    NonlinearityTestResult
        The F statistic ``((RSS_0 - RSS_1) / k) / (RSS_1 / (n - m - p -
        k))`` of adding the ``k = m (m + 1) / 2`` products ``y_{t-i}
        y_{t-j}`` (``i <= j``) to the autoregression, with ``p`` its
        number of coefficients and ``n - m`` observations.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> res = sp.tsay_test(rng.standard_normal(300), order=2)
    >>> bool(0.0 <= res.pvalue <= 1.0)
    True
    """
    x, m, selected = _prepare(y, order, "tsay_test")
    X, target = _lag_matrix(x, m, constant)
    lags = X[:, int(constant) :]
    prods = np.column_stack(
        [lags[:, i] * lags[:, j] for i in range(m) for j in range(i, m)]
    )
    k = prods.shape[1]
    n_used = target.size
    df2 = n_used - X.shape[1] - k
    if df2 < 1:
        raise DataInsufficient(
            f"tsay_test: {x.size} observations are too few for order {m}."
        )
    e, _ = _resid(X, target)
    full = np.column_stack([X, prods])
    if np.linalg.matrix_rank(full) < full.shape[1]:
        raise MethodIncompatibility(
            "tsay_test: the lag products are collinear with the lags; the "
            "test is not defined for this series and order.",
        )
    u, _ = _resid(full, target)
    rss0, rss1 = float(e @ e), float(u @ u)
    stat = ((rss0 - rss1) / k) / (rss1 / df2)
    return NonlinearityTestResult(
        test="Tsay",
        statistic=float(stat),
        pvalue=float(stats.f.sf(stat, k, df2)),
        df=(int(k), int(df2)),
        order=m,
        order_selected=selected,
        constant=bool(constant),
        n_obs=int(n_used),
    )
