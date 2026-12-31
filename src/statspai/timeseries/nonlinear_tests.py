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

``prnd_test`` is the portmanteau test of Pena and Rodriguez on the
determinant of the autocorrelation matrix, for a series, its absolute
values or the residuals of a fitted model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "keenan_test",
    "tsay_test",
    "prnd_test",
    "NonlinearityTestResult",
    "PortmanteauTestResult",
]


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
    coef = _lstsq(X, v, rcond=None)[0]
    fit = X @ coef
    return v - fit, fit


def _t_ratios(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Least-squares t-ratios of ``v`` on ``X``."""
    Q, R = np.linalg.qr(X)
    b = np.linalg.solve(R, Q.T @ v)
    e = v - X @ b
    s2 = float(e @ e) / (X.shape[0] - X.shape[1])
    r_inv = np.linalg.inv(R)
    out: np.ndarray = b / np.sqrt(s2 * np.sum(r_inv**2, axis=1))
    return out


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
    y: Any,
    order: Optional[int] = None,
    constant: bool = True,
    min_abs_t: float = 0.0,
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
    min_abs_t : float, default 0.0
        Build the products only from the lags whose t-ratio in the linear
        autoregression is at least this large in absolute value, the
        ``thres=`` of ``NTS::F.test``. It saves degrees of freedom at a
        high order; when no lag passes, all are used.

    Returns
    -------
    NonlinearityTestResult
        The F statistic ``((RSS_0 - RSS_1) / k) / (RSS_1 / (n - m - p -
        k))`` of adding the ``k = m (m + 1) / 2`` products ``y_{t-i}
        y_{t-j}`` (``i <= j``) to the autoregression, with ``p`` its
        number of coefficients and ``n - m`` observations. With
        ``min_abs_t`` the products of the ``s`` lags kept, ``k = s (s +
        1) / 2``.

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
    use: np.ndarray = np.arange(m)
    if not float(min_abs_t) >= 0.0:
        raise MethodIncompatibility(
            f"tsay_test: min_abs_t={min_abs_t!r} must be zero or positive.",
            recovery_hint="1.645 keeps the lags significant at 10%.",
        )
    if min_abs_t > 0.0:
        t_lags = np.abs(_t_ratios(X, target))[int(constant) :]
        passed = np.flatnonzero(t_lags >= float(min_abs_t))
        use = passed if passed.size else use
    prods = np.column_stack(
        [lags[:, i] * lags[:, j] for a, i in enumerate(use) for j in use[a:]]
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
    if _matrix_rank(full) < full.shape[1]:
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


@dataclass
class PortmanteauTestResult(ResultProtocolMixin):
    """Outcome of :func:`prnd_test`.

    Attributes
    ----------
    test : str
    statistic, pvalue : float
        ``ND`` and its upper-tail normal probability.
    determinant_statistic : float
        ``D = -n / (m + 1) log |R_m|``.
    gamma_pvalue : float
        Upper tail of ``D`` under the gamma approximation.
    shape, rate : float
        Parameters of that gamma distribution.
    lags, model_df, n_obs : int

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> res = sp.prnd_test(np.random.default_rng(0).standard_normal(400), 8)
    >>> isinstance(res, sp.PortmanteauTestResult), res.lags
    (True, 8)
    """

    test: str
    statistic: float
    pvalue: float
    determinant_statistic: float
    gamma_pvalue: float
    shape: float
    rate: float
    lags: int
    model_df: int
    n_obs: int

    _citation_keys: ClassVar[Tuple[str, ...]] = ("pena2006log",)

    def summary(self) -> str:
        return (
            f"{self.test}, {self.lags} lags"
            f"{f', {self.model_df} fitted ARMA terms' if self.model_df else ''}, "
            f"n = {self.n_obs}\n"
            f"ND = {self.statistic:.4f}, p = {self.pvalue:.4g} "
            f"(gamma approximation: D = {self.determinant_statistic:.4f}, "
            f"p = {self.gamma_pvalue:.4g})"
        )

    def __repr__(self) -> str:
        return self.summary()


def prnd_test(
    y: Any, lags: int = 10, model_df: int = 0, standardize: bool = True
) -> PortmanteauTestResult:
    """Pena-Rodriguez portmanteau test on the autocorrelation matrix.

    Parameters
    ----------
    y : array-like or pandas.Series
        A series, its absolute or squared values (a test of nonlinearity
        or of changing volatility), or the residuals of an ARMA model.
    lags : int, default 10
        Largest lag ``m``.
    model_df : int, default 0
        ``p + q`` when ``y`` holds the residuals of an ARMA(p, q).
    standardize : bool, default True
        Multiply the squared autocorrelation at lag ``k`` by ``(n + 2) /
        (n - k)``, the Ljung-Box correction. ``False`` uses the plain ones.

    Returns
    -------
    PortmanteauTestResult
        ``D = -n / (m + 1) log |R_m|`` with ``R_m`` the autocorrelation
        matrix of order ``m + 1``, its gamma p-value, and ``ND``, the power
        of ``D`` that is nearly standard normal. Large values reject; the
        p-values are upper-tail.

    Raises
    ------
    MethodIncompatibility
        The approximation has no positive parameters for this ``lags`` and
        ``model_df`` (take more lags).

    Notes
    -----
    Under independence ``D`` behaves like ``sum_k w_k chi2_1`` with ``w_k =
    (m + 1 - k) / (m + 1)``; the gamma distribution matches its first two
    moments and the power in ``ND`` its third.

    ``NTS::PRnd`` (version 1.1.3) multiplies by ``1 / sqrt(shape)`` where
    the standardisation needs ``sqrt(shape)``: its statistic is ours
    divided by ``shape`` (3.9 for 10 lags), with standard deviation 0.26
    and not 1 under independence, so it almost never rejects. It also
    scales the autocorrelation, not its square, by ``(n + 2) / (n - k)``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> e = rng.standard_normal(500)
    >>> y = e[1:] + 0.4 * e[:-1]
    >>> bool(sp.prnd_test(y, lags=8).pvalue < 0.001)
    True

    References
    ----------
    [@pena2006log]
    """
    for nm, v, low in (("lags", lags, 1), ("model_df", model_df, 0)):
        if isinstance(v, bool) or int(v) != v or v < low:
            raise MethodIncompatibility(
                f"prnd_test: {nm}={v!r} must be an integer of at least {low}.",
                recovery_hint=f"Pass {nm} as a whole number.",
            )
    x, m, _ = _prepare(y, int(lags), "prnd_test")
    s = int(model_df)
    n = x.size
    if n < m + 2:
        raise DataInsufficient(
            f"prnd_test: {n} observations are too few for {m} lags.",
            recovery_hint="Use fewer lags.",
        )
    xc = x - x.mean()
    c0 = float(xc @ xc)
    if not c0 > 0:
        raise DataInsufficient("prnd_test: the series is constant.")
    r = np.array([1.0] + [float(xc[: n - k] @ xc[k:]) / c0 for k in range(1, m + 1)])
    if standardize:
        r[1:] *= np.sqrt((n + 2.0) / (n - np.arange(1, m + 1)))
    from scipy.linalg import toeplitz

    sign, logdet = np.linalg.slogdet(toeplitz(r))
    if sign <= 0:
        raise MethodIncompatibility(
            "prnd_test: the standardised autocorrelation matrix is not "
            "positive definite (the series is close to a unit root or short "
            "for this many lags).",
            recovery_hint="Use fewer lags or standardize=False.",
        )
    d_stat = float(-n / (m + 1.0) * logdet)
    # cumulants of sum_k w_k chi2_1, less the s terms lost to the ARMA fit
    k1 = m / 2.0 - s
    half_k2 = m * (2.0 * m + 1.0) / (6.0 * (m + 1.0)) - s
    eighth_k3 = m * m / (4.0 * (m + 1.0)) - s
    if min(k1, half_k2) <= 0:
        raise MethodIncompatibility(
            f"prnd_test: {m} lags are too few with {s} fitted ARMA terms.",
            recovery_hint="Use more lags.",
            diagnostics={"lags": m, "model_df": s},
        )
    shape = k1 * k1 / (2.0 * half_k2)
    rate = k1 / (2.0 * half_k2)
    power = 1.0 - 2.0 * k1 * eighth_k3 / (3.0 * half_k2**2)
    if not power > 0:
        raise MethodIncompatibility(
            f"prnd_test: the normal approximation is not defined for {m} lags "
            f"with {s} fitted ARMA terms.",
            recovery_hint="Use more lags.",
            diagnostics={"lags": m, "model_df": s},
        )
    centre = 1.0 + power * (power - 1.0) / (2.0 * shape)
    nd = float(((d_stat / k1) ** power - centre) * np.sqrt(shape) / power)
    return PortmanteauTestResult(
        test="Pena-Rodriguez portmanteau test",
        statistic=nd,
        pvalue=float(stats.norm.sf(nd)),
        determinant_statistic=d_stat,
        gamma_pvalue=float(stats.gamma.sf(d_stat, shape, scale=1.0 / rate)),
        shape=float(shape),
        rate=float(rate),
        lags=m,
        model_df=s,
        n_obs=n,
    )
