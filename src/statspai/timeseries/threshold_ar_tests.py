"""Tests of a linear autoregression against a threshold autoregression.

``method='lr'`` is the likelihood-ratio test with homoskedastic normal
errors and the large-sample p-value of Chan (1991); ``'arranged'`` is
the F test of Tsay (1989) on the predictive residuals of the arranged
autoregression, which needs no threshold. Both were checked against the
R packages TSA (``tlrt``) and NTS (``thr.test``), run as black boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import read_series
from ._nlts_common import check_choice, check_int, check_trim, lag_matrix
from ._tar_core import candidate_cuts, nested_rss

__all__ = ["tar_test", "TARTestResult"]


@dataclass
class TARTestResult(ResultProtocolMixin):
    """Outcome of :func:`tar_test`.

    Attributes
    ----------
    test : str
    method : str
        ``'lr'`` or ``'arranged'``.
    statistic, pvalue : float
    df : tuple of int or None
        Degrees of freedom of the F statistic (``'arranged'``).
    threshold : float or None
        Threshold at which the statistic is largest (``'lr'``).
    search : tuple of float or None
        Shares of the sample between which the threshold was searched.
    order, delay, n_obs : int
    boot_pvalue : float or None
        Bootstrap p-value when ``reps > 0``.

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([1.0, 0.5], [-1.0, 0.3], 0.0, n=200, seed=0)
    >>> res = sp.tar_test(y, order=1)
    >>> isinstance(res, sp.TARTestResult), bool(res.pvalue < 0.01)
    (True, True)
    """

    test: str
    method: str
    statistic: float
    pvalue: float
    df: Optional[Tuple[int, int]]
    threshold: Optional[float]
    search: Optional[Tuple[float, float]]
    order: int
    delay: int
    n_obs: int
    boot_pvalue: Optional[float] = None

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "chan1991percentage",
        "tsay1989testing",
    )

    def summary(self) -> str:
        """The test in a few lines."""
        lines = [
            f"{self.test} (AR order {self.order}, delay {self.delay}, "
            f"n = {self.n_obs})",
            "H0: the autoregression is linear",
        ]
        if self.df is not None:
            lines.append(
                f"F({self.df[0]}, {self.df[1]}) = {self.statistic:.4f}, "
                f"p = {self.pvalue:.4g}"
            )
        else:
            lines.append(
                f"LR = {self.statistic:.4f} at threshold {self.threshold:.6g}, "
                f"p = {self.pvalue:.4g}"
            )
        if self.boot_pvalue is not None:
            lines.append(f"bootstrap p = {self.boot_pvalue:.4g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _chan_pvalue(stat: float, order: int, lower: float, upper: float) -> float:
    """``1 - exp{-2 f(T) (T / k - 1) sum_i [t_i(upper) - t_i(lower)]}``
    with ``k = order + 1``, ``f`` the chi-squared density with ``k``
    degrees of freedom and ``t_i = log(m_i / (1 - m_i)) / 2``. The ``m_i``
    are the eigenvalues of ``E[x x' 1(z <= r)]`` for standardised normal
    regressors: ``order - 1`` of them equal ``Phi(r)``, the other two come
    from the block of the constant and ``z`` itself."""
    k = order + 1
    if stat <= k:
        return 1.0

    def half_logit(m: float) -> float:
        return 0.5 * float(np.log(m / (1.0 - m)))

    def total(q: float) -> float:
        r = float(stats.norm.ppf(q))
        dens = float(stats.norm.pdf(r))
        mid = q - 0.5 * r * dens
        half = 0.5 * dens * float(np.sqrt(r * r + 4.0))
        return (
            (order - 1) * half_logit(q)
            + half_logit(mid + half)
            + half_logit(mid - half)
        )

    rate = 2.0 * float(stats.chi2.pdf(stat, k)) * (stat / k - 1.0)
    return float(-np.expm1(-rate * (total(upper) - total(lower))))


def _lr(
    y: np.ndarray, order: int, delay: int, trim: Tuple[float, float]
) -> Dict[str, Any]:
    start = max(order, delay)
    n = y.size
    Y = y[start:]
    X = np.column_stack([np.ones(Y.size), lag_matrix(y, order, start)])
    z = y[start - delay : n - delay]
    o = np.argsort(z, kind="stable")
    k = X.shape[1]
    cuts = candidate_cuts(z[o], *trim, k + 1, k + 2)
    if cuts.size == 0:
        raise DataInsufficient(
            f"tar_test: {Y.size} observations leave no threshold to search.",
            recovery_hint="Lower the order or trim, or use a longer series.",
        )
    Xs, Ys = X[o], Y[o]
    low = nested_rss(Xs, Ys, cuts)[:, -1]
    high = nested_rss(Xs[::-1], Ys[::-1], Y.size - cuts)[:, -1]
    total = low + high
    i = int(np.argmin(total))
    b = _lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    rss0 = float(e @ e)
    return {
        "stat": Y.size * (rss0 - float(total[i])) / float(total[i]),
        "threshold": float(z[o][cuts[i] - 1]),
        "search": (cuts[0] / Y.size, cuts[-1] / Y.size),
        "n": int(Y.size),
        "coef": b,
        "resid": e,
    }


def _bootstrap(
    y: np.ndarray,
    fit: Dict[str, Any],
    order: int,
    delay: int,
    trim: Tuple[float, float],
    reps: int,
    seed: Optional[int],
) -> float:
    """Share of residual-bootstrap statistics, from the linear
    autoregression, at least as large as the observed one."""
    rng = np.random.default_rng(seed)
    e = fit["resid"] - fit["resid"].mean()
    b = fit["coef"]
    start = max(order, delay)
    n = y.size
    sim = np.empty((reps, n))
    sim[:, :start] = y[:start]
    shocks = rng.choice(e, size=(reps, n - start), replace=True)
    for t in range(start, n):
        val = b[0] + shocks[:, t - start]
        for j in range(1, order + 1):
            val = val + b[j] * sim[:, t - j]
        sim[:, t] = val
    if not np.all(np.isfinite(sim)) or np.abs(sim).max() > 1e8 * np.abs(y).max():
        raise MethodIncompatibility(
            "tar_test: the fitted linear autoregression is explosive; its "
            "bootstrap distribution does not exist.",
            recovery_hint="Difference the series, or use reps=0.",
        )
    hits = sum(_lr(row, order, delay, trim)["stat"] >= fit["stat"] for row in sim)
    return float(1 + hits) / (1 + reps)


def _arranged(
    y: np.ndarray, z: np.ndarray, order: int, delay: int, initial: int, constant: bool
) -> Dict[str, Any]:
    start = max(order, delay)
    n = y.size
    lags = lag_matrix(y, order, start)
    ones = np.ones((lags.shape[0], 1))
    zt = z[start - delay : n - delay]
    o = np.argsort(zt, kind="stable")
    X = (np.hstack([ones, lags]) if constant else lags)[o]
    Y = y[start:][o]
    W = np.hstack([ones, lags])[o][initial:]
    N, k, q = Y.size, X.shape[1], W.shape[1]
    df2 = N - initial - q
    if initial <= k or df2 < 1:
        raise DataInsufficient(
            f"tar_test: {N} observations do not allow a start of {initial} "
            f"and an F test with {q} numerator degrees of freedom.",
            recovery_hint="Change initial, lower the order or use a longer series.",
            diagnostics={"n_used": int(N), "initial": int(initial)},
        )
    A = X[:initial]
    cross = A.T @ A
    if np.linalg.cond(cross) > 1e14:
        raise MethodIncompatibility(
            "tar_test: the first arranged observations do not identify the "
            "autoregression.",
            recovery_hint="Raise initial.",
        )
    P = np.linalg.inv(cross)
    b = P @ (A.T @ Y[:initial])
    e = np.empty(N - initial)
    for i in range(initial, N):
        x = X[i]
        g = P @ x
        h = 1.0 + float(x @ g)
        u = float(Y[i] - x @ b)
        e[i - initial] = u / np.sqrt(h)
        b = b + g * (u / h)
        P = P - np.outer(g, g) / h
    coef = _lstsq(W, e, rcond=None)[0]
    v = e - W @ coef
    rss0, rss1 = float(e @ e), float(v @ v)
    f = ((rss0 - rss1) / q) / (rss1 / df2)
    return {"stat": f, "df": (q, df2), "n": N}


def tar_test(
    y: Any,
    order: int = 1,
    delay: int = 1,
    method: str = "lr",
    *,
    data: Optional[pd.DataFrame] = None,
    trim: Union[float, Tuple[float, float]] = 0.25,
    threshold_var: Any = None,
    initial: int = 40,
    constant: bool = True,
    reps: int = 0,
    seed: Optional[int] = None,
) -> TARTestResult:
    """Test a linear autoregression against a threshold autoregression.

    =============================================  =======================
    Call                                           R
    =============================================  =======================
    ``sp.tar_test(y, 5, 2)``                       ``TSA::tlrt(y, 5, 2)``
    ``sp.tar_test(y, 5, 2, method="arranged")``    ``NTS::thr.test(y, 5, 2)``
    =============================================  =======================

    Parameters
    ----------
    y : array-like, pandas.Series or str
        The series in time order, or a column name with ``data=``.
    order : int, default 1
        Order ``p`` of the autoregression, the same in both regimes.
    delay : int, default 1
        Delay ``d`` of the threshold variable ``y_{t-d}``.
    method : {'lr', 'arranged'}, default 'lr'
        ``'lr'``: ``n (RSS_0 - RSS_1) / RSS_1`` at the best threshold, with
        Chan's large-sample p-value. ``'arranged'``: sort the
        autoregression by ``y_{t-d}``, take its standardised one-step
        predictive residuals and test that the regressors do not explain
        them; an ordinary F test.
    data : pandas.DataFrame, optional
    trim : float or pair, default 0.25
        ``'lr'``: quantile range of the threshold search, ``(trim, 1 -
        trim)`` or the two quantiles. The p-value depends on it.
    threshold_var : array-like, optional
        ``'arranged'``: another series that orders the observations.
    initial : int, default 40
        ``'arranged'``: observations that start the recursion.
    constant : bool, default True
        ``'arranged'``: a constant in the recursive regression (the final
        regression always has one, as in NTS).
    reps : int, default 0
        ``'lr'``: also compute a residual-bootstrap p-value with this
        many samples from the fitted linear autoregression.
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    TARTestResult

    Raises
    ------
    MethodIncompatibility
        Unknown method or options that do not belong to it.
    DataInsufficient
        Too few observations for the order.

    Notes
    -----
    Chan's p-value is an approximation for the upper tail: it is meant for
    small p-values and is set to 1 when the statistic is below ``p + 1``.
    It is derived for normal errors and ``d <= p``.

    Examples
    --------
    >>> import statspai as sp
    >>> y = sp.tar_simulate([1.0, 0.5], [-1.0, 0.3], 0.0, n=300, seed=2)
    >>> bool(sp.tar_test(y, order=2).pvalue < 0.01)
    True
    >>> sp.tar_test(y, order=2, method="arranged").df
    (3, 255)

    References
    ----------
    [@chan1991percentage], [@tsay1989testing]
    """
    check_choice(method, "method", "tar_test", ("lr", "arranged"))
    order = check_int(order, "order", "tar_test", 1)
    delay = check_int(delay, "delay", "tar_test", 1)
    reps = check_int(reps, "reps", "tar_test")
    values, _, _ = read_series(y, data, fn="tar_test")
    if np.ptp(values) == 0:
        raise DataInsufficient(
            "tar_test: the series is constant.", recovery_hint="Check the column."
        )
    if method == "lr":
        if threshold_var is not None:
            raise MethodIncompatibility(
                "tar_test: the p-value of method='lr' holds for a threshold "
                "on a lag of y only.",
                recovery_hint="Use method='arranged', or sp.threshold.",
            )
        trim_ab = check_trim(trim, "tar_test")
        if trim_ab[0] <= 0.0 or trim_ab[1] >= 1.0:
            raise MethodIncompatibility(
                "tar_test: the search must leave out both ends of the sample; "
                "without trimming the statistic has no limit distribution.",
                recovery_hint="trim=0.25 is the usual choice.",
            )
        fit = _lr(values, order, delay, trim_ab)
        boot = None
        if reps:
            boot = _bootstrap(values, fit, order, delay, trim_ab, reps, seed)
        return TARTestResult(
            test="Likelihood-ratio test for threshold autoregression",
            method="lr",
            statistic=float(fit["stat"]),
            pvalue=_chan_pvalue(fit["stat"], order, *fit["search"]),
            df=None,
            threshold=fit["threshold"],
            search=fit["search"],
            order=order,
            delay=delay,
            n_obs=fit["n"],
            boot_pvalue=boot,
        )
    if reps:
        raise MethodIncompatibility(
            "tar_test: reps= belongs to method='lr'; the arranged "
            "autoregression has an F distribution.",
            recovery_hint="Drop reps=.",
        )
    z = values
    if threshold_var is not None:
        z = np.asarray(threshold_var, dtype=float).ravel()
        if z.size != values.size or not np.all(np.isfinite(z)):
            raise MethodIncompatibility(
                "tar_test: threshold_var must be as long as y and complete.",
                recovery_hint="Align the two series first.",
            )
    initial = check_int(initial, "initial", "tar_test", 1)
    fit = _arranged(values, z, order, delay, initial, bool(constant))
    return TARTestResult(
        test="Arranged-autoregression F test for threshold nonlinearity",
        method="arranged",
        statistic=float(fit["stat"]),
        pvalue=float(stats.f.sf(fit["stat"], *fit["df"])),
        df=(int(fit["df"][0]), int(fit["df"][1])),
        threshold=None,
        search=None,
        order=order,
        delay=delay,
        n_obs=int(fit["n"]),
    )
