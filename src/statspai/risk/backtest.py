"""Rolling VaR forecasts and VaR / ES backtests.

``sp.rolling_var`` produces one-step-ahead value-at-risk and expected
shortfall forecasts from a moving estimation window (historical
simulation, the moving-window normal) or the RiskMetrics EWMA variance.
``sp.var_backtest`` evaluates a series of VaR forecasts against the
realised returns: the violation ratio, Kupiec's unconditional-coverage
LR test, Christoffersen's independence and conditional-coverage LR tests
(the statistics of rugarch ``VaRTest``) and, given ES forecasts, the
normalised ES of Danielsson's *Financial Risk Forecasting*, Listing 8.17.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Union

import numpy as np
import pandas as pd
from scipy.special import xlogy

from .._deferred import stats
from .._dict_result import DictResult
from .._input_validation import require_choice
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._common import as_returns, check_alpha, portfolio_returns
from .var import (
    R_QUANTILE_TYPES,
    ESRule,
    averaged_inverted_cdf,
    check_es_rule,
    n_tail_order,
    normal_var_es,
)

RollingMethod = Literal["historical", "normal", "ewma", "fit"]
_ROLLING = ("historical", "normal", "ewma", "fit")
VaRScale = Literal["return", "loss"]


class RollingVaRResult(DictResult):
    """Result of :func:`rolling_var`.

    A ``dict`` with ``forecasts`` (a DataFrame, one row per forecast
    period ``t = window + 1, ..., n`` with the realised ``return``, the
    forecasts ``var`` and ``es`` made with data up to ``t - 1``, and
    ``sigma`` for the normal and EWMA methods), ``var`` / ``es`` /
    ``sigma`` (the forecast for period ``n + 1``, from the last window),
    ``alpha``, ``tail``, ``method``, ``window``, ``n`` and, for EWMA,
    ``lam``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = 0.01 * np.random.RandomState(1).standard_t(5, size=600)
    >>> res = sp.rolling_var(r, window=250, alpha=0.01, method="ewma")
    >>> res.forecasts.shape
    (350, 4)
    >>> bool(res.var < 0)
    True
    """

    _title = "Rolling value-at-risk forecasts"

    def summary(self) -> str:
        """Settings, the next-period forecast and the last five rows."""
        lines = [self._title, "=" * 50]
        for key in ("method", "alpha", "tail", "window", "lam", "n"):
            if key in self:
                lines.append(f"{key:<24} {self[key]}")
        lines.append(f"{'n_forecasts':<24} {len(self['forecasts'])}")
        for key in ("var", "es", "sigma"):
            if key in self and self[key] is not None:
                lines.append(f"{'next ' + key:<24} {float(self[key]):.6g}")
        lines += ["", "last forecasts:", self["forecasts"].tail(5).to_string()]
        return "\n".join(lines)


class VaRBacktestResult(DictResult):
    """Result of :func:`var_backtest`.

    A ``dict`` with the counts (``n``, ``n_violations``,
    ``expected_violations``, ``violation_ratio``), the transition counts
    ``n00``, ``n01``, ``n10``, ``n11``, the LR statistics and p-values
    ``lr_uc`` / ``p_uc`` (Kupiec, chi2(1)), ``lr_ind`` / ``p_ind``
    (Christoffersen independence, chi2(1)) and ``lr_cc`` / ``p_cc``
    (conditional coverage ``lr_uc + lr_ind``, chi2(2)), the boolean
    ``violations`` array and, with ES forecasts, ``nes`` and ``n_es``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = np.random.RandomState(0).standard_normal(1000)
    >>> bt = sp.var_backtest(r, -2.326348, alpha=0.01)
    >>> int(bt.n_violations), round(float(bt.violation_ratio), 1)
    (11, 1.1)
    """

    _title = "Value-at-risk backtest"


def _as_forecast(v: Any, n: int, name: str, function: str) -> np.ndarray:
    """A scalar or a length-``n`` series of finite forecasts."""
    arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.size == 1:
        arr = np.full(n, float(arr[0]))
    if arr.size != n:
        raise MethodIncompatibility(
            f"{function}: {name} has {arr.size} value(s) but the returns have {n}.",
            recovery_hint=f"Pass one {name} forecast per return (or a single number).",
            diagnostics={"n": n, f"n_{name}": int(arr.size)},
        )
    bad = ~np.isfinite(arr)
    if bad.any():
        raise DataInsufficient(
            f"{function}: {int(bad.sum())} missing or infinite {name} forecast(s).",
            recovery_hint="Drop the periods without a forecast from both series.",
            diagnostics={"n_bad": int(bad.sum())},
        )
    return arr


def var_backtest(
    x: Any,
    var: Any,
    alpha: float = 0.05,
    *,
    es: Optional[Any] = None,
    var_scale: VaRScale = "return",
) -> VaRBacktestResult:
    """Backtest value-at-risk (and expected-shortfall) forecasts.

    Parameters
    ----------
    x : array-like
        Realised returns (or losses), one per forecast period. Missing
        values raise.
    var : float or array-like
        The VaR forecast of each period (a single number is used for every
        period). On the scale of ``x`` by default, as
        :func:`value_at_risk` and :func:`rolling_var` report it.
    alpha : float, default 0.05
        Probability of the VaR quantile, as in :func:`value_at_risk`:
        below 0.5 the lower tail of a return series (a violation is
        ``x < var``), above 0.5 the upper tail of a loss series (a
        violation is ``x > var``). The coverage tests use the tail
        probability ``p = alpha`` (lower) or ``1 - alpha`` (upper).
    es : float or array-like, optional
        Expected-shortfall forecasts, on the same scale as ``var``. Adds
        the normalised ES ``nes = mean(x / es)`` over the violations,
        which is 1 when the ES is right (Danielsson, *Financial Risk
        Forecasting*, Listing 8.17).
    var_scale : {"return", "loss"}, default "return"
        ``"loss"``: ``var`` and ``es`` are positive losses on a long
        position (Danielsson's convention, ``VaR = -quantile``), so a
        violation is ``x < -var``. Lower tail (``alpha < 0.5``) only.

    Returns
    -------
    VaRBacktestResult
        See the class. ``violation_ratio`` is ``n_violations / (p n)``;
        ``lr_uc = -2 log[(1-p)^(n-N) p^N / ((1-N/n)^(n-N) (N/n)^N)]``;
        ``lr_ind`` compares the first-order Markov chain of the violation
        indicator with independence on the ``n - 1`` transitions;
        ``lr_cc = lr_uc + lr_ind``.

    Notes
    -----
    The statistics are those of rugarch ``VaRTest`` (Kupiec and
    Christoffersen) and of Danielsson's ``bern_test`` / ``ind_test``
    (Listings 8.9 and 8.11). Empty cells contribute ``0 log 0 = 0``, so a
    sample without consecutive violations (``n11 = 0``) or without any
    violation gives a finite statistic where the book's code returns NaN.
    A period with ``x`` exactly equal to its VaR is not a violation (the
    book's ES backtest counts ``x <= -VaR``; with continuous returns the
    two agree).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = 0.01 * np.random.RandomState(1).standard_t(5, size=1500)
    >>> fc = sp.rolling_var(r, window=500, alpha=0.01, method="normal").forecasts
    >>> bt = sp.var_backtest(fc["return"], fc["var"], alpha=0.01, es=fc["es"])
    >>> int(bt.n), bool(0 <= bt.p_uc <= 1)
    (1000, True)
    """
    a = check_alpha(alpha, "var_backtest", tail=True)
    if var_scale not in ("return", "loss"):
        raise MethodIncompatibility(
            f"var_backtest: var_scale={var_scale!r} is not supported.",
            recovery_hint="Use var_scale='return' or 'loss'.",
        )
    if var_scale == "loss" and a > 0.5:
        raise MethodIncompatibility(
            "var_backtest: var_scale='loss' states the VaR of a long position "
            "as a positive loss and needs the lower tail (alpha < 0.5).",
            recovery_hint="For a loss series pass alpha > 0.5 with "
            "var_scale='return'.",
        )
    y = as_returns(x, "var_backtest")
    n = y.size
    v = _as_forecast(var, n, "var", "var_backtest")
    e = None if es is None else _as_forecast(es, n, "es", "var_backtest")
    if var_scale == "loss":
        v = -v
        e = None if e is None else -e
    upper = a > 0.5
    p = 1.0 - a if upper else a
    hit = y > v if upper else y < v
    n_viol = int(hit.sum())

    # Kupiec unconditional coverage
    ph = n_viol / n
    ll0 = xlogy(n - n_viol, 1.0 - p) + xlogy(n_viol, p)
    ll1 = xlogy(n - n_viol, 1.0 - ph) + xlogy(n_viol, ph)
    lr_uc = max(-2.0 * (ll0 - ll1), 0.0)

    # Christoffersen independence on the n - 1 transitions
    prev, curr = hit[:-1], hit[1:]
    n00 = int(np.sum(~prev & ~curr))
    n01 = int(np.sum(~prev & curr))
    n10 = int(np.sum(prev & ~curr))
    n11 = int(np.sum(prev & curr))
    m = n00 + n01 + n10 + n11
    if m == 0:
        raise DataInsufficient(
            "var_backtest: the independence test needs at least two periods.",
            recovery_hint="Backtest a longer series.",
            diagnostics={"n": n},
        )
    p01 = n01 / (n00 + n01) if n00 + n01 > 0 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    pi = (n01 + n11) / m
    l_null = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    l_alt = (
        xlogy(n00, 1.0 - p01)
        + xlogy(n01, p01)
        + xlogy(n10, 1.0 - p11)
        + xlogy(n11, p11)
    )
    lr_ind = max(-2.0 * (l_null - l_alt), 0.0)
    lr_cc = lr_uc + lr_ind

    out: Dict[str, Any] = {
        "n": int(n),
        "alpha": a,
        "tail": "upper" if upper else "lower",
        "n_violations": n_viol,
        "expected_violations": float(p * n),
        "violation_ratio": float(n_viol / (p * n)),
        "lr_uc": float(lr_uc),
        "p_uc": float(stats.chi2.sf(lr_uc, 1)),
        "lr_ind": float(lr_ind),
        "p_ind": float(stats.chi2.sf(lr_ind, 1)),
        "lr_cc": float(lr_cc),
        "p_cc": float(stats.chi2.sf(lr_cc, 2)),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "var_scale": var_scale,
    }
    if e is not None:
        if n_viol == 0:
            raise DataInsufficient(
                "var_backtest: no VaR violation, so the normalised ES is " "undefined.",
                recovery_hint="Drop es= or backtest a longer series.",
            )
        if np.any(e[hit] == 0):
            raise DataInsufficient(
                "var_backtest: an ES forecast of exactly zero in a violation "
                "period; the normalised ES divides by it.",
                recovery_hint="Check the ES forecasts.",
            )
        out["nes"] = float(np.mean(y[hit] / e[hit]))
        out["n_es"] = n_viol
    out["violations"] = hit
    return VaRBacktestResult(**out)


def _ewma_variance(
    y: np.ndarray, lam: float, init: Union[str, float], window: int
) -> np.ndarray:
    """``s2[t] = lam s2[t-1] + (1 - lam) y[t-1]^2`` for ``t = 1, ..., n``
    (0-based, ``s2[n]`` the out-of-sample forecast) from ``s2[0] = init``."""
    if isinstance(init, str):
        if init == "full":
            s0 = float(np.var(y, ddof=1))
        elif init == "window":
            s0 = float(np.var(y[:window], ddof=1))
        else:
            raise MethodIncompatibility(
                f"rolling_var: init={init!r} is not supported.",
                recovery_hint="Use init='window', 'full' or a positive number.",
            )
    else:
        s0 = float(init)
        if not (np.isfinite(s0) and s0 > 0):
            raise MethodIncompatibility(
                f"rolling_var: init={init!r} must be a positive variance.",
                recovery_hint="Use init='window', 'full' or a positive number.",
            )
    n = y.size
    s2 = np.empty(n + 1)
    s2[0] = s0
    c = 1.0 - lam
    for t in range(1, n + 1):
        s2[t] = lam * s2[t - 1] + c * y[t - 1] * y[t - 1]
    return s2


def _rolling_fit(
    y: np.ndarray,
    window: int,
    a: float,
    dist: str,
    method: str,
    every: int,
    var: np.ndarray,
    es: np.ndarray,
) -> int:
    """Fill ``var`` and ``es`` from fits to the windows; returns how many fits
    had no interior maximum (reported once)."""
    import warnings

    from ..exceptions import ConvergenceWarning
    from .fit import fit_distribution

    n_bad = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for i in range(0, var.size, every):
            fit = fit_distribution(
                y[i : i + window], dist, method=method  # type: ignore[arg-type]
            )
            n_bad += not fit["converged"]
            var[i : i + every] = fit.value_at_risk(a)
            es[i : i + every] = fit.expected_shortfall(a)
    if n_bad:
        warnings.warn(
            f"rolling_var: {n_bad} of {len(range(0, var.size, every))} fits of "
            f"dist={dist!r} have no interior maximum of the likelihood.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return n_bad


def rolling_var(
    x: Any,
    window: int,
    alpha: float = 0.05,
    method: RollingMethod = "historical",
    *,
    lam: float = 0.94,
    init: Union[str, float] = "window",
    type: int = 7,
    es_rule: ESRule = "strict",
    zero_mean: bool = False,
    ddof: int = 1,
    portfolio_weights: Optional[Any] = None,
    dist: str = "t",
    fit_method: Literal["ml", "lmom"] = "ml",
    refit_every: int = 1,
) -> RollingVaRResult:
    """One-step-ahead VaR and ES forecasts from a moving window or EWMA.

    The forecast for period ``t`` uses the returns up to ``t - 1`` only:
    the ``window`` returns ``t - window, ..., t - 1`` (historical and
    normal), or the EWMA variance updated with ``x[t-1]``.

    Parameters
    ----------
    x : array-like
        Returns (or losses). Missing values raise. With
        ``portfolio_weights``, one column per asset.
    window : int
        Length of the estimation window; forecasts start at period
        ``window + 1``. For ``method="ewma"`` it only sets the first
        forecast period (and the starting variance with
        ``init="window"``).
    alpha : float, default 0.05
        Probability of the VaR quantile, as in :func:`value_at_risk`
        (below 0.5 the lower tail of returns, above 0.5 the upper tail of
        losses).
    method : {"historical", "normal", "ewma", "fit"}, default "historical"
        ``"historical"``: :func:`value_at_risk` with ``method="historical"``
        on each window (``type=``, ``es_rule=``). ``"normal"``: the
        moving-window normal (``mean + sd z``, ``zero_mean=``, ``ddof=``).
        ``"ewma"``: RiskMetrics, mean zero and variance
        ``s2_t = lam s2_{t-1} + (1 - lam) x_{t-1}^2``. ``"fit"``: the
        quantile and tail mean of the distribution ``dist`` fitted to each
        window by :func:`fit_distribution`.
    lam : float, default 0.94
        EWMA decay, in (0, 1).
    init : {"window", "full"} or float, default "window"
        Starting EWMA variance ``s2_1`` (for period 1): the sample variance
        of the first ``window`` returns (no data after the first forecast
        is used), of the whole series (``"full"``, Danielsson's Listings
        5.21 and 8.3), or a number.
    type : int, default 7
        Sample-quantile definition of the historical VaR (R's
        ``quantile(type=)``; ``1`` is Danielsson's ``ys[ceiling(n p)]``).
    es_rule : {"strict", "order"}, default "strict"
        Historical ES, as in :func:`value_at_risk`.
    zero_mean : bool, default False
        Moving-window normal with mean zero (Danielsson's Listing 8.5).
    ddof : int, default 1
        Divisor ``window - ddof`` of the moving-window standard deviation.
    portfolio_weights : array-like, optional
        One weight per column of ``x``: forecasts for the portfolio return
        ``x @ w``. The EWMA portfolio variance ``w' S_t w`` of the
        covariance recursion ``S_t = lam S_{t-1} + (1 - lam) x_{t-1}
        x_{t-1}'`` equals the EWMA variance of ``x @ w`` started at
        ``w' S_1 w``, so the two are computed the same way.
    dist : str, default "t"
        Distribution of ``method="fit"``: any name of
        :func:`fit_distribution`.
    fit_method : {"ml", "lmom"}, default "ml"
        Estimator of ``method="fit"``; ``"lmom"`` (L-moments, for ``"gld"``)
        is much faster.
    refit_every : int, default 1
        With ``method="fit"``, estimate the parameters every this many
        periods and keep them in between.

    Returns
    -------
    RollingVaRResult
        ``forecasts``: a DataFrame indexed as ``x`` (periods ``window + 1``
        to ``n``) with ``return``, ``var``, ``es`` and, for ``"normal"``
        and ``"ewma"``, ``sigma``; ``var``, ``es``, ``sigma``: the forecast
        for period ``n + 1``. Pass ``forecasts["return"]`` and
        ``forecasts["var"]`` to :func:`var_backtest`.

    Notes
    -----
    Danielsson (*Financial Risk Forecasting*, Listing 8.5) is
    ``method="ewma", init="full"``, ``method="normal", zero_mean=True`` and
    ``method="historical", type=1`` with ``window=1000`` (his ES of
    Listing 8.15 adds ``es_rule="order"``). His Listings 5.21 and 5.23 (the
    EWMA VaR of one asset and of a portfolio) are the last row of
    ``forecasts`` with ``window=1, init="full"``: the variance for the last
    observed day, not for the next one.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = 0.01 * np.random.RandomState(1).standard_t(5, size=600)
    >>> res = sp.rolling_var(r, window=250, alpha=0.01, method="historical", type=1)
    >>> list(res.forecasts.columns)
    ['return', 'var', 'es']
    >>> bool(np.isclose(res.var, np.sort(r[-250:])[2]))
    True
    """
    if isinstance(init, str):  # a number is the starting variance itself
        require_choice(
            init, ("window", "full"), argument="init", function="rolling_var"
        )
    require_choice(
        fit_method, ("ml", "lmom"), argument="fit_method", function="rolling_var"
    )
    a = check_alpha(alpha, "rolling_var", tail=True)
    if not isinstance(method, str) or method not in _ROLLING:
        raise MethodIncompatibility(
            f"rolling_var: method={method!r} is not supported.",
            recovery_hint="Use 'historical', 'normal', 'ewma' or 'fit'.",
            diagnostics={"method": repr(method)},
        )
    check_es_rule(es_rule, "rolling_var")
    if es_rule != "strict" and method != "historical":
        raise MethodIncompatibility(
            f"rolling_var: es_rule={es_rule!r} applies to method='historical' only.",
            recovery_hint="Drop es_rule= or use method='historical'.",
        )
    if zero_mean and method != "normal":
        raise MethodIncompatibility(
            "rolling_var: zero_mean=True applies to method='normal' only "
            "(the EWMA method always has mean zero).",
            recovery_hint="Drop zero_mean= or use method='normal'.",
        )
    if isinstance(type, bool) or type not in R_QUANTILE_TYPES:
        raise MethodIncompatibility(
            f"rolling_var: type={type!r} is not one of R's quantile types 1-9.",
            recovery_hint="Use an integer 1-9 (7 is R's default).",
        )
    if not (np.isfinite(lam) and 0.0 < float(lam) < 1.0):
        raise MethodIncompatibility(
            f"rolling_var: lam={lam!r} must lie in (0, 1).",
            recovery_hint="RiskMetrics uses lam=0.94 for daily data.",
        )
    src = portfolio_returns(x, portfolio_weights, "rolling_var")
    index = src.index if isinstance(src, (pd.Series, pd.DataFrame)) else None
    y = as_returns(src, "rolling_var")
    n = y.size
    if isinstance(window, (bool, np.bool_)) or not isinstance(
        window, (int, np.integer)
    ):
        raise MethodIncompatibility(
            f"rolling_var: window={window!r} must be an integer.",
            recovery_hint="E.g. window=250 (one year of daily returns).",
        )
    window = int(window)
    min_window = {"historical": 1, "normal": ddof + 1, "ewma": 1, "fit": 8}[method]
    if int(refit_every) != refit_every or refit_every < 1:
        raise MethodIncompatibility(
            f"rolling_var: refit_every={refit_every!r} must be a positive integer.",
            recovery_hint="1 fits every window; 20 about once a trading month.",
        )
    if method == "ewma" and init == "window":
        min_window = 2
    if window < min_window or window >= n:
        raise DataInsufficient(
            f"rolling_var: window={window} must be at least {min_window} and "
            f"less than the {n} observations.",
            recovery_hint="Use a shorter window or a longer series.",
            diagnostics={"n": n, "window": window},
        )

    upper = a > 0.5
    # windows ending at t - 1 for the forecast periods t = window+1 .. n+1
    k = n - window + 1
    var = np.empty(k)
    es = np.empty(k)
    sigma: Optional[np.ndarray] = None
    if method == "ewma":
        s2 = _ewma_variance(y, float(lam), init, window)[window:]
        sigma = np.sqrt(s2)
        for i in range(k):
            var[i], es[i] = normal_var_es(0.0, float(sigma[i]), a)
    elif method == "fit":
        n_bad = _rolling_fit(y, window, a, dist, fit_method, int(refit_every), var, es)
    else:
        from numpy.lib.stride_tricks import sliding_window_view

        wins = sliding_window_view(y, window)  # row i = y[i : i + window]
        if method == "normal":
            sd = np.std(wins, axis=1, ddof=ddof)
            mu = np.zeros(k) if zero_mean else np.mean(wins, axis=1)
            sigma = sd
            for i in range(k):
                var[i], es[i] = normal_var_es(float(mu[i]), float(sd[i]), a)
        else:
            rule: Any = R_QUANTILE_TYPES[type]
            m_tail = n_tail_order(window, a)
            step = max(1, 4_000_000 // window)
            for start in range(0, k, step):
                block = np.sort(wins[start : start + step], axis=1)
                q = (
                    averaged_inverted_cdf(block, a)
                    if type == 2
                    else np.quantile(block, a, axis=1, method=rule)
                )
                var[start : start + step] = q
                if es_rule == "order":
                    tail = block[:, -m_tail:] if upper else block[:, :m_tail]
                    es[start : start + step] = tail.mean(axis=1)
                    continue
                beyond = block > q[:, None] if upper else block < q[:, None]
                cnt = beyond.sum(axis=1)
                if np.any(cnt == 0):
                    first = start + int(np.argmax(cnt == 0))
                    raise DataInsufficient(
                        f"rolling_var: the window ending at observation "
                        f"{first + window} has no observation strictly beyond "
                        f"its alpha={a} quantile, so the historical ES is "
                        "undefined.",
                        recovery_hint="Use a longer window, a less extreme "
                        "alpha, or es_rule='order'.",
                        diagnostics={"window": window, "alpha": a},
                    )
                es[start : start + step] = (block * beyond).sum(axis=1) / cnt

    rows = slice(window, n)
    frame = pd.DataFrame(
        {"return": y[rows], "var": var[:-1], "es": es[:-1]},
        index=None if index is None else index[rows],
    )
    if index is None:
        frame.index = pd.RangeIndex(window, n)
    if sigma is not None:
        frame["sigma"] = sigma[:-1]
    out: Dict[str, Any] = {
        "forecasts": frame,
        "var": float(var[-1]),
        "es": float(es[-1]),
        "sigma": None if sigma is None else float(sigma[-1]),
        "alpha": a,
        "tail": "upper" if upper else "lower",
        "method": method,
        "window": window,
        "n": int(n),
    }
    if method == "ewma":
        out["lam"] = float(lam)
    if method == "fit":
        out.update(dist=dist, refit_every=int(refit_every), n_not_converged=n_bad)
    return RollingVaRResult(**out)
