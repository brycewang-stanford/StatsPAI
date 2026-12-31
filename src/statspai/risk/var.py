"""Value at risk and expected shortfall of a return series.

``sp.value_at_risk`` is the single entry point: the historical
(nonparametric) quantile with R's nine sample-quantile definitions, the
normal quantile, any distribution of :func:`sp.fit_distribution`, or a
generalised Pareto tail fitted beyond a threshold (:func:`sp.gpd_fit`).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Literal, Optional, get_args

import numpy as np

from .._deferred import stats
from .._dict_result import DictResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._common import as_returns, check_alpha, portfolio_returns

VaRMethod = Literal[
    "historical",
    "normal",
    "t",
    "std",
    "sstd",
    "ged",
    "sged",
    "gpd",
    "ghyp",
    "hyp",
    "nig",
    "vg",
    "gld",
    "gld_rs",
]
_METHODS = get_args(VaRMethod)
ESRule = Literal["strict", "order"]
_ES_RULES = ("strict", "order")

#: R's ``quantile(type=)`` definitions (Hyndman and Fan's numbering) as the
#: names numpy uses for the same rules.
R_QUANTILE_TYPES: Dict[int, str] = {
    1: "inverted_cdf",
    2: "averaged_inverted_cdf",
    3: "closest_observation",
    4: "interpolated_inverted_cdf",
    5: "hazen",
    6: "weibull",
    7: "linear",
    8: "median_unbiased",
    9: "normal_unbiased",
}


class RiskMeasureResult(DictResult):
    """Result of :func:`value_at_risk`: a ``dict`` with ``var``, ``es``,
    ``alpha``, ``tail``, ``method``, ``n`` and, for parametric methods,
    ``fit`` (the fitted distribution or tail).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> r = 0.01 * np.random.RandomState(1).standard_t(5, size=1000)
    >>> res = sp.value_at_risk(r, alpha=0.05)
    >>> isinstance(res, sp.RiskMeasureResult), bool(res.es < res.var)
    (True, True)
    """

    _title = "Value at risk and expected shortfall"


def sample_quantile(x: Any, probs: Any, type: int = 7) -> np.ndarray:
    """Sample quantiles under R's ``quantile(x, probs, type=)`` definitions.

    Parameters
    ----------
    x : array-like
        The sample; missing values raise.
    probs : float or array-like
        Probabilities in [0, 1].
    type : int, default 7
        Hyndman and Fan's definition, 1 to 9, numbered as in R
        (``7`` is R's and numpy's default, linear interpolation at
        ``1 + (n - 1) p``; ``2`` is Stata's ``_pctile`` / ``summarize,
        detail``; ``6`` is Stata's ``centile`` and ``_pctile, altdef``).

    Returns
    -------
    numpy.ndarray
        One quantile per probability (a 0-d array for a scalar ``probs``).

    Notes
    -----
    ``type=2`` averages the ``n p``-th and ``(n p + 1)``-th order
    statistics when ``n p`` is an integer and takes the
    ``ceil(n p)``-th otherwise. ``n p`` is formed in floating point, so a
    product that is an integer on paper can land just above it
    (``420 * 0.55 == 231.00000000000003``). StatsPAI treats ``n p`` as
    the integer ``k`` when ``|n p - k| <= 1e-12 * max(k, 1)``, which
    reproduces Stata's ``_pctile`` (``_pctile x, p(55)`` on ``1, ..., 420``
    gives 231.5). R's ``quantile(type = 2)`` tests ``n p > j`` without a
    tolerance and returns 232 in that case (R 4.5.2), so on such
    products the two differ and StatsPAI follows Stata; away from them
    ``type=2`` equals R. Types 1 and 3 are R's rules exactly (numpy's
    ``inverted_cdf`` / ``closest_observation``, no tolerance).

    .. versionchanged:: 1.50
       ``type=2`` applies the integer tolerance above (before, it took
       the upper order statistic whenever rounding pushed ``n p`` above
       an integer, as R does).

    Examples
    --------
    >>> import statspai as sp
    >>> float(sp.sample_quantile([1, 2, 3, 4], 0.5, type=7))
    2.5
    >>> float(sp.sample_quantile([1, 2, 3, 4], 0.25, type=1))
    1.0
    """
    if isinstance(type, bool) or type not in R_QUANTILE_TYPES:
        raise MethodIncompatibility(
            f"sample_quantile: type={type!r} is not one of R's quantile types 1-9.",
            recovery_hint="Use an integer 1-9 (7 is R's default).",
            diagnostics={"type": repr(type)},
        )
    data = as_returns(x, "sample_quantile")
    p = np.asarray(probs, dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise MethodIncompatibility(
            "sample_quantile: probs must lie in [0, 1].",
            recovery_hint="Pass probabilities, e.g. 0.05, not percentages.",
        )
    if type == 2:
        return averaged_inverted_cdf(data, p)
    rule: Any = R_QUANTILE_TYPES[type]
    return np.asarray(np.quantile(data, p, method=rule))


def averaged_inverted_cdf(data: Any, p: Any) -> np.ndarray:
    """Hyndman and Fan's type 2 (Stata's ``_pctile``) along the last axis.

    ``g = n p`` within a relative 1e-12 of an integer ``k`` counts as
    ``k``: the mean of the ``k``-th and ``(k + 1)``-th order statistics
    (the first / last one at ``k = 0`` / ``k = n``); otherwise the
    ``ceil(g)``-th order statistic. ``data`` is 1-D (result shaped like
    ``p``) or 2-D with a scalar ``p`` (one quantile per row).
    """
    s = np.sort(np.asarray(data, dtype=float), axis=-1)
    n = s.shape[-1]
    g = n * np.asarray(p, dtype=float)
    k = np.rint(g)
    on_integer = np.abs(g - k) <= 1e-12 * np.maximum(k, 1.0)
    j = np.where(on_integer, k, np.floor(g)).astype(int)
    lo = np.take(s, np.clip(j - 1, 0, n - 1), axis=-1)
    hi = np.take(s, np.clip(j, 0, n - 1), axis=-1)
    return np.asarray(np.where(on_integer, 0.5 * (lo + hi), hi))


def check_es_rule(es_rule: Any, function: str) -> str:
    """``es_rule`` is ``"strict"`` or ``"order"``."""
    if not isinstance(es_rule, str) or es_rule not in _ES_RULES:
        raise MethodIncompatibility(
            f"{function}: es_rule={es_rule!r} is not supported.",
            recovery_hint="Use es_rule='strict' (mean beyond the quantile) or "
            "'order' (mean of the ceil(n p) most extreme observations).",
            diagnostics={"es_rule": repr(es_rule)},
        )
    return es_rule


def n_tail_order(n: int, a: float) -> int:
    """``ceil(n p)`` with ``p = a`` (lower tail) or ``1 - a`` (upper tail).

    A relative fuzz of 1e-12 keeps products such as ``100 * 0.07`` (which
    rounds to ``7.000000000000001``) from counting one observation too many.
    """
    p = 1.0 - a if a > 0.5 else a
    return max(1, int(np.ceil(n * p * (1.0 - 1e-12))))


def historical_es(data: np.ndarray, q: float, a: float, es_rule: str) -> tuple:
    """Historical expected shortfall and the number of observations averaged.

    ``"strict"``: the mean of the observations strictly beyond ``q``;
    ``"order"``: the mean of the ``ceil(n p)`` most extreme observations.
    Raises when the strict rule finds no observation beyond ``q``.
    """
    upper = a > 0.5
    if es_rule == "order":
        k = n_tail_order(data.size, a)
        ordered = np.sort(data)
        tail = ordered[-k:] if upper else ordered[:k]
        return float(np.mean(tail)), int(k)
    beyond = data[data > q] if upper else data[data < q]
    if beyond.size == 0:
        raise DataInsufficient(
            f"value_at_risk: no observation lies strictly beyond the "
            f"alpha={a} sample quantile ({q:.6g}), so the historical "
            "expected shortfall is undefined.",
            recovery_hint="Use a less extreme alpha, a longer sample, "
            "es_rule='order', or a parametric method.",
            diagnostics={"n": int(data.size), "alpha": a},
        )
    return float(np.mean(beyond)), int(beyond.size)


def normal_var_es(m: float, s: float, a: float) -> tuple:
    """Normal VaR (the ``a`` quantile) and ES (the tail mean) for mean
    ``m`` and standard deviation ``s``; ``a > 0.5`` is the upper tail."""
    upper = a > 0.5
    tail_p = 1.0 - a if upper else a
    z = float(stats.norm.ppf(tail_p))
    shift = float(stats.norm.pdf(z)) / tail_p
    var = m + s * float(stats.norm.ppf(a))
    es = m + s * shift if upper else m - s * shift
    return float(var), float(es)


def value_at_risk(
    x: Any,
    alpha: float = 0.05,
    method: VaRMethod = "historical",
    *,
    type: int = 7,
    ddof: int = 1,
    threshold: Optional[float] = None,
    es_rule: ESRule = "strict",
    zero_mean: bool = False,
    portfolio_weights: Optional[Any] = None,
    extrapolate: bool = False,
) -> RiskMeasureResult:
    """Value at risk and expected shortfall of a return (or loss) series.

    Parameters
    ----------
    x : array-like
        Returns (or losses). Missing values raise. With
        ``portfolio_weights``, a DataFrame (or 2-D array) with one column
        of returns per asset.
    alpha : float, default 0.05
        Probability of the quantile, in (0, 1) and not 0.5. Below 0.5 the
        lower tail of a return series (VaR is the ``alpha`` quantile, ES
        the mean below it); above 0.5 the upper tail of a loss series
        (``0.99``: the 99% quantile and the mean above it), as in Tsay's
        ``RMeasure`` and evir's ``riskmeasures``.
    method : str, default "historical"
        ``"historical"``: the sample quantile (``type=``) and the mean of
        the observations strictly beyond it. ``"normal"``: ``mean + sd *
        z_alpha`` with the sample standard deviation (``ddof=``) and the
        normal tail mean. ``"t"`` ... ``"sged"``: the quantile and tail
        mean of the distribution fitted by :func:`fit_distribution`.
        ``"ghyp"``, ``"hyp"``, ``"nig"``, ``"vg"``, ``"gld"`` and
        ``"gld_rs"``: likewise, for the generalised hyperbolic family and the
        generalised lambda distribution. ``"gpd"``: a generalised Pareto
        distribution fitted to the observations beyond ``threshold``
        (:func:`gpd_fit`).
    type : int, default 7
        Sample-quantile definition of ``method="historical"``, numbered as
        R's ``quantile(type=)`` (see :func:`sample_quantile`).
    ddof : int, default 1
        Divisor ``n - ddof`` of the standard deviation of
        ``method="normal"`` (1: R ``sd``, Stata ``summarize``; 0: the ML
        estimate).
    threshold : float, optional
        Required with ``method="gpd"``, on the scale of ``x``: for
        ``alpha < 0.5`` the observations below it form the tail (e.g.
        ``-0.025`` for daily returns), for ``alpha > 0.5`` those above it.
    es_rule : {"strict", "order"}, default "strict"
        Historical expected shortfall. ``"strict"``: the mean of the
        observations strictly beyond the VaR. ``"order"``: the mean of the
        ``ceil(n p)`` most extreme observations (``p = alpha`` in the lower
        tail, ``1 - alpha`` in the upper), Danielsson's
        ``-mean(ys[1:ceiling(n*p)])`` (Financial Risk Forecasting, Listing
        5.7); with ``type=1`` the VaR is the last of these observations.
        Only for ``method="historical"``.

        .. versionadded:: 1.48
    zero_mean : bool, default False
        ``method="normal"`` with mean zero: ``VaR = sd * z_alpha`` and
        ``ES = -sd * phi(z_alpha) / alpha`` (Danielsson, Listings 5.9 and
        5.15); ``sd`` is still the sample standard deviation about the
        sample mean. Only for ``method="normal"``.

        .. versionadded:: 1.48
    portfolio_weights : array-like, optional
        One weight per column of ``x``: the risk measures of the portfolio
        return ``x @ portfolio_weights``. For ``method="normal"`` its
        standard deviation is ``sqrt(w' S w)`` with ``S`` the sample
        covariance matrix (Danielsson, Listings 5.5 and 5.11).

        .. versionadded:: 1.48
    extrapolate : bool, default False
        Only for ``method="gpd"``: allow an ``alpha`` that lies inside the
        threshold (less extreme than the share of observations beyond it) by
        continuing the tail formula, with a warning. By default this raises.

    Returns
    -------
    RiskMeasureResult
        ``var`` and ``es`` on the scale of ``x`` (multiply by
        ``-position`` for the loss on a long position, as Ruppert and
        Matteson's ``-20000 * q``), ``alpha``, ``tail`` (``"lower"`` /
        ``"upper"``), ``method``, ``n``, and ``fit`` for the parametric
        methods.

    Notes
    -----
    The historical expected shortfall is ``mean(x[x < q])`` for the lower
    tail (``mean(x[x > q])`` for the upper), the rule of Ruppert and
    Matteson's ``risk.R`` and of Tsay's empirical ES; it raises when no
    observation lies strictly beyond the quantile.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = 0.01 * np.random.RandomState(1).standard_t(5, size=1000)
    >>> res = sp.value_at_risk(r, alpha=0.05)
    >>> bool(np.isclose(res.var, np.quantile(r, 0.05)))
    True
    >>> res.es < res.var
    True
    """
    a = check_alpha(alpha, "value_at_risk", tail=True)
    if not isinstance(method, str) or method not in _METHODS:
        raise MethodIncompatibility(
            f"value_at_risk: method={method!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(repr(m) for m in _METHODS) + ".",
            diagnostics={"method": repr(method)},
        )
    check_es_rule(es_rule, "value_at_risk")
    if es_rule != "strict" and method != "historical":
        raise MethodIncompatibility(
            f"value_at_risk: es_rule={es_rule!r} applies to "
            "method='historical' only.",
            recovery_hint="Drop es_rule= or use method='historical'.",
        )
    if zero_mean and method != "normal":
        raise MethodIncompatibility(
            "value_at_risk: zero_mean=True applies to method='normal' only.",
            recovery_hint="Drop zero_mean= or use method='normal'.",
        )
    if extrapolate and method != "gpd":
        raise MethodIncompatibility(
            "value_at_risk: extrapolate=True applies to method='gpd' only.",
            recovery_hint="Drop extrapolate= or use method='gpd'.",
        )
    data = as_returns(
        portfolio_returns(x, portfolio_weights, "value_at_risk"), "value_at_risk"
    )
    upper = a > 0.5
    out: Dict[str, Any] = {}
    if method == "historical":
        q = float(sample_quantile(data, a, type=type))
        es, n_tail = historical_es(data, q, a, es_rule)
        var = q
        out["n_tail"] = n_tail
        out["type"] = int(type)
        out["es_rule"] = es_rule
    elif method == "normal":
        if data.size <= ddof:
            raise DataInsufficient(
                f"value_at_risk: {data.size} observation(s) leave no degrees "
                f"of freedom for ddof={ddof}.",
                recovery_hint="Provide more observations.",
            )
        m = 0.0 if zero_mean else float(np.mean(data))
        s = float(np.std(data, ddof=ddof))
        var, es = normal_var_es(m, s, a)
        out["mean"], out["sd"] = m, s
    elif method == "gpd":
        if threshold is None:
            raise MethodIncompatibility(
                "value_at_risk: method='gpd' needs threshold= (on the scale of x).",
                recovery_hint="E.g. threshold=-0.025 for the lower tail of "
                "daily returns, or a high sample quantile of a loss series.",
            )
        from .evt import gpd_fit

        gpd = gpd_fit(data, threshold=threshold, tail="upper" if upper else "lower")
        p_loss = a if upper else 1.0 - a
        var = gpd.value_at_risk(p_loss, extrapolate=extrapolate)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AssumptionWarning)  # given above
            es = gpd.expected_shortfall(p_loss, extrapolate=extrapolate)
        out["fit"] = gpd
    else:
        from .fit import fit_distribution

        fit = fit_distribution(data, dist=method)
        var = fit.value_at_risk(a)
        es = fit.expected_shortfall(a)
        out["fit"] = fit
    return RiskMeasureResult(
        var=float(var),
        es=float(es),
        alpha=a,
        tail="upper" if upper else "lower",
        method=method,
        n=int(data.size),
        **out,
    )
