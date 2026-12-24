"""Risk of a portfolio and its split across the assets."""

from __future__ import annotations

import warnings
from typing import Any, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from ._inputs import as_vector, read_assets
from ._scenario_lp import tail_average

RiskMeasure = Literal["sd", "var", "es"]
RiskMethod = Literal["normal", "modified", "historical"]
TailRule = Literal["fractional", "strict"]


def check_tail_options(fn: str, es_rule: str, type: Any) -> None:
    """Refuse an unknown tail rule or quantile definition."""
    if es_rule not in ("fractional", "strict"):
        raise MethodIncompatibility(
            f"{fn}: es_rule={es_rule!r} is not supported.",
            recovery_hint="Use 'fractional' (the worst alpha * T periods) or "
            "'strict' (the periods beyond the sample quantile).",
        )
    if isinstance(type, bool) or type not in range(1, 10):
        raise MethodIncompatibility(
            f"{fn}: type={type!r} is not a quantile definition.",
            recovery_hint="Use an integer from 1 to 9, as in sp.sample_quantile.",
        )


def beyond_quantile(returns: np.ndarray, alpha: float, type: int, fn: str) -> Any:
    """Which periods have a return strictly below the ``alpha`` sample
    quantile (Hyndman and Fan's definition ``type``)."""
    from ..risk.var import sample_quantile

    tail = returns < float(sample_quantile(returns, alpha, type=type))
    if not tail.any():
        raise DataInsufficient(
            f"{fn}: no period lies strictly beyond the {alpha:g} quantile, so "
            "es_rule='strict' has nothing to average.",
            recovery_hint="Use es_rule='fractional', a larger alpha, or more periods.",
        )
    return tail


def concentration(weights: np.ndarray, cov: np.ndarray) -> Tuple[float, float, float]:
    """Diversification ratio, concentration ratio and volatility-weighted
    average correlation (Choueifaty and Coignard 2008)."""
    sd = np.sqrt(np.diag(cov))
    ws = weights * sd
    var = float(weights @ cov @ weights)
    if not var > 0:
        return float("nan"), float("nan"), float("nan")
    dr = float(ws.sum() / np.sqrt(var))
    cr = float((ws**2).sum() / ws.sum() ** 2) if ws.sum() != 0 else float("nan")
    cross = float(ws.sum() ** 2 - (ws**2).sum())
    avg = float((var - (ws**2).sum()) / cross) if cross != 0 else float("nan")
    return dr, cr, avg


class PortfolioRiskResult(DictResult):
    """Result of :func:`portfolio_risk`.

    ``table`` has one row per asset with ``weight``, ``marginal``,
    ``component``, ``percent``, ``beta`` and ``correlation``; ``risk`` is the
    portfolio figure the components add up to.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> r = sp.portfolio_risk([0.5, 0.5], cov=S)
    >>> bool(np.isclose(r.table["component"].sum(), r.risk))
    True
    """

    _title = "Portfolio risk and its components"


def _cornish_fisher(z: float, s: float, k: float) -> Tuple[float, float, float]:
    """Cornish-Fisher quantile and its derivatives in skewness and excess
    kurtosis."""
    h = (
        z
        + (z**2 - 1.0) * s / 6.0
        + (z**3 - 3.0 * z) * k / 24.0
        - (2.0 * z**3 - 5.0 * z) * s**2 / 36.0
    )
    return (
        float(h),
        float((z**2 - 1.0) / 6.0 - (2.0 * z**3 - 5.0 * z) * s / 18.0),
        float((z**3 - 3.0 * z) / 24.0),
    )


def _edgeworth_es(h: float, s: float, k: float, alpha: float) -> np.ndarray:
    """Standardised expected shortfall of the second-order Edgeworth density
    beyond ``h`` (Boudt, Peterson and Croux 2008), with its derivatives in
    ``h``, ``s`` and ``k``."""
    phi = float(np.exp(-0.5 * h * h) / np.sqrt(2.0 * np.pi))
    c3 = h**3  # -phi * h^3 + ... are the truncated Hermite integrals below
    i1 = c3
    i2 = h**4 - 2.0 * h**2 - 1.0
    i3 = h**6 - 9.0 * h**4 + 9.0 * h**2 + 3.0
    bracket = 1.0 + s / 6.0 * i1 + k / 24.0 * i2 + s * s / 72.0 * i3
    value = -phi * bracket / alpha
    d1 = 3.0 * h**2
    d2 = 4.0 * h**3 - 4.0 * h
    d3 = 6.0 * h**5 - 36.0 * h**3 + 18.0 * h
    dh = (
        -phi / alpha * (-h * bracket + s / 6.0 * d1 + k / 24.0 * d2 + s * s / 72.0 * d3)
    )
    ds = -phi / alpha * (i1 / 6.0 + s / 36.0 * i3)
    dk = -phi / alpha * i2 / 24.0
    return np.array([value, dh, ds, dk])


def _moment_gradients(X: np.ndarray, w: np.ndarray, ddof: int) -> Tuple[Any, ...]:
    """Skewness and excess kurtosis of ``Xw`` (central moments with divisor
    T, variance with ``T - ddof``) and their gradients in ``w``."""
    C = X - X.mean(axis=0)
    p = C @ w
    T = p.size
    m2, m3, m4 = (float(np.mean(p**j)) for j in (2, 3, 4))
    g2, g3, g4 = (j * (C.T @ p ** (j - 1)) / T for j in (2, 3, 4))
    m2, g2 = m2 * T / (T - ddof), g2 * T / (T - ddof)
    s = m3 / m2**1.5
    k = m4 / m2**2 - 3.0
    gs = g3 / m2**1.5 - 1.5 * m3 * g2 / m2**2.5
    gk = g4 / m2**2 - 2.0 * m4 * g2 / m2**3
    return s, k, gs, gk


def portfolio_risk(
    weights: Any,
    data: Any = None,
    *,
    mean: Any = None,
    cov: Any = None,
    measure: RiskMeasure = "sd",
    method: RiskMethod = "normal",
    alpha: float = 0.05,
    ddof: Optional[int] = None,
    bandwidth: Optional[float] = None,
    es_rule: TailRule = "fractional",
    type: int = 7,
) -> PortfolioRiskResult:
    """Risk of a portfolio and the contribution of every asset to it.

    The standard deviation, value at risk and expected shortfall are
    homogeneous of degree one in the weights, so by Euler's theorem
    ``risk = sum(w_i * d risk / d w_i)``. The terms of the sum are the
    component contributions, the derivatives the marginal ones.

    Parameters
    ----------
    weights : array-like
        Portfolio weights; a Series or dict is matched to the assets by name.
    data : DataFrame or array, optional
        Returns, one column per asset. Needed for ``method="modified"`` and
        ``"historical"``; otherwise ``mean`` and ``cov`` will do.
    mean, cov : array-like, optional
        Expected returns and covariance matrix; they replace the sample
        moments of ``data`` (divisor ``T - 1``) under ``method="normal"``.
    measure : {"sd", "var", "es"}, default "sd"
        Standard deviation, value at risk or expected shortfall. The last
        two are reported as losses (positive numbers).
    method : {"normal", "modified", "historical"}, default "normal"
        How VaR and ES are computed. ``"normal"``: ``-w'mean + c *
        sd(w)``. ``"modified"``: the Cornish-Fisher quantile with the sample
        skewness and kurtosis of the portfolio and, for ES, the Edgeworth
        tail mean of [@boudt2008estimation] (R ``PerformanceAnalytics``,
        ``method = "modified"``), with a warning where the expansion is not
        monotone. ``"historical"``: the empirical tail; the
        component of an asset is its average loss in the scenarios that form
        the tail.
    alpha : float, default 0.05
        Tail probability of VaR and ES.
    ddof : int, optional
        Divisor ``T - ddof`` of the sample variance. Default 1 for the
        standard deviation and the normal measures and 0 for the modified
        ones, which makes the risk equal to R ``VaR(p, method =
        "modified")`` of the portfolio's own return series. R's component
        version uses the divisor ``T - 1``: ``ddof=1`` gives that.
    bandwidth : float, optional
        Only for ``measure="var", method="historical"``: the contribution of
        an asset is the kernel-weighted mean of its losses near the
        portfolio's VaR (Epanechnikov kernel with this half-width, in return
        units). Default ``2.575 * sd * T**(-1/5)``. The components are then
        rescaled to add up to the VaR.
    es_rule : {"fractional", "strict"}, default "fractional"
        Which scenarios the historical ES averages. ``"fractional"``: the
        worst ``alpha * T``, the one at the edge counted in part.
        ``"strict"``: those with a portfolio return strictly below its
        ``alpha`` sample quantile, the rule of R ``PerformanceAnalytics``.
    type : int, default 7
        Definition of the sample quantile, 1 to 9 as in
        :func:`sample_quantile`, for the historical VaR and for
        ``es_rule="strict"``. With ``es_rule="strict"``, 7 reproduces R
        ``ES(p, method = "historical")`` of the portfolio's own returns and
        1 the version with ``portfolio_method = "component"``.

    Returns
    -------
    PortfolioRiskResult
        ``risk``, ``table`` (per asset: ``weight``, ``marginal``,
        ``component``, ``percent`` in shares of one, ``beta`` and
        ``correlation`` with the portfolio), ``volatility``,
        ``expected_return``, ``diversification_ratio``,
        ``concentration_ratio`` and ``average_correlation`` (R ``FRAPO::dr``,
        ``cr``, ``rhow``).

    Notes
    -----
    The normal formulas are those of Zivot's course (``MCR = cov w /
    sd``) and of R ``PerformanceAnalytics`` with ``portfolio_method =
    "component"`` (its one-series ``VaR(p, method = "gaussian")`` has the
    divisor ``T``, here ``ddof=0``). R's ``method = "historical"`` averages the
    scenarios strictly beyond the quantile (``es_rule="strict"``) and reports
    components of VaR that do not add up to it; here they do.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> r = sp.portfolio_risk([0.5, 0.5], cov=S)
    >>> round(r.risk, 6)
    0.124499
    >>> r.table["percent"].round(4).tolist()
    [0.7419, 0.2581]

    References
    ----------
    [@boudt2008estimation], [@choueifaty2008toward]
    """
    from ..risk._common import check_alpha

    fn = "portfolio_risk"
    a = check_alpha(alpha, fn)
    if measure not in ("sd", "var", "es"):
        raise MethodIncompatibility(
            f"{fn}: measure={measure!r} is not supported.",
            recovery_hint="Use 'sd', 'var' or 'es'.",
        )
    if method not in ("normal", "modified", "historical"):
        raise MethodIncompatibility(
            f"{fn}: method={method!r} is not supported.",
            recovery_hint="Use 'normal', 'modified' or 'historical'.",
        )
    if a >= 0.5:
        raise MethodIncompatibility(
            f"{fn}: alpha={a} is the tail probability and must lie below 0.5.",
            recovery_hint="Use alpha=0.05 for the 95% VaR.",
        )
    if ddof is not None and ddof not in (0, 1):
        raise MethodIncompatibility(
            f"{fn}: ddof={ddof!r} must be 0 or 1.",
            recovery_hint="1 is the unbiased variance, 0 the divisor T.",
        )
    if ddof is not None and cov is not None:
        raise MethodIncompatibility(
            f"{fn}: ddof= applies to the sample covariance, but cov= is given.",
            recovery_hint="Give one of the two.",
        )
    check_tail_options(fn, es_rule, type)
    historical_es = method == "historical" and measure == "es"
    if es_rule != "fractional" and not historical_es:
        raise MethodIncompatibility(
            f"{fn}: es_rule= applies to measure='es', method='historical' only.",
            recovery_hint="Drop it, or ask for the historical ES.",
        )
    if type != 7 and not (
        method == "historical" and (measure == "var" or es_rule == "strict")
    ):
        raise MethodIncompatibility(
            f"{fn}: type= picks the sample quantile, which only the historical VaR "
            "and es_rule='strict' use.",
            recovery_hint="Drop it, or use method='historical'.",
        )
    assets = read_assets(data, mean, cov, fn)
    w = as_vector(weights, assets.names, "weights", fn)
    S = assets.cov
    assert S is not None
    if ddof == 0 and assets.returns is not None:
        S = S * (assets.returns.shape[0] - 1) / assets.returns.shape[0]
    if method != "normal" and measure != "sd":
        if assets.returns is None:
            raise MethodIncompatibility(
                f"{fn}: method={method!r} needs the returns, not only moments.",
                recovery_hint="Pass data=returns.",
            )
        if mean is not None or cov is not None:
            raise MethodIncompatibility(
                f"{fn}: mean= and cov= apply to method='normal' only.",
                recovery_hint="Drop them; the other methods use data alone.",
            )
    var_p = float(w @ S @ w)
    if not var_p > 0:
        raise IdentificationFailure(
            f"{fn}: the portfolio has zero variance.",
            recovery_hint="Check the weights and the covariance matrix.",
        )
    sd = float(np.sqrt(var_p))
    dsd = S @ w / sd
    mu = assets.mean
    if measure == "sd":
        risk, marginal = sd, dsd
    elif method == "normal":
        from scipy.stats import norm

        z = float(norm.ppf(a))
        c = -z if measure == "var" else float(norm.pdf(z)) / a
        centre = np.zeros(w.size) if mu is None else mu
        risk = float(-w @ centre + c * sd)
        marginal = -centre + c * dsd
    elif method == "modified":
        risk, marginal = _modified(assets.returns, w, measure, a, ddof or 0)
    else:
        assert assets.returns is not None
        if es_rule == "strict":
            tail = beyond_quantile(assets.returns @ w, a, type, fn)
            marginal = -assets.returns[tail].mean(axis=0)
            risk = float(w @ marginal)
        else:
            risk, marginal = _historical(assets.returns, w, measure, a, bandwidth, type)
    component = w * marginal
    table = pd.DataFrame(
        {
            "weight": w,
            "marginal": marginal,
            "component": component,
            "percent": component / risk if risk != 0 else np.nan,
            "beta": dsd / sd,
            "correlation": dsd / np.sqrt(np.diag(S)),
        },
        index=pd.Index(assets.names, name="asset"),
    )
    dr, cr, avg = concentration(w, S)
    out = {
        "risk": float(risk),
        "measure": measure,
        "method": method,
        "volatility": sd,
        "diversification_ratio": dr,
        "concentration_ratio": cr,
        "average_correlation": avg,
        "table": table,
    }
    if measure != "sd":
        out["alpha"] = a
    if mu is not None:
        out["expected_return"] = float(w @ mu)
    return PortfolioRiskResult(**out)


def _modified(
    X: Any, w: np.ndarray, measure: str, a: float, ddof: int
) -> Tuple[float, Any]:
    from scipy.stats import norm

    mu = X.mean(axis=0)
    S = np.atleast_2d(np.cov(X, rowvar=False, ddof=ddof))
    sd = float(np.sqrt(w @ S @ w))
    dsd = S @ w / sd
    s, k, gs, gk = _moment_gradients(X, w, ddof)
    z = float(norm.ppf(a))
    h, h_s, h_k = _cornish_fisher(z, s, k)
    slope = 1 + z * s / 3 + (z * z - 1) * k / 8 - (6 * z * z - 5) * s * s / 36
    if slope <= 0:
        warnings.warn(
            f"portfolio_risk: with skewness {s:.2f} and excess kurtosis {k:.2f} "
            f"the Cornish-Fisher quantile is not monotone at alpha={a:g} (a more "
            "extreme alpha would give a smaller VaR), so the figure is not "
            "reliable. Use method='historical'.",
            UserWarning,
            stacklevel=3,
        )
    if measure == "var":
        value, grad = h, h_s * gs + h_k * gk
    else:
        e, e_h, e_s, e_k = _edgeworth_es(h, s, k, a)
        value = float(e)
        grad = (e_h * h_s + e_s) * gs + (e_h * h_k + e_k) * gk
    risk = float(-w @ mu - sd * value)
    return risk, -mu - value * dsd - sd * grad


def _historical(
    X: Any,
    w: np.ndarray,
    measure: str,
    a: float,
    bandwidth: Optional[float],
    type: int = 7,
) -> Tuple[float, Any]:
    loss = -(X @ w)
    T = loss.size
    es, q = tail_average(loss, a)
    if measure == "es":
        # the scenarios of the tail, the one at the edge counted in part
        order = np.argsort(-loss, kind="stable")
        size = a * T
        share = np.zeros(T)
        whole = int(np.floor(size * (1.0 + 1e-13)))
        share[order[:whole]] = 1.0
        if size - whole > 1e-12 * size:
            share[order[whole]] = size - whole
        return es, -(share @ X) / size
    h = (
        2.575 * float(np.std(loss, ddof=1)) * T ** (-0.2)
        if bandwidth is None
        else float(bandwidth)
    )
    if not h > 0:
        raise MethodIncompatibility(
            f"portfolio_risk: bandwidth={bandwidth} must be positive.",
            recovery_hint="Leave it out for the default.",
        )
    from ..risk.var import sample_quantile

    var = (
        float(sample_quantile(loss, 1.0 - a))
        if type == 7
        else -float(sample_quantile(X @ w, a, type=type))
    )
    kern = np.maximum(1.0 - ((loss - var) / h) ** 2, 0.0)
    marginal = -(kern @ X) / kern.sum()
    total = float(w @ marginal)
    return var, marginal * (var / total)


__all__ = ["portfolio_risk", "PortfolioRiskResult"]
