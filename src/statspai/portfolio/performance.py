"""Performance and drawdown measures of return series."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._inputs import return_matrix
from ._scenario_lp import tail_average


class PerformanceResult(DictResult):
    """Result of :func:`performance_measures`: ``table`` (measures x series)
    and ``drawdowns`` (periods x series, relative to the previous peak).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = np.array([0.10, -0.05, 0.02, -0.10, 0.08])
    >>> round(sp.performance_measures(r, periods=1)["max_drawdown"], 6)
    0.1279
    """

    _title = "Performance of return series"

    def summary(self) -> str:
        """The table of measures."""
        head = [self._title, "=" * 50, f"{'periods per year':<26} {self['periods']:g}"]
        return "\n".join([*head, "", self["table"].to_string()])


def _drawdown(r: np.ndarray, geometric: bool) -> np.ndarray:
    """Loss from the previous peak, starting wealth included."""
    if geometric:
        path = np.concatenate([[1.0], np.cumprod(1.0 + r)])
        return np.asarray((1.0 - path / np.maximum.accumulate(path))[1:])
    path = np.concatenate([[0.0], np.cumsum(r)]) + 1.0
    return np.asarray((1.0 - path / np.maximum.accumulate(path))[1:])


def _episodes(dd: np.ndarray) -> np.ndarray:
    """Depth of each spell below the previous peak."""
    under = dd > 1e-15
    starts = np.flatnonzero(under & ~np.concatenate([[False], under[:-1]]))
    ends = np.flatnonzero(under & ~np.concatenate([under[1:], [False]]))
    return np.array([dd[s : e + 1].max() for s, e in zip(starts, ends)])


def _annual(r: np.ndarray, periods: float, geometric: bool) -> float:
    if geometric:
        growth = float(np.prod(1.0 + r))
        if growth <= 0:
            return -1.0
        return float(growth ** (periods / r.size) - 1.0)
    return float(r.mean() * periods)


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def _one_series(
    r: np.ndarray,
    rf: float,
    periods: float,
    mar: float,
    alpha: float,
    geometric: bool,
    es_rule: str = "fractional",
    type: int = 7,
) -> Dict[str, float]:
    from scipy.stats import norm

    from ..risk.var import sample_quantile
    from .risk import _cornish_fisher, _edgeworth_es, beyond_quantile

    T = r.size
    m, sd = float(r.mean()), float(r.std(ddof=1))
    s0 = float(r.std(ddof=0))
    if not sd > 1e-12 * max(1e-300, float(np.abs(r).max())):
        raise DataInsufficient(
            "performance_measures: a return series is constant.",
            recovery_hint="Drop it: risk ratios are undefined.",
        )
    c = r - m
    skew = float(np.mean(c**3) / s0**3)
    kurt = float(np.mean(c**4) / s0**4 - 3.0)
    down = float(np.sqrt(np.mean(np.minimum(r - mar, 0.0) ** 2)))
    gain = float(np.maximum(r - mar, 0.0).mean())
    loss = float(np.maximum(mar - r, 0.0).mean())
    dd = _drawdown(r, geometric)
    episodes = _episodes(dd)
    ann = _annual(r, periods, geometric)
    z = float(norm.ppf(alpha))
    h = _cornish_fisher(z, skew, kurt)[0]
    worst = float(dd.max())
    if es_rule == "strict":
        es = -float(r[beyond_quantile(r, alpha, type, "performance_measures")].mean())
    else:
        es = tail_average(-r, alpha)[0]
    return {
        "mean": m,
        "sd": sd,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "annual_return": ann,
        "annual_volatility": sd * float(np.sqrt(periods)),
        "sharpe_ratio": (m - rf) / sd,
        "annual_sharpe_ratio": (m - rf) / sd * float(np.sqrt(periods)),
        "downside_deviation": down,
        "sortino_ratio": _ratio(m - mar, down),
        "omega_ratio": _ratio(gain, loss),
        "max_drawdown": worst,
        "average_drawdown": float(episodes.mean()) if episodes.size else 0.0,
        "pain_index": float(dd.mean()),
        "ulcer_index": float(np.sqrt(np.mean(dd**2))),
        "calmar_ratio": _ratio(ann, worst),
        "var_historical": -float(sample_quantile(r, alpha, type=type)),
        "es_historical": es,
        "var_normal": -m - z * s0,
        "es_normal": -m + float(norm.pdf(z)) / alpha * s0,
        "var_modified": -m - h * s0,
        "es_modified": -m - s0 * float(_edgeworth_es(h, skew, kurt, alpha)[0]),
        "n_obs": float(T),
    }


def _against(
    r: np.ndarray, b: np.ndarray, rf: float, periods: float, geometric: bool
) -> Dict[str, float]:
    """Measures relative to a benchmark."""
    cov = np.cov(r, b)
    if not cov[1, 1] > 0:
        raise DataInsufficient(
            "performance_measures: the benchmark is constant.",
            recovery_hint="Use rf= for a riskless comparison.",
        )
    beta = float(cov[0, 1] / cov[1, 1])
    active = float(np.std(r - b, ddof=1) * np.sqrt(periods))
    premium = _annual(r, periods, geometric) - _annual(b, periods, geometric)
    up, down = b > 0, b < 0

    def capture(rows: np.ndarray) -> float:
        if not rows.any():
            return float("nan")
        if geometric:
            return float((np.prod(1 + r[rows]) - 1) / (np.prod(1 + b[rows]) - 1))
        return float(r[rows].sum() / b[rows].sum())

    return {
        "alpha": float((r.mean() - rf) - beta * (b.mean() - rf)),
        "beta": beta,
        "correlation": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
        "active_return": premium,
        "tracking_error": active,
        "information_ratio": _ratio(premium, active),
        "up_capture": capture(up),
        "down_capture": capture(down),
    }


def performance_measures(
    data: Any,
    benchmark: Any = None,
    *,
    rf: float = 0.0,
    periods: float = 252,
    mar: Optional[float] = None,
    alpha: float = 0.05,
    geometric: bool = True,
    es_rule: Literal["fractional", "strict"] = "fractional",
    type: int = 7,
) -> PerformanceResult:
    """Return, risk and drawdown measures of one or several return series.

    Parameters
    ----------
    data : Series, DataFrame or array
        Returns in decimals, one column per portfolio or asset, in time
        order.
    benchmark : str or array-like, optional
        Benchmark returns, or the name of a column of ``data``. Adds alpha,
        beta, tracking error, information ratio and capture ratios.
    rf : float, default 0
        Riskless return per period.
    periods : float, default 252
        Periods per year (252 daily, 52 weekly, 12 monthly).
    mar : float, optional
        Minimum acceptable return per period for the downside measures;
        default ``rf``.
    alpha : float, default 0.05
        Tail probability of VaR and ES, reported as losses.
    geometric : bool, default True
        Compound the returns when annualising and for the drawdowns.
    es_rule : {"fractional", "strict"}, default "fractional"
        Periods that ``es_historical`` averages. ``"fractional"``: the worst
        ``alpha * T``, the one at the edge counted in part. ``"strict"``:
        those strictly below the ``alpha`` sample quantile, the rule of R
        ``PerformanceAnalytics``.
    type : int, default 7
        Definition of the sample quantile, 1 to 9 as in
        :func:`sample_quantile`, for ``var_historical`` and
        ``es_rule="strict"``.

    Returns
    -------
    PerformanceResult
        ``table`` with one column per series and the rows ``mean``, ``sd``,
        ``skewness``, ``excess_kurtosis``, ``annual_return``,
        ``annual_volatility``, ``sharpe_ratio``, ``annual_sharpe_ratio``,
        ``downside_deviation``, ``sortino_ratio``, ``omega_ratio``,
        ``max_drawdown``, ``average_drawdown`` (mean depth of the spells
        below a peak), ``pain_index`` (mean drawdown over all periods),
        ``ulcer_index``, ``calmar_ratio``, VaR and ES by three methods and,
        with a benchmark, ``alpha``, ``beta``, ``correlation``,
        ``active_return``, ``tracking_error``, ``information_ratio``,
        ``up_capture`` and ``down_capture``. With one series the measures are
        also attributes of the result.

    Notes
    -----
    Definitions follow R ``PerformanceAnalytics``. ``annual_sharpe_ratio``
    is ``sharpe_ratio * sqrt(periods)``; the downside deviation divides by all
    periods; the capture ratios compare the returns, compounded when
    ``geometric``, over the periods in which the benchmark rose or fell;
    ``es_historical`` is the mean of the worst ``alpha * T`` periods, the one
    at the edge counted in part, where R averages the periods beyond the
    quantile (``es_rule="strict"``).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = np.random.default_rng(0).normal(0.0005, 0.01, size=500)
    >>> m = sp.performance_measures(r, periods=252)
    >>> bool(np.isclose(m["annual_volatility"], r.std(ddof=1) * 252 ** 0.5))
    True
    """
    from ..risk._common import check_alpha
    from .risk import check_tail_options

    fn = "performance_measures"
    a = check_alpha(alpha, fn)
    if a >= 0.5:
        raise MethodIncompatibility(
            f"{fn}: alpha={a} is the tail probability and must lie below 0.5.",
            recovery_hint="Use alpha=0.05 for the 95% VaR.",
        )
    check_tail_options(fn, es_rule, type)
    if not float(periods) > 0:
        raise MethodIncompatibility(
            f"{fn}: periods={periods} must be positive.",
            recovery_hint="252 for daily, 52 weekly, 12 monthly returns.",
        )
    bench: Optional[np.ndarray] = None
    if isinstance(benchmark, str):
        if not isinstance(data, pd.DataFrame) or benchmark not in data.columns:
            raise MethodIncompatibility(
                f"{fn}: benchmark={benchmark!r} is not a column of data.",
                recovery_hint="Pass a column name or the series itself.",
            )
        series: Any = data[benchmark]
        data = data.drop(columns=benchmark)
    else:
        series = benchmark
    X, names, index = return_matrix(data, fn)
    if isinstance(data, pd.Series):
        names = [data.name if data.name is not None else "returns"]
    elif not isinstance(data, pd.DataFrame) and X.shape[1] == 1:
        names = ["returns"]
    if X.min() < -1.0 and geometric:
        raise MethodIncompatibility(
            f"{fn}: a return below -100% cannot be compounded.",
            recovery_hint="Returns are decimals (0.01 = 1%), not percent. Use "
            "geometric=False for profits per unit of capital.",
        )
    if series is not None:
        B, _, b_index = return_matrix(series, fn)
        if B.shape != (X.shape[0], 1) or (
            index is not None and b_index is not None and not b_index.equals(index)
        ):
            raise MethodIncompatibility(
                f"{fn}: the benchmark must be one series over the same periods.",
                recovery_hint="Align it first, e.g. data.join(benchmark, "
                "how='inner').",
            )
        bench = B[:, 0]
    floor = float(rf) if mar is None else float(mar)
    cols: List[Dict[str, float]] = []
    for j in range(X.shape[1]):
        r = X[:, j]
        row = _one_series(
            r, float(rf), float(periods), floor, a, geometric, es_rule, type
        )
        if bench is not None:
            row.update(_against(r, bench, float(rf), float(periods), geometric))
        cols.append(row)
    out: Dict[str, Any] = {
        "table": pd.DataFrame(cols, index=pd.Index(names)).T,
        "drawdowns": pd.DataFrame(
            np.column_stack([_drawdown(X[:, j], geometric) for j in range(X.shape[1])]),
            columns=names,
            index=index,
        ),
        "periods": float(periods),
    }
    if X.shape[1] == 1:
        out.update(cols[0])
    return PerformanceResult(**out)


__all__ = ["performance_measures", "PerformanceResult"]
