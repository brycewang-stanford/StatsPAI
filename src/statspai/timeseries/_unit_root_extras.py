"""Pieces of :func:`statspai.unitroot` beyond the test statistic itself.

* :func:`regression_table` -- the coefficient table of the test regression
  (Stata ``dfuller, regress`` / ``pperron, regress``);
* :func:`drift_inference` -- the t-distribution p-value and critical values
  of Stata's ``dfuller, drift``;
* :func:`dfgls_lag_criteria` -- the SIC / MAIC / last-lag p-value columns
  Stata's ``dfgls`` prints next to each lag order;
* :func:`dfgls_stata_lag` -- the lag order Stata's ``dfgls`` reports as
  optimal by Ng-Perron's sequential t, minimum SIC or minimum MAIC;
* :func:`hobijn_lags` -- the automatic KPSS bandwidth of Hobijn, Franses and
  Ooms (statsmodels ``kpss(nlags="auto")``).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats

__all__ = [
    "regression_table",
    "drift_inference",
    "dfgls_lag_criteria",
    "dfgls_stata_lag",
    "hobijn_lags",
]


def _design(
    series: np.ndarray, lags: int, trend: str, level: bool, trend_origin: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Dependent variable, regressors and their names.

    ``level=False`` is the (augmented) Dickey-Fuller regression of ``dy[t]``
    on ``y[t-1]``, ``dy[t-1] .. dy[t-lags]`` and the deterministic terms;
    ``level=True`` is the Phillips-Perron regression of ``y[t]`` on
    ``y[t-1]`` and the deterministic terms. The trend counts observations
    from 0 at the first observation of the series (Stata's ``_trend``, the
    time variable minus its minimum); ``trend_origin`` shifts it when the
    series passed in starts later than the user's series.
    """
    y = np.asarray(series, dtype=float)
    T = y.size
    if level:
        dep = y[1:]
        cols = [y[:-1]]
        names = ["L.y"]
        first = 1
    else:
        dy = np.diff(y)
        dep = dy[lags:]
        cols = [y[lags:-1]]
        names = ["L.y"]
        for j in range(1, lags + 1):
            cols.append(dy[lags - j : T - 1 - j])
            names.append("LD.y" if j == 1 else f"L{j}D.y")
        first = lags + 1
    n = dep.size
    if trend == "ct":
        cols.append(np.arange(first, first + n, dtype=float) + trend_origin)
        names.append("trend")
    if trend in ("c", "ct", "drift"):
        cols.append(np.ones(n))
        names.append("const")
    return dep, np.column_stack(cols), names


def _ols(dep: np.ndarray, X: np.ndarray) -> Dict[str, np.ndarray]:
    n, k = X.shape
    q, r = np.linalg.qr(X)
    beta = np.linalg.solve(r, q.T @ dep)
    resid = dep - X @ beta
    rss = float(resid @ resid)
    r_inv = np.linalg.inv(r)
    var = rss / (n - k) * np.sum(r_inv**2, axis=1)
    return {"beta": beta, "se": np.sqrt(var), "rss": rss, "n": n, "k": k}


def regression_table(
    series: np.ndarray,
    lags: int,
    trend: str,
    *,
    level: bool = False,
    trend_origin: int = 0,
) -> pd.DataFrame:
    """Coefficient table of the unit-root test regression.

    Columns ``coef``, ``se``, ``t`` and ``pvalue`` (two-sided, ``t(n - k)``:
    the ordinary regression output, not the Dickey-Fuller distribution of
    the coefficient on ``L.y``). Rows ``L.y``, ``LD.y``, ``L2D.y`` ...,
    ``trend``, ``const``.
    """
    dep, X, names = _design(series, lags, trend, level, trend_origin)
    fit = _ols(dep, X)
    t = fit["beta"] / fit["se"]
    df = fit["n"] - fit["k"]
    table = pd.DataFrame(
        {
            "coef": fit["beta"],
            "se": fit["se"],
            "t": t,
            "pvalue": 2.0 * stats.t.sf(np.abs(t), df),
        },
        index=pd.Index(names, name="term"),
    )
    table.attrs["df_resid"] = int(df)
    table.attrs["dependent"] = "y" if level else "D.y"
    return table


def drift_inference(
    stat: float, df_resid: int, levels: Tuple[int, ...]
) -> Tuple[float, Dict[str, float]]:
    """Stata ``dfuller, drift``: under a random walk *with* drift the t
    statistic on ``y[t-1]`` is asymptotically normal, and Stata reads its
    lower-tail p-value and critical values off ``t(n - k)``."""
    pvalue = float(stats.t.cdf(stat, df_resid))
    cvs = {f"{lv}%": float(stats.t.ppf(lv / 100.0, df_resid)) for lv in levels}
    return pvalue, cvs


def dfgls_lag_criteria(detrended: np.ndarray, widest: int) -> pd.DataFrame:
    """SIC, MAIC and the p-value of the last lagged difference for every
    lag order ``0 .. widest``, each regression on the sample of ``widest``.

    The formulas of Stata's ``dfgls`` (Ng and Perron's modified AIC):
    with ``s2 = rss / n``, ``SIC = log(s2) + (k + 1) log(n) / n`` and
    ``MAIC = log(s2) + 2 (tau + k) / n``, ``tau = b^2 sum(y[t-1]^2) / s2``,
    the sum over the common sample. ``last_lag_pvalue`` is the two-sided
    p-value of the t test on ``dy[t-k]`` (Ng and Perron's sequential rule
    keeps the largest ``k`` with ``p < 0.10``); it is ``nan`` at ``k = 0``,
    which has no lagged difference.
    """
    rows = []
    for p in range(widest + 1):
        dep, X, _ = _design(detrended[widest - p :], p, "n", False, 0)
        fit = _ols(dep, X)
        n = fit["n"]
        s2 = fit["rss"] / n
        ylag2 = float(X[:, 0] @ X[:, 0])
        tau = fit["beta"][0] ** 2 * ylag2 / s2
        if p > 0:
            t_last = fit["beta"][p] / fit["se"][p]
            p_last = float(2.0 * stats.t.sf(abs(t_last), n - fit["k"]))
        else:
            p_last = float("nan")
        rows.append(
            {
                "lags": p,
                "sic": float(np.log(s2) + (p + 1) * np.log(n) / n),
                "maic": float(np.log(s2) + 2.0 * (tau + p) / n),
                "rmse": float(np.sqrt(s2)),
                "last_lag_pvalue": p_last,
            }
        )
    return pd.DataFrame(rows).set_index("lags")


DFGLS_LAG_RULES = ("maic", "sic", "seqt")


def dfgls_stata_lag(criteria: pd.DataFrame, rule: str) -> int:
    """The lag order Stata's ``dfgls`` reports as optimal under ``rule``.

    ``criteria`` is :func:`dfgls_lag_criteria`'s table. Stata searches the
    orders ``1 .. maxlag`` only (lag 0 is never chosen by SIC or MAIC):
    ``"maic"`` is ``r(maiclag)``, ``"sic"`` is ``r(siclag)`` and
    ``"seqt"`` is ``r(optlag)``, the largest order whose last lagged
    difference has a two-sided p-value below 0.10 (Ng and Perron's
    sequential t rule). When no order qualifies Stata sets ``r(optlag)``
    to -1; here the rule falls back to 0 lagged differences.
    """
    search = criteria.loc[1:]
    if search.empty:
        return 0
    if rule == "seqt":
        hits = search.index[search["last_lag_pvalue"].to_numpy() < 0.10]
        return int(hits.max()) if len(hits) else 0
    return int(search[rule].idxmin())


def hobijn_lags(residuals: np.ndarray) -> int:
    """Automatic Bartlett bandwidth of Hobijn, Franses and Ooms for the KPSS
    long-run variance, computed from the KPSS regression residuals.

    ``n = floor(T^(2/9))`` autocovariances (divisor ``T``, every available
    pair), ``s0 = g0 + 2 sum g_j``, ``s1 = 2 sum j g_j``, and the lag
    ``floor(1.1447 ((s1 / s0)^2)^(1/3) T^(1/3))``. This is statsmodels
    ``kpss(nlags="auto")``.
    """
    e = np.asarray(residuals, dtype=float)
    T = e.size
    covlags = int(np.power(T, 2.0 / 9.0))
    s0 = float(e @ e) / T
    s1 = 0.0
    for j in range(1, covlags + 1):
        g = 2.0 * float(e[j:] @ e[: T - j]) / T
        s0 += g
        s1 += j * g
    gamma = 1.1447 * np.power((s1 / s0) ** 2, 1.0 / 3.0)
    return int(gamma * np.power(T, 1.0 / 3.0))
