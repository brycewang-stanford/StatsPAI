"""Seasonal unit-root test of Hylleberg, Engle, Granger and Yoo (1990), for
any seasonal period: ``sp.hegy_test``.

The seasonal difference of the series is regressed on filtered lags, each of
which keeps the unit root at one seasonal frequency and removes the others
(Beaulieu and Miron, 1993, for monthly data). The null distributions depend on
the sample size, the deterministic terms and the number of lags, so p-values
and critical values are simulated for the regression at hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union, cast

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import date_frequency, read_series
from ._nlts_common import check_choice, check_int

__all__ = ["hegy_test", "HEGYResult"]

_FN = "hegy_test"
_TRENDS = ("n", "c", "ct", "cs", "cts")
_WORDS = {
    "n": "none",
    "c": "constant",
    "ct": "constant and trend",
    "cs": "constant and seasonal dummies",
    "cts": "constant, trend and seasonal dummies",
}
_CRITICAL = (0.01, 0.05, 0.10)


@dataclass
class HEGYResult(ResultProtocolMixin):
    """Outcome of :func:`hegy_test`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per test, labelled as in the literature: ``t_1`` (zero
        frequency, the ordinary unit root), ``t_2`` (an alternation every
        period, for an even period), ``F_3:4``, ``F_5:6``, ... (one pair of
        coefficients for each other seasonal frequency), ``F_2:s`` (all
        seasonal roots) and ``F_1:s`` (all roots). Columns: ``cycles`` (cycles
        per year, or per seasonal period), ``statistic``, ``pvalue``, ``1%``,
        ``5%``, ``10%`` (critical values) and ``reject``.
    params, std_errors : pandas.Series
        The test regression: ``pi1`` ... ``pis``, the deterministic terms and
        the lags.
    lags : int
        Lagged seasonal differences in the regression.
    trend : str
        Deterministic terms.
    period : int
    nobs : int
        Observations in the regression.
    alpha : float
    n_sim : int
        Simulated series behind the p-values.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.cumsum(np.random.default_rng(0).normal(size=100))
    >>> res = sp.hegy_test(y, period=4, n_sim=500)
    >>> list(res.table.index)
    ['t_1', 't_2', 'F_3:4', 'F_2:4', 'F_1:4']
    """

    table: pd.DataFrame
    params: pd.Series = field(repr=False)
    std_errors: pd.Series = field(repr=False)
    lags: int = 0
    trend: str = "cs"
    period: int = 4
    nobs: int = 0
    alpha: float = 0.05
    n_sim: int = 0
    model_info: Dict[str, Any] = field(default_factory=dict, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "hylleberg1990seasonal",
        "beaulieu1993seasonal",
    )

    def summary(self) -> str:
        """Plain-text table of the tests and what they say."""
        show = self.table.drop(columns="reject")
        lines = [
            f"HEGY seasonal unit-root test: period {self.period}, {self.nobs} "
            f"observations, {self.lags} lag(s)",
            f"Deterministic terms: {_WORDS[self.trend]}",
            "H0 of each row: unit root(s) at that frequency",
            show.to_string(float_format=lambda v: f"{v:.4f}"),
        ]
        pairs = [k for k in self.table.index if k in self._single()]
        kept = [k for k in pairs if not self.table.loc[k, "reject"]]
        if kept:
            freq = ", ".join(f"{self.table.loc[k, 'cycles']:g}" for k in kept)
            lines.append(
                f"Not rejected at {100 * self.alpha:g}%: unit roots at {freq} "
                "cycles per seasonal period"
                + (" (0 is the ordinary unit root)" if "t_1" in kept else "")
            )
        else:
            lines.append(f"Every unit root is rejected at {100 * self.alpha:g}%")
        return "\n".join(lines)

    def _single(self) -> List[str]:
        return list(self.table.index[:-2])


def _frequencies(s: int) -> List[Tuple[str, float, int]]:
    """``(label, cycles per seasonal period, number of coefficients)``."""
    out: List[Tuple[str, float, int]] = [("t_1", 0.0, 1)]
    pos = 2
    if s % 2 == 0:
        out.append(("t_2", s / 2.0, 1))
        pos = 3
    for k in range(1, (s - 1) // 2 + 1):
        out.append((f"F_{pos}:{pos + 1}", float(k), 2))
        pos += 2
    return out


def _filters(s: int) -> np.ndarray:
    """Weights on ``y_{t-1} .. y_{t-s}`` of the regressors ``pi1 .. pis``.

    For quarterly data these are the variables of Hylleberg et al.:
    ``(1 + B + B^2 + B^3) y_{t-1}``, ``-(1 - B + B^2 - B^3) y_{t-1}``,
    ``-(1 - B^2) y_{t-2}`` and ``-(1 - B^2) y_{t-1}``.
    """
    j = np.arange(1, s + 1)
    rows = []
    for _, cycles, size in _frequencies(s):
        w = 2.0 * np.pi * cycles / s
        rows.append(np.cos(j * w))
        if size == 2:
            # uroot's sign; the F statistics do not depend on it
            rows.append(np.sin(j * w) * (-1.0 if 4 * cycles <= s else 1.0))
    out = np.array(rows)
    return np.where(np.abs(out) < 1e-14, 0.0, out)


def _regressors(y: np.ndarray, s: int, lags: int) -> Tuple[np.ndarray, np.ndarray]:
    """Dependent variable and stochastic regressors for a batch of series
    (last axis time): ``(B, T)`` and ``(B, T, s + lags)``."""
    n = y.shape[-1]
    first = s + lags
    past = np.stack([y[..., first - j : n - j] for j in range(1, s + 1)], axis=-1)
    diff = y[..., s:] - y[..., :-s]
    lagged = [
        diff[..., lags - j : diff.shape[-1] - j, None] for j in range(1, lags + 1)
    ]
    return diff[..., lags:], np.concatenate([past @ _filters(s).T] + lagged, axis=-1)


def _deterministic(trend: str, s: int, n: int, first: int) -> np.ndarray:
    """Deterministic terms of the observations ``first .. n - 1``."""
    t = np.arange(first, n)
    cols: List[np.ndarray] = []
    if trend != "n":
        cols.append(np.ones(t.size))
    if trend in ("ct", "cts"):
        cols.append(t + 1.0)
    if trend in ("cs", "cts"):
        cols += [(t % s == j).astype(float) for j in range(1, s)]
    return np.column_stack(cols) if cols else np.empty((t.size, 0))


def _statistics(
    d: np.ndarray, X: np.ndarray, Q: np.ndarray, s: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test statistics ``(B, tests)`` of the batch regression of ``d`` on ``X``
    and the deterministic terms with orthonormal basis ``Q``; also the
    coefficients and standard errors of ``X``."""
    if Q.shape[1]:
        X = X - Q @ (Q.T @ X)
        d = d - (d @ Q) @ Q.T
    T, k = X.shape[-2:]
    size = np.sqrt((X**2).sum(axis=-2, keepdims=True))
    X = X / size
    XT = np.swapaxes(X, -1, -2)
    V = np.linalg.inv(XT @ X)
    b = (V @ (XT @ d[..., None]))[..., 0]
    e = d - (X @ b[..., None])[..., 0]
    s2 = (e**2).sum(axis=-1) / (T - k - Q.shape[1])
    se = np.sqrt(np.einsum("...ii->...i", V) * s2[..., None])

    def wald(lo: int, hi: int) -> np.ndarray:
        c = b[..., lo:hi]
        solved = np.linalg.solve(V[..., lo:hi, lo:hi], c[..., None])[..., 0]
        return np.asarray((c * solved).sum(axis=-1) / (hi - lo) / s2)

    out, pos = [], 0
    for _, _, m in _frequencies(s):
        out.append(b[..., pos] / se[..., pos] if m == 1 else wald(pos, pos + 2))
        pos += m
    out += [wald(1, s), wald(0, s)]
    return np.stack(out, axis=-1), b / size[..., 0, :], se / size[..., 0, :]


@lru_cache(maxsize=32)
def _null_draws(
    n: int, s: int, trend: str, lags: int, n_sim: int, seed: int
) -> np.ndarray:
    """Statistics of ``n_sim`` series with ``y_t = y_{t-s} + e_t``, normal
    errors and zero starting values, in the same regression."""
    rng = np.random.default_rng(seed)
    first = s + lags
    D = _deterministic(trend, s, n, first)
    Q = np.linalg.qr(D)[0] if D.shape[1] else D
    years = -(-n // s)
    out = []
    left = n_sim
    while left > 0:
        size = min(left, 250)
        e = rng.normal(size=(size, years, s))
        e[:, 0, :] = 0.0
        y = np.cumsum(e, axis=1).reshape(size, -1)[:, :n]
        # the first cycle is the (zero) starting values: the lagged regressors
        # of the first rows are then partly zero, as in the published tables
        d, X = _regressors(y, s, lags)
        out.append(_statistics(d, X, Q, s)[0])
        left -= size
    draws = np.concatenate(out)
    draws.setflags(write=False)
    return cast(np.ndarray, draws)


def _least_squares(d: np.ndarray, Z: np.ndarray) -> float:
    e = d - Z @ _lstsq(Z, d, rcond=None)[0]
    return float(e @ e)


def _select_lags(y: np.ndarray, s: int, trend: str, how: str, top: int) -> int:
    """Order with the smallest criterion, all orders on the sample of the
    largest."""
    n = y.size
    d, X = _regressors(y[None], s, top)
    D = _deterministic(trend, s, n, s + top)
    T = d.shape[1]
    best, score = 0, np.inf
    for p in range(top + 1):
        Z = np.column_stack([X[0][:, : s + p], D])
        k = Z.shape[1] + 1
        value = T * np.log(_least_squares(d[0], Z) / T)
        if how == "bic":
            value += k * np.log(T)
        else:
            value += 2.0 * k
            if how == "aicc":
                value += 2.0 * k * (k + 1) / max(T - k - 1, 1)
        if value < score - 1e-12:
            best, score = p, value
    return best


def hegy_test(
    y: Any,
    period: Optional[int] = None,
    *,
    data: Optional[pd.DataFrame] = None,
    trend: str = "cs",
    lags: Union[int, str] = "aic",
    max_lags: Optional[int] = None,
    alpha: float = 0.05,
    n_sim: int = 4000,
    seed: int = 0,
) -> HEGYResult:
    """Test for unit roots at the seasonal frequencies (HEGY).

    Says which of the unit roots in ``1 - B^s`` a seasonal series has: the
    ordinary one (frequency zero), and one at each seasonal frequency. If all
    are present the series needs a seasonal difference; if only the ordinary
    one is, a first difference with seasonal dummies.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series in time order, or the name of a column of ``data``.
        Usually in logs.
    period : int, optional
        Observations per year (4, 12, ...). Read from a quarterly or
        monthly index when omitted.
    data : pandas.DataFrame, optional
    trend : {"n", "c", "ct", "cs", "cts"}, default "cs"
        Deterministic terms: none, a constant (``c``), a trend (``t``),
        seasonal dummies (``s``). Seasonal dummies cost little power and
        leaving them out of a series that needs them distorts the tests.
    lags : int or {"aic", "bic", "aicc"}, default "aic"
        Lagged seasonal differences: a number, or the criterion that chooses
        it among ``0 .. max_lags`` (compared on one sample).
    max_lags : int, optional
        Default ``min(2 * period, n // 10)``.
    alpha : float, default 0.05
        Level of the ``reject`` column.
    n_sim : int, default 4000
        Series simulated under the null for the p-values and critical
        values (a p-value of 0.05 then has a standard error of 0.0035).
    seed : int, default 0
        Seed of that simulation.

    Returns
    -------
    HEGYResult

    Notes
    -----
    The ``t`` tests reject for large negative values, the ``F`` tests for
    large ones. The null distribution is simulated with the sample size,
    deterministic terms and number of lags of the test regression, normal
    errors and zero starting values; a number of lags chosen by a criterion is
    treated as given. The statistics equal those of ``uroot::hegy.test`` in R
    (``deterministic=c(1, 0, 1)`` is ``trend="cs"``), whose p-values come from
    response surfaces.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> y = np.cumsum(rng.normal(size=160)) + np.tile([3.0, -1.0, 0.0, 2.0], 40)
    >>> res = sp.hegy_test(y, period=4, lags=0, n_sim=1000)
    >>> res.table["reject"].to_dict()["t_1"]  # a random walk ...
    False
    >>> bool(res.table.loc["F_2:4", "reject"])  # ... with fixed seasonals
    True

    References
    ----------
    [@hylleberg1990seasonal], [@beaulieu1993seasonal]
    """
    check_choice(trend, "trend", _FN, _TRENDS)
    n_sim = check_int(n_sim, "n_sim", _FN, 200)
    seed = check_int(seed, "seed", _FN, 0)
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"{_FN}: alpha must lie between 0 and 1, got {alpha!r}.",
            recovery_hint="alpha=0.05",
        )
    x, index, _ = read_series(y, data, fn=_FN)
    s = _period(period, index)
    n = x.size
    k0 = s + _deterministic(trend, s, s, 0).shape[1]
    if not float(np.std(x[s:] - x[:-s] if n > s else x)) > 1e-10 * np.abs(x).max():
        raise DataInsufficient(
            f"{_FN}: the seasonal difference of the series has no variation.",
            recovery_hint="Check the column and the period.",
        )
    if isinstance(lags, str):
        check_choice(lags, "lags", _FN, ("aic", "bic", "aicc"))
        top = min(2 * s, n // 10)
        if max_lags is not None:
            top = check_int(max_lags, "max_lags", _FN, 0)
        _room(n, s, top, k0)
        p = _select_lags(x, s, trend, lags, top)
    else:
        p = check_int(lags, "lags", _FN, 0)
    T = _room(n, s, p, k0)
    d, X = _regressors(x[None], s, p)
    D = _deterministic(trend, s, n, s + p)
    Q = np.linalg.qr(D)[0] if D.shape[1] else D
    stat = _statistics(d, X, Q, s)[0][0]
    draws = _null_draws(n, s, trend, p, n_sim, seed)

    labels = _frequencies(s)
    names = [f[0] for f in labels] + [f"F_2:{s}", f"F_1:{s}"]
    cycles = [f[1] for f in labels] + [np.nan, np.nan]
    rows = []
    for j, name in enumerate(names):
        left = name.startswith("t")
        col = draws[:, j]
        beyond = (col <= stat[j]) if left else (col >= stat[j])
        q = [a if left else 1.0 - a for a in _CRITICAL]
        p_value = float((beyond.sum() + 1.0) / (n_sim + 1.0))
        rows.append([cycles[j], stat[j], p_value, *np.quantile(col, q)])
    table = pd.DataFrame(
        rows, index=names, columns=["cycles", "statistic", "pvalue", "1%", "5%", "10%"]
    )
    table["reject"] = table["pvalue"] <= alpha

    Z = np.column_stack([X[0], D])
    coef = _lstsq(Z, d[0], rcond=None)[0]
    e = d[0] - Z @ coef
    s2 = float(e @ e) / (T - Z.shape[1])
    R = np.linalg.qr(Z, mode="r")
    cov = np.linalg.inv(R)
    labels_z = [f"pi{j}" for j in range(1, s + 1)] + [
        f"lag{j}" for j in range(1, p + 1)
    ]
    if trend != "n":
        labels_z.append("const")
    if "t" in trend:
        labels_z.append("trend")
    if "s" in trend:
        labels_z += [f"season{j + 1}" for j in range(1, s)]
    return HEGYResult(
        table=table,
        params=pd.Series(coef, index=labels_z),
        std_errors=pd.Series(np.sqrt(s2 * (cov**2).sum(axis=1)), index=labels_z),
        lags=p,
        trend=trend,
        period=s,
        nobs=T,
        alpha=float(alpha),
        n_sim=n_sim,
        model_info={"lag_choice": lags if isinstance(lags, str) else "fixed"},
    )


def _period(period: Optional[int], index: Optional[pd.Index]) -> int:
    if period is None:
        alias = str(date_frequency(index) or "").upper()
        found = {"Q": 4, "M": 12}.get(alias.lstrip("B")[:1])
        if found is None:
            raise MethodIncompatibility(
                f"{_FN}: the seasonal period is not known from the index.",
                recovery_hint="Pass period=4 for quarterly or 12 for monthly data.",
            )
        return found
    s = check_int(period, "period", _FN, 2)
    if s > 60:
        raise MethodIncompatibility(
            f"{_FN}: period={s} has too many seasonal frequencies to test.",
            recovery_hint="Aggregate the series to a lower frequency.",
        )
    return s


def _room(n: int, s: int, lags: int, k0: int) -> int:
    """Observations left for the regression, which must exceed the number of
    coefficients by at least five."""
    T = n - s - lags
    if T < k0 + lags + 5:
        raise DataInsufficient(
            f"{_FN}: {n} observations leave {T} for a regression with "
            f"{k0 + lags} coefficients.",
            recovery_hint="Use a longer series, fewer lags or fewer "
            "deterministic terms.",
            diagnostics={"n": n, "nobs": T, "n_params": k0 + lags},
        )
    return T
