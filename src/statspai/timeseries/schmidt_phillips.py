"""Unit-root test of Schmidt and Phillips (1992): ``sp.schmidt_phillips_test``.

A Lagrange-multiplier test in which the deterministic trend has the same
meaning under the null and the alternative. Its parameters are estimated from
the differences (as the null implies), the partial sums of those residuals
take the place of the detrended levels of the Dickey-Fuller regression, and a
ratio of variances corrects for serial correlation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._forecast_common import read_series
from ._nlts_common import check_int

__all__ = ["schmidt_phillips_test", "SchmidtPhillipsResult"]

_FN = "schmidt_phillips_test"
_CRITICAL = (0.01, 0.05, 0.10)


@dataclass
class SchmidtPhillipsResult(ResultProtocolMixin):
    """Outcome of :func:`schmidt_phillips_test`.

    Attributes
    ----------
    table : pandas.DataFrame
        Rows ``tau`` (t statistic) and ``rho`` (coefficient statistic), both
        corrected for serial correlation; columns ``statistic``, ``pvalue``,
        ``1%``, ``5%``, ``10%`` and ``reject``.
    tau, rho : float
        The same statistics without the correction.
    omega2 : float
        The ratio of the short-run to the long-run innovation variance that
        corrects them.
    lags : int
        Autocovariances in the long-run variance.
    degree : int
        Degree of the polynomial trend.
    nobs : int
        Length of the series.
    alpha : float
    n_sim : int

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> y = np.cumsum(np.random.default_rng(0).normal(size=100))
    >>> res = sp.schmidt_phillips_test(y, n_sim=500)
    >>> list(res.table.index)
    ['tau', 'rho']
    """

    table: pd.DataFrame
    tau: float = np.nan
    rho: float = np.nan
    omega2: float = np.nan
    lags: int = 0
    degree: int = 1
    nobs: int = 0
    alpha: float = 0.05
    n_sim: int = field(default=0, repr=False)

    _citation_keys: ClassVar[Tuple[str, ...]] = ("schmidt1992lm",)

    @property
    def statistic(self) -> float:
        """The corrected t statistic."""
        return float(self.table.loc["tau", "statistic"])

    @property
    def pvalue(self) -> float:
        """p-value of the corrected t statistic."""
        return float(self.table.loc["tau", "pvalue"])

    def summary(self) -> str:
        """Plain-text table."""
        word = "rejected" if self.pvalue <= self.alpha else "not rejected"
        return "\n".join(
            [
                f"Schmidt-Phillips unit-root test: n = {self.nobs}, trend of degree "
                f"{self.degree}, {self.lags} lag(s)",
                "H0: unit root (with a trend of that degree under H0 and H1)",
                self.table.drop(columns="reject").to_string(
                    float_format=lambda v: f"{v:.4f}"
                ),
                f"tau: the unit root is {word} at {100 * self.alpha:g}%",
            ]
        )


def _bartlett(lags: int) -> np.ndarray:
    return np.asarray(1.0 - np.arange(1, lags + 1) / (lags + 1.0))


def _statistics(
    y: np.ndarray, degree: int, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(tau, rho, omega2)`` of each row of ``y``, uncorrected statistics.

    ``weights`` are those of the autocovariances ``1, 2, ...`` in the long-run
    variance.
    """
    y = np.atleast_2d(y)
    n = y.shape[1]
    t = np.linspace(-1.0, 1.0, n)[1:]
    Z = np.column_stack([t**j for j in range(degree + 1)])
    Q = np.linalg.qr(Z)[0]
    D = Q[:, :degree]  # the trend of the differences
    dy = np.diff(y, axis=1)
    u = dy - (dy @ D) @ D.T
    S = np.column_stack([np.zeros(y.shape[0]), np.cumsum(u, axis=1)[:, :-1]])
    S = S - (S @ D) @ D.T
    sss = (S**2).sum(axis=1)
    phi = (S * u).sum(axis=1) / sss
    e = u - phi[:, None] * S
    tau = phi * np.sqrt(sss / ((e**2).sum(axis=1) / (n - 1 - degree - 1)))
    # the two variances come from the Dickey-Fuller regression in levels, so
    # that the test is consistent (section 4 of the article)
    lag, head = y[:, :-1], y[:, 1:]
    lag = lag - (lag @ Q) @ Q.T
    head = head - (head @ Q) @ Q.T
    r = head - ((lag * head).sum(axis=1) / (lag**2).sum(axis=1))[:, None] * lag
    short = (r**2).sum(axis=1)
    long = short.copy()
    for j, w in enumerate(weights, start=1):
        long += 2.0 * w * (r[:, j:] * r[:, :-j]).sum(axis=1)
    return tau, n * phi, short / long


@lru_cache(maxsize=32)
def _null_draws(n: int, degree: int, lags: int, n_sim: int, seed: int) -> np.ndarray:
    """Corrected statistics ``(n_sim, 2)`` of random walks of length ``n``."""
    rng = np.random.default_rng(seed)
    weights, out, left = _bartlett(lags), [], n_sim
    while left > 0:
        size = min(left, 1000)
        y = np.cumsum(rng.normal(size=(size, n)), axis=1)
        tau, rho, omega2 = _statistics(y, degree, weights)
        out.append(np.column_stack([tau / np.sqrt(omega2), rho / omega2]))
        left -= size
    draws: np.ndarray = np.concatenate(out)
    draws.setflags(write=False)
    return draws


def schmidt_phillips_test(
    y: Any,
    degree: int = 1,
    *,
    data: Optional[pd.DataFrame] = None,
    lags: Union[int, str] = "auto",
    alpha: float = 0.05,
    n_sim: int = 20000,
    seed: int = 0,
) -> SchmidtPhillipsResult:
    """Schmidt-Phillips test for a unit root around a polynomial trend.

    The null is a unit root, the alternative stationarity around a trend of
    degree ``degree``; the trend has the same parameters and the same reading
    under both, unlike in the Dickey-Fuller regressions, and the distribution
    under the null does not depend on them.

    Parameters
    ----------
    y : array, pandas.Series or str
        The series in time order, or the name of a column of ``data``.
    degree : {1, 2, 3, 4}, default 1
        Degree of the trend: 1 is linear.
    data : pandas.DataFrame, optional
    lags : int or "auto", default "auto"
        Autocovariances in the long-run variance (Bartlett weights).
        ``"auto"`` is ``floor(4 (n / 100) ** (1 / 4))``; 0 leaves the
        statistics uncorrected, which is right when the differences are
        serially uncorrelated.
    alpha : float, default 0.05
        Level of the ``reject`` column.
    n_sim : int, default 20000
        Random walks simulated for the p-values and critical values.
    seed : int, default 0
        Seed of that simulation.

    Returns
    -------
    SchmidtPhillipsResult
        ``.table``, ``.statistic`` and ``.pvalue`` (of ``tau``).

    Notes
    -----
    Both statistics reject for large negative values. P-values and critical
    values are simulated for the sample size, degree and number of lags at
    hand with normal innovations; with ``lags=0`` they reproduce the tables of
    the article.

    The correction for serial correlation works slowly. With 200 observations
    and moving-average innovations of coefficient 0.5 a 5% test rejects a
    true unit root in under 2% of samples; with a coefficient of -0.4 it
    rejects in about 40%, the failing it shares with the Phillips-Perron test.

    ``urca::ur.sp`` in R computes the same ``tau``, ``rho`` and residuals but
    another long-run variance: lag ``j`` of ``L = trunc(12 (n / 100) ** (1 /
    4))`` gets the weight ``(2 (L - j) / L) ** 2``, which tends to 4 and not to 1
    as ``j / L`` goes to 0, so that the estimate is not consistent and is
    negative for some series (urca then returns NaN). The article has no such
    weights, and the statistics here differ from urca's for that reason alone.
    urca's critical values of ``tau`` for degrees above 1 are also not those of
    the article's table.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> trend = 0.1 * np.arange(150)
    >>> res = sp.schmidt_phillips_test(trend + rng.normal(size=150), n_sim=2000)
    >>> bool(res.pvalue < 0.01)
    True

    References
    ----------
    [@schmidt1992lm]
    """
    degree = check_int(degree, "degree", _FN, 1)
    if degree > 4:
        raise MethodIncompatibility(
            f"{_FN}: degree={degree}; trends of degree 1 to 4 are covered.",
            recovery_hint="degree=1 is a linear trend.",
        )
    n_sim = check_int(n_sim, "n_sim", _FN, 200)
    seed = check_int(seed, "seed", _FN, 0)
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"{_FN}: alpha must lie between 0 and 1, got {alpha!r}.",
            recovery_hint="alpha=0.05",
        )
    x, _, _ = read_series(y, data, fn=_FN)
    n = x.size
    if isinstance(lags, str):
        if lags != "auto":
            raise MethodIncompatibility(
                f"{_FN}: lags must be a whole number or 'auto', got {lags!r}.",
                recovery_hint="lags='auto'",
            )
        k = int(np.floor(4.0 * (n / 100.0) ** 0.25))
    else:
        k = check_int(lags, "lags", _FN, 0)
    if n < degree + 10 or k > n // 3:
        raise DataInsufficient(
            f"{_FN}: {n} observations are too few for a trend of degree {degree} "
            f"and {k} autocovariances.",
            recovery_hint="Use a longer series, a lower degree or fewer lags.",
            diagnostics={"n": n, "degree": degree, "lags": k},
        )
    x = x - x.mean()
    spread = float(np.abs(x).max())
    if not spread > 0.0 or not _roughness(x / spread, degree) > 1e-10:
        raise DataInsufficient(
            f"{_FN}: the series is an exact polynomial of degree {degree}.",
            recovery_hint="Check the column; there is nothing to test.",
        )
    tau, rho, omega2 = (
        float(v[0]) for v in _statistics(x / spread, degree, _bartlett(k))
    )
    stat = np.array([tau / np.sqrt(omega2), rho / omega2])
    draws = _null_draws(n, degree, k, n_sim, seed)
    rows = [
        [
            stat[j],
            float((np.sum(draws[:, j] <= stat[j]) + 1.0) / (n_sim + 1.0)),
            *np.quantile(draws[:, j], _CRITICAL),
        ]
        for j in range(2)
    ]
    table = pd.DataFrame(
        rows,
        index=["tau", "rho"],
        columns=["statistic", "pvalue", "1%", "5%", "10%"],
    )
    table["reject"] = table["pvalue"] <= alpha
    return SchmidtPhillipsResult(
        table=table,
        tau=tau,
        rho=rho,
        omega2=omega2,
        lags=k,
        degree=degree,
        nobs=n,
        alpha=float(alpha),
        n_sim=n_sim,
    )


def _roughness(x: np.ndarray, degree: int) -> float:
    """Root mean square of the detrended differences."""
    t = np.linspace(-1.0, 1.0, x.size)[1:]
    Z = np.column_stack([t**j for j in range(degree)])
    dy = np.diff(x)
    u = dy - Z @ _lstsq(Z, dy, rcond=None)[0]
    return float(np.sqrt(np.mean(u**2)))
