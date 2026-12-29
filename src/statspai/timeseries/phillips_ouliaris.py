"""Phillips-Ouliaris residual-based tests of no cointegration.

Four statistics, all with the null of no cointegration among the
``k`` series ``z_t = (y_t, x_t')'``:

* ``'Pu'``, the variance ratio ``n^2 omega_{11.2} / sum u_t^2`` with
  ``u`` the residuals of the regression of ``y`` on ``x`` and
  ``omega_{11.2}`` the conditional long-run variance of ``y`` given ``x``
  (from the residuals of the first-order vector autoregression of
  ``z``); large values reject. R ``urca::ca.po(type = "Pu")``.
* ``'Pz'``, the multivariate trace ``n tr(Omega M_zz^{-1})``, invariant
  to which series is normalised; large values reject.
  ``urca::ca.po(type = "Pz")``.
* ``'Zalpha'``, the Phillips ``Z(alpha)`` statistic of the residuals:
  ``n (a - 1) - (s_l^2 - s^2) / (2 n^{-2} sum u_{t-1}^2)`` with ``a``
  the first-order autoregressive coefficient of ``u`` and ``s_l^2`` the
  Bartlett long-run variance of its innovations; small values reject.
  R ``tseries::po.test``.
* ``'Zt'``, the corresponding ``Z(t)`` statistic, whose limit is that of
  the Engle-Granger ADF ``t``; small values reject. Its residual
  variance has divisor ``n``, as in ``'Zalpha'``; ``convention='stata'``
  gives Stata's ``pperron`` ``Z(t)`` instead.

Each long-run variance uses Bartlett weights ``1 - s / (l + 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["phillips_ouliaris", "PhillipsOuliarisResult"]

# Critical values (10%, 5%, 1%) of Pu and Pz by number of series k = 2..6
# and deterministic case, as R urca::ca.po reports them from Phillips and
# Ouliaris (1990), Tables Ia-IIIc (k counts y and the regressors). Large
# statistics reject.
_PU_CV = {
    "n": {
        2: (20.3933, 25.9711, 38.3413),
        3: (26.7022, 32.9392, 46.4097),
        4: (33.5359, 40.1220, 55.7341),
        5: (39.2826, 46.2691, 63.2149),
        6: (44.3725, 51.8614, 69.4939),
    },
    "c": {
        2: (27.8536, 33.7130, 48.0021),
        3: (33.6955, 40.5252, 53.8731),
        4: (39.6949, 46.7281, 63.4128),
        5: (45.3308, 53.2502, 71.5214),
        6: (50.3537, 57.7855, 76.7705),
    },
    "ct": {
        2: (41.2488, 48.8439, 65.1714),
        3: (46.1061, 53.8300, 69.2629),
        4: (52.0015, 60.2384, 78.3470),
        5: (57.3667, 65.8706, 84.5480),
        6: (61.6155, 70.7416, 91.0392),
    },
}
_PZ_CV = {
    "n": {
        2: (33.9267, 40.8217, 55.1911),
        3: (62.1436, 71.2751, 89.6679),
        4: (99.2664, 109.7426, 131.5716),
        5: (143.0775, 155.8019, 180.4845),
        6: (195.6202, 210.2910, 237.7723),
    },
    "c": {
        2: (47.5877, 55.2202, 71.9273),
        3: (80.2034, 89.7619, 109.4525),
        4: (120.3035, 132.2207, 153.4504),
        5: (168.8572, 182.0749, 209.8054),
        6: (225.2303, 241.3316, 270.5018),
    },
    "ct": {
        2: (71.9586, 81.3812, 102.0167),
        3: (113.4929, 124.3933, 145.8644),
        4: (163.1050, 175.9902, 201.0905),
        5: (219.5098, 234.2865, 264.4988),
        6: (284.0100, 301.0949, 335.9054),
    },
}
_TESTS = ("Pu", "Pz", "Zalpha", "Zt")
_TRENDS = {"n": "n", "none": "n", "c": "c", "constant": "c", "ct": "ct", "trend": "ct"}


@dataclass
class PhillipsOuliarisResult(ResultProtocolMixin):
    """Outcome of :func:`phillips_ouliaris`.

    Attributes
    ----------
    test : str
        ``'Pu'``, ``'Pz'``, ``'Zalpha'`` or ``'Zt'``.
    statistic : float
    critical_values : dict or None
        ``{0.10: ..., 0.05: ..., 0.01: ...}``. For ``'Pu'`` / ``'Pz'``
        the Phillips-Ouliaris (1990) values (reject above); for ``'Zt'``
        the MacKinnon (2010) Engle-Granger values for ``n_vars`` series
        (reject below); None for ``'Zalpha'`` (not tabulated here) and
        where no table covers the case.
    pvalue : float or None
        MacKinnon's asymptotic p-value for ``'Zt'``; None otherwise.
    cointegrated : bool or None
        The decision at ``alpha``; None when there is no critical value.
    lags : int
        Bartlett truncation lag ``l``.
    trend : str
        ``'n'``, ``'c'`` or ``'ct'``.
    n_obs, n_vars : int
    coefficients : numpy.ndarray
        Cointegrating regression of ``y`` on the deterministic terms and
        ``x`` (constant, trend, then the regressors).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = np.cumsum(rng.standard_normal(300))
    >>> df = pd.DataFrame({"y": 0.5 * x + rng.standard_normal(300), "x": x})
    >>> res = sp.phillips_ouliaris(df, ["y", "x"])
    >>> res.cointegrated
    True
    """

    test: str
    statistic: float
    critical_values: Optional[Dict[float, float]]
    pvalue: Optional[float]
    cointegrated: Optional[bool]
    lags: int
    trend: str
    n_obs: int
    n_vars: int
    alpha: float
    coefficients: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    def summary(self) -> str:
        lines = [
            f"Phillips-Ouliaris cointegration test ({self.test})",
            "=" * 55,
            f"Series: {self.n_vars}   N: {self.n_obs}   Bartlett lag: "
            f"{self.lags}   Deterministic: {self.trend}",
            f"Statistic: {self.statistic:.4f}",
        ]
        if self.pvalue is not None:
            lines.append(f"MacKinnon p-value: {self.pvalue:.4f}")
        if self.critical_values:
            cv = self.critical_values
            lines.append(
                "Critical values (10%, 5%, 1%): "
                + ", ".join(f"{cv[a]:.3f}" for a in (0.10, 0.05, 0.01))
            )
        if self.cointegrated is not None:
            verdict = "Cointegrated" if self.cointegrated else "Not cointegrated"
            lines.append(f"Conclusion at {100 * self.alpha:g}%: {verdict}")
        lines.append("=" * 55)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _bartlett_lrv(e: np.ndarray, lags: int) -> np.ndarray:
    """Long-run covariance ``G0 + sum_s (1 - s / (l + 1)) (G_s + G_s')``
    of the rows of ``e`` (divisor ``n``)."""
    e = np.atleast_2d(e.T).T
    n = e.shape[0]
    omega = e.T @ e / n
    for s in range(1, lags + 1):
        g = e[s:].T @ e[:-s] / n
        omega = omega + (1.0 - s / (lags + 1.0)) * (g + g.T)
    out: np.ndarray = omega
    return out


def _resolve_lags(lags: Union[int, str], test: str, n: int) -> int:
    if isinstance(lags, str):
        if lags not in ("short", "long"):
            raise MethodIncompatibility(
                f"phillips_ouliaris: lags={lags!r} is not 'short', 'long' or "
                "an integer."
            )
        if test in ("Pu", "Pz"):  # urca::ca.po
            return int(
                np.trunc((4.0 if lags == "short" else 12.0) * (n / 100.0) ** 0.25)
            )
        return int(np.trunc(n / 100.0 if lags == "short" else n / 30.0))  # po.test
    if isinstance(lags, bool) or int(lags) != lags or lags < 0:
        raise MethodIncompatibility(
            f"phillips_ouliaris: lags={lags!r} must be a non-negative integer."
        )
    return int(lags)


def phillips_ouliaris(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    trend: str = "c",
    test: str = "Pu",
    lags: Union[int, str] = "short",
    alpha: float = 0.05,
    convention: Literal["po", "stata"] = "po",
) -> PhillipsOuliarisResult:
    """Phillips-Ouliaris test of the null of no cointegration.

    Parameters
    ----------
    data : pandas.DataFrame
        The series, in time order.
    variables : list of str, optional
        Columns to test; the first is normalised (``y``). Default: every
        column. Two to six series for the tabulated critical values.
    trend : {'n', 'c', 'ct'}, default 'c'
        Deterministic terms in the regressions: none, a constant, a
        constant and linear trend (urca ``demean = "none"``,
        ``"constant"``, ``"trend"``; ``tseries::po.test(demean=)`` is
        ``'c'`` or ``'n'``).
    test : {'Pu', 'Pz', 'Zalpha', 'Zt'}, default 'Pu'
        Which statistic (see the module description).
    lags : int or {'short', 'long'}, default 'short'
        Bartlett truncation lag. For ``'Pu'`` / ``'Pz'``, ``'short'`` is
        ``trunc(4 (n / 100)^0.25)`` and ``'long'`` ``trunc(12 (n /
        100)^0.25)`` (urca); for ``'Zalpha'`` / ``'Zt'``, ``trunc(n /
        100)`` and ``trunc(n / 30)`` (``tseries::po.test(lshort=)``).
    alpha : float, default 0.05
        Level of the decision in ``cointegrated``: 0.10, 0.05 or 0.01.
    convention : {'po', 'stata'}, default 'po'
        Divisor of the residual variance ``s^2`` inside the regression
        ``t`` statistic of ``'Zt'`` (ignored by the other tests).
        ``'po'``: ``n``, the residual variance that ``'Zalpha'`` uses
        (and that makes it equal ``tseries::po.test`` and Stata's
        ``Z(rho)``); the variance ratio in front of ``t`` then cancels
        ``s`` exactly.
        ``'stata'``: ``n - 1``, the regression standard error Stata's
        ``pperron`` uses, so the statistic equals the ``Z(t)`` of
        ``regress y x`` (with the same deterministic terms), ``predict u,
        resid`` and ``pperron u, noconstant lags(l)``. The two differ by
        the factor ``sqrt((n - 1) / n)`` on the first term only and have
        the same limit. ``'Zalpha'`` already equals Stata's ``Z(rho)``.

        .. versionadded:: 1.50

    Returns
    -------
    PhillipsOuliarisResult

    Notes
    -----
    ``'Pu'`` and ``'Zalpha'`` reproduce ``urca::ca.po`` and
    ``tseries::po.test``. For ``'Pz'`` with ``trend='c'`` or ``'ct'``,
    ``M_zz`` here is the moment matrix of the series detrended over the
    whole sample, which makes the statistic invariant to the levels of
    the series; urca forms it from the series as given, so the two agree
    for ``trend='n'``, or when the series are already demeaned
    (detrended). The
    vector-autoregression residuals behind ``Omega`` drop the first
    observation, and ``n`` is the number left.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = np.cumsum(rng.standard_normal(300))
    >>> df = pd.DataFrame({"y": 0.5 * x + rng.standard_normal(300), "x": x})
    >>> res = sp.phillips_ouliaris(df, ["y", "x"], test="Zt")
    >>> bool(res.pvalue < 0.01)
    True
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility("phillips_ouliaris: data must be a DataFrame.")
    cols = list(data.columns) if variables is None else list(variables)
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"phillips_ouliaris: columns {missing} are not in data."
        )
    if len(cols) < 2:
        raise MethodIncompatibility(
            "phillips_ouliaris: at least two series are needed."
        )
    if trend not in _TRENDS:
        raise MethodIncompatibility(
            f"phillips_ouliaris: trend={trend!r} is not 'n', 'c' or 'ct'."
        )
    trend = _TRENDS[trend]
    if test not in _TESTS:
        raise MethodIncompatibility(
            f"phillips_ouliaris: test={test!r} is not one of {_TESTS}."
        )
    if convention not in ("po", "stata"):
        raise MethodIncompatibility(
            f"phillips_ouliaris: convention={convention!r} is not 'po' or 'stata'."
        )
    if alpha not in (0.10, 0.05, 0.01):
        raise MethodIncompatibility(
            f"phillips_ouliaris: alpha={alpha!r} is not 0.10, 0.05 or 0.01."
        )
    z = data[cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(z)):
        raise MethodIncompatibility(
            "phillips_ouliaris: the series have missing or infinite values.",
            recovery_hint="Drop those rows (the test needs a contiguous sample).",
        )
    T, k = z.shape
    if T < 3 * k + 10:
        raise DataInsufficient(
            f"phillips_ouliaris: {T} observations are too few for {k} series."
        )
    t_idx = np.arange(1.0, T + 1.0)
    det = {
        "n": np.zeros((T, 0)),
        "c": np.ones((T, 1)),
        "ct": np.column_stack([np.ones(T), t_idx]),
    }[trend]
    X = np.column_stack([det, z[:, 1:]])
    coef = _lstsq(X, z[:, 0], rcond=None)[0]
    u = z[:, 0] - X @ coef
    n = T - 1
    lag = _resolve_lags(lags, test, T)
    if lag >= n - 1:
        raise DataInsufficient(
            f"phillips_ouliaris: lags={lag} is too large for {T} observations."
        )

    critical: Optional[Dict[float, float]] = None
    pvalue: Optional[float] = None
    if test in ("Pu", "Pz"):
        R = np.column_stack([z[:-1], det[1:]])
        xi = z[1:] - R @ _lstsq(R, z[1:], rcond=None)[0]
        omega = _bartlett_lrv(xi, lag)
        if test == "Pu":
            o22 = omega[1:, 1:]
            w112 = omega[0, 0] - omega[0, 1:] @ np.linalg.solve(o22, omega[1:, 0])
            stat = float(n * n * w112 / (u @ u))
        else:
            zd = z
            if det.shape[1]:  # detrended over the whole sample
                zd = z - det @ _lstsq(det, z, rcond=None)[0]
            zz = zd[1:]
            M = zz.T @ zz / zz.shape[0]
            stat = float(n * np.trace(omega @ np.linalg.inv(M)))
        table = (_PU_CV if test == "Pu" else _PZ_CV)[trend]
        if k in table:
            critical = dict(zip((0.10, 0.05, 0.01), table[k]))
        decision = None if critical is None else bool(stat > critical[alpha])
    else:
        ul, ut = u[:-1], u[1:]
        a = float(ul @ ut / (ul @ ul))
        e = ut - a * ul
        s2 = float(e @ e / n)
        s2l = float(_bartlett_lrv(e, lag)[0, 0])
        if test == "Zalpha":
            stat = float(n * (a - 1.0) - 0.5 * (s2l - s2) / (ul @ ul / n**2))
            decision = None
        else:
            # Stata's pperron: the t statistic's s^2 has divisor n - 1
            s2_t = s2 * n / (n - 1.0) if convention == "stata" else s2
            se_a = np.sqrt(s2_t / (ul @ ul))
            t_a = (a - 1.0) / se_a
            stat = float(
                np.sqrt(s2 / s2l) * t_a
                - 0.5 * (s2l - s2) / (np.sqrt(s2l) * np.sqrt(ul @ ul / n**2))
            )
            from ._critvals import MACKINNON_2010, mackinnon_cv

            case = {"n": "nc", "c": "c", "ct": "ct"}[trend]
            if (k, 5) in MACKINNON_2010[case]:
                critical = {
                    lvl / 100.0: mackinnon_cv(case, k, lvl, T - 1) for lvl in (10, 5, 1)
                }
            if k <= 6 and case != "nc":
                from statsmodels.tsa.adfvalues import mackinnonp

                pvalue = float(mackinnonp(stat, regression=case, N=k))
            decision = None if critical is None else bool(stat < critical[alpha])
    return PhillipsOuliarisResult(
        test=test,
        statistic=stat,
        critical_values=critical,
        pvalue=pvalue,
        cointegrated=decision,
        lags=lag,
        trend=trend,
        n_obs=T,
        n_vars=k,
        alpha=float(alpha),
        coefficients=np.asarray(coef, float),
    )
