"""Unit-root tests for a single time series: augmented Dickey-Fuller, DF-GLS,
Phillips-Perron and KPSS.

ADF and DF-GLS test ``H0: the series has a unit root`` against stationarity (around a
constant or a linear trend) with the t statistic on ``y[t-1]`` in

    dy[t] = rho * y[t-1] + sum_j b_j * dy[t-j] + deterministics + e[t]

* **ADF** runs that regression on the series itself. P-values follow
  MacKinnon (1994) and critical values MacKinnon's (2010) response surface,
  the tables already used by :func:`statspai.engle_granger` and
  :func:`statspai.panel_unitroot`.
* **DF-GLS** (Elliott, Rothenberg and Stock 1996) first removes the constant
  or trend by GLS under a local alternative, then runs the regression with
  no deterministic terms. It has more power than ADF when the root is close
  to one. Its critical values come from a response surface in the sample
  size and the lag order, fitted to simulated null distributions
  (``scripts/simulate_dfgls_critical_values.py``): the asymptotic values
  are too lenient in the samples macro data come in (with a constant the 5%
  point is -1.95 asymptotically and about -2.27 at 50 observations).

* **Phillips-Perron** and **KPSS** handle serial correlation with a
  Newey-West long-run variance instead of lagged differences
  (:mod:`._unit_root_pp_kpss`). KPSS reverses the hypotheses: its null is
  stationarity.

The panel counterparts are in :mod:`statspai.panel.unit_root`.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar, Dict, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ..panel.unit_root import _adf_unit, mackinnon1994_pvalue
from ._critvals import DFGLS_MIN_T, dfgls_cv, fuller_cv, mackinnon_cv
from ._forecast_common import require_time_order
from ._unit_root_extras import (
    DFGLS_LAG_RULES,
    dfgls_lag_criteria,
    dfgls_stata_lag,
    drift_inference,
    hobijn_lags,
    regression_table,
)
from ._unit_root_pp_kpss import KPSS_CV, _deterministics, kpss_statistic, pp_statistics

__all__ = ["unitroot", "UnitRootResult"]

_LEVELS = (1, 5, 10)
_CBAR = {"c": -7.0, "ct": -13.5}
_TREND_LABEL = {
    "n": "none",
    "c": "constant",
    "ct": "constant and trend",
    "drift": "constant (random walk with drift under H0)",
}


class UnitRootResult(ResultProtocolMixin):
    """Outcome of :func:`unitroot`.

    Attributes
    ----------
    test : str
        ``"ADF"``, ``"DF-GLS"``, ``"Phillips-Perron"``, ``"KPSS"`` or ``"ERS P"``.
    statistic : float
        The t statistic on the lagged level (ADF, DF-GLS), the adjusted
        ``Z(t)`` (Phillips-Perron), or the KPSS statistic.
    pvalue : float or None
        MacKinnon (1994) approximate p-value for ADF and Phillips-Perron;
        with ``trend="drift"`` the lower-tail ``t(n - k)`` p-value (Stata
        ``dfuller, drift``). ``None`` for DF-GLS and KPSS, whose null
        distributions are only tabulated at a few points.
    null : str
        ``"unit root"``, or ``"stationarity"`` for KPSS -- there ``reject``
        is evidence *of* a unit root.
    z_rho : float or None
        Phillips-Perron: the adjusted ``n (rho - 1)`` statistic. ADF: the
        coefficient statistic ``n rho_diff / (1 - zeta_1 - ... - zeta_p)``
        with ``zeta_j`` the coefficients of the lagged differences
        (Hayashi's ``rho^mu`` / ``rho^tau``; ``n rho_diff`` without lags).
        None for DF-GLS and KPSS.
    critical_values : dict
        ``{"1%": ..., "5%": ..., "10%": ...}`` for this sample size (and,
        for DF-GLS, this lag order).
    reject : bool
        Whether the null is rejected at ``alpha``.
    lags : int
        Lagged differences in the test regression; for Phillips-Perron and
        KPSS, the Newey-West truncation lag.
    lag_selection : str
        ``"fixed"`` or the rule that chose ``lags``.
    n_obs : int
        Observations in the test regression.
    rho, se : float
        Coefficient on the lagged level and its standard error. The
        regression differs by test: for ADF and DF-GLS the dependent
        variable is the *difference*, ``dy[t] = rho * y[t-1] + ...``, so
        ``rho`` is near 0 under a unit root; for Phillips-Perron it is the
        *level*, ``y[t] = rho * y[t-1] + ...``, so ``rho`` is near 1 (the
        number Stata's ``pperron`` prints). The two are one apart and
        share the standard error; ``rho_level`` and ``rho_diff`` name
        them without ambiguity. ``nan`` for KPSS.
    rho_level, rho_diff : float
        The coefficient on ``y[t-1]`` when the dependent variable is
        ``y[t]`` (``rho_level``, 1 under a unit root) and when it is
        ``dy[t]`` (``rho_diff = rho_level - 1``, 0 under a unit root),
        whichever regression the test ran. ``nan`` for KPSS.
    trend : str
        ``"n"``, ``"c"``, ``"ct"`` or ``"drift"``.
    lag_table : pandas.DataFrame or None
        With ``common_sample=True``: ``statistic``, ``rho``, ``se`` and
        ``n_obs`` of every lag order ``0 .. max_lags``, each estimated on
        the sample of the largest order (the table Stata's ``dfgls``
        prints, which starts at lag 1). For DF-GLS also ``sic``, ``maic``,
        ``rmse`` and ``last_lag_pvalue``, Stata's ``dfgls`` columns (the
        last is ``nan`` at lag 0, which has no lagged difference). Stata
        searches lags ``1 .. max_lags`` only: its choices are
        ``lag_table.loc[1:, "sic"].idxmin()``,
        ``lag_table.loc[1:, "maic"].idxmin()`` and the largest lag with
        ``last_lag_pvalue < 0.10`` (Ng-Perron sequential t; none if no lag
        qualifies). ``None`` otherwise.
    regression : pandas.DataFrame or None
        The test regression (Stata ``dfuller, regress`` /
        ``pperron, regress``): ``coef``, ``se``, ``t`` and a two-sided
        ``pvalue`` from ``t(n - k)`` for the rows ``L.y``, ``LD.y``,
        ``L2D.y`` ..., ``trend``, ``const``. The dependent variable is
        ``D.y`` for ADF and DF-GLS (DF-GLS: the GLS-detrended series, no
        deterministic terms) and ``y`` for Phillips-Perron. ``trend`` counts
        from 0 at the first observation, as Stata's ``_trend`` does, so the
        constant matches Stata's ``_cons``. The p-value of ``L.y`` here is
        the ordinary regression p-value, not the unit-root test's.
        ``None`` for KPSS.

    Notes
    -----
    This is a test result, so it has no ``params``. ``regression`` holds
    the coefficients of the test regression, and ``tidy()`` gives the test
    as one row (``term``, ``statistic``, ``p_value``, ...).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> walk = pd.DataFrame({"y": np.cumsum(rng.normal(size=200))})
    >>> res = sp.unitroot(walk, "y", lags=1)
    >>> type(res).__name__
    'UnitRootResult'
    >>> sorted(res.critical_values)
    ['1%', '10%', '5%']
    >>> res.lags
    1
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = (
        "dickey1979distribution",
        "elliott1996efficient",
    )

    def __init__(
        self,
        *,
        test: str,
        statistic: float,
        pvalue: Optional[float],
        critical_values: Dict[str, float],
        reject: bool,
        alpha: float,
        lags: int,
        lag_selection: str,
        n_obs: int,
        rho: float,
        se: float,
        trend: str,
        ic_table: Optional[pd.DataFrame] = None,
        null: str = "unit root",
        z_rho: Optional[float] = None,
        lag_table: Optional[pd.DataFrame] = None,
        regression: Optional[pd.DataFrame] = None,
    ) -> None:
        self.test = test
        self.method = f"{test} unit-root test"
        self.statistic = statistic
        self.pvalue = pvalue
        self.critical_values = critical_values
        self.reject = reject
        self.alpha = alpha
        self.lags = lags
        self.lag_selection = lag_selection
        self.n_obs = n_obs
        self.rho = rho
        # Phillips-Perron regresses the level on its lag, the Dickey-Fuller
        # tests the difference: the same coefficient, one apart
        if test == "Phillips-Perron":
            self.rho_level, self.rho_diff = float(rho), float(rho) - 1.0
        else:
            self.rho_level, self.rho_diff = float(rho) + 1.0, float(rho)
        self.se = se
        self.trend = trend
        self.ic_table = ic_table
        self.null = null
        self.z_rho = z_rho
        #: with ``common_sample=True``: statistic, rho, se and n_obs of every
        #: lag order ``0 .. max_lags`` on the sample of the largest one
        self.lag_table = lag_table
        #: coefficient table of the test regression (None for KPSS)
        self.regression = regression

    def summary(self) -> str:
        long_run = self.test in ("Phillips-Perron", "KPSS")
        head = f"{self.test} test for " + (
            "stationarity" if self.null == "stationarity" else "a unit root"
        )
        cv = "   ".join(f"{k}: {v:.3f}" for k, v in self.critical_values.items())
        lines = [
            head,
            "=" * len(head),
            (
                "H0: the series is stationary"
                if self.null == "stationarity"
                else "H0: the series has a unit root"
            ),
            f"Deterministic terms : {_TREND_LABEL[self.trend]}",
            (
                f"Newey-West lags     : {self.lags} ({self.lag_selection})"
                if long_run
                else f"Lagged differences  : {self.lags} ({self.lag_selection})"
            ),
            f"Observations        : {self.n_obs}",
            "",
            f"Test statistic      : {self.statistic:.4f}",
            f"Critical values     : {cv}",
        ]
        if self.z_rho is not None:
            lines.insert(-1, f"Z(rho)              : {self.z_rho:.4f}")
        if np.isfinite(self.rho_level):
            lines.append(
                f"Coefficient on y[t-1]: {self.rho_level:.4f} in levels, "
                f"{self.rho_diff:.4f} in differences (rho reports the "
                + ("former" if self.test == "Phillips-Perron" else "latter")
                + ")"
            )
        if self.pvalue is not None:
            if self.trend == "drift" and self.regression is not None:
                df = self.regression.attrs.get("df_resid")
                label = f"p-value, t({df})"
                lines.append(f"{label:<20}: {self.pvalue:.4f}")
            else:
                lines.append(f"MacKinnon p-value   : {self.pvalue:.4f}")
        verdict = "rejected" if self.reject else "not rejected"
        what = "Stationarity" if self.null == "stationarity" else "Unit root"
        lines.append(f"{what} {verdict} at the {100 * self.alpha:g}% level.")
        if self.regression is not None:
            dep = self.regression.attrs.get("dependent", "D.y")
            lines += [
                "",
                f"Test regression (dependent variable {dep}):",
                self.regression.to_string(float_format=lambda v: f"{v:.6g}"),
            ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"UnitRootResult({self.test}: statistic={self.statistic:.4f}, "
            f"lags={self.lags}, reject={self.reject})"
        )


def _series(
    data: Union[pd.DataFrame, pd.Series, np.ndarray], y: Optional[str], time: Any
) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        if y is None:
            raise MethodIncompatibility(
                "unitroot: pass y=<column> when data is a DataFrame.",
                recovery_hint="sp.unitroot(df, 'gdp')",
            )
        shown = {"columns": [str(c) for c in data.columns][:20]}
        check_columns(
            data,
            {"y": y},
            message=f"unitroot: column {y!r} is not in data.",
            extra_diagnostics=shown,
        )
        check_columns(
            data,
            {"time": time},
            message=f"unitroot: time column {time!r} is not in data.",
            extra_diagnostics=shown,
        )
        frame = data
        if time is not None:
            if data[time].isna().any():
                raise MethodIncompatibility(
                    f"unitroot: {int(data[time].isna().sum())} rows have a "
                    f"missing value in the time column {time!r}; their place "
                    "in the series is not known.",
                    recovery_hint="Fill the dates or drop those rows first.",
                )
            from .var import _refuse_repeated_dates

            _refuse_repeated_dates(data[time], time, "unitroot")
            frame = data.sort_values(time, kind="stable")
        else:
            require_time_order(data.index, fn="unitroot")
        values = frame[y].to_numpy(dtype=float)
    else:
        if isinstance(data, pd.Series):
            require_time_order(data.index, fn="unitroot")
        values = np.asarray(data, dtype=float).ravel()
    keep = np.flatnonzero(~np.isnan(values))
    if keep.size == 0:
        raise DataInsufficient(
            "unitroot: the series has no non-missing values.",
            recovery_hint="Check the column.",
        )
    values = values[keep[0] : keep[-1] + 1]
    if np.isnan(values).any():
        raise MethodIncompatibility(
            "unitroot: the series has missing values between its first and "
            "last observation; lags are not defined across a gap.",
            recovery_hint="Fill or drop the gap deliberately, or test the "
            "longest complete stretch.",
            diagnostics={"n_missing": int(np.isnan(values).sum())},
        )
    if not np.isfinite(values).all():
        raise MethodIncompatibility(
            "unitroot: the series has infinite values.",
            recovery_hint="Remove or correct them (a logarithm of zero?).",
            diagnostics={"n_infinite": int(np.isinf(values).sum())},
        )
    # constant to rounding, relative to the size of the values
    if np.ptp(values) <= 1e-12 * np.max(np.abs(values)):
        raise DataInsufficient(
            "unitroot: the series is constant; the test regression is "
            "singular and no statistic is defined.",
            recovery_hint="Check the column: a constant has no dynamics to test.",
            diagnostics={"n_obs": int(values.size)},
        )
    return np.asarray(values, dtype=float)


def _gls_detrend(y: np.ndarray, trend: str) -> np.ndarray:
    """Remove the constant / trend by GLS under the local alternative."""
    T = y.size
    a = 1.0 + _CBAR[trend] / T
    z: np.ndarray = np.ones((T, 1))
    if trend == "ct":
        z = np.column_stack([np.ones(T), np.arange(1.0, T + 1.0)])
    yq = np.concatenate([y[:1], y[1:] - a * y[:-1]])
    zq = np.vstack([z[:1], z[1:] - a * z[:-1]])
    delta = _lstsq(zq, yq, rcond=None)[0]
    return np.asarray(y - z @ delta)


def _fit(series: np.ndarray, lags: int, trend: str) -> Dict[str, Any]:
    try:
        return _adf_unit(series, lags, trend, dfcor=True)
    except np.linalg.LinAlgError as exc:
        raise DataInsufficient(
            f"unitroot: {series.size} observations are too few for a test "
            f"regression with {lags} lagged differences ({exc}).",
            recovery_hint="Use fewer lags or a longer series.",
            diagnostics={"n_obs": int(series.size), "lags": int(lags)},
        ) from exc


def _select_lags(
    series: np.ndarray, trend: str, max_lags: int, criterion: str
) -> Tuple[int, pd.DataFrame]:
    """Pick the lag order by AIC / BIC on the common sample of ``max_lags``."""
    rows = []
    for p in range(max_lags + 1):
        # drop the first (max_lags - p) points so every p uses the same rows
        fit = _fit(series[max_lags - p :], p, trend)
        n, k = fit["n"], fit["K"]
        base = np.log(fit["rss"] / n)
        rows.append(
            {
                "lags": p,
                "aic": base + 2.0 * k / n,
                "bic": base + np.log(n) * k / n,
                "n_obs": n,
            }
        )
    table = pd.DataFrame(rows).set_index("lags")
    return int(table[criterion].idxmin()), table


def unitroot(
    data: Union[pd.DataFrame, pd.Series, np.ndarray],
    y: Optional[str] = None,
    *,
    test: str = "adf",
    trend: str = "c",
    lags: Union[int, str] = "aic",
    max_lags: Optional[int] = None,
    time: Optional[str] = None,
    alpha: float = 0.05,
    common_sample: bool = False,
    critical_values: Literal["mackinnon", "fuller"] = "mackinnon",
) -> UnitRootResult:
    """Unit-root test for one series: ADF, DF-GLS, Phillips-Perron or KPSS.

    Equivalent to Stata's ``dfuller`` / ``dfgls`` / ``pperron`` / ``kpss``,
    R's ``urca::ur.df`` / ``urca::ur.ers`` / ``urca::ur.pp`` /
    ``urca::ur.kpss`` and ``statsmodels.tsa.stattools.adfuller`` / ``kpss``.

    Parameters
    ----------
    data : pandas.DataFrame, pandas.Series or array
        The series, in time order (or pass ``time=``). Leading and trailing
        missing values are trimmed; a gap inside the series is an error.
    y : str, optional
        Column to test when ``data`` is a DataFrame.
    test : {"adf", "dfgls", "pp", "kpss", "ers"}, default "adf"
        ``"dfgls"`` is the Elliott-Rothenberg-Stock test, more powerful when
        the largest root is near one. ``"pp"`` is the Phillips-Perron test:
        the Dickey-Fuller regression without lagged differences, corrected
        for serial correlation by a Newey-West long-run variance.
        ``"kpss"`` is the Kwiatkowski-Phillips-Schmidt-Shin test, whose
        **null is stationarity** (around a constant with ``trend="c"``,
        around a linear trend with ``"ct"``): there ``reject=True`` is
        evidence of a unit root. ``"ers"`` is the Elliott-Rothenberg-Stock
        point-optimal test ``P_T`` (``urca::ur.ers(type="P-test")``):
        ``[S(a) - a S(1)] / omega^2`` from the GLS step of DF-GLS, with
        ``omega^2`` the autoregressive spectral density at zero from the
        ADF regression with a constant and ``lags`` lagged differences;
        it rejects for **small** values, against the critical values of
        Elliott, Rothenberg and Stock (1996, Table I) for the nearest
        sample size (urca's rows). Its ``lags`` is an integer or
        ``"bic"`` / ``"aic"`` (R's criteria over ``1 .. max_lags``, each
        order on its own sample, ``max_lags`` 4 by default: urca's rule;
        the default ``"aic"`` means AIC there); ``pvalue`` is None.
    trend : {"c", "ct", "n", "drift"}, default "c"
        Deterministic terms under the alternative: a constant, a constant
        and a linear trend, or nothing (``"n"``: ADF, as Stata's
        ``dfuller, noconstant``, and Phillips-Perron, as ``pperron,
        noconstant``; not DF-GLS or KPSS). Use ``"ct"`` for a series that
        visibly trends. ``"drift"`` (ADF only) is Stata's ``dfuller,
        drift``: the same regression and statistic as ``"c"``, but the null
        is a random walk *with* drift, under which the statistic is
        asymptotically normal, so the p-value and critical values come from
        ``t(n - k)`` instead of the Dickey-Fuller distribution.
    lags : int or {"aic", "bic", "auto", "hobijn", "maic", "sic", "seqt"}, default "aic"
        Lagged differences in the test regression. An information criterion
        searches ``0 .. max_lags`` on the common sample those regressions
        share, then the test is run on every observation the chosen order
        allows. Stata's ``dfuller`` default is ``lags=0``. For ``"pp"``
        and ``"kpss"`` this is the Newey-West truncation lag instead:
        an integer, or the default (``"aic"`` as left unset, or
        ``"auto"``) for the rule ``floor(4 (T/100)^(2/9))`` for
        Phillips-Perron (Stata's ``pperron``), ``floor(4 (T/100)^(1/4))``
        for KPSS (the ``l4`` rule of the original paper and of R's
        ``tseries::kpss.test``). KPSS also takes ``"hobijn"``, the
        automatic bandwidth of Hobijn, Franses and Ooms computed from the
        KPSS residuals (statsmodels ``kpss(nlags="auto")``); see Notes for
        how Stata's SSC ``kpss, auto`` differs. DF-GLS also takes the three
        rules Stata's ``dfgls`` reports, each searching ``1 .. max_lags``
        on the common sample of ``max_lags``: ``"maic"`` (Ng-Perron's
        modified AIC, ``r(maiclag)``), ``"sic"`` (Stata's SIC,
        ``r(siclag)``) and ``"seqt"`` (Ng-Perron's sequential t: the
        largest order whose last lagged difference has p < 0.10,
        ``r(optlag)``; 0 when no order qualifies, where Stata reports
        -1). Their criteria are in ``result.ic_table``. ADF takes
        ``"seqt"`` as the general-to-specific rule of Ng and Perron that
        Hayashi (section 9.4) recommends: starting from ``max_lags``, drop
        the last lagged difference while its ``|t| < 1.645``, every order
        fitted on the common sample of ``max_lags`` (0 when no order
        qualifies); ``result.ic_table`` holds each order's ``last_lag_t``. With
        ``common_sample=True`` the statistic is the row of Stata's table
        for the chosen order; without it, the chosen order is re-run on
        every observation it allows, as for ``"aic"`` / ``"bic"``.
    max_lags : int, optional
        Upper end of the search. Default: Schwert's (1989) rule
        ``floor(12 * (T / 100) ** 0.25)``, the rule of Stata's ``dfgls``.
        statsmodels ``adfuller(autolag="AIC")`` rounds up instead,
        ``ceil(12 * (T / 100) ** 0.25)`` capped at ``T // 2 - 1 - d``
        with ``d`` the number of deterministic terms (0, 1 or 2); pass
        that number as ``max_lags`` to reproduce its choice.
    time : str, optional
        Column to sort a DataFrame by first.
    alpha : float, default 0.05
        Level for ``result.reject``. DF-GLS supports 0.01, 0.05 and 0.10;
        KPSS also 0.025.
    common_sample : bool, default False
        ADF and DF-GLS only. ``False`` runs the test regression on every
        observation its lag order allows. ``True`` runs it on the sample
        the regression with ``max_lags`` lagged differences can use,
        whatever the lag order: the first ``max_lags - lags`` usable
        observations are left out (for DF-GLS the series is still
        detrended on all of it). This is what Stata's ``dfgls y,
        maxlag(k)`` prints for every lag order ``1 .. k``:
        ``sp.unitroot(y, test="dfgls", trend="ct", lags=j, max_lags=k,
        common_sample=True)`` is its row ``j``. With an integer ``lags``
        it needs ``max_lags`` (at least ``lags``). The statistic of every
        order ``0 .. max_lags`` on that sample is in ``result.lag_table``.
        The two choices agree when ``lags == max_lags``.
    critical_values : {"mackinnon", "fuller"}, default "mackinnon"
        ADF only: where the critical values, and ``reject`` at 1%, 5% and
        10%, come from. ``"mackinnon"`` is MacKinnon's (2010) response
        surface, as in statsmodels; ``"fuller"`` is the table Stata's
        ``dfuller`` prints, interpolated between its sample sizes as there.
        The statistic and the p-value do not depend on it, and neither does
        ``trend="drift"``, whose values come from the t distribution.

    Returns
    -------
    UnitRootResult

    Raises
    ------
    MethodIncompatibility
        Unknown ``test`` / ``trend`` / lag rule, ``trend="n"`` with DF-GLS
        or KPSS, ``trend="drift"`` with a test other than ADF,
        a gap or an infinite value in the series, a missing value in
        ``time``, or a DF-GLS level other than 1%, 5%, 10%.
    DataInsufficient
        Too few observations for the requested lag order, a constant
        series, or a series the test regression fits exactly.

    Notes
    -----
    Rejecting means the data are unlikely under a unit root. Not rejecting
    is not evidence of a unit root: these tests have little power against a
    root of, say, 0.95 in a few decades of quarterly data.

    The ADF critical values are MacKinnon's response surface, not the
    interpolated Fuller table Stata prints, so they differ in the second
    decimal; the statistic is identical. ``critical_values="fuller"`` gives
    Stata's.

    ``lags="hobijn"`` follows the published rule and statsmodels. Stata's
    user-written ``kpss, auto`` (C F Baum, SSC, version 1.2.3) adds the
    autocovariance sums *before* dividing them by ``T`` to the residual
    variance *after* dividing, and sums the autocovariances only over the
    rows where all ``floor(T^(2/9))`` lags exist; its lag therefore differs
    from this one whenever the autocovariances are not negligible (on a
    150-observation random walk it picks 9 where the rule picks 8). The
    statistic at a given lag is the same as Stata's ``kpss, maxlag()``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=300)
    >>> df = pd.DataFrame({"walk": np.cumsum(e)})
    >>> df["ar"] = 0.0
    >>> for t in range(1, 300):
    ...     df.loc[t, "ar"] = 0.5 * df.loc[t - 1, "ar"] + e[t]
    >>> bool(sp.unitroot(df, "walk").reject)
    False
    >>> bool(sp.unitroot(df, "ar").reject)
    True
    >>> gls = sp.unitroot(df, "ar", test="dfgls", lags=1)
    >>> gls.test
    'DF-GLS'

    References
    ----------
    [@dickey1979distribution],
    [@said1984testing],
    [@elliott1996efficient],
    [@mackinnon1994approximate],
    [@schwert1989tests],
    [@phillips1988testing],
    [@kwiatkowski1992testing],
    [@ng2001lag]
    """
    test_key = str(test).lower().replace("-", "").replace("_", "")
    test_key = {"pperron": "pp", "phillipsperron": "pp"}.get(test_key, test_key)
    if test_key not in ("adf", "dfgls", "pp", "kpss", "ers"):
        raise MethodIncompatibility(
            f"unitroot: unknown test {test!r}.",
            recovery_hint="Use test='adf', 'dfgls', 'pp', 'kpss' or 'ers'.",
        )
    if trend not in ("n", "c", "ct", "drift"):
        raise MethodIncompatibility(
            f"unitroot: unknown trend {trend!r}.",
            recovery_hint="Use 'c' (constant), 'ct' (constant and trend), "
            "'n' (none) or 'drift' (ADF with a t-distribution p-value).",
        )
    if trend == "drift" and test_key != "adf":
        raise MethodIncompatibility(
            f"unitroot: trend='drift' is the ADF test of Stata's dfuller, "
            f"drift; it is not defined for test={test!r}.",
            recovery_hint="Use test='adf' with trend='drift', or trend='c'.",
        )
    if test_key == "dfgls" and trend == "n":
        raise MethodIncompatibility(
            "unitroot: DF-GLS removes a constant or a trend by GLS; there is "
            "no trend='n' version.",
            recovery_hint="Use test='adf', trend='n', or trend='c'.",
        )
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"unitroot: alpha must be in (0, 1), got {alpha!r}.",
            recovery_hint="Use 0.01, 0.05 or 0.10.",
        )
    level = int(round(100 * alpha))
    tabulated = abs(100 * alpha - level) < 1e-9 and level in _LEVELS
    if test_key == "dfgls" and not tabulated:
        raise MethodIncompatibility(
            "unitroot: DF-GLS critical values are tabulated at the 1%, 5% "
            f"and 10% levels only, not alpha={alpha!r}.",
            recovery_hint="Use alpha=0.01, 0.05 or 0.10.",
        )

    if not isinstance(common_sample, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"unitroot: common_sample must be True or False, got {common_sample!r}.",
            recovery_hint="Pass common_sample=True with max_lags=k.",
        )
    if common_sample and test_key in ("pp", "kpss", "ers"):
        raise MethodIncompatibility(
            "unitroot: common_sample applies to the tests with lagged "
            "differences (test='adf' or 'dfgls'); Phillips-Perron and KPSS "
            "have one regression sample.",
            recovery_hint="Drop common_sample=True.",
        )

    if critical_values not in ("mackinnon", "fuller"):
        raise MethodIncompatibility(
            f"unitroot: unknown critical_values {critical_values!r}.",
            recovery_hint="Use 'mackinnon' (response surface) or 'fuller' "
            "(the interpolated table of Stata's dfuller).",
        )
    if critical_values == "fuller" and test_key != "adf":
        raise MethodIncompatibility(
            "unitroot: critical_values='fuller' is the Dickey-Fuller table of "
            f"the ADF test; it does not apply to test={test!r}.",
            recovery_hint="Use test='adf', or drop critical_values=.",
        )

    series = _series(data, y, time)
    T = series.size
    if test_key in ("pp", "kpss"):
        return _long_run_test(test_key, series, trend, lags, alpha, tabulated, level)
    if test_key == "ers":
        from ._unit_root_ers import ers_result

        return ers_result(series, trend, lags, max_lags, alpha, tabulated, level)
    if test_key == "dfgls":
        series = _gls_detrend(series, trend)
        reg_trend = "n"
    else:
        # dfuller, drift runs the regression with a constant
        reg_trend = "c" if trend == "drift" else trend

    if isinstance(lags, str):
        criterion = lags.lower()
        if (
            criterion in DFGLS_LAG_RULES
            and test_key != "dfgls"
            and (criterion != "seqt")
        ):
            raise MethodIncompatibility(
                f"unitroot: lags={lags!r} is a lag rule of Stata's dfgls "
                f"(Ng-Perron); it is not defined for test={test!r}.",
                recovery_hint="Use test='dfgls', or lags='aic' / 'bic'.",
            )
        if criterion not in ("aic", "bic") + DFGLS_LAG_RULES:
            raise MethodIncompatibility(
                f"unitroot: unknown lag rule {lags!r}.",
                recovery_hint="Pass an integer, 'aic', 'bic' or 'seqt' "
                "(DF-GLS also 'maic' or 'sic').",
            )
        if max_lags is None:
            max_lags = int(np.floor(12.0 * (T / 100.0) ** 0.25))
        # keep the widest regression estimable
        max_lags = max(0, min(int(max_lags), (T - 6) // 3))
        if criterion == "seqt" and test_key == "adf":
            from ._unit_root_ers import sequential_t

            chosen, ic_table = sequential_t(series, reg_trend, max_lags)
            selection: str = "sequential t (|t| >= 1.645)"
        elif criterion in DFGLS_LAG_RULES:
            ic_table = dfgls_lag_criteria(series, max_lags)
            chosen = dfgls_stata_lag(ic_table, criterion)
            selection = {"maic": "MAIC", "sic": "SIC", "seqt": "Ng-Perron seq t"}[
                criterion
            ]
        else:
            chosen, ic_table = _select_lags(series, reg_trend, max_lags, criterion)
            selection = criterion.upper()
    else:
        chosen, ic_table, selection = int(lags), None, "fixed"
        if chosen < 0:
            raise MethodIncompatibility(
                f"unitroot: lags must be non-negative, got {lags!r}.",
                recovery_hint="Pass lags=0 for the plain Dickey-Fuller test.",
            )

    lag_table: Optional[pd.DataFrame] = None
    if common_sample:
        if max_lags is None:
            raise MethodIncompatibility(
                "unitroot: common_sample=True needs max_lags, the lag order "
                "whose regression sample every other order is run on.",
                recovery_hint="Pass max_lags=k (Stata: dfgls y, maxlag(k)).",
            )
        widest = int(max_lags)
        if widest < chosen:
            raise MethodIncompatibility(
                f"unitroot: max_lags={max_lags!r} is below lags={chosen}; the "
                "common sample is that of the largest lag order.",
                recovery_hint="Pass max_lags >= lags.",
            )
        # drop the first (widest - p) points so every order uses the rows
        # of the widest regression (as ``_select_lags`` does)
        fits = {p: _fit(series[widest - p :], p, reg_trend) for p in range(widest + 1)}
        fit = fits[chosen]
        lag_table = pd.DataFrame(
            {
                "statistic": [float(f["t"]) for f in fits.values()],
                "rho": [float(f["rho"]) for f in fits.values()],
                "se": [float(f["se"]) for f in fits.values()],
                "n_obs": [int(f["n"]) for f in fits.values()],
            },
            index=pd.Index(list(fits), name="lags"),
        )
        if test_key == "dfgls":
            lag_table = lag_table.join(dfgls_lag_criteria(series, widest))
        fit_series, origin = series[widest - chosen :], widest - chosen
        fit = fits[chosen]
    else:
        fit_series, origin = series, 0
        fit = _fit(series, chosen, reg_trend)
    regression = regression_table(fit_series, chosen, reg_trend, trend_origin=origin)
    stat, n = float(fit["t"]), int(fit["n"])
    z_rho: Optional[float] = None
    if test_key == "adf":
        zeta = float(
            regression.loc[
                [("LD.y" if j == 1 else f"L{j}D.y") for j in range(1, chosen + 1)],
                "coef",
            ].sum()
        )
        z_rho = float(n * float(fit["rho"]) / (1.0 - zeta))
    pvalue: Optional[float]
    if test_key == "adf" and trend == "drift":
        pvalue, cvs = drift_inference(stat, n - int(fit["K"]), _LEVELS)
        reject = bool(stat < cvs[f"{level}%"]) if tabulated else bool(pvalue < alpha)
        name = "ADF"
    elif test_key == "adf":
        case = {"n": "nc", "c": "c", "ct": "ct"}[trend]
        if critical_values == "fuller":
            cvs = {f"{lv}%": fuller_cv(case, lv, n) for lv in _LEVELS}
        else:
            cvs = {f"{lv}%": float(mackinnon_cv(case, 1, lv, n)) for lv in _LEVELS}
        adf_p = float(mackinnon1994_pvalue(stat, trend))
        pvalue = adf_p
        reject = bool(stat < cvs[f"{level}%"]) if tabulated else bool(adf_p < alpha)
        name = "ADF"
    else:
        if T < DFGLS_MIN_T or chosen > 12:
            warnings.warn(
                f"unitroot: DF-GLS critical values were fitted for series of "
                f"at least {DFGLS_MIN_T} observations and at most 12 lags; "
                f"at T={T}, lags={chosen} they are extrapolated.",
                AssumptionWarning,
                stacklevel=2,
            )
        cvs = {f"{lv}%": float(dfgls_cv(trend, lv, T, chosen)) for lv in _LEVELS}
        pvalue = None
        reject = bool(stat < cvs[f"{level}%"])
        name = "DF-GLS"

    return UnitRootResult(
        test=name,
        statistic=stat,
        pvalue=pvalue,
        critical_values=cvs,
        reject=reject,
        alpha=float(alpha),
        lags=chosen,
        lag_selection=selection,
        n_obs=n,
        rho=float(fit["rho"]),
        se=float(fit["se"]),
        trend=trend,
        ic_table=ic_table,
        lag_table=lag_table,
        regression=regression,
        z_rho=z_rho,
    )


def _long_run_test(
    test_key: str,
    series: np.ndarray,
    trend: str,
    lags: Union[int, str],
    alpha: float,
    tabulated: bool,
    level: int,
) -> UnitRootResult:
    """Phillips-Perron and KPSS: the two tests built on a long-run variance."""
    T = series.size
    name = "Phillips-Perron" if test_key == "pp" else "KPSS"
    if test_key == "kpss" and trend == "n":
        raise MethodIncompatibility(
            "unitroot: KPSS tests stationarity around a constant or a trend; "
            "there is no trend='n' version.",
            recovery_hint="Use trend='c' or trend='ct'.",
        )
    if isinstance(lags, str):
        # "aic" is the default of sp.unitroot (it names the ADF rule): here
        # it means "not set". An information criterion does not choose a
        # Newey-West truncation lag, so other names are refused.
        if test_key == "kpss" and lags.lower() == "hobijn":
            Z = _deterministics(T, trend)
            resid = series - Z @ _lstsq(Z, series, rcond=None)[0]
            chosen = hobijn_lags(resid)
            selection = "Hobijn-Franses-Ooms automatic bandwidth"
        elif lags.lower() not in ("aic", "auto"):
            rule = (
                "floor(4 (T/100)^(2/9))"
                if test_key == "pp"
                else "floor(4 (T/100)^(1/4))"
            )
            raise MethodIncompatibility(
                f"unitroot: unknown lag rule {lags!r} for the {name} test.",
                recovery_hint="Pass an integer number of Newey-West lags, or "
                f"leave lags unset (or lags='auto') for the rule {rule}"
                + (", or lags='hobijn' (automatic)." if test_key == "kpss" else "."),
            )
        else:
            power = 2.0 / 9.0 if test_key == "pp" else 0.25
            chosen = int(np.floor(4.0 * (T / 100.0) ** power))
            selection = "Newey-West rule" if test_key == "pp" else "l4 rule"
    else:
        chosen, selection = int(lags), "fixed"
    if chosen < 0 or chosen >= T - 3:
        raise DataInsufficient(
            f"unitroot: {name} with {chosen} Newey-West lags is not defined "
            f"on {T} observations.",
            recovery_hint="Use fewer lags or a longer series.",
            diagnostics={"n_obs": int(T), "lags": int(chosen)},
        )
    if test_key == "pp":
        fit = pp_statistics(series, chosen, trend)
        stat, n = fit["z_t"], fit["n"]
        case = {"n": "nc", "c": "c", "ct": "ct"}[trend]
        cvs = {f"{lv}%": float(mackinnon_cv(case, 1, lv, n)) for lv in _LEVELS}
        pp_p = float(mackinnon1994_pvalue(stat, trend))
        reject = bool(stat < cvs[f"{level}%"]) if tabulated else bool(pp_p < alpha)
        return UnitRootResult(
            test=name, statistic=stat, pvalue=pp_p, critical_values=cvs,
            reject=reject, alpha=float(alpha), lags=chosen,
            lag_selection=selection, n_obs=n, rho=fit["rho"], se=fit["se"],
            trend=trend, z_rho=fit["z_rho"],
            regression=regression_table(series, 0, trend, level=True),
        )  # fmt: skip
    cvs = dict(KPSS_CV[trend])
    key = f"{100 * alpha:g}%"
    if key not in cvs:
        raise MethodIncompatibility(
            "unitroot: KPSS critical values are tabulated at the 1%, 2.5%, "
            f"5% and 10% levels only, not alpha={alpha!r}.",
            recovery_hint="Use alpha=0.01, 0.025, 0.05 or 0.10.",
        )
    out = kpss_statistic(series, chosen, trend)
    return UnitRootResult(
        test=name, statistic=out["stat"], pvalue=None, critical_values=cvs,
        reject=bool(out["stat"] > cvs[key]), alpha=float(alpha), lags=chosen,
        lag_selection=selection, n_obs=out["n"], rho=float("nan"),
        se=float("nan"), trend=trend, null="stationarity",
    )  # fmt: skip
