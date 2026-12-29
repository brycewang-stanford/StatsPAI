"""
Cointegration tests and estimation.

Provides Engle-Granger two-step procedure, Johansen test for
cointegration rank, and VECM estimation.

Equivalent to Stata's ``vecrank`` / ``vec`` and R's ``ca.jo()``.

References
----------
Engle, R.F. & Granger, C.W.J. (1987).
"Co-Integration and Error Correction: Representation, Estimation,
and Testing." *Econometrica*, 55(2), 251-276. [@engle1987integration]

Johansen, S. (1991).
"Estimation and Hypothesis Testing of Cointegration Vectors in
Gaussian Vector Autoregressive Models." *Econometrica*, 59(6),
1551-1580. [@johansen1991estimation]
"""

from typing import Any, List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from .var import _consecutive_rows, _require_independent_series

#: the five deterministic cases of the Johansen procedure, as printed
_TREND_CASES = {
    "n": "none",
    "rc": "constant restricted to the cointegrating relations",
    "c": "unrestricted constant",
    "rt": "trend restricted to the cointegrating relations, unrestricted constant",
    "ct": "unrestricted constant and trend",
}


class CointegrationResult(ResultProtocolMixin):
    """Results from cointegration test.

    Produced by :func:`engle_granger` (and the Johansen routine). Exposes
    the test statistic(s), critical values, estimated cointegration rank
    and a formatted ``.summary()``.

    This is a test result, so it has no ``params``. ``tidy()`` gives the
    test as a table, one row per null hypothesis; after :func:`johansen`
    the estimated cointegrating vectors are the columns of
    ``eigenvectors``. Coefficients with standard errors come from
    ``sp.vec`` (Stata ``vec``) or ``sp.cointreg``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> T = 200
    >>> x = np.cumsum(rng.normal(size=T))      # random walk
    >>> y = 2.0 * x + rng.normal(size=T)       # cointegrated with x
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.engle_granger(df, variables=["y", "x"])
    >>> type(res).__name__
    'CointegrationResult'
    >>> res.test_type
    'Engle-Granger'
    >>> res.n_vars
    2
    >>> isinstance(res.summary(), str)
    True

    References
    ----------
    [@engle1987integration]
    """

    def __init__(
        self,
        test_type: str,
        test_stats: Any,
        critical_values: list[float],
        rank: int,
        eigenvalues: Optional[np.ndarray],
        eigenvectors: Optional[np.ndarray],
        n_obs: int,
        n_vars: int,
        lags: int,
        pvalue: Optional[float] = None,
    ) -> None:
        self.pvalue = pvalue
        self.test_type = test_type
        self.test_stats = test_stats
        self.critical_values = critical_values
        self.rank = rank
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self.n_obs = n_obs
        self.n_vars = n_vars
        self.lags = lags
        # set by johansen(): observations entering the statistics, the level
        # of the critical values, the deterministic case, the variable names
        self.n_used: Optional[int] = None
        self.alpha: float = 0.05
        self.trend: Optional[str] = None
        self.var_names: list[str] = []
        #: Stata `vecrank, ic` table (Johansen only); see :func:`johansen`.
        self.ic_table: Optional[pd.DataFrame] = None
        #: exogenous columns partialled out (Johansen ``exog=`` / ``season=``)
        self.exog_names: list[str] = []

    @property
    def statistic(self) -> Any:
        """The test statistic under the name :class:`UnitRootResult` uses:
        the ADF ``t``-ratio of the residuals (a float) for Engle-Granger,
        the trace or maximum-eigenvalue statistics for ranks ``0 .. K-1``
        (an array) for Johansen. Same values as ``test_stats``."""
        if self.test_type == "Engle-Granger":
            return float(self.test_stats)
        return np.asarray(self.test_stats, dtype=float)

    def _engle_granger_critical_value(self) -> float:
        """The tabulated value at the level of the call."""
        column = {0.01: 0, 0.05: 1, 0.10: 2}[round(self.alpha, 2)]
        return float(self.critical_values[column])

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The test as a table, one row per null hypothesis.

        Columns: ``term`` (the null: ``"no cointegration"``, or ``"rank <=
        r"`` for the trace and ``"rank = r"`` for the maximum-eigenvalue
        test), ``statistic``, ``p_value`` (MacKinnon's for Engle-Granger,
        NaN for Johansen, whose distribution is tabulated),
        ``critical_value`` (at the ``alpha`` of the call) and ``reject``. ``conf_level`` is accepted for the
        common interface and must be left out: there is no interval.
        """
        if conf_level is not None:
            raise MethodIncompatibility(
                "CointegrationResult.tidy: a test has no confidence interval.",
                recovery_hint="Leave conf_level out.",
            )
        if self.test_type == "Engle-Granger":
            stats_ = np.array([float(self.test_stats)])
            crit = np.array([self._engle_granger_critical_value()])
            terms = ["no cointegration"]
            p = [np.nan if self.pvalue is None else float(self.pvalue)]
            reject = stats_ < crit
        else:
            stats_ = np.asarray(self.test_stats, dtype=float).ravel()
            crit = np.full(stats_.size, np.nan)
            given = np.asarray(self.critical_values, dtype=float).ravel()
            crit[: given.size] = given[: stats_.size]
            rel = "=" if "maxeig" in self.test_type else "<="
            terms = [f"rank {rel} {r}" for r in range(stats_.size)]
            p = [np.nan] * stats_.size
            reject = stats_ > crit
        return pd.DataFrame(
            {
                "term": terms,
                "statistic": stats_,
                "p_value": p,
                "critical_value": crit,
                "reject": reject,
            }
        )

    def __repr__(self) -> str:
        if self.test_type == "Engle-Granger":
            p = "" if self.pvalue is None else f", pvalue={self.pvalue:.4g}"
            return (
                f"CointegrationResult(Engle-Granger: statistic="
                f"{self.test_stats:.4f}{p}, lags={self.lags}, "
                f"cointegrated={bool(self.rank)})"
            )
        return (
            f"CointegrationResult({self.test_type}: rank={self.rank}, "
            f"n_vars={self.n_vars}, lags={self.lags})"
        )

    def summary(self) -> str:
        lines = [
            f"Cointegration Test: {self.test_type}",
            "=" * 65,
            f"Variables: {self.n_vars}   Lags: {self.lags}   N: {self.n_obs}",
            "",
        ]
        n_used = self.n_used
        if n_used is not None:
            # the statistics are scaled by the observations left after
            # differencing and lagging, not by the length of the series
            lines[2] += f"   Used: {n_used}"
        case = _TREND_CASES.get(str(self.trend))
        if case is not None and self.test_type != "Engle-Granger":
            lines.insert(3, f"Deterministic terms: {case}")

        if self.test_type == "Engle-Granger":
            lines.append(f"ADF test statistic: {self.test_stats:.4f}")
            if self.pvalue is not None:
                lines.append(f"MacKinnon p-value: {self.pvalue:.4f}")
            lines.append(
                f"Critical values (1%, 5%, 10%): "
                f"{self.critical_values[0]:.3f}, "
                f"{self.critical_values[1]:.3f}, "
                f"{self.critical_values[2]:.3f}"
            )
            reject = self.test_stats < self._engle_granger_critical_value()
            conclusion = "Cointegrated" if reject else "Not cointegrated"
            lines.append(f"Conclusion: {conclusion} at {100 * self.alpha:g}%")
        else:
            # the trace test's null is rank <= r, the maximum-eigenvalue
            # test's is rank = r
            maxeig = "maxeig" in self.test_type
            label = "Max-eig stat" if maxeig else "Trace stat"
            rel = "r = " if maxeig else "r <= "
            level = self.alpha
            cv_label = f"{100 * level:g}% CV"
            lines.append(
                f"{'H0: rank':>12s} {label:>12s}" f" {cv_label:>10s} {'Reject':>8s}"
            )
            lines.append("-" * 50)
            for i in range(self.n_vars):
                ts = self.test_stats[i] if i < len(self.test_stats) else np.nan
                cv = (
                    self.critical_values[i] if i < len(self.critical_values) else np.nan
                )
                reject = ts > cv if np.isfinite(ts) and np.isfinite(cv) else False
                lines.append(
                    f"{rel + str(i):>12s} {ts:>12.4f}"
                    f" {cv:>10.3f} {'Yes' if reject else 'No':>8s}"
                )

            lines.append(f"\nEstimated cointegration rank: {self.rank}")

        lines.append("=" * 65)
        return "\n".join(lines)


def engle_granger(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    lags: Optional[int] = None,
    trend: str = "c",
    alpha: float = 0.05,
) -> CointegrationResult:
    """
    Engle-Granger (1987) two-step cointegration test.

    Step 1: OLS regression of ``y`` (first variable) on the remaining
    variables and the deterministic terms selected by ``trend``.
    Step 2: augmented Dickey-Fuller regression on the step-1 residuals
    **without** deterministic terms,

    .. math:: \\Delta e_t = \\rho e_{t-1} + \\sum_{j=1}^{L} \\gamma_j
              \\Delta e_{t-j} + u_t ,

    whose ``t``-ratio on ``rho`` is the test statistic. This is the
    specification of Stata's ``egranger`` (Schaffer, SSC) and the one the
    MacKinnon critical values are tabulated for; the deterministic terms
    live in step 1 only.

    Parameters
    ----------
    data : pd.DataFrame
    variables : list of str
        Variables to test (first is dependent).
    lags : int, optional
        Number of lagged differences ``L`` in the step-2 regression
        (Stata ``egranger, lags()``). If None, uses the fixed rule
        ``int(4 * (n / 100) ** 0.25)``.
    trend : {'c', 'ct', 'ctt'}, default 'c'
        Deterministic terms in step 1: constant; constant + linear trend
        (``egranger, trend``); constant + linear + quadratic trend
        (``egranger, qtrend``). The trend is ``t = 0, 1, ...``.
    alpha : {0.01, 0.05, 0.10}, default 0.05
        Level at which ``rank`` (1 = cointegrated) is decided.

    Returns
    -------
    CointegrationResult
        ``test_stats`` is the ADF ``t``-ratio; ``critical_values`` the
        (1%, 5%, 10%) MacKinnon (2010) response-surface critical values for
        ``N = len(variables)`` series and ``T = n - 1`` (the ``egranger``
        convention); ``eigenvectors`` holds the step-1 coefficients
        (constant, regressors, trend terms); ``pvalue`` is MacKinnon's
        (1994) asymptotic p-value, the one statsmodels' ``coint`` reports,
        or None with more than six series, which his surfaces do not
        cover. The decision in ``rank`` uses the finite-sample critical
        value, so near a boundary it can disagree with ``pvalue < alpha``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> T = 200
    >>> x = np.cumsum(rng.normal(size=T))      # random walk
    >>> y = 2.0 * x + rng.normal(size=T)       # cointegrated with x
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.engle_granger(df, variables=["y", "x"])
    >>> res.test_type
    'Engle-Granger'
    >>> res.n_vars
    2
    >>> bool(res.rank in (0, 1))
    True
    >>> isinstance(res.summary(), str)
    True

    References
    ----------
    [@engle1987integration], [@mackinnon1994approximate]
    """
    from ._critvals import mackinnon_cv

    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    if trend not in ("c", "ct", "ctt"):
        raise MethodIncompatibility(
            "trend must be 'c', 'ct' or 'ctt' for engle_granger"
        )
    level_pct = {0.01: 1, 0.05: 5, 0.10: 10}.get(round(float(alpha), 2))
    if level_pct is None:
        raise MethodIncompatibility(
            "alpha must be 0.01, 0.05 or 0.10 (MacKinnon tabulates only these)"
        )
    k = len(variables)
    if not 2 <= k <= 12:
        raise MethodIncompatibility(
            "engle_granger needs 2..12 variables (MacKinnon 2010 tables)"
        )

    Z = _consecutive_rows(data[list(variables)], "engle_granger").to_numpy(dtype=float)
    y = Z[:, 0]
    X = Z[:, 1:]
    n = len(y)

    # Step 1: OLS with the deterministic terms
    tt = np.arange(n, dtype=float)
    det = [np.ones(n)]
    if trend in ("ct", "ctt"):
        det.append(tt)
    if trend == "ctt":
        det.append(tt**2)
    X_const = np.column_stack([det[0], X] + det[1:])
    beta = _lstsq(X_const, y, rcond=None)[0]
    residuals = y - X_const @ beta
    # A first variable that is an exact linear function of the others
    # leaves residuals of rounding size (root mean square below 1e-10 of
    # that of the series); a unit-root statistic of those means nothing.
    if not float(residuals @ residuals) > 1e-20 * float(y @ y):
        raise DataInsufficient(
            f"engle_granger: {variables[0]!r} is an exact linear function "
            "of the other variables and the deterministic terms, so the "
            "first-step residuals are rounding error.",
            recovery_hint="Cointegration is a question about distinct "
            "series; drop the redundant one.",
        )

    # Step 2: ADF on residuals, no deterministic terms
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** 0.25))
    lags = int(lags)
    if lags < 0:
        raise MethodIncompatibility("lags must be >= 0")

    dy = np.diff(residuals)
    y_lag = residuals[:-1]
    T = len(dy)
    # the regression of T - lags differences on the lagged residual and
    # ``lags`` lagged differences needs residual degrees of freedom
    if T - lags <= lags + 1:
        raise DataInsufficient(
            f"engle_granger: lags={lags} leaves {max(T - lags, 0)} "
            f"observation(s) for {lags + 1} coefficient(s) in the residual "
            f"unit-root regression ({n} observations).",
            recovery_hint="Use fewer lags or a longer series.",
            diagnostics={"n_obs": int(n), "lags": int(lags)},
        )
    max_lag = min(lags, T - 2)

    Y_adf = dy[max_lag:]
    n_adf = len(Y_adf)
    X_adf = y_lag[max_lag : max_lag + n_adf].reshape(-1, 1)
    for j in range(1, max_lag + 1):
        lag_slice = dy[max_lag - j : max_lag - j + n_adf]
        X_adf = np.column_stack([X_adf, lag_slice])

    beta_adf = _lstsq(X_adf, Y_adf, rcond=None)[0]
    resid_adf = Y_adf - X_adf @ beta_adf
    XtX_inv = np.linalg.inv(X_adf.T @ X_adf)
    se_rho = np.sqrt(np.sum(resid_adf**2) / (n_adf - X_adf.shape[1]) * XtX_inv[0, 0])
    adf_stat = float(beta_adf[0] / se_rho)

    # MacKinnon (2010) response surface, T = (step-1 observations) - 1
    cvs = [mackinnon_cv(trend, k, lvl, n - 1) for lvl in (1, 5, 10)]
    reject = adf_stat < cvs[(1, 5, 10).index(level_pct)]

    # MacKinnon (1994) asymptotic p-value. His surfaces stop at six series.
    pvalue: Optional[float] = None
    if k <= 6:
        from statsmodels.tsa.adfvalues import mackinnonp

        pvalue = float(mackinnonp(adf_stat, regression=trend, N=k))

    _result = CointegrationResult(
        test_type="Engle-Granger",
        test_stats=adf_stat,
        critical_values=cvs,
        rank=1 if reject else 0,
        eigenvalues=None,
        eigenvectors=beta,
        n_obs=n,
        n_vars=k,
        lags=max_lag,
        pvalue=pvalue,
    )
    _result.alpha = round(float(alpha), 2)
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.timeseries.engle_granger",
            params={
                "variables": list(variables) if variables else None,
                "lags": lags,
                "trend": trend,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


_JOHANSEN_TREND_ALIASES = {
    "n": "n",
    "none": "n",
    "rc": "rc",
    "rconstant": "rc",
    "c": "c",
    "constant": "c",
    "rt": "rt",
    "rtrend": "rt",
    "ct": "ct",
    "trend": "ct",
}


def _johansen_residuals(
    Y: np.ndarray, lags: int, case: str, exog: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Differences and lagged levels with the short-run dynamics and the
    unrestricted deterministic terms partialled out (``R0``, ``R1``), and
    the number of observations they hold.

    Restricted deterministic terms (``'rc'``, ``'rt'``) are the last
    column of ``R1``. ``exog`` (one row per row of ``Y``) is partialled
    out as well, dated like the differences.
    """
    T, k = Y.shape
    dY = np.diff(Y, axis=0)  # (T-1) x k
    Y_lag = Y[:-1]  # (T-1) x k

    T_eff = T - 1 - lags
    if T_eff < k + 1:
        raise DataInsufficient(
            "johansen: too few observations for the number of lags.",
            recovery_hint="Use fewer lags or a longer sample.",
        )

    dY_trim = dY[lags:]  # T_eff x k
    Y_lag_trim = Y_lag[lags:]  # T_eff x k
    # time index of the effective sample; any origin gives the same
    # statistics (a shift is absorbed by the constant)
    tt = np.arange(lags + 2, T + 1, dtype=float)

    lag_blocks: list[np.ndarray] = [
        dY[lags - j : T - 1 - j] for j in range(1, lags + 1)
    ]
    Z = np.hstack(lag_blocks) if lag_blocks else np.empty((T_eff, 0))
    if exog is not None and exog.shape[1] > 0:
        Z = np.column_stack([Z, exog[lags + 1 :]])

    # Deterministic terms: unrestricted ones enter Z (concentrated out),
    # restricted ones are appended to the lagged levels.
    if case in ("c", "rt", "ct"):
        Z = np.column_stack([Z, np.ones(T_eff)])
    if case == "ct":
        Z = np.column_stack([Z, tt])
    if case == "rc":
        Y_lag_trim = np.column_stack([Y_lag_trim, np.ones(T_eff)])
    elif case == "rt":
        Y_lag_trim = np.column_stack([Y_lag_trim, tt])

    if Z.shape[1] > 0:
        coefs0 = _lstsq(Z, dY_trim, rcond=None)[0]
        coefs1 = _lstsq(Z, Y_lag_trim, rcond=None)[0]
        R0 = dY_trim - Z @ coefs0
        R1 = Y_lag_trim - Z @ coefs1
    else:
        R0 = dY_trim
        R1 = Y_lag_trim
    return R0, R1, T_eff


def johansen(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    lags: int = 1,
    trend: str = "c",
    test: str = "trace",
    alpha: float = 0.05,
    exog: Optional[List[str]] = None,
    season: Optional[int] = None,
) -> CointegrationResult:
    """
    Johansen (1991) cointegration test.

    Tests for the cointegration rank using the trace or maximum
    eigenvalue test statistic.

    Equivalent to Stata's ``vecrank`` and R's ``urca::ca.jo()``.

    Parameters
    ----------
    data : pd.DataFrame
    variables : list of str
        Variables to test.
    lags : int, default 1
        Number of lagged **differences** in the VECM. This is Stata's
        ``vecrank, lags(p)`` minus one and ``ca.jo(K = lags + 1)``.
    trend : str, default 'c'
        Deterministic specification (Stata ``vecrank, trend()`` names in
        parentheses): ``'n'`` (``none``); ``'rc'`` (``rconstant``, constant
        restricted to the cointegrating space = ``ca.jo(ecdet="const")``);
        ``'c'`` (``constant``, unrestricted constant =
        ``ca.jo(ecdet="none")``); ``'rt'`` (``rtrend``, trend restricted to
        the cointegrating space, unrestricted constant =
        ``ca.jo(ecdet="trend")``); ``'ct'`` (``trend``, unrestricted
        constant and trend). Stata's long names are accepted as aliases.
    test : {'trace', 'maxeig'}, default 'trace'
    alpha : {0.05, 0.01}, default 0.05
        Level of the Osterwald-Lenum critical values (the table Stata's
        ``vecrank`` uses) that decide ``rank``.
    exog : list of str, optional
        Columns of ``data`` partialled out with the lagged differences
        (Stata's ``vecrank, sindicators()``, ``urca::ca.jo(dumvar=)``):
        seasonal or intervention dummies, dated like the differences.
    season : int, optional
        Add ``season - 1`` centred seasonal dummies, as
        ``urca::ca.jo(season=)``; the first row of ``data`` is the first
        season.

    Returns
    -------
    CointegrationResult
        ``test_stats[r]`` tests H0: rank <= r (r = 0..k-1);
        ``eigenvalues`` are the k largest squared canonical correlations;
        ``eigenvectors`` are the cointegrating vectors (columns), normalised
        so the first element is 1 (``ca.jo``'s ``@V`` convention; restricted
        cases carry the deterministic coefficient as the last row).
        ``ic_table`` is Stata's ``vecrank, ic`` table: one row per rank
        ``0 .. k`` with ``params``, ``ll``, ``eigenvalue``, ``sbic``,
        ``hqic`` and ``aic``; ``ic_table.attrs["selected"]`` maps each
        criterion to the rank that minimises it.

    Notes
    -----
    The critical values are those of the model without ``exog``. Centred
    seasonal dummies leave the asymptotic distribution unchanged; other
    dummies (a shift dummy, a broken trend) change it, and the tabulated
    values are then only a guide.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> trend = np.cumsum(rng.normal(size=200))  # common stochastic trend
    >>> df = pd.DataFrame({
    ...     'gdp': trend + rng.normal(scale=0.5, size=200),
    ...     'consumption': 0.8 * trend + rng.normal(scale=0.5, size=200),
    ...     'investment': 0.3 * trend + rng.normal(scale=0.5, size=200),
    ... })
    >>> result = sp.johansen(
    ...     df, variables=['gdp', 'consumption', 'investment'], lags=2)
    >>> type(result).__name__
    'CointegrationResult'
    >>> isinstance(result.summary(), str)
    True
    """
    from ._critvals import JOHANSEN_CV

    case = _JOHANSEN_TREND_ALIASES.get(str(trend).lower())
    if case is None:
        raise MethodIncompatibility(
            "trend must be one of 'n', 'rc', 'c', 'rt', 'ct' (or Stata's "
            "none / rconstant / constant / rtrend / trend)"
        )
    if test not in ("trace", "maxeig"):
        raise MethodIncompatibility("test must be 'trace' or 'maxeig'")
    alpha_key = round(float(alpha), 2)
    if alpha_key not in (0.05, 0.01):
        raise MethodIncompatibility(
            "alpha must be 0.05 or 0.01 (Osterwald-Lenum table)"
        )
    lags = int(lags)
    if lags < 0:
        raise MethodIncompatibility("lags must be >= 0")

    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()

    from ._coint_exog import levels_and_exog

    Y, extra, extra_names, _ = levels_and_exog(
        data, [str(v) for v in variables], exog, season, "johansen"
    )
    T, k = Y.shape
    # A series that is a linear combination of the others (or constant)
    # makes the moment matrices singular: the eigenvalue problem has no
    # solution to report.
    _require_independent_series(Y, variables, "johansen", constant=case != "n")

    if extra_names:
        from ._coint_exog import check_full_rank

        check_full_rank(
            np.column_stack(
                [np.diff(Y, axis=0)[lags - j : T - 1 - j] for j in range(1, lags + 1)]
                + [extra[lags + 1 :]]
                + ([np.ones((T - 1 - lags, 1))] if case in ("c", "rt", "ct") else [])
            ),
            extra_names,
            "johansen",
        )
    R0, R1, T_eff = _johansen_residuals(Y, lags, case, extra)

    S00 = R0.T @ R0 / T_eff
    S11 = R1.T @ R1 / T_eff
    S01 = R0.T @ R1 / T_eff
    S10 = S01.T

    # |lambda S11 - S10 S00^{-1} S01| = 0, solved in symmetric form
    C = np.linalg.cholesky(S11)
    Cinv = np.linalg.inv(C)
    Msym = Cinv @ S10 @ np.linalg.solve(S00, S01) @ Cinv.T
    Msym = (Msym + Msym.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(Msym)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    V = Cinv.T @ eigvecs[:, order]
    with np.errstate(divide="ignore", invalid="ignore"):
        V = V / V[0, :]

    eigenvalues = np.clip(eigvals[:k], 0.0, 1.0 - 1e-15)
    eigenvectors = V

    if test == "trace":
        test_stats = np.array(
            [-T_eff * np.sum(np.log(1 - eigenvalues[r:])) for r in range(k)]
        )
    else:
        test_stats = np.array([-T_eff * np.log(1 - eigenvalues[r]) for r in range(k)])

    table = JOHANSEN_CV[test][alpha_key][case]
    # critical value for H0 rank <= r is indexed by k - r
    cvs = [table[k - r - 1] if k - r <= len(table) else np.nan for r in range(k)]
    if k > len(table):
        import warnings

        warnings.warn(
            f"johansen: critical values are tabulated for k - r <= {len(table)}; "
            "the rank decision ignores hypotheses beyond the table.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Rank: first r whose statistic does not exceed its critical value
    rank = 0
    for r in range(k):
        if np.isfinite(cvs[r]) and test_stats[r] > cvs[r]:
            rank = r + 1
        else:
            break

    _result = CointegrationResult(
        test_type=f"Johansen ({test})",
        test_stats=test_stats,
        critical_values=cvs,
        rank=rank,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        n_obs=T,
        n_vars=k,
        lags=lags,
    )
    _result.n_used = int(T_eff)
    _result.alpha = float(alpha_key)
    _result.trend = case
    from ._vecrank_ic import rank_ic_table

    ic = rank_ic_table(S00, eigenvalues, T_eff, lags, case)
    if extra_names:
        # K coefficients per exogenous column (Stata's vecrank, ic)
        ic["params"] = ic["params"] + k * len(extra_names)
        logT = np.log(float(T_eff))
        for col, c in (("sbic", logT), ("hqic", 2.0 * np.log(logT)), ("aic", 2.0)):
            ic[col] = (-2.0 * ic["ll"] + c * ic["params"]) / float(T_eff)
        ic.attrs["selected"] = {
            c: int(ic.loc[ic[c].idxmin(), "rank"]) for c in ("sbic", "hqic", "aic")
        }
    _result.ic_table = ic
    _result.exog_names = list(extra_names)
    _result.var_names = [str(v) for v in variables]
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.timeseries.johansen",
            params={
                "variables": list(variables) if variables else None,
                "lags": lags,
                "trend": trend,
                "test": test,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
