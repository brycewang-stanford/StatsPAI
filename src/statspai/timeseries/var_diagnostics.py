"""What is read off a VAR besides its coefficients.

Lag-order selection before the fit (:func:`varsoc`), and after it the Wald
test that a lag can be dropped, the LM test for residual autocorrelation,
the stability condition, Granger causality and forecasts. The post-fit
pieces are methods of :class:`~statspai.timeseries.var.VARResult` and are
reachable through :func:`statspai.estat`.

Every statistic uses the maximum-likelihood residual covariance (divisor
``T``), which is what Stata's ``var`` suite reports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "varsoc",
    "lag_exclusion",
    "lm_autocorrelation",
    "stability",
    "granger_table",
    "forecast",
    "equation_table",
]


# ------------------------------------------------------------------ helpers
def _design(values: np.ndarray, lags: int, trend: str, skip: int) -> tuple:
    """``(Y, X)`` of a VAR(``lags``) whose first usable row is ``skip``."""
    n = values.shape[0]
    Y = values[skip:]
    parts = [values[skip - lag : n - lag] for lag in range(1, lags + 1)]
    T = Y.shape[0]
    if trend in ("c", "ct"):
        parts.append(np.ones((T, 1)))
    if trend == "ct":
        parts.append(np.arange(1, T + 1, dtype=float).reshape(-1, 1))
    X = np.hstack(parts) if parts else np.zeros((T, 0))
    return Y, X


def _ml_sigma(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    if X.shape[1]:
        resid = Y - X @ _lstsq(X, Y, rcond=None)[0]
    else:
        resid = Y
    return np.asarray(resid.T @ resid / Y.shape[0])


def _require_fit(result: Any) -> None:
    if getattr(result, "_B", None) is None or getattr(result, "_X", None) is None:
        raise MethodIncompatibility(
            "This diagnostic needs a VAR fitted by sp.var.",
            recovery_hint="Fit the model with sp.var(...) and pass the result.",
        )


# ---------------------------------------------------------- lag selection
def varsoc(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    maxlag: int = 4,
    trend: str = "c",
    alpha: float = 0.05,
    exog: Optional[Sequence[str]] = None,
    exog_lags: Optional[int] = None,
) -> pd.DataFrame:
    """Lag-order selection statistics for a VAR.

    Fits VAR(0) .. VAR(``maxlag``) on the same observations (the first
    ``maxlag`` are set aside for every model, so the likelihoods are
    comparable) and reports, for each order, the log likelihood, the
    likelihood-ratio test against the order below, the final prediction
    error and the Akaike, Hannan-Quinn and Schwarz criteria.

    Parameters
    ----------
    data : pandas.DataFrame
        The series, in time order.
    variables : sequence of str, optional
        Endogenous variables. Default: every numeric column.
    maxlag : int, default 4
        Highest order considered.
    trend : {'c', 'ct', 'n'}, default 'c'
        Deterministic terms: constant, constant and trend, or none.
    alpha : float, default 0.05
        Level of the sequential likelihood-ratio test.
    exog : sequence of str, optional
        Exogenous variables that enter every model contemporaneously
        (Stata ``varsoc, exog()``). A row in which only an exogenous
        variable is missing still supplies lags.
    exog_lags : int, optional
        Choose the number of lags of ``exog`` as well: every VARX(``p``,
        ``s``) with ``p <= maxlag`` and ``s <= exog_lags`` is fitted on the
        same observations, and the table is indexed by the pair ``(lag,
        exog_lag)`` (R ``MTS::VARXorder``). See Notes.

    Returns
    -------
    pandas.DataFrame
        Indexed by lag, with columns ``LL``, ``LR``, ``df``, ``p``, ``FPE``,
        ``AIC``, ``HQIC``, ``SBIC``. ``attrs['selected']`` maps each
        criterion to the order it picks: the minimum of FPE / AIC / HQIC /
        SBIC, and for ``LR`` the highest order whose test against the order
        below rejects. ``attrs['n']`` is the common number of observations.

    Notes
    -----
    The criteria are scaled by the number of observations, ``AIC = (-2 LL +
    2 m) / T`` with ``m`` the total number of coefficients, as in Stata's
    ``varsoc`` and Lütkepohl's text; R's ``vars::VARselect`` reports
    ``log|Sigma| + 2 m / T``, which ranks the orders the same way.

    Without deterministic terms (``trend='n'`` and no ``exog``) the lag-0
    model has no coefficients at all: its row is the Gaussian likelihood of
    the raw series around zero with covariance ``Y'Y / T``, and the ``LR``
    of lag 1 tests all first-lag coefficients against that zero-mean white
    noise. Both are well defined and are kept. Stata's ``varsoc,
    noconstant`` cannot fit an empty model, so its table starts at lag 1
    and has no LR test there; rows 1 .. ``maxlag`` agree with it, but a
    criterion minimised at lag 0 here selects 0 where Stata cannot. If the
    series have non-zero means, lag 0 is not a sensible candidate and the
    large ``LR`` at lag 1 mostly reflects the missing constant.

    With ``exog_lags=`` the first ``max(maxlag, exog_lags)`` rows are set
    aside for every model, ``attrs['selected']`` holds a pair ``(p, s)`` per
    criterion, and there is no ``LR`` column because the models are not a
    nested sequence; ``n_params`` counts the coefficients of the system.
    ``MTS::VARXorder`` fits each model on its own sample and, with several
    exogenous variables, counts the coefficients of one only, so its
    criteria are not comparable across rows and can pick another pair. Fit
    the choice with ``sp.var(..., lags=p, exog=exog, exog_lags=s)``.

    SBIC and HQIC are consistent for the true order; AIC and FPE
    overestimate it with positive probability in large samples but can
    forecast better in small ones. When they disagree, check the residuals
    of the smaller model (``sp.estat(fit, 'varlmar')``) before settling.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> T = 300
    >>> y = np.zeros((T, 2))
    >>> for t in range(1, T):
    ...     y[t] = 0.5 * y[t - 1] + rng.normal(size=2)
    >>> table = sp.varsoc(pd.DataFrame(y, columns=["a", "b"]), maxlag=3)
    >>> int(table.attrs["selected"]["SBIC"])
    1

    References
    ----------
    lutkepohl2005new
    """
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    variables = list(variables)
    check_columns(data, {"variables": variables}, function="sp.varsoc")
    if not variables:
        raise MethodIncompatibility(
            "sp.varsoc: no variables given.",
            recovery_hint="Name the endogenous series.",
        )
    if trend not in ("c", "ct", "n"):
        raise MethodIncompatibility(
            f"sp.varsoc: trend={trend!r} is not 'c', 'ct' or 'n'.",
            recovery_hint="Use trend='c'.",
        )
    exog_names = [str(v) for v in (exog or [])]
    check_columns(data, {"exog": exog_names}, function="sp.varsoc")
    if [v for v in exog_names if v in variables]:
        raise MethodIncompatibility(
            f"sp.varsoc: exog={exog_names} must name columns that are not "
            "among the endogenous variables.",
            recovery_hint="Check the names passed to exog=.",
        )
    from ._var_exog import estimation_sample
    from .ardl import _check_alpha
    from .var import _require_independent_series

    _check_alpha(alpha, "sp.varsoc")
    if isinstance(maxlag, bool) or int(maxlag) != maxlag or maxlag < 1:
        raise MethodIncompatibility(
            f"sp.varsoc: maxlag must be a positive integer, got {maxlag!r}.",
            recovery_hint="Use maxlag=4.",
        )
    maxlag = int(maxlag)
    values, extra = estimation_sample(data, variables, exog_names, maxlag, "sp.varsoc")
    if values.shape[0] <= maxlag:
        raise DataInsufficient(
            f"sp.varsoc: {values.shape[0]} observations cannot support "
            f"maxlag={maxlag}.",
            recovery_hint="Lower maxlag.",
        )
    _require_independent_series(values, variables, "sp.varsoc", constant=trend != "n")
    n, k = values.shape
    T = n - maxlag
    deterministic = {"c": 1, "ct": 2, "n": 0}[trend] + len(exog_names)
    if maxlag < 1 or T <= k * maxlag + deterministic:
        raise DataInsufficient(
            f"sp.varsoc: {n} observations cannot support maxlag={maxlag} "
            f"with {k} variable(s).",
            recovery_hint="Lower maxlag.",
        )
    if exog_lags is not None:
        from ._var_exog_order import varx_table

        return varx_table(data, variables, exog_names, maxlag, exog_lags, trend)
    rows: List[Dict[str, float]] = []
    previous = np.nan
    for p in range(maxlag + 1):
        Y, X = _design(values, p, trend, maxlag)
        X = np.hstack([X, extra])
        sigma = _ml_sigma(Y, X)
        det = float(np.linalg.det(sigma))
        ll = -0.5 * T * k * (1.0 + np.log(2.0 * np.pi)) - 0.5 * T * np.log(det)
        per_eq = k * p + deterministic
        total = k * per_eq
        lr = 2.0 * (ll - previous) if p else np.nan
        rows.append(
            {
                "LL": ll,
                "LR": lr,
                "df": float(k * k) if p else np.nan,
                "p": float(stats.chi2.sf(lr, k * k)) if p else np.nan,
                "FPE": det * ((T + per_eq) / (T - per_eq)) ** k,
                "AIC": (-2.0 * ll + 2.0 * total) / T,
                "HQIC": (-2.0 * ll + 2.0 * np.log(np.log(T)) * total) / T,
                "SBIC": (-2.0 * ll + np.log(T) * total) / T,
            }
        )
        previous = ll
    table = pd.DataFrame(rows, index=pd.RangeIndex(maxlag + 1, name="lag"))
    selected = {c: int(table[c].idxmin()) for c in ("FPE", "AIC", "HQIC", "SBIC")}
    rejecting = [p for p in range(maxlag, 0, -1) if table.loc[p, "p"] < alpha]
    selected["LR"] = rejecting[0] if rejecting else 0
    table.attrs.update(selected=selected, n=int(T), variables=variables)
    return table


# ------------------------------------------------------------- after a fit
def _lag_columns(result: Any, lag: int) -> List[int]:
    k = len(result.var_names)
    return list(range((lag - 1) * k, lag * k))


def lag_exclusion(result: Any) -> pd.DataFrame:
    """Wald tests that all endogenous variables at a lag can be dropped,
    equation by equation and in all equations at once (Stata ``varwle``)."""
    _require_fit(result)
    B, bread = result._B, result._XtX_inv
    sigma = np.asarray(result._coef_sigma_u, dtype=float)
    names = list(result.var_names)
    k = len(names)
    rows = []
    for lag in range(1, result.lags + 1):
        cols = _lag_columns(result, lag)
        inv_block = np.linalg.inv(bread[np.ix_(cols, cols)])
        for i, name in enumerate(names):
            b = B[cols, i]
            chi2 = float(b @ inv_block @ b) / sigma[i, i]
            rows.append((name, lag, chi2, k))
        # all equations: Var(vec B_lag) = Sigma (x) bread_block
        stacked = B[cols, :]
        chi2 = float(np.trace(np.linalg.inv(sigma) @ stacked.T @ inv_block @ stacked))
        rows.append(("All", lag, chi2, k * k))
    table = pd.DataFrame(rows, columns=["equation", "lag", "chi2", "df"])
    table["p"] = stats.chi2.sf(table["chi2"], table["df"])
    order = {name: i for i, name in enumerate(names + ["All"])}
    table = table.sort_values(
        ["equation", "lag"], key=lambda s: s.map(order) if s.name == "equation" else s
    )
    return table.reset_index(drop=True)


def lm_autocorrelation(result: Any, lags: int = 2) -> pd.DataFrame:
    """LM test for residual autocorrelation at each lag order (Stata
    ``varlmar``).

    For lag ``s`` the VAR is re-estimated with the residuals lagged ``s``
    periods added (zeros where the lag does not exist). The statistic is
    ``(T - d - 0.5) * log(|Sigma| / |Sigma_s|)`` with ``d`` the number of
    coefficients in one equation of the augmented model, chi-squared with
    ``K^2`` degrees of freedom under no autocorrelation at that order.
    """
    _require_fit(result)
    X, Y = result._X, result._Y
    T, k = Y.shape
    resid = np.asarray(result.residuals, dtype=float)
    det0 = float(np.linalg.det(resid.T @ resid / T))
    rows = []
    for s in range(1, lags + 1):
        if s >= T:
            raise DataInsufficient(
                f"lag {s} is not available with {T} observations.",
                recovery_hint="Lower the number of lags.",
            )
        lagged = np.zeros_like(resid)
        lagged[s:] = resid[:-s]
        aug = np.column_stack([X, lagged])
        det_s = float(np.linalg.det(_ml_sigma(Y, aug)))
        d = aug.shape[1]
        chi2 = (T - d - 0.5) * np.log(det0 / det_s)
        rows.append((s, chi2, k * k, float(stats.chi2.sf(chi2, k * k))))
    return pd.DataFrame(rows, columns=["lag", "chi2", "df", "p"])


def stability(result: Any) -> pd.DataFrame:
    """Eigenvalues of the companion matrix and their moduli (Stata
    ``varstable``). The VAR is stable when every modulus is below one;
    ``attrs['stable']`` says whether it is."""
    _require_fit(result)
    k, p = len(result.var_names), result.lags
    A = result._B[: k * p, :].T  # K x Kp
    companion = np.zeros((k * p, k * p))
    companion[:k, :] = A
    if p > 1:
        companion[k:, :-k] = np.eye(k * (p - 1))
    eig = np.linalg.eigvals(companion)
    order = np.argsort(-np.abs(eig), kind="stable")
    eig = eig[order]
    table = pd.DataFrame(
        {"real": eig.real, "imaginary": eig.imag, "modulus": np.abs(eig)}
    )
    table.attrs["stable"] = bool(np.all(np.abs(eig) < 1.0))
    return table


def granger_table(result: Any) -> pd.DataFrame:
    """Granger-causality Wald tests for every equation (Stata
    ``vargranger``): each other variable's lags, and all of them together."""
    _require_fit(result)
    B, bread = result._B, result._XtX_inv
    sigma = np.asarray(result._coef_sigma_u, dtype=float)
    names = list(result.var_names)
    k, p = len(names), result.lags
    rows = []
    for i, eq in enumerate(names):
        others = [j for j in range(k) if j != i]
        groups = [(names[j], [lag * k + j for lag in range(p)]) for j in others]
        groups.append(("ALL", [lag * k + j for lag in range(p) for j in others]))
        for label, cols in groups:
            b = B[cols, i]
            chi2 = float(b @ np.linalg.inv(bread[np.ix_(cols, cols)]) @ b) / sigma[i, i]
            rows.append(
                (eq, label, chi2, len(cols), float(stats.chi2.sf(chi2, len(cols))))
            )
    return pd.DataFrame(rows, columns=["equation", "excluded", "chi2", "df", "p"])


def equation_table(result: Any) -> pd.DataFrame:
    """Per-equation fit: number of coefficients, root MSE (divisor ``T -
    coefficients``), R-squared and the Wald chi-squared that every
    coefficient except the constant is zero."""
    _require_fit(result)
    X, Y, B = result._X, result._Y, result._B
    T, m = X.shape
    resid = np.asarray(result.residuals, dtype=float)
    sigma = np.asarray(result._coef_sigma_u, dtype=float)
    trend = result._trend or "c"
    constant = result._k * result.lags if trend in ("c", "ct") else -1
    slopes = [j for j in range(m) if j != constant]
    inv_block = np.linalg.inv(result._XtX_inv[np.ix_(slopes, slopes)])
    rows = []
    for i, name in enumerate(result.var_names):
        rss = float(resid[:, i] @ resid[:, i])
        y = Y[:, i]
        tss = float(((y - y.mean()) ** 2).sum()) if trend != "n" else float(y @ y)
        b = B[slopes, i]
        chi2 = float(b @ inv_block @ b) / sigma[i, i]
        rows.append(
            {
                "equation": name,
                "parms": m,
                "rmse": float(np.sqrt(rss / (T - m))),
                "r2": 1.0 - rss / tss,
                "chi2": chi2,
                "p": float(stats.chi2.sf(chi2, len(slopes))),
            }
        )
    return pd.DataFrame(rows).set_index("equation")


def forecast(
    result: Any,
    steps: int = 1,
    alpha: float = 0.05,
    *,
    sigma_df: Any = None,
    param_uncertainty: bool = False,
    exog: Any = None,
    dynamic: Any = None,
) -> pd.DataFrame:
    """Dynamic forecasts ``steps`` periods past the estimation sample, or
    from the period ``dynamic`` inside it.

    Each forecast feeds the next. The standard error is the root of the
    forecast-error variance ``sum_i Phi_i Sigma Phi_i'`` built from the
    moving-average coefficients. By default it treats the VAR coefficients
    as known, so it understates the uncertainty in short samples.

    Parameters
    ----------
    steps : int, default 1
    alpha : float, default 0.05
        One minus the coverage of the interval.
    sigma_df : {'ml', 'unbiased'}, optional
        Divisor of the residual covariance ``Sigma``: ``'ml'`` = ``T``,
        ``'unbiased'`` = ``T - m`` with ``m`` regressors per equation
        (R ``vars::predict``). Default: the fitted model's ``se_df``
        (``'stata'`` / ``'ml'`` -> ``'ml'``, ``'r'`` / ``'unbiased'`` ->
        ``'unbiased'``), as for :func:`statspai.irf`.
    param_uncertainty : bool, default False
        Add the asymptotic variance of the estimated coefficients,
        ``Omega(h) / T`` (Luetkepohl 2005, section 3.5), as Stata's
        ``fcast compute`` does. At ``h = 1`` it multiplies the variance by
        ``1 + m / T``. Available without a time trend and without
        exogenous variables (Stata's ``fcast compute`` gives no standard
        errors at all for a VAR with exogenous variables).
    exog : DataFrame or array-like, optional
        Future values of the exogenous variables of the model, ``steps``
        rows by one column per variable (a DataFrame with the names given
        to ``sp.var(exog=)``, or an array in that order). Required when
        the model has exogenous variables and refused when it has none.
        They are taken as known, so the standard errors are those of the
        endogenous dynamics alone, as in ``vars::predict(dumvar=)``; the
        point forecasts are those of Stata's ``fcast compute`` with the
        values in the rows after the sample.
    dynamic : index label, optional
        First period to forecast, inside the sample (Stata ``dynamic()``).

    Returns
    -------
    pandas.DataFrame
        See Notes.

    Notes
    -----
    Returns a DataFrame indexed by horizon ``1 .. steps`` with, for each
    variable, the columns ``<name>``, ``<name>_se``, ``<name>_lower`` and
    ``<name>_upper``.
    """
    _require_fit(result)
    if steps < 1:
        raise MethodIncompatibility(
            "forecast: steps must be at least 1.", recovery_hint="Use steps=1."
        )
    from ._var_exog import future_exog, lagged_future
    from ._var_predict import forecast_origin

    exog_names = list(getattr(result, "_exog", None) or [])
    steps = int(steps)
    n_levels = len(result._levels)
    origin, periods = forecast_origin(
        result._index, n_levels, result.lags, dynamic, "VARResult.forecast"
    )
    # rows still inside the sample have their exogenous values in the design
    seen = result._X[origin - result.lags :, result._X.shape[1] - len(exog_names) :]
    seen = seen[:steps]
    beyond = steps - len(seen)
    if beyond == 0:
        if exog is not None:
            raise MethodIncompatibility(
                "forecast: exog was given but every period to forecast is "
                "inside the sample, where the values are known.",
                recovery_hint="Drop exog=.",
            )
        x_future = seen
    elif result._exog_lags:
        last = result._X[-1, result._X.shape[1] - len(exog_names) :]
        x_future = np.vstack(
            [
                seen,
                lagged_future(result._exog_base, result._exog_lags, last, exog, beyond),
            ]
        )
    else:
        x_future = np.vstack([seen, future_exog(exog_names, exog, beyond)])
    names = list(result.var_names)
    k, p = len(names), result.lags
    B = result._B
    trend = result._trend or "c"
    T = result._Y.shape[0]
    # most recent first
    history = [result._levels[origin - lag] for lag in range(1, p + 1)]
    sigma = np.asarray(result.sigma_u, dtype=float)
    if sigma_df is None:
        sigma_df = (
            "unbiased"
            if str(getattr(result, "se_df", "stata")).lower() in {"r", "unbiased"}
            else "ml"
        )
    if sigma_df not in ("ml", "unbiased"):
        raise MethodIncompatibility(
            f"forecast: sigma_df must be 'ml' or 'unbiased', got {sigma_df!r}.",
            recovery_hint="Leave it unset to follow the fit's se_df.",
        )
    if sigma_df == "unbiased":
        sigma = sigma * T / (T - B.shape[0])
    A = [B[lag * k : (lag + 1) * k, :].T for lag in range(p)]
    omega_terms = None
    if param_uncertainty:
        if trend == "ct" or exog_names:
            raise MethodIncompatibility(
                "forecast: param_uncertainty=True is not available for a VAR "
                "with a time trend or exogenous variables.",
                recovery_hint="Use param_uncertainty=False (the default).",
            )
        omega_terms = _coefficient_uncertainty_setup(result, A, k, p, trend)
    phi = [np.eye(k)]
    mse = np.zeros((k, k))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    rows = []
    for h in range(1, steps + 1):
        x = np.concatenate(history[:p]) if p else np.zeros(0)
        if trend in ("c", "ct"):
            x = np.append(x, 1.0)
        if trend == "ct":
            x = np.append(x, float(origin - p + h))
        x = np.concatenate([x, x_future[h - 1]])
        point = x @ B
        mse = mse + phi[h - 1] @ sigma @ phi[h - 1].T
        nxt = np.zeros((k, k))
        for j in range(1, min(h, p) + 1):
            nxt += phi[h - j] @ A[j - 1]
        phi.append(nxt)
        total = mse
        if omega_terms is not None:
            total = mse + _omega(h, phi, sigma, *omega_terms) / T
        se = np.sqrt(np.diag(total))
        row: Dict[str, float] = {}
        for i, name in enumerate(names):
            row[name] = float(point[i])
            row[f"{name}_se"] = float(se[i])
            row[f"{name}_lower"] = float(point[i] - z * se[i])
            row[f"{name}_upper"] = float(point[i] + z * se[i])
        rows.append(row)
        history.insert(0, point)
    out = pd.DataFrame(rows, index=pd.RangeIndex(1, steps + 1, name="horizon"))
    if dynamic is not None:
        out.attrs["periods"] = periods[:steps]
    return out


def _coefficient_uncertainty_setup(
    result: Any, A: list, k: int, p: int, trend: str
) -> tuple:
    """Companion matrix of the regressor vector ``Z_t`` and its second
    moment ``Gamma = Z Z' / T`` (Luetkepohl 2005, eq. 3.5.12), with
    ``Z_t = (1, y_t', ..., y_{t-p+1}')'`` (no leading one without a
    constant)."""
    const = trend == "c"
    lev = np.asarray(result._levels, dtype=float)
    n_all = lev.shape[0]
    T = result._Y.shape[0]
    # rows t = p-1 .. n-2 of the levels are the regressors of the sample
    blocks = [lev[n_all - T - lag : n_all - lag] for lag in range(1, p + 1)]
    Z = np.column_stack(blocks) if blocks else np.zeros((T, 0))
    if const:
        Z = np.column_stack([np.ones(T), Z])
    gamma = Z.T @ Z / T
    m = Z.shape[1]
    comp = np.zeros((m, m))
    off = 1 if const else 0
    if const:
        comp[0, 0] = 1.0
        comp[1 : 1 + k, 0] = np.asarray(result._B, dtype=float)[k * p, :]
    for lag in range(p):
        comp[off : off + k, off + lag * k : off + (lag + 1) * k] = A[lag]
    if p > 1:
        comp[off + k :, off : off + k * (p - 1)] = np.eye(k * (p - 1))
    return comp, gamma, np.linalg.inv(gamma)


def _omega(
    h: int,
    phi: list,
    sigma: np.ndarray,
    comp: np.ndarray,
    gamma: np.ndarray,
    gamma_inv: np.ndarray,
) -> np.ndarray:
    """``Omega(h) = sum_i sum_j tr[(B')^{h-1-i} Gamma^-1 B^{h-1-j} Gamma]
    Phi_i Sigma Phi_j'`` for ``i, j = 0 .. h-1``."""
    powers = [np.linalg.matrix_power(comp, e) for e in range(h)]
    out = np.zeros_like(sigma)
    for i in range(h):
        left = powers[h - 1 - i].T @ gamma_inv
        for j in range(h):
            w = float(np.trace(left @ powers[h - 1 - j] @ gamma))
            out += w * (phi[i] @ sigma @ phi[j].T)
    return out


def normality_test(result: Any, center: bool = True) -> pd.DataFrame:
    """Jarque-Bera, skewness and kurtosis tests of the VAR residuals.

    The residuals are orthogonalised with the Cholesky factor of their
    maximum-likelihood covariance, ``w_t = P^{-1} u_t`` (Luetkepohl 2005,
    section 4.5), so the components are uncorrelated with unit variance
    and the statistic depends on the order of the variables. With
    ``b1_k = mean(w_k^3)`` and ``b2_k = mean(w_k^4)``:

    * skewness: ``T b1_k^2 / 6`` per equation (chi2(1)), their sum for the
      system (chi2(K));
    * kurtosis: ``T (b2_k - 3)^2 / 24`` per equation, their sum for the
      system;
    * Jarque-Bera: the sum of the two (chi2(2) and chi2(2K)).

    Returns one row per test and equation (``equation`` is ``'ALL'`` for
    the system) with ``test``, ``equation``, ``value`` (the skewness or
    kurtosis coefficient; missing for Jarque-Bera and the system rows),
    ``chi2``, ``df`` and ``p``. This is Stata's ``varnorm`` and the
    multivariate rows of R's ``vars::normality.test``.

    ``center=True`` (the default) removes the residual means first, as
    ``vars::normality.test`` does; ``center=False`` uses the raw residuals
    and their uncentred covariance ``u'u / T``, as Stata's ``varnorm`` and
    ``vecnorm`` do. With a constant in every equation the residuals have
    mean zero and the two agree; without one (``trend='n'``) they differ,
    and ``center=False`` reproduces Stata.
    """
    _require_fit(result)
    return normality_table(
        np.asarray(result.residuals, dtype=float),
        list(result.var_names),
        center=center,
    )


def normality_table(
    u: np.ndarray, names: List[str], center: bool = True
) -> pd.DataFrame:
    """The table of :func:`normality_test` for residuals ``u`` (``T x K``)
    labelled ``names``; shared with ``VECResult.normality_test``."""
    T, k = u.shape
    if center:
        u = u - u.mean(axis=0)
    chol = np.linalg.cholesky(u.T @ u / T)
    w = np.linalg.solve(chol, u.T).T
    b1 = (w**3).mean(axis=0)
    b2 = (w**4).mean(axis=0)
    skew = T * b1**2 / 6.0
    kurt = T * (b2 - 3.0) ** 2 / 24.0
    rows = []

    def add(test: str, eq: str, value: float, chi2: float, df: int) -> None:
        rows.append(
            {
                "test": test,
                "equation": eq,
                "value": value,
                "chi2": float(chi2),
                "df": int(df),
                "p": float(stats.chi2.sf(chi2, df)),
            }
        )

    for i, name in enumerate(names):
        add("jarque-bera", name, float("nan"), skew[i] + kurt[i], 2)
    add("jarque-bera", "ALL", float("nan"), skew.sum() + kurt.sum(), 2 * k)
    for i, name in enumerate(names):
        add("skewness", name, float(b1[i]), skew[i], 1)
    add("skewness", "ALL", float("nan"), skew.sum(), k)
    for i, name in enumerate(names):
        add("kurtosis", name, float(b2[i]), kurt[i], 1)
    add("kurtosis", "ALL", float("nan"), kurt.sum(), k)
    return pd.DataFrame(rows)
