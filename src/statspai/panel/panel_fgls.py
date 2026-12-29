"""
Panel Feasible Generalized Least Squares (FGLS).

Handles heteroskedasticity and/or autocorrelation across panels.

Equivalent to Stata's ``xtgls`` and R's ``plm::pggls()``.

References
----------
Parks, R.W. (1967).
"Efficient Estimation of a System of Regression Equations When
Disturbances Are Both Serially and Contemporaneously Correlated."
*JASA*, 62(318), 500-509. [@parks1967efficient]

Beck, N. & Katz, J.N. (1995).
"What To Do (and Not To Do) with Time-Series Cross-Section Data."
*APSR*, 89(3), 634-647. [@beck1995what]
"""

import warnings
from typing import List

import numpy as np
import pandas as pd

from ..core._collinear import drop_collinear_names
from ..core._label_guard import refuses_label_columns
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core.results import EconometricResults


@refuses_label_columns("x")
def panel_fgls(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id: str = "id",
    time: str = "time",
    panels: str = "heteroskedastic",
    corr: str = "independent",
    igls: bool = False,
    maxiter: int = 100,
    tol: float = 1e-6,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Panel FGLS (Feasible Generalized Least Squares), Stata's ``xtgls``.

    Fits a pooled linear model by feasible GLS under a chosen error
    structure:

    - across panels: common variance, panel-specific variances, or a full
      contemporaneous covariance matrix (Parks);
    - within panels: no autocorrelation, one AR(1) coefficient shared by
      all panels, or one AR(1) coefficient per panel.

    ``sp.panel_fgls(df, y, x, id=, time=, panels="heteroskedastic",
    corr="ar1")`` is ``xtgls y x, panels(hetero) corr(ar1)``.

    Parameters
    ----------
    data : pd.DataFrame
        Panel data.
    y : str
        Dependent variable.
    x : list of str
        Regressors.
    id : str, default 'id'
        Panel identifier.
    time : str, default 'time'
        Time identifier.
    panels : {'heteroskedastic', 'homoskedastic', 'correlated'}
        Error structure across panels. ``'homoskedastic'`` (alias
        ``'iid'``) is one common variance, ``'heteroskedastic'`` (alias
        ``'hetero'``) is one variance per panel, ``'correlated'`` adds
        contemporaneous covariances between panels and needs a balanced
        panel. Note that Stata's own default is ``panels(iid)``; the
        default here is ``'heteroskedastic'``.
    corr : {'independent', 'ar1', 'psar1'}
        Within-panel autocorrelation, named as in Stata. ``'ar1'`` is one
        AR(1) coefficient common to all panels (the mean of the per-panel
        estimates, weighted by panel length), ``'psar1'`` is a
        panel-specific AR(1) coefficient. Each per-panel coefficient is
        the regression of the pooled-OLS residual on its lag (Stata's
        default ``rhotype(regress)``).

        .. versionchanged:: 1.48
           The two names were swapped relative to Stata: ``'ar1'`` fitted
           panel-specific coefficients and ``'psar1'`` the common one.
           They now mean what they mean in ``xtgls``. The AR(1) estimator
           itself was also corrected (variances are taken from the
           Prais-Winsten-transformed residuals), and
           ``panels='correlated'``, which was silently fitted as
           ``'heteroskedastic'``, is now implemented.
    igls : bool, default False
        Iterate the variance estimates to convergence (Stata's ``igls``).
        The default is the two-step estimator Stata's ``xtgls`` reports
        without that option.

        .. versionchanged:: 1.27.0
           This function iterated unconditionally, so its default was
           Stata's ``igls`` while the docstring claimed equivalence to the
           plain command. On a balanced N=60, T=12 panel under
           ``panels(hetero)`` the two differ by 2.8% on the slope. Pass
           ``igls=True`` for the previous behaviour.
    maxiter : int, default 100
    tol : float, default 1e-6
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``model_info['rho']`` holds the AR(1) estimate: a float for
        ``corr='ar1'``, a ``{panel: rho}`` dict for ``corr='psar1'``,
        ``None`` for ``corr='independent'``.

    Raises
    ------
    MethodIncompatibility
        Unknown ``panels`` / ``corr`` value, or ``panels='correlated'`` on
        an unbalanced panel or one with repeated ``(id, time)`` rows.

    Notes
    -----
    The steps are those of ``xtgls``. Pooled OLS gives residuals. Without
    autocorrelation these give the panel covariance ``Sigma`` (divisor
    ``T_i``, no degrees-of-freedom correction) and one GLS solve follows.
    With AR(1), the residuals give rho, the data are Prais-Winsten
    transformed, OLS on the transformed data gives the residuals that
    ``Sigma`` is computed from, and GLS is run on the transformed data.
    ``igls=True`` then iterates ``Sigma`` and the coefficients with rho
    held fixed. Standard errors come from ``(X' Omega^-1 X)^-1``.

    A panel-specific rho is not restricted to (-1, 1). When
    ``|rho_i| > 1`` the first-period Prais-Winsten factor
    ``sqrt(1 - rho_i^2)`` does not exist and that one observation is
    dropped, as in Stata; an ``AssumptionWarning`` reports it. Under
    ``panels='correlated'`` that period is then left out of ``Sigma`` for
    every panel (the divisor stays ``T``). A unit with one observation
    leaves the sample under ``corr='ar1'`` / ``'psar1'``, as in Stata.

    With ``panels='correlated'`` and fewer periods than panels ``Sigma``
    is singular. Stata then uses a generalized inverse; this function uses
    the Moore-Penrose inverse and warns, and that case is not verified
    against Stata.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n_id, n_t = 8, 20
    >>> ids = np.repeat(np.arange(n_id), n_t)
    >>> years = np.tile(np.arange(2000, 2000 + n_t), n_id)
    >>> investment = rng.normal(5, 1, n_id * n_t)
    >>> trade = rng.normal(3, 1, n_id * n_t)
    >>> gdp = 1.0 + 0.4 * investment + 0.3 * trade + rng.normal(0, 0.5, n_id * n_t)
    >>> df = pd.DataFrame({'country': ids, 'year': years, 'gdp': gdp,
    ...                    'investment': investment, 'trade': trade})
    >>> result = sp.panel_fgls(df, y='gdp', x=['investment', 'trade'],
    ...                        id='country', time='year',
    ...                        panels='heteroskedastic', corr='ar1')
    >>> print(result.summary())  # doctest: +SKIP
    >>> isinstance(result.model_info['rho'], float)
    True
    """
    from ..exceptions import (
        AssumptionWarning,
        ConvergenceWarning,
        MethodIncompatibility,
        NumericalInstability,
    )

    panels_in, corr_in = panels, corr
    panels = _PANELS.get(str(panels).lower())  # type: ignore[assignment]
    if panels is None:
        raise MethodIncompatibility(
            f"panel_fgls: unknown panels={panels_in!r}.",
            recovery_hint="Use one of 'homoskedastic' (alias 'iid'), "
            "'heteroskedastic' (alias 'hetero'), 'correlated'.",
            diagnostics={"panels": panels_in, "valid": sorted(_PANELS)},
        )
    corr = str(corr).lower()
    if corr not in _CORR:
        raise MethodIncompatibility(
            f"panel_fgls: unknown corr={corr_in!r}.",
            recovery_hint="Use one of 'independent', 'ar1' (one rho common "
            "to all panels), 'psar1' (panel-specific rho).",
            diagnostics={"corr": corr_in, "valid": list(_CORR)},
        )

    # as xtgls: rows with a missing value leave the sample (the input check
    # has already reported them)
    df = data.dropna(subset=[y, *x, id, time]).sort_values([id, time])
    if corr != "independent":
        # a unit seen once says nothing about rho: xtgls drops it, where a rho
        # of zero entered the common one
        once = df.groupby(id)[id].transform("size") == 1
        if once.any() and not once.all():
            warnings.warn(
                f"panel_fgls: {int(once.sum())} unit(s) with a single observation "
                f"dropped: corr={corr!r} needs two periods (as Stata xtgls).",
                AssumptionWarning,
                stacklevel=3,
            )
            df = df[~once]
    # xtgls omits a dependent regressor; with it X'X was inverted all the same
    # and the slopes came with standard errors of 1e5
    x, _ = drop_collinear_names(df, x, "panel_fgls", stacklevel=3)
    unit_codes, units = pd.factorize(df[id], sort=False)
    time_codes, times = pd.factorize(df[time], sort=True)
    N = len(units)
    T = len(times)

    y_data = df[y].values.astype(float)
    X_data = np.column_stack([np.ones(len(df)), df[x].values.astype(float)])
    n_total = len(df)
    k_total = X_data.shape[1]
    var_names = ["_cons"] + list(x)
    # rows are sorted by (id, time): each panel is one contiguous block
    starts = np.flatnonzero(np.r_[True, unit_codes[1:] != unit_codes[:-1]])
    stops = np.r_[starts[1:], n_total]
    T_i = (stops - starts).astype(float)

    if panels == "correlated":
        if df.duplicated([id, time]).any() or not np.all(T_i == T):
            raise MethodIncompatibility(
                "panel_fgls: panels='correlated' needs a balanced panel "
                "(every panel observed once in every period).",
                recovery_hint="Balance the panel, or use " "panels='heteroskedastic'.",
                diagnostics={"n_units": N, "n_periods": T, "n_obs": n_total},
            )

    # Step 1: pooled OLS residuals
    beta_ols = _lstsq(X_data, y_data, rcond=None)[0]
    resid = y_data - X_data @ beta_ols

    # Step 2 (AR(1) only): rho from the OLS residuals, then Prais-Winsten.
    # xtgls: rho_i = sum e_it e_i,t-1 / sum e_i,t-1^2 (rhotype(regress)); the
    # common rho of corr(ar1) is the T_i-weighted mean of the rho_i.
    rho_vec = np.zeros(N)
    keep = np.ones(n_total, dtype=bool)
    ys, Xs = y_data, X_data
    n_dropped = 0
    if corr != "independent":
        _warn_unequal_spacing(df[time].values, starts, stops, AssumptionWarning)
        for g, (a, b) in enumerate(zip(starts, stops)):
            e = resid[a:b]
            den = float(np.sum(e[:-1] ** 2))
            rho_vec[g] = float(np.sum(e[1:] * e[:-1])) / den if den > 0 else 0.0
        if corr == "ar1":
            # weighted by panel length; the plain mean when balanced
            rho_vec = np.full(N, float(rho_vec @ T_i) / float(T_i.sum()))
        rho_row = rho_vec[unit_codes]
        ys = y_data.copy()
        Xs = X_data.copy()
        lagged = np.ones(n_total, dtype=bool)
        lagged[starts] = False
        ys[lagged] = y_data[lagged] - rho_row[lagged] * y_data[:-1][lagged[1:]]
        Xs[lagged] = X_data[lagged] - rho_row[lagged, None] * X_data[:-1][lagged[1:]]
        # First period: scale by sqrt(1 - rho^2). For |rho| > 1 the factor
        # does not exist; Stata's variable is missing there and the row
        # leaves the estimation. Same here, with a warning.
        one_m = 1.0 - rho_vec[unit_codes[starts]] ** 2
        bad = one_m < 0
        first = np.sqrt(np.where(bad, 0.0, one_m))
        ys[starts] = first * y_data[starts]
        Xs[starts] = first[:, None] * X_data[starts]
        keep[starts[bad]] = False
        n_dropped = int(bad.sum())
        if n_dropped:
            bad_units = [_plain(units[g]) for g in unit_codes[starts[bad]]]
            warnings.warn(
                AssumptionWarning(
                    f"panel_fgls: estimated |rho| > 1 for {n_dropped} "
                    f"panel(s) {bad_units}; the first observation of each "
                    "is dropped because the Prais-Winsten factor "
                    "sqrt(1 - rho^2) does not exist (as in Stata's xtgls). "
                    "An AR(1) coefficient above one means the errors are "
                    "not stationary.",
                    recovery_hint="Use corr='ar1' (common rho), difference "
                    "the data, or model the trend.",
                    diagnostics={"panels": bad_units},
                ),
                stacklevel=2,
            )

    n_used = int(keep.sum())
    T_used = np.bincount(unit_codes[keep], minlength=N).astype(float)
    if panels == "correlated":
        # (N, T) layout; a dropped row contributes zeros (xtgls convention)
        w0 = keep.astype(float)
        Xc = np.zeros((N, T, k_total))
        yc = np.zeros((N, T))
        Xc[unit_codes, time_codes] = Xs * w0[:, None]
        yc[unit_codes, time_codes] = ys * w0
        # periods in which every panel is present enter Sigma
        full_t = np.ones(T, dtype=bool)
        full_t[time_codes[~keep]] = False
        if T < N:
            warnings.warn(
                AssumptionWarning(
                    f"panel_fgls: panels='correlated' with fewer periods "
                    f"(T={T}) than panels (N={N}); the estimated covariance "
                    "matrix is singular and a Moore-Penrose inverse is "
                    "used. This case is not verified against Stata.",
                    recovery_hint="Use panels='heteroskedastic', or "
                    "sp.xtpcse for panel-corrected standard errors.",
                    diagnostics={"n_units": N, "n_periods": T},
                ),
                stacklevel=2,
            )

    def _sigma(e):  # type: ignore[no-untyped-def]
        """Panel covariance from (transformed-data) residuals, divisor T."""
        e = np.where(keep, e, 0.0)
        if panels == "correlated":
            E = np.zeros((N, T))
            E[unit_codes, time_codes] = e
            E = E[:, full_t]
            return E @ E.T / T
        ss = np.bincount(unit_codes, weights=e**2, minlength=N)
        if panels == "homoskedastic":
            return np.eye(N) * (ss.sum() / n_used)
        return np.diag(ss / np.maximum(T_used, 1.0))

    def _gls(sigma):  # type: ignore[no-untyped-def]
        if panels == "correlated":
            s_inv = _pinv(sigma, hermitian=True)
            SX = np.einsum("ij,jtk->itk", s_inv, Xc)
            A = np.einsum("itk,itl->kl", Xc, SX)
            c = np.einsum("itk,it->k", SX, yc)
        else:
            s2 = np.diag(sigma)
            if not np.all(s2 > 0):
                raise NumericalInstability(
                    "panel_fgls: a panel has zero residual variance, so its "
                    "GLS weight is infinite.",
                    recovery_hint="Use panels='homoskedastic', or drop "
                    "panels that the regressors fit exactly.",
                    diagnostics={"sigma2": s2.tolist()},
                )
            w = keep / s2[unit_codes]
            A = Xs.T @ (Xs * w[:, None])
            c = Xs.T @ (w * ys)
        try:
            return np.linalg.solve(A, c), A
        except np.linalg.LinAlgError as exc:
            raise NumericalInstability(
                "panel_fgls: the GLS normal equations are singular.",
                recovery_hint="Check the regressors for exact collinearity "
                "(including with the constant).",
                diagnostics={"regressors": var_names},
            ) from exc

    # Step 3: OLS on the (transformed) data gives the residuals behind Sigma.
    # Without AR(1) this is step 1 again.
    if corr == "independent":
        beta_step = beta_ols
    else:
        beta_step = _lstsq(Xs[keep], ys[keep], rcond=None)[0]
    sigma = _sigma(ys - Xs @ beta_step)

    # Step 4: GLS. Stata's `xtgls` stops here (two-step, or three-step with
    # AR(1)). Re-estimating Sigma from the GLS residuals and iterating is
    # `igls` there -- an option, not the default; rho stays fixed throughout.
    # StatsPAI once iterated unconditionally while its docstring claimed
    # equivalence to the default command; on a balanced N=60, T=12 panel
    # with `panels(hetero)` that is 2.8% on the slope.
    beta_gls, XtOiX = _gls(sigma)
    iteration = 0
    fgls_converged = True
    if igls:
        fgls_converged = False
        for iteration in range(maxiter):
            beta_old = beta_gls
            sigma = _sigma(ys - Xs @ beta_gls)
            beta_gls, XtOiX = _gls(sigma)
            if np.max(np.abs(beta_gls - beta_old)) < tol:
                fgls_converged = True
                break
    if not fgls_converged:
        warnings.warn(
            ConvergenceWarning(
                f"panel_fgls: igls did not converge in {maxiter} iterations "
                f"(tol={tol}).",
                recovery_hint="Raise maxiter, or use the two-step default "
                "igls=False.",
                diagnostics={"maxiter": maxiter, "tol": tol},
            ),
            stacklevel=2,
        )

    var_cov = np.linalg.inv(XtOiX)
    se = np.sqrt(np.diag(var_cov))

    params = pd.Series(beta_gls, index=var_names)
    std_errors = pd.Series(se, index=var_names)

    # R-squared (original, untransformed data)
    resid_final = y_data - X_data @ beta_gls
    tss = np.sum((y_data - y_data.mean()) ** 2)
    rss = np.sum(resid_final**2)
    r2 = 1 - rss / tss

    if corr == "independent":
        rho_out = None
    elif corr == "ar1":
        rho_out = float(rho_vec[0])
    else:
        rho_out = {_plain(u): float(r) for u, r in zip(units, rho_vec)}  # type: ignore[assignment]  # noqa: E501

    _result = EconometricResults(
        params=params,
        std_errors=std_errors,
        model_info={
            "alpha": alpha,
            "model_type": "Panel FGLS",
            "panels": panels,
            "corr": corr,
            "rho": rho_out,
            "rhotype": "regress" if corr != "independent" else None,
            "igls": bool(igls),
            "n_dropped_first_obs": n_dropped,
            "n_iterations": iteration + 1,
            "n_iter": iteration + 1,
            "converged": bool(fgls_converged),
        },
        data_info={
            "n_obs": n_total,
            "n_units": N,
            "n_periods": T,
            "dep_var": y,
            "df_resid": n_total - k_total,
        },
        diagnostics={
            "r_squared": r2,
            "mean_sigma2": float(np.mean(np.diag(sigma))),
            "mean_rho": float(rho_vec.mean()) if corr != "independent" else 0,
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.panel.panel_fgls",
            params={
                "y": y,
                "x": list(x),
                "id": id,
                "time": time,
                "panels": panels,
                "corr": corr,
                "igls": igls,
                "maxiter": maxiter,
                "tol": tol,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


_PANELS = {
    "homoskedastic": "homoskedastic",
    "iid": "homoskedastic",
    "heteroskedastic": "heteroskedastic",
    "hetero": "heteroskedastic",
    "correlated": "correlated",
}
_CORR = ("independent", "ar1", "psar1")


def _plain(value):  # type: ignore[no-untyped-def]
    """NumPy scalar -> Python scalar, so labels print and serialise cleanly."""
    return value.item() if isinstance(value, np.generic) else value


def _warn_unequal_spacing(time_values, starts, stops, warning_cls) -> None:  # type: ignore[no-untyped-def]  # noqa: E501
    """Warn when an AR(1) lag would span unequal time steps.

    Stata's ``xtgls`` refuses such data unless ``force`` is given, and with
    ``force`` it treats consecutive rows as one lag apart. That is what the
    estimator here does, so the condition is reported rather than hidden.
    Non-numeric time columns cannot be checked and are taken as ordered.
    """
    try:
        tv = np.asarray(time_values, dtype=float)
    except (TypeError, ValueError):
        return
    steps = np.diff(tv)
    inner = np.ones(len(tv) - 1, dtype=bool)
    inner[starts[1:] - 1] = False
    steps = steps[inner]
    if steps.size and not np.allclose(steps, steps.min()):
        warnings.warn(
            warning_cls(
                "panel_fgls: the time variable is not equally spaced within "
                "panels; AR(1) lags are taken between consecutive rows "
                "(Stata's xtgls would need `force` for this).",
                recovery_hint="Fill the gaps, or use corr='independent'.",
                diagnostics={"min_step": float(steps.min())},
            ),
            stacklevel=3,
        )
