"""Panels whose slopes differ by unit: Swamy, mean group, CCE.

``sp.xtrc`` is Swamy's random-coefficients GLS (Stata ``xtrc``, R
``plm::pvcm(model = "random")``). ``sp.xtmg`` is the family of estimators
that average one regression per unit: the mean group estimator (Stata
``xtmg``, ``plm::pmg``), its demeaned and common-correlated-effects
versions, and the pooled CCE estimator (``plm::pcce(model = "p")``, Stata
``xtdcce2, pooled()``).
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from ..core._collinear import independent_columns, scaled_lstsq, scaled_qr, warn_omitted
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._hetero_core import (
    PanelDesign,
    build_result,
    keep_columns,
    omit_dependent,
    omit_unit_dependent,
    panel_design,
    pooltest,
    require_unit_rows,
    unit_columns,
    unit_ols,
    well_conditioned_basis,
)

_XTMG_METHODS = ("mg", "dmg", "cce", "cce_pooled")


def xtrc(
    data: pd.DataFrame,
    formula: str,
    id: str,
    time: Optional[str] = None,
    *,
    delta: Literal["xtrc", "swamy"] = "xtrc",
    alpha: float = 0.05,
) -> EconometricResults:
    """Swamy random-coefficients regression.

    Every unit has its own coefficient vector ``b_i = beta + u_i`` with
    ``Var(u_i) = Delta``. The unit OLS estimates ``b_i`` (covariance
    ``V_i``) are combined by GLS: ``beta = sum_i W_i b_i`` with ``W_i``
    proportional to ``(Delta + V_i)^-1`` and ``Var(beta) = (sum_i (Delta +
    V_i)^-1)^-1``.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel, one row per unit and period.
    formula : str
        Regression formula, e.g. ``"np.log(price) ~ np.log(income)"``.
    id : str
        Unit column. One regression is run per unit.
    time : str, optional
        Period column, used only to check for duplicated unit-period rows.
    delta : {"xtrc", "swamy"}, default "xtrc"
        Estimate of ``Delta``. ``"xtrc"`` is the covariance of the unit
        estimates, ``S = sum_i (b_i - b_bar)(b_i - b_bar)' / (N - 1)``, as
        Stata ``xtrc``. ``"swamy"`` subtracts the average OLS covariance,
        ``S - sum_i V_i / N``, and falls back to ``S`` with a warning when
        that difference is not positive semi-definite, as R
        ``plm::pvcm(model = "random")``.
    alpha : float, default 0.05
        Significance level of the confidence intervals.

    Returns
    -------
    EconometricResults
        ``params`` is the GLS mean ``beta``; inference is normal (z).
        ``model_info`` holds ``delta`` (DataFrame), ``delta_used``
        (``"xtrc"`` or ``"swamy"``), ``unit_coefs`` (one row per unit),
        ``chi2_constancy``, ``df_constancy`` and ``p_constancy`` (Swamy's
        test that all ``b_i`` are equal, Stata's "test of parameter
        constancy", plm's ``summary(...)$chisq.test``), ``unit_blp`` and
        ``unit_blp_se`` (the best linear predictor of each unit's own
        coefficients, which shrinks ``b_i`` towards ``beta``, and its
        standard errors: Stata ``xtrc, betas``), and ``resid``
        (the unit OLS residuals, indexed like ``data``).

    Notes
    -----
    A regressor that no unit can estimate (collinear with the others, or
    constant within every unit) is omitted with a note and listed in
    ``model_info['omitted']``, as Stata does. In the whole sample the one
    written last goes; within units (``x`` and ``2 * x + z``, ``z`` constant
    within units) the one with the least variation. The degrees of freedom of
    the constancy test count the coefficients that are left; Stata counts the
    omitted columns as well, although its statistic does not change.

    A unit whose own regressors are collinear (a variable constant within it)
    cannot estimate every coefficient. Its missing coefficients are set to
    the mean of the other units when ``Delta`` is computed, and get no
    weight in its GLS term: the column of ``W_i`` is zero there. This is
    what ``plm::pvcm`` does (the estimates agree); Stata ``xtrc`` refuses
    such panels. The constancy test then uses each unit's estimable
    coefficients and has ``sum_i k_i - k`` degrees of freedom; plm keeps
    ``k (N - 1)`` and reports a different statistic in that case. With
    every unit full rank the test is Stata's and plm's.

    The second term of ``Delta`` is of order ``1 / T``. Stata drops it
    always (its manual cites the possibility of a non-definite estimate);
    plm keeps it when it can. On balanced panels with long ``T`` the two
    are close.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, t = 30, 20
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(n), t),
    ...                    "year": np.tile(np.arange(t), n)})
    >>> df["x"] = rng.normal(size=n * t)
    >>> slope = 1 + 0.3 * rng.normal(size=n)
    >>> df["y"] = slope[df["id"]] * df["x"] + rng.normal(size=n * t)
    >>> res = sp.xtrc(df, "y ~ x", id="id", time="year")
    >>> bool(abs(res.params["x"] - 1) < 0.2)
    True
    >>> int(res.model_info["df_constancy"])
    58
    """
    fn = "sp.xtrc"
    if delta not in ("xtrc", "swamy"):
        raise MethodIncompatibility(
            f"{fn}: delta must be 'xtrc' or 'swamy', got {delta!r}."
        )
    design = panel_design(formula, data, id, time, fn)
    N = len(design.groups)
    if N < 2:
        raise DataInsufficient(
            f"{fn}: the random-coefficients variance needs at least two units, got {N}."
        )
    # Stata: _rmcoll on the whole sample (the later column goes), then the
    # unit regressions choose for themselves (the smaller one goes)
    design, omitted = omit_dependent(design, "written")
    design, late = omit_unit_dependent(design, "largest")
    keep, never = unit_columns(design.X, design.names, design.groups)
    if never.any():
        late = late + _never_estimated(design.names, never)
        design = keep_columns(design, [int(j) for j in np.flatnonzero(~never)])
        keep = keep[:, ~never]
    omitted = omitted + late
    names = design.names
    k = len(names)
    if omitted and names == ["Intercept"]:
        raise DataInsufficient(
            f"{fn}: no unit can estimate {[o['variable'] for o in omitted]}; the "
            "terms do not vary within units, or are collinear.",
            recovery_hint="Add a regressor that varies within units.",
            diagnostics={"omitted": omitted},
        )
    if omitted:
        warn_omitted(fn, omitted)
    require_unit_rows(design, k, fn)

    # the coefficients of X G until the end, see well_conditioned_basis
    G = well_conditioned_basis(design, np.asarray(keep.all(axis=0)))
    B = np.full((N, k), np.nan)
    V = np.zeros((N, k, k))
    resid = np.empty(len(design.y))
    fitted = np.empty(len(design.y))
    partial: List[Any] = []
    for i, g in enumerate(design.groups):
        Xi, yi = design.X[g] @ G, design.y[g]
        kk = keep[i]
        if kk.sum() < k:
            partial.append(design.unit_labels[i])
        b, v, e, _ = unit_ols(yi, Xi[:, kk])
        B[i, kk] = b
        V[i][np.ix_(kk, kk)] = v
        resid[g] = e
        fitted[g] = yi - e
    if partial:
        warnings.warn(
            f"{fn}: {len(partial)} unit(s) cannot estimate every coefficient "
            f"(collinear regressors; first: {partial[:5]}); their missing "
            "coefficients get no weight, as plm::pvcm.",
            UserWarning,
            stacklevel=2,
        )

    Bfill = np.where(keep, B, np.nanmean(B, axis=0))
    dev = Bfill - Bfill.mean(axis=0)
    S = dev.T @ dev / (N - 1)
    delta_hat = S
    delta_used = "xtrc"
    if delta == "swamy":
        full = S - V.sum(axis=0) / N
        if np.linalg.eigvalsh((full + full.T) / 2).min() < 0:
            warnings.warn(
                f"{fn}: S - mean(V_i) is not positive semi-definite; using S "
                "alone for Delta (as plm::pvcm and Stata xtrc).",
                UserWarning,
                stacklevel=2,
            )
        else:
            delta_hat = full
            delta_used = "swamy"

    W = np.zeros((N, k, k))
    for i in range(N):
        kk = keep[i]
        W[i][np.ix_(kk, kk)] = np.linalg.inv((V[i] + delta_hat)[np.ix_(kk, kk)])
    cov = np.linalg.inv(W.sum(axis=0))
    beta = cov @ np.einsum("ijk,ik->j", W, Bfill)

    # Swamy's test of parameter constancy: b_i against their V_i^-1-weighted mean
    Vinv = np.zeros((N, k, k))
    for i in range(N):
        kk = keep[i]
        Vinv[i][np.ix_(kk, kk)] = np.linalg.inv(V[i][np.ix_(kk, kk)])
    b_star = np.linalg.solve(Vinv.sum(axis=0), np.einsum("ijk,ik->j", Vinv, Bfill))
    d = Bfill - b_star
    chi2 = float(np.einsum("ij,ijk,ik->", d, Vinv, d))
    df_c = int(keep.sum() - k)
    from .._deferred import stats

    p_c = float(stats.chi2.sf(chi2, df_c))

    unit_index = pd.Index(design.unit_labels, name=id)
    blp, blp_se = np.full((N, k), np.nan), np.full((N, k), np.nan)
    if _matrix_rank(delta_hat) == k:
        delta_inv = np.linalg.inv(delta_hat)
        for i in range(N):
            P = np.linalg.inv(delta_inv + Vinv[i])
            own = P @ Vinv[i]  # the weight of the unit's own estimate
            blp[i] = beta + own @ (Bfill[i] - beta)
            var = cov + P @ Vinv[i] @ P.T - own @ cov @ own.T
            blp_se[i] = np.sqrt(np.maximum(np.diag(G @ var @ G.T), 0.0))
    beta, blp = G @ beta, blp @ G.T
    cov, delta_hat = G @ cov @ G.T, G @ delta_hat @ G.T
    for i in range(N):
        kk = keep[i]
        B[i, kk] = G[np.ix_(kk, kk)] @ B[i, kk]
    unit_coefs = pd.DataFrame(B, index=unit_index, columns=names)
    model_info: Dict[str, Any] = {
        "model_type": "Random coefficients (Swamy)",
        "method": "Swamy random-coefficients GLS",
        "vcov_type": "Swamy GLS",
        "id": id,
        "delta": pd.DataFrame(delta_hat, index=names, columns=names),
        "delta_used": delta_used,
        "unit_coefs": unit_coefs,
        "unit_blp": pd.DataFrame(blp, index=unit_index, columns=names),
        "unit_blp_se": pd.DataFrame(blp_se, index=unit_index, columns=names),
        "chi2_constancy": chi2,
        "df_constancy": df_c,
        "p_constancy": p_c,
        "units_partial": partial,
        "omitted": omitted,
        "formula": formula,
    }
    diagnostics: Dict[str, Any] = {
        "Units": N,
        f"Parameter constancy chi2({df_c})": chi2,
        "Parameter constancy p": p_c,
    }
    return build_result(
        beta=beta,
        cov=cov,
        names=names,
        design=design,
        resid=resid,
        fitted=fitted,
        model_info=model_info,
        diagnostics=diagnostics,
        alpha=alpha,
    )


def _never_estimated(names: List[str], never: np.ndarray) -> List[Dict[str, str]]:
    return [
        {"variable": names[j], "reason": "collinear with the others in every unit"}
        for j in np.flatnonzero(never)
    ]


def _require_regressor(
    names: List[str], omitted: List[Dict[str, str]], function: str
) -> None:
    """Raise when the omissions leave nothing but the intercept."""
    if omitted and not [n for n in names if n != "Intercept"]:
        raise DataInsufficient(
            f"{function}: no unit can estimate {[o['variable'] for o in omitted]}; "
            "they do not vary within units, or are collinear.",
            recovery_hint="Add a regressor that varies within units.",
            diagnostics={"omitted": omitted},
        )


def _period_means(design: PanelDesign, M: np.ndarray) -> np.ndarray:
    """Cross-sectional mean of each column of ``M`` in every period, per row."""
    T = len(design.period_labels)
    sums = np.zeros((T, M.shape[1]))
    np.add.at(sums, design.period, M)
    counts = np.bincount(design.period, minlength=T).astype(float)
    means: np.ndarray = (sums / counts[:, None])[design.period]
    return means


def _unit_trend(design: PanelDesign) -> np.ndarray:
    """``1, 2, ..., T_i`` over each unit's own rows (plm's ``trend = TRUE``)."""
    t = np.empty(len(design.y))
    for g in design.groups:
        t[g] = np.arange(1.0, len(g) + 1.0)
    return t


def _mean_group_cov(C: np.ndarray) -> np.ndarray:
    n = C.shape[0]
    dev = C - C.mean(axis=0)
    cov: np.ndarray = dev.T @ dev / (n * (n - 1))
    return cov


def xtmg(
    data: pd.DataFrame,
    formula: str,
    id: str,
    time: str,
    *,
    method: Literal["mg", "dmg", "cce", "cce_pooled"] = "mg",
    trend: bool = False,
    cce_scaling: Literal["plm", "unit"] = "plm",
    alpha: float = 0.05,
) -> EconometricResults:
    """Mean group and common correlated effects estimators.

    One regression per unit, combined. The standard errors of the mean
    group estimators are the dispersion of the unit estimates,
    ``sd(b_i) / sqrt(N)``.

    Parameters
    ----------
    data : pd.DataFrame
        Long panel, one row per unit and period.
    formula : str
        Regression formula, e.g. ``"lny ~ lnl + lnk"``.
    id : str
        Unit column.
    time : str
        Period column. The cross-sectional means of the CCE estimators and
        the trend are taken over its sorted values.
    method : {"mg", "dmg", "cce", "cce_pooled"}, default "mg"
        ``"mg"``: Pesaran-Smith mean group, the average of the unit OLS
        coefficients (Stata ``xtmg``, ``plm::pmg(model = "mg")``).
        ``"dmg"``: the same after subtracting the period mean of the
        dependent variable and of every regressor
        (``plm::pmg(model = "dmg")``).
        ``"cce"``: Pesaran's CCE mean group; every unit regression adds the
        period means of the dependent variable and of the regressors, and
        all coefficients are averaged, the means' included (Stata ``xtmg,
        cce``, ``plm::pmg(model = "cmg")``; ``plm::pcce(model = "mg")``
        gives the same slopes).
        ``"cce_pooled"``: Pesaran's pooled CCE; each unit's data are
        projected off its own coefficients on the period means, a
        constant (and the trend), and the slopes are estimated from all
        units at once, with Pesaran's nonparametric variance
        (``plm::pcce(model = "p")``, Stata ``xtdcce2, pooled()``). Only
        the slopes are reported.
    trend : bool, default False
        Add a unit-specific linear trend ``1, 2, ..., T_i`` counted over
        the unit's own rows, as plm. Reported as ``trend``.
    cce_scaling : {"plm", "unit"}, default "plm"
        Scaling of the pooled CCE variance on unbalanced panels (ignored
        otherwise). ``"plm"`` divides ``sum X'MX`` by the number of rows and
        the dispersion term by ``min(T_i)^2``, as ``plm::pcce``; ``"unit"``
        scales each unit by its own ``T_i``, as ``xtdcce2``. The two agree
        on balanced panels. In a unit whose regressors are collinear the
        missing coefficient enters the dispersion term as that program has
        it: the shortest solution (``"plm"``), or zero for the later column
        (``"unit"``).
    alpha : float, default 0.05
        Significance level of the confidence intervals.

    Returns
    -------
    EconometricResults
        Normal (z) inference. ``model_info['unit_coefs']`` holds one row
        of coefficients per unit, ``model_info['resid']`` the residuals
        indexed like ``data`` (unit residuals for the mean group methods;
        ``M_i (y_i - X_i b)`` for ``"cce_pooled"``, as plm), which
        ``sp.pcdtest`` and ``sp.cips`` accept. With ``method="mg"`` and no
        trend, ``model_info['pooltest']`` holds the F tests of common
        coefficients against the unit regressions (``plm::pooltest``):
        ``"pooled"`` (all coefficients common, ``k (N - 1)`` restrictions)
        and ``"within"`` (common slopes, unit intercepts), each a dict with
        ``F``, ``df1``, ``df2`` and ``p``.

    Notes
    -----
    With ``method="cce"`` the augmented terms are named ``<y>_bar`` and
    ``<x>_bar``. Stata ``xtmg, trend`` numbers its trend from 0, so its
    intercept differs from this one (and plm's) by one trend coefficient;
    the slopes are the same. Its trend is calendar time, so on a panel with
    gaps put the period in the formula instead to reproduce it.

    A regressor that depends on the others in the whole sample, or within
    every unit (one that is constant within units), is omitted with a note
    and listed in ``model_info['omitted']``. As in Stata ``xtmg`` the one with
    the least variation goes (``x`` rather than ``2 * x``; of two with the same
    variation, the later one, which Stata decides by rounding error); with
    ``"cce_pooled"`` the one written last, as in ``xtdcce2``.

    A regressor that is collinear in some units only stays in the
    regressions of the others, but has no average over the units. It is
    left out of the results as well, where ``plm::pmg`` prints ``NA``;
    ``model_info['unit_coefs']`` has the estimates of the other units and
    ``model_info['units_partial']`` names the units concerned. In those
    units its effect goes to the regressors it is collinear with. Stata
    ``xtmg`` counts the missing coefficients as zeros, which pulls the
    average towards zero, and is not followed.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n, t = 25, 30
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(n), t),
    ...                    "year": np.tile(np.arange(t), n)})
    >>> f = rng.normal(size=t)[df["year"]]
    >>> df["x"] = rng.normal(size=n * t) + f
    >>> df["y"] = 0.5 * df["x"] + (1 + rng.normal(size=n))[df["id"]] * f \\
    ...     + rng.normal(size=n * t)
    >>> mg = sp.xtmg(df, "y ~ x", id="id", time="year")
    >>> cce = sp.xtmg(df, "y ~ x", id="id", time="year", method="cce")
    >>> bool(abs(cce.params["x"] - 0.5) < 0.1)
    True
    """
    fn = "sp.xtmg"
    if method not in _XTMG_METHODS:
        raise MethodIncompatibility(
            f"{fn}: method must be one of {_XTMG_METHODS}, got {method!r}."
        )
    if cce_scaling not in ("plm", "unit"):
        raise MethodIncompatibility(
            f"{fn}: cce_scaling must be 'plm' or 'unit', got {cce_scaling!r}."
        )
    design = panel_design(formula, data, id, time, fn)
    N = len(design.groups)
    if N < 2:
        raise DataInsufficient(
            f"{fn}: a mean group variance needs at least two units, got {N}."
        )
    if not [n for n in design.names if n != "Intercept"]:
        raise MethodIncompatibility(
            f"{fn}: the formula has no regressor besides the intercept."
        )
    if method == "cce_pooled":
        return _cce_pooled(design, trend, cce_scaling, formula, id, alpha)

    design, omitted = omit_dependent(design, "largest")
    _require_regressor(design.names, omitted, fn)
    y = design.y
    bars: Optional[np.ndarray] = None
    bar_names: List[str] = []
    size = np.sqrt(np.einsum("ij,ij->j", design.X, design.X))
    slopes = [j for j, n in enumerate(design.names) if n != "Intercept"]
    if method == "dmg":
        y = y - _period_means(design, y[:, None])[:, 0]
        X = design.X.copy()
        X[:, slopes] = X[:, slopes] - _period_means(design, X[:, slopes])
        X[np.abs(X) <= 1e-12 * np.abs(design.X).max(axis=0)] = 0.0  # rounding noise
        design = replace(design, X=X)
    elif method == "cce":
        # the period mean of a regressor constant within units still varies
        # over time on an unbalanced panel, and stays (xtmg, plm::pmg)
        bars = _period_means(design, np.column_stack([y, design.X[:, slopes]]))
        bar_names = [f"{design.yname}_bar"]
        bar_names += [f"{design.names[j]}_bar" for j in slopes]
    design, late = omit_unit_dependent(design, "largest", size)
    omitted = omitted + late
    _require_regressor(design.names, omitted, fn)
    X = design.X
    names = list(design.names)
    if bars is not None:
        ones = np.ones((len(y), 1))
        means, gone = omit_unit_dependent(
            replace(
                design,
                X=np.column_stack([ones, bars]),
                names=["Intercept"] + bar_names,
                written=list(range(1 + len(bar_names))),
            ),
            "largest",
        )
        omitted = omitted + gone
        X = np.column_stack([X, means.X[:, 1:]])
        names += means.names[1:]
    if trend:
        X = np.column_stack([X, _unit_trend(design)])
        names += ["trend"]
    keep, never = unit_columns(X, names, design.groups)
    if never.any():
        omitted = omitted + _never_estimated(names, never)
        X, keep = X[:, ~never], keep[:, ~never]
        names = [names[j] for j in np.flatnonzero(~never)]
    k = X.shape[1]
    require_unit_rows(design, k, fn)

    C = np.full((N, k), np.nan)
    resid = np.empty(len(y))
    for i, g in enumerate(design.groups):
        C[i, keep[i]], _, e, _ = unit_ols(y[g], X[g][:, keep[i]])
        resid[g] = e
    # A coefficient that some unit cannot estimate has no average over the
    # units: plm::pmg reports NA. Stata xtmg counts the missing ones as zeros.
    everywhere = np.asarray(keep.all(axis=0))
    units_partial = [design.unit_labels[i] for i in np.flatnonzero(~keep.all(axis=1))]
    unit_coefs = pd.DataFrame(
        C, index=pd.Index(design.unit_labels, name=id), columns=names
    )
    if units_partial:
        for j in np.flatnonzero(~everywhere):
            missing = [design.unit_labels[i] for i in np.flatnonzero(~keep[:, j])]
            omitted.append(
                {
                    "variable": names[j],
                    "reason": f"collinear in {len(missing)} of {N} units (first: "
                    f"{missing[:5]}), so it has no average over the units; "
                    "model_info['unit_coefs'] has the others",
                }
            )
        names = [n for n, ok in zip(names, everywhere) if ok]
        C = C[:, everywhere]
        if not set(names) & {n for n in design.names if n != "Intercept"}:
            raise DataInsufficient(
                f"{fn}: the regressors of unit {units_partial[0]!r} are "
                "collinear, so no slope can be averaged over the units.",
                recovery_hint="Drop that unit or the term that is constant in it.",
                diagnostics={"units": units_partial[:20], "method": method},
            )
    if omitted:
        warn_omitted(fn, omitted)
    beta = C.mean(axis=0)
    cov = _mean_group_cov(C)
    labels = {
        "mg": "Mean group (Pesaran-Smith)",
        "dmg": "Demeaned mean group",
        "cce": "CCE mean group (Pesaran)",
    }
    model_info: Dict[str, Any] = {
        "model_type": labels[method],
        "method": labels[method],
        "vcov_type": "mean group",
        "xtmg_method": method,
        "trend": trend,
        "id": id,
        "time": time,
        "unit_coefs": unit_coefs,
        "units_partial": units_partial,
        "omitted": omitted,
        "formula": formula,
    }
    diagnostics: Dict[str, Any] = {
        "Units": N,
        "Root MSE": float(np.sqrt(np.mean(resid**2))),
    }
    if method == "mg" and not trend:
        tests = pooltest(design, float(resid @ resid), int(keep.sum()))
        model_info["pooltest"] = tests
        for kind, res in tests.items():
            label = f"Poolability F vs {kind} ({res['df1']:.0f}, {res['df2']:.0f})"
            diagnostics[label] = res["F"]
    return build_result(
        beta=beta,
        cov=cov,
        names=names,
        design=design,
        resid=resid,
        fitted=design.y - resid,
        model_info=model_info,
        diagnostics=diagnostics,
        alpha=alpha,
    )


def _annihilator(bars: np.ndarray, fine: np.ndarray, trend: bool) -> np.ndarray:
    """``I - H H^+`` with ``H`` a unit's period means, constant (and trend).

    ``fine`` holds the same means counted from one value of each variable:
    next to the constant they span the same space, with more digits.
    """
    T = len(bars)
    H = np.column_stack([bars, np.ones(T)])
    if trend:
        H = np.column_stack([H, np.arange(1.0, T + 1.0)])
    # unit lengths: which direction counts as redundant must not depend on units
    length = np.sqrt(np.einsum("ij,ij->j", H, H))
    unit = H / np.where(length > 0, length, 1.0)
    # A mean that repeats the others leaves a singular value of rounding noise.
    # pinv's own cut (1e-15) can take that noise for one more regressor to
    # project off; 1e-12 is far above it and far below powers of a year.
    s = np.linalg.svd(unit, compute_uv=False)
    rank = int(np.sum(s > 1e-12 * s[0]))
    # The projection itself takes the constant off first. The powers of a
    # calendar year hardly vary next to their level, and the singular vectors
    # of the columns as they are lose the digits that the level takes up.
    H = _off_mean(np.column_stack([fine, H[:, bars.shape[1] :]]))
    noise = 1e-12 * length
    shift = np.sqrt(np.einsum("ij,ij->j", bars - fine, bars - fine))
    noise[: len(shift)] = np.maximum(noise[: len(shift)], 1e-12 * shift)
    length = np.sqrt(np.einsum("ij,ij->j", H, H))
    H = np.where(length > noise, H, 0.0) / np.where(length > noise, length, 1.0)
    u = np.linalg.svd(H, full_matrices=False)[0][:, : rank - 1]
    M: np.ndarray = np.eye(T) - 1.0 / T - u @ u.T
    return M


def _off_mean(A: np.ndarray) -> np.ndarray:
    """Columns less their mean; a column of one repeated value gives zeros."""
    first = A - A[0]
    out: np.ndarray = first - first.mean(axis=0)
    return out


def _off_period_means(
    design: PanelDesign,
    slopes: List[int],
    bars: np.ndarray,
    fine: np.ndarray,
    trend: bool,
) -> np.ndarray:
    """``M_i X_i`` stacked, a column left with rounding noise set to zero."""
    X = design.X[:, slopes]
    out = np.empty_like(X)
    for g in design.groups:
        out[g] = _annihilator(bars[g], fine[g], trend) @ _off_mean(X[g])
        noise = np.sqrt(np.einsum("ij,ij->j", X[g], X[g])) * 1e-9
        left = np.sqrt(np.einsum("ij,ij->j", out[g], out[g]))
        out[np.ix_(g, np.flatnonzero(left <= noise))] = 0.0
    return out


def _cce_pooled(
    design: PanelDesign,
    trend: bool,
    cce_scaling: str,
    formula: str,
    id: str,
    alpha: float,
) -> EconometricResults:
    """Pooled CCE with Pesaran's nonparametric covariance (``xtmg`` helper)."""
    fn = "sp.xtmg(method='cce_pooled')"
    design, omitted = omit_dependent(design, "written")
    _require_regressor(design.names, omitted, fn)
    y = design.y
    slopes = [j for j, n in enumerate(design.names) if n != "Intercept"]
    data = np.column_stack([y, design.X[:, slopes]])
    bars = _period_means(design, data)
    fine = _period_means(design, data - data[0])
    projected = _off_period_means(design, slopes, bars, fine, trend)
    kept, late = independent_columns(
        projected,
        [design.names[j] for j in slopes],
        [slopes.index(j) for j in design.written if j in slopes],
    )
    if late:
        for o in late:
            o["reason"] = (
                "no variation left within units given the period means"
                if o["reason"] == "zero column"
                else f"{o['reason']} within units, given the period means"
            )
        omitted = omitted + late
        slopes = [slopes[j] for j in kept]
        _require_regressor([design.names[j] for j in slopes], omitted, fn)
    if omitted:
        warn_omitted(fn, omitted, stacklevel=4)
    names = [design.names[j] for j in slopes]
    X = design.X[:, slopes]
    k = X.shape[1]
    h = bars.shape[1] + 1 + int(trend)
    require_unit_rows(design, k + h, fn, what="regressors and cross-sectional means")
    N = len(design.groups)
    # M_i X_i = Q_i G^-1 and M_i y_i, stacked. The sums of A_i = X_i'M_i X_i
    # are formed in the coordinates of the orthonormal Q, where a design close
    # to collinear does no harm.
    MX = projected[:, kept]
    My = np.empty(len(y))
    for g in design.groups:
        My[g] = _annihilator(bars[g], fine[g], trend) @ _off_mean(y[g])
    Q, G = scaled_qr(MX)
    XMX = [Q[g].T @ Q[g] for g in design.groups]
    Ti = np.array([len(g) for g in design.groups], dtype=float)
    C = np.zeros((N, k))
    partial: List[Any] = []
    for i, g in enumerate(design.groups):
        unit_kept, gone = independent_columns(MX[g], names)
        if not gone:
            C[i] = scaled_lstsq(MX[g], My[g])
            continue
        # The pooled slopes need no unit estimate; their variance compares
        # the unit estimates. Those of a collinear unit are a convention.
        partial.append(design.unit_labels[i])
        if cce_scaling == "unit":  # xtdcce2: the later column is zero
            C[i, unit_kept] = scaled_lstsq(MX[g][:, unit_kept], My[g])
        else:  # plm::pcce: the shortest solution
            cut = np.sqrt(np.finfo(float).eps)
            C[i] = np.linalg.pinv(MX[g].T @ MX[g], rcond=cut) @ (MX[g].T @ My[g])
    if partial:
        warnings.warn(
            f"{fn}: {len(partial)} unit(s) cannot estimate every coefficient "
            f"(collinear regressors; first: {partial[:5]}). The pooled slopes "
            "are not affected; the standard errors use a convention for the "
            "missing unit coefficients (see cce_scaling).",
            UserWarning,
            stacklevel=3,
        )
    beta = G @ (Q.T @ My)
    dev = (C - C.mean(axis=0)) @ (Q.T @ MX).T
    balanced = bool(np.all(Ti == Ti[0]))
    if cce_scaling == "unit" and not balanced:
        scaled = [A / t for A, t in zip(XMX, Ti)]
        R = sum(A @ np.outer(e, e) @ A for A, e in zip(scaled, dev)) / (N - 1)
        psi = np.sum(scaled, axis=0) / N
    else:
        R = sum(A @ np.outer(e, e) @ A for A, e in zip(XMX, dev)) / (
            (N - 1) * Ti.min() ** 2
        )
        psi = np.eye(k) / len(y)
    psi_inv = np.linalg.inv(psi)
    cov = G @ (psi_inv @ R @ psi_inv / N) @ G.T
    resid = My - MX @ beta
    model_info: Dict[str, Any] = {
        "model_type": "Pooled CCE (Pesaran)",
        "method": "Pooled CCE (Pesaran)",
        "vcov_type": "Pesaran nonparametric",
        "xtmg_method": "cce_pooled",
        "cce_scaling": cce_scaling,
        "trend": trend,
        "id": id,
        "unit_coefs": pd.DataFrame(
            C, index=pd.Index(design.unit_labels, name=id), columns=names
        ),
        "units_partial": partial,
        "omitted": omitted,
        "formula": formula,
    }
    diagnostics = {"Units": N, "Balanced": balanced}
    return build_result(
        beta=beta,
        cov=cov,
        names=names,
        design=design,
        resid=resid,
        fitted=X @ beta,
        model_info=model_info,
        diagnostics=diagnostics,
        alpha=alpha,
    )
