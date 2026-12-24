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
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._hetero_core import (
    PanelDesign,
    build_result,
    independent_columns,
    panel_design,
    pooltest,
    require_unit_rows,
    unit_ols,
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
    A unit whose regressors are collinear (a variable constant within it)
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
    names = design.names
    k = len(names)
    N = len(design.groups)
    if N < 2:
        raise DataInsufficient(
            f"{fn}: the random-coefficients variance needs at least two units, got {N}."
        )
    require_unit_rows(design, k, fn)

    B = np.full((N, k), np.nan)
    V = np.zeros((N, k, k))
    keep = np.zeros((N, k), dtype=bool)
    resid = np.empty(len(design.y))
    fitted = np.empty(len(design.y))
    partial: List[Any] = []
    for i, g in enumerate(design.groups):
        Xi, yi = design.X[g], design.y[g]
        kk = independent_columns(Xi)
        if kk.sum() < k:
            partial.append(design.unit_labels[i])
        b, v, e, _ = unit_ols(yi, Xi[:, kk])
        B[i, kk] = b
        V[i][np.ix_(kk, kk)] = v
        keep[i] = kk
        resid[g] = e
        fitted[g] = yi - e
    if (~keep).all(axis=0).any():
        estimable: List[bool] = [bool(keep[:, j].any()) for j in range(k)]
        bad = [n for n, ok in zip(names, estimable) if not ok]
        raise DataInsufficient(
            f"{fn}: no unit can estimate {bad}; the term is collinear in every unit.",
            recovery_hint="Remove the term from the formula.",
        )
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
    from scipy import stats

    p_c = float(stats.chi2.sf(chi2, df_c))

    unit_index = pd.Index(design.unit_labels, name=id)
    unit_coefs = pd.DataFrame(B, index=unit_index, columns=names)
    blp, blp_se = np.full((N, k), np.nan), np.full((N, k), np.nan)
    if np.linalg.matrix_rank(delta_hat) == k:
        delta_inv = np.linalg.inv(delta_hat)
        for i in range(N):
            P = np.linalg.inv(delta_inv + Vinv[i])
            own = P @ Vinv[i]  # the weight of the unit's own estimate
            blp[i] = beta + own @ (Bfill[i] - beta)
            var = cov + P @ Vinv[i] @ P.T - own @ cov @ own.T
            blp_se[i] = np.sqrt(np.maximum(np.diag(var), 0.0))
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
        on balanced panels.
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
    the slopes are the same.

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
    names = list(design.names)
    X = design.X
    y = design.y
    slopes = [j for j, n in enumerate(names) if n != "Intercept"]
    if not slopes:
        raise MethodIncompatibility(
            f"{fn}: the formula has no regressor besides the intercept."
        )
    tvec = _unit_trend(design)[:, None]

    if method == "cce_pooled":
        return _cce_pooled(design, slopes, trend, cce_scaling, formula, id, alpha)

    if method == "dmg":
        y = y - _period_means(design, y[:, None])[:, 0]
        X = X.copy()
        X[:, slopes] = X[:, slopes] - _period_means(design, X[:, slopes])
    elif method == "cce":
        bars = _period_means(design, np.column_stack([y, X[:, slopes]]))
        X = np.column_stack([X, bars])
        names = names + [f"{design.yname}_bar"] + [f"{names[j]}_bar" for j in slopes]
    if trend:
        X = np.column_stack([X, tvec])
        names = names + ["trend"]
    k = X.shape[1]
    require_unit_rows(design, k, fn)

    C = np.empty((N, k))
    resid = np.empty(len(y))
    for i, g in enumerate(design.groups):
        Xi = X[g]
        if np.linalg.matrix_rank(Xi) < k:
            raise DataInsufficient(
                f"{fn}: the regressors of unit {design.unit_labels[i]!r} are "
                "collinear, so its coefficients are not identified.",
                recovery_hint="Drop that unit or the term that is constant in it.",
                diagnostics={"unit": design.unit_labels[i], "method": method},
            )
        b, _, e, _ = unit_ols(y[g], Xi)
        C[i] = b
        resid[g] = e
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
        "unit_coefs": pd.DataFrame(
            C, index=pd.Index(design.unit_labels, name=id), columns=names
        ),
        "formula": formula,
    }
    diagnostics: Dict[str, Any] = {
        "Units": N,
        "Root MSE": float(np.sqrt(np.mean(resid**2))),
    }
    if method == "mg" and not trend:
        tests = pooltest(design, float(resid @ resid))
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


def _cce_pooled(
    design: PanelDesign,
    slopes: List[int],
    trend: bool,
    cce_scaling: str,
    formula: str,
    id: str,
    alpha: float,
) -> EconometricResults:
    """Pooled CCE with Pesaran's nonparametric covariance (``xtmg`` helper)."""
    fn = "sp.xtmg(method='cce_pooled')"
    names = [design.names[j] for j in slopes]
    X = design.X[:, slopes]
    y = design.y
    bars = _period_means(design, np.column_stack([y, X]))
    k = X.shape[1]
    h = bars.shape[1] + 1 + int(trend)
    require_unit_rows(design, k + h, fn, what="regressors and cross-sectional means")
    N = len(design.groups)
    XMX: List[np.ndarray] = []
    XMy: List[np.ndarray] = []
    Ms: List[np.ndarray] = []
    Ti = np.array([len(g) for g in design.groups], dtype=float)
    C = np.empty((N, k))
    for i, g in enumerate(design.groups):
        H = np.column_stack([bars[g], np.ones(len(g))])
        if trend:
            H = np.column_stack([H, np.arange(1.0, len(g) + 1.0)])
        M = np.eye(len(g)) - H @ np.linalg.pinv(H)
        Xi = X[g]
        A = Xi.T @ M @ Xi
        if np.linalg.matrix_rank(A) < k:
            raise DataInsufficient(
                f"{fn}: unit {design.unit_labels[i]!r} has regressors that are "
                "collinear with the cross-sectional means.",
                recovery_hint="Drop that unit.",
            )
        XMX.append(A)
        XMy.append(Xi.T @ M @ y[g])
        Ms.append(M)
        C[i] = np.linalg.solve(A, XMy[-1])
    sXMX = np.sum(XMX, axis=0)
    beta = np.linalg.solve(sXMX, np.sum(XMy, axis=0))
    dev = C - C.mean(axis=0)
    balanced = bool(np.all(Ti == Ti[0]))
    if cce_scaling == "unit" and not balanced:
        scaled = [A / t for A, t in zip(XMX, Ti)]
        R = sum(A @ np.outer(e, e) @ A for A, e in zip(scaled, dev)) / (N - 1)
        psi = np.sum(scaled, axis=0) / N
    else:
        R = sum(A @ np.outer(e, e) @ A for A, e in zip(XMX, dev)) / (
            (N - 1) * Ti.min() ** 2
        )
        psi = sXMX / len(y)
    psi_inv = np.linalg.inv(psi)
    cov = psi_inv @ R @ psi_inv / N
    resid = np.empty(len(y))
    for g, M in zip(design.groups, Ms):
        resid[g] = M @ (y[g] - X[g] @ beta)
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
