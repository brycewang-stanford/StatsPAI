"""
Panel data diagnostic tests.

Provides helper functions used by PanelResults methods:
- Hausman (1978) test: FE vs RE
- Breusch-Pagan (1980) LM test: Pooled OLS vs RE
- F-test for joint significance of entity effects
- Pesaran (2004) CD test for cross-sectional dependence

These are called internally by PanelResults methods and can also
be used standalone via ``sp.hausman_test()``, ``sp.bp_lm_test()``, etc.

References
----------
Hausman, J.A. (1978). "Specification Tests in Econometrics."
Breusch, T.S. and Pagan, A.R. (1980). "The Lagrange Multiplier Test."
Pesaran, M.H. (2004). "General Diagnostic Tests for Cross Section
    Dependence in Panels." [@hausman1978specification]
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core._projection import origin_shift


def _near_origin(frame: pd.DataFrame, x: List[str]) -> pd.DataFrame:
    """``frame`` with the regressors that are far from zero (a timestamp)
    measured from their mean. Every model here has a constant or unit
    effects, which take up the shift, so no statistic depends on it."""
    numeric = [c for c in x if pd.api.types.is_numeric_dtype(frame[c].dtype)]
    shift = origin_shift(frame[numeric].to_numpy(dtype=float)) if numeric else None
    if shift is None:
        return frame
    return frame.assign(
        **{c: frame[c].astype(float) - m for c, m in zip(numeric, shift) if m != 0.0}
    )


# ======================================================================
# Hausman test: FE vs RE
# ======================================================================


def _hausman_from_data(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: str,
    alpha: float = 0.05,
    sigmamore: bool = False,
) -> Dict[str, Any]:
    """
    Hausman (1978) specification test.

    H0: RE is consistent and efficient (use RE).
    H1: RE is inconsistent (use FE).

    Matches Stata ``xtreg, fe`` / ``xtreg, re`` / ``hausman fe re``
    (``tests/reference_parity/test_hausman_stata_parity.py``).
    ``sigmamore=True`` is ``hausman fe re, sigmamore``: both covariance
    matrices use the RE disturbance variance, i.e. ``V_FE`` is rescaled by
    ``s2_RE / s2_FE``, which keeps the variance difference usable where the
    classical statistic goes negative.
    """
    df = _near_origin(data[[id_col, time_col, y] + x].dropna(), x)
    k = len(x)

    from linearmodels.panel import PanelOLS, RandomEffects
    from statsmodels.tools import add_constant

    panel_df = df.set_index([id_col, time_col])
    dep = panel_df[y]
    exog = panel_df[x]
    fit_fe = PanelOLS(dep, exog, entity_effects=True).fit(cov_type="unadjusted")
    fit_re = RandomEffects(dep, add_constant(exog)).fit(cov_type="unadjusted")

    beta_fe = fit_fe.params.loc[x].to_numpy(dtype=float)
    beta_re = fit_re.params.loc[x].to_numpy(dtype=float)
    vcov_fe = fit_fe.cov.loc[x, x].to_numpy(dtype=float)
    vcov_re = fit_re.cov.loc[x, x].to_numpy(dtype=float)
    if sigmamore:
        vcov_fe = vcov_fe * float(fit_re.s2) / float(fit_fe.s2)

    from ..diagnostics.hausman import _hausman_decision

    return {
        **_hausman_decision(beta_fe - beta_re, vcov_fe - vcov_re, k, alpha),
        "sigmamore": bool(sigmamore),
        "beta_fe": pd.Series(beta_fe, index=x),
        "beta_re": pd.Series(beta_re, index=x),
        "covariance_reference": "linearmodels/plm unadjusted FE-RE covariance",
    }


# ======================================================================
# Breusch-Pagan LM test: Pooled OLS vs RE
# ======================================================================


def _bp_lm_test(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: str,
) -> Dict[str, Any]:
    """
    Breusch-Pagan (1980) Lagrange Multiplier test.

    H0: Var(alpha_i) = 0 (Pooled OLS appropriate).
    H1: Var(alpha_i) > 0 (Random Effects needed).

    With ``N`` observations in panels of ``T_i`` periods, the statistic is

        LM = N^2 / (2 (sum_i T_i^2 - N))
             * [sum_i (sum_t e_it)^2 / sum_i sum_t e_it^2 - 1]^2

    the form of Baltagi and Li (1990) for incomplete panels, which is the
    textbook ``nT / (2 (T - 1))`` factor when every panel has ``T`` periods
    (Stata's ``xttest0``). Under H0, LM ~ chi2(1). [@baltagi1990lagrange]
    ``pvalue`` is the two-sided chi2(1) one; ``pvalue_one_sided`` is the
    chibar2(01) p-value ``xttest0`` prints, half of it when the estimated
    variance of the unit effect is positive.
    """
    df = _near_origin(data[[id_col, time_col, y] + x].dropna(), x)

    # Pooled OLS residuals
    Y = df[y].values.astype(float)
    X = np.column_stack([np.ones(len(df)), df[x].values.astype(float)])

    try:
        beta = np.linalg.solve(X.T @ X, X.T @ Y)
    except np.linalg.LinAlgError:  # pragma: no cover
        beta = _lstsq(X.T @ X, X.T @ Y, rcond=None)[0]

    e = Y - X @ beta

    # Group residuals by entity
    ids = df[id_col].values
    unique_ids = np.unique(ids)
    nT = len(e)

    T_counts = np.array([np.sum(ids == uid) for uid in unique_ids])

    # Sum of squared group-summed residuals
    sum_ei_sq = 0.0
    for uid in unique_ids:
        mask = ids == uid
        sum_ei_sq += (e[mask].sum()) ** 2

    # Total sum of squared residuals
    total_sq = np.sum(e**2)

    # Baltagi-Li (1990): with unequal T_i the scale factor uses sum T_i^2,
    # not the average panel length (which overstated LM on unbalanced panels).
    ratio = sum_ei_sq / total_sq - 1
    LM = nT**2 / (2.0 * (float(np.sum(T_counts.astype(float) ** 2)) - nT)) * ratio**2

    LM = max(LM, 0)
    pvalue = float(stats.chi2.sf(LM, 1))

    return {
        "statistic": LM,
        "df": 1,
        "pvalue": pvalue,
        # xttest0 prints this one: the variance cannot be negative, so the
        # reference distribution is the 50:50 mixture chibar2(01), and the
        # statistic is set to zero when the estimated variance is negative.
        "pvalue_one_sided": (
            float(0.5 * stats.chi2.sf(LM, 1)) if ratio > 0 and LM > 0 else 1.0
        ),
        "recommendation": "RE" if pvalue < 0.05 else "Pooled OLS",
        "interpretation": (
            f"LM = {LM:.4f}, p = {pvalue:.4f}. "
            f"{'Reject H0: use Random Effects.' if pvalue < 0.05 else 'Cannot reject H0: Pooled OLS is adequate.'}"
        ),
    }


# ======================================================================
# F-test for entity fixed effects
# ======================================================================


def _f_test_effects(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    id_col: str,
    time_col: str,
) -> Dict[str, Any]:
    """
    F-test for joint significance of entity fixed effects.

    H0: all alpha_i = 0.
    """
    df = _near_origin(data[[id_col, time_col, y] + x].dropna(), x)
    n = len(df)
    k = len(x)

    Y = df[y].values.astype(float)
    X = np.column_stack([np.ones(n), df[x].values.astype(float)])

    # Restricted model: Pooled OLS
    try:
        beta_r = np.linalg.solve(X.T @ X, X.T @ Y)
    except np.linalg.LinAlgError:  # pragma: no cover
        beta_r = _lstsq(X.T @ X, X.T @ Y, rcond=None)[0]
    rss_r = np.sum((Y - X @ beta_r) ** 2)

    # Unrestricted model: FE (within estimator)
    ids = df[id_col].values
    unique_ids = np.unique(ids)
    N = len(unique_ids)

    Y_dm = Y.copy()
    X_dm = df[x].values.astype(float).copy()
    for uid in unique_ids:
        mask = ids == uid
        Y_dm[mask] -= Y_dm[mask].mean()
        X_dm[mask] -= X_dm[mask].mean(axis=0)

    try:
        beta_u = np.linalg.solve(X_dm.T @ X_dm, X_dm.T @ Y_dm)
    except np.linalg.LinAlgError:  # pragma: no cover
        beta_u = _lstsq(X_dm.T @ X_dm, X_dm.T @ Y_dm, rcond=None)[0]
    rss_u = np.sum((Y_dm - X_dm @ beta_u) ** 2)

    # F-statistic
    df1 = N - 1
    df2 = n - N - k
    if df2 <= 0 or rss_u <= 0:
        return {  # pragma: no cover
            "statistic": np.nan,
            "df1": df1,
            "df2": df2,
            "pvalue": np.nan,
            "interpretation": "Insufficient degrees of freedom.",
        }

    F = ((rss_r - rss_u) / df1) / (rss_u / df2)
    F = max(F, 0)
    pvalue = float(stats.f.sf(F, df1, df2))

    return {
        "statistic": F,
        "df1": df1,
        "df2": df2,
        "pvalue": pvalue,
        "interpretation": (
            f"F({df1}, {df2}) = {F:.4f}, p = {pvalue:.4f}. "
            f"{'Reject H0: entity effects are significant — use FE.' if pvalue < 0.05 else 'Cannot reject H0: entity effects not significant.'}"
        ),
    }


# ======================================================================
# Pesaran CD test for cross-sectional dependence
# ======================================================================


def _pesaran_cd(
    resids: pd.Series,
    entity_col: str,
    time_col: str,
    data: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Pesaran (2004) CD test for cross-sectional dependence.

    H0: no cross-sectional dependence.
    """
    ids = data[entity_col].values
    unique_ids = np.unique(ids)
    N = len(unique_ids)

    # Reshape residuals to (T x N) panel
    resid_dict = {}
    for uid in unique_ids:
        mask = ids == uid
        resid_dict[uid] = pd.Series(
            resids.values[mask] if hasattr(resids, "values") else resids[mask],
            index=data.loc[mask, time_col].values,
        )
    resid_panel = pd.DataFrame(resid_dict)

    # Pairwise correlations
    T_common = len(resid_panel.dropna())
    if T_common < 3 or N < 2:
        return {  # pragma: no cover
            "statistic": np.nan,
            "pvalue": np.nan,
            "interpretation": "Insufficient data for CD test.",
        }

    sum_rho = 0.0
    count = 0
    cols = resid_panel.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pair = resid_panel[[cols[i], cols[j]]].dropna()
            if len(pair) >= 3:
                T_ij = len(pair)
                rho_ij = pair.corr().iloc[0, 1]
                sum_rho += np.sqrt(T_ij) * rho_ij
                count += 1

    if count == 0:
        return {  # pragma: no cover
            "statistic": np.nan,
            "pvalue": np.nan,
            "interpretation": "No valid pairs for CD test.",
        }

    CD = np.sqrt(2.0 / (N * (N - 1))) * sum_rho
    pvalue = float(2 * stats.norm.sf(abs(CD)))

    return {
        "statistic": float(CD),
        "pvalue": pvalue,
        "interpretation": (
            f"CD = {CD:.4f}, p = {pvalue:.4f}. "
            f"{'Reject H0: cross-sectional dependence detected.' if pvalue < 0.05 else 'Cannot reject H0: no cross-sectional dependence.'}"
        ),
    }


# ======================================================================
# Internal helpers (from diagnostics/hausman.py)
# ======================================================================


def _within_estimator(
    df: pd.DataFrame, y: str, x: List[str], id_col: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed Effects (within transformation)."""
    n = len(df)
    k = len(x)

    Y = df[y].values.astype(float)
    X = df[x].values.astype(float)
    ids = df[id_col].values

    Y_dm = Y.copy()
    X_dm = X.copy()
    for uid in np.unique(ids):
        mask = ids == uid
        Y_dm[mask] -= Y_dm[mask].mean()
        X_dm[mask] -= X_dm[mask].mean(axis=0)

    XtX = X_dm.T @ X_dm
    XtY = X_dm.T @ Y_dm
    try:
        beta = np.linalg.solve(XtX, XtY)
    except np.linalg.LinAlgError:  # pragma: no cover
        beta = _lstsq(XtX, XtY, rcond=None)[0]

    resid = Y_dm - X_dm @ beta
    n_groups = len(np.unique(ids))
    sigma2 = np.sum(resid**2) / (n - n_groups - k)
    vcov = sigma2 * _pinv(XtX)

    return beta, vcov


def _re_estimator(
    df: pd.DataFrame, y: str, x: List[str], id_col: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Random Effects (GLS with estimated variance components)."""
    n = len(df)
    k = len(x)
    ids = df[id_col].values
    unique_ids = np.unique(ids)
    N = len(unique_ids)

    Y = df[y].values.astype(float)
    X = np.column_stack([np.ones(n), df[x].values.astype(float)])

    beta_fe, _ = _within_estimator(df, y, x, id_col)
    Y_dm = Y.copy()
    X_fe = df[x].values.astype(float)
    X_dm = X_fe.copy()
    for uid in unique_ids:
        mask = ids == uid
        Y_dm[mask] -= Y_dm[mask].mean()
        X_dm[mask] -= X_dm[mask].mean(axis=0)
    resid_fe = Y_dm - X_dm @ beta_fe

    T_bar = n / N
    sigma2_e = np.sum(resid_fe**2) / (n - N - k)

    group_means_y = np.array([Y[ids == uid].mean() for uid in unique_ids])
    group_means_x = np.column_stack(
        [np.ones(N)]
        + [np.array([df[v].values[ids == uid].mean() for uid in unique_ids]) for v in x]
    )
    beta_between = _lstsq(group_means_x, group_means_y, rcond=None)[0]
    resid_between = group_means_y - group_means_x @ beta_between
    sigma2_b = max(np.var(resid_between) - sigma2_e / T_bar, 0)

    theta = 1 - np.sqrt(sigma2_e / (T_bar * sigma2_b + sigma2_e)) if sigma2_b > 0 else 0

    Y_gls = Y.copy()
    X_gls = X.copy()
    for uid in unique_ids:
        mask = ids == uid
        Y_gls[mask] -= theta * Y_gls[mask].mean()
        X_gls[mask] -= theta * X_gls[mask].mean(axis=0)

    XtX = X_gls.T @ X_gls
    XtY = X_gls.T @ Y_gls
    try:
        beta_full = np.linalg.solve(XtX, XtY)
    except np.linalg.LinAlgError:  # pragma: no cover
        beta_full = _lstsq(XtX, XtY, rcond=None)[0]

    # Use the idiosyncratic-error variance sigma2_e (computed from the
    # FE-within residuals) as the scale of the GLS sandwich, not the
    # residual variance of the theta-transformed regression. After the
    # Swamy-Arora theta transform, E[u_it*^2 | X] = sigma2_e by
    # construction, so the textbook RE vcov is sigma2_e * (X*'X*)^{-1}
    # (Baltagi 2008, eq. 2.39; this matches plm::plm(model="random") at
    # rel < 1e-6 and is required for the Hausman test statistic to align
    # with plm::phtest and Stata `hausman`).
    vcov_full = sigma2_e * _pinv(XtX)

    beta_re = beta_full[1:]
    vcov_re = vcov_full[1:, 1:]

    return beta_re, vcov_re
