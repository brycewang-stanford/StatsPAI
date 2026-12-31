"""
Heckman (1979) two-step selection model.

Corrects for sample selection bias when the outcome is only observed
for a non-random subset of the population.

    Selection:  D_i* = Z_i'γ + u_i,   D_i = 1(D_i* > 0)
    Outcome:    Y_i  = X_i'β + ε_i,   observed only if D_i = 1

Estimation proceeds in two steps:
1. Probit of D on Z → compute inverse Mills ratio λ̂(Z'γ̂)
2. OLS of Y on X and λ̂ → consistent β̂ and σ̂_εu (selection effect)

References
----------
Heckman, J.J. (1979).
"Sample Selection Bias as a Specification Error."
*Econometrica*, 47(1), 153-161. [@heckman1979sample]
"""

import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import MissingPolicy, check_columns, checks_input, weight_rule
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_nan
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..core._projection import recentre
from ..core._term_names import INTERCEPT, RENAMED_IN_SYSTEMS, attach_term_aliases
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, MethodIncompatibility
from ._limited_dep_result import LimitedDepResult, refer_to_t

#: labels of the constants before 1.49
_RETIRED = {"const": INTERCEPT, "select:const": f"select:{INTERCEPT}"}


@records_call("heckman")
@accepts_aliases(robust="vce")
@checks_input("heckman", outcome=("y",), nan_ok=("y",))
@weight_rule("heckman")
def heckman(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    select: Optional[str] = None,
    z: Optional[List[str]] = None,
    alpha: float = 0.05,
    method: str = "twostep",
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    *,
    missing: MissingPolicy = "drop",
    crit_dist: Optional[str] = None,
) -> CausalResult:
    """
    Heckman (1979) two-step selection model.

    Equivalent to Stata's ``heckman y x, select(z)``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable (observed only when ``select=1``).
    x : list of str
        Regressors in the outcome equation.
    select : str, optional
        Binary selection indicator (1 = observed, 0 = not observed). When
        omitted, an observation is selected when ``y`` is not missing, as
        in Stata's ``heckman y x, select(z1 z2)``.
    z : list of str
        Variables in the selection equation (should include exclusion
        restrictions — variables in z but not in x).
    alpha : float, default 0.05
    method : {'twostep', 'ml'}, default 'twostep'
        ``'twostep'`` is Heckman's (1979) probit + OLS-with-IMR estimator
        with the Heckman / Greene analytical variance (Stata
        ``heckman ..., twostep``); the first-step probit enters it through
        the inverse of its observed information, as in Stata. ``'mle'`` is
        accepted for ``'ml'``. ``'ml'`` is full-information maximum
        likelihood -- Stata's default ``heckman`` -- parameterised as
        ``(beta, gamma, atanh rho, ln sigma)``; the result's ``detail`` also
        carries the selection equation and ``rho`` / ``sigma`` / ``lambda``.
    vce : str, optional
        ``method='ml'`` only: ``None`` / ``'oim'`` (observed information),
        ``'robust'`` or ``'cluster'``; ``robust=`` is accepted as an alias.
        Stata's twostep does not offer robust standard errors, and neither
        does this one.
    cluster : str, optional
        ``method='ml'`` only: cluster column (``vce(cluster c)``).
    weights : str, optional
        ``method='ml'`` only: sampling weights (``[pw=]``), which imply
        robust standard errors as in Stata.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count. A
        missing outcome marks an unselected row and is not counted. A
        selected row without its outcome or an outcome regressor leaves
        both equations, as in Stata and R ``sampleSelection``.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    crit_dist : {'normal', 't'}, optional
        Reference distribution of the p-values and limits. ``'normal'``
        (default) is Stata's ``heckman``; ``'t'`` is R ``sampleSelection``'s
        rule for both methods, t with N minus the number of parameters (the
        coefficients of the two equations, sigma and rho).

    Returns
    -------
    CausalResult
        Outcome equation coefficients, with inverse Mills ratio (lambda)
        and selection diagnostics.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> education = rng.normal(12, 3, n)
    >>> experience = rng.uniform(0, 30, n)
    >>> children = rng.integers(0, 4, n)
    >>> spouse_income = rng.normal(30, 10, n)
    >>> u = rng.normal(size=n)
    >>> e = 0.7 * u + rng.normal(size=n)  # correlated errors -> selection bias
    >>> employed = (-0.5 + 0.1 * education - 0.4 * children
    ...             - 0.02 * spouse_income + e > 0).astype(int)
    >>> wage = 5 + 1.2 * education + 0.3 * experience + 2.0 * u
    >>> wage = np.where(employed == 1, wage, np.nan)  # observed only if employed
    >>> df = pd.DataFrame({'wage': wage, 'education': education,
    ...                    'experience': experience, 'employed': employed,
    ...                    'children': children, 'spouse_income': spouse_income})
    >>> result = sp.heckman(df, y='wage', x=['education', 'experience'],
    ...                     select='employed',
    ...                     z=['education', 'children', 'spouse_income'])
    >>> bool(result.estimate is not None)
    True

    Notes
    -----
    The inverse Mills ratio λ(·) = φ(·)/Φ(·) captures the selection
    correction. If the coefficient on λ (called ``rho * sigma``) is
    statistically significant, selection bias is present.

    **Exclusion restriction**: At least one variable should be in ``z``
    but not in ``x`` (affects selection but not outcome directly).
    Without this, identification relies on functional form only.

    See Heckman (1979, *Econometrica*), Section 2.
    """
    if method == "mle":  # the spelling sp.etregress / sp.tobit use
        method = "ml"
    if method not in ("twostep", "ml"):
        raise MethodIncompatibility(
            f"heckman: method must be 'twostep' or 'ml', got {method!r}."
        )
    from ..core._reference_dist import pick_crit_dist
    from ..core._vcov_spec import parse_se_request

    dist = pick_crit_dist(
        crit_dist,
        function="heckman",
        default="normal",
        t_rule="N minus the number of parameters, R's sampleSelection",
    )
    se_req = parse_se_request(
        vce,
        cluster,
        function="heckman",
        supported=("nonrobust", "robust", "cluster"),
    )
    se_kind, cluster = se_req.kind, se_req.cluster
    if method == "twostep" and (se_kind != "nonrobust" or weights is not None):
        raise MethodIncompatibility(
            "heckman: robust / cluster standard errors and weights need "
            "method='ml' (Stata's heckman twostep offers neither).",
            recovery_hint="Pass method='ml', or drop vce= / cluster= / weights=.",
        )
    if weights is not None and se_kind == "nonrobust":
        se_kind = "robust"  # Stata: pweights imply vce(robust)

    if not z:
        raise MethodIncompatibility(
            "heckman: z= lists the variables of the selection equation.",
            recovery_hint="Pass z=[...]; include at least one variable that "
            "is not in x (an exclusion restriction).",
        )
    check_columns(
        data,
        {
            "y": y,
            "select": select,
            "x": x,
            "z": z,
            "cluster": cluster,
            "weights": weights,
        },
        function="heckman",
    )
    from ..core.utils import refuse_label_columns

    refuse_label_columns(
        data, list(dict.fromkeys(list(x) + list(z))), function="heckman"
    )
    if select is None:
        select = "_selected"
        while select in data.columns:
            select = "_" + select
        data = data.assign(**{select: data[y].notna().astype(float)})
    df = data.copy()

    D = df[select].values.astype(float)
    n_total = len(df)
    # The probit reads the indicator as a 0/1 outcome; any other code (1/2,
    # 0/2, a stray 3) used to enter the likelihood as is, giving either a
    # division by zero or a silently wrong first step.
    d_seen = D[np.isfinite(D)]
    if not np.isin(d_seen, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"heckman: the selection indicator {select!r} must be 0/1; found "
            f"values {np.unique(d_seen).tolist()[:6]}.",
            recovery_hint=f"Recode {select!r} as 1 = selected (outcome "
            "observed), 0 = not selected; missing codes are dropped.",
            diagnostics={"select": select, "values": np.unique(d_seen).tolist()[:6]},
        )
    x, z, omitted, usable = _heckman_usable_design(df, y, list(x), select, list(z))
    # Both equations use one sample. The probit used to keep a selected row
    # whose outcome or outcome regressor is missing, which moved the Mills
    # ratio and with it every two-step coefficient.
    df = df.loc[usable].copy()
    D = D[usable]
    n_total = len(df)

    # --- Step 1: Probit selection equation ---
    Z = np.column_stack([np.ones(n_total)] + [df[v].values.astype(float) for v in z])
    # a regressor far from zero costs the normal equations their digits;
    # both steps run on centred columns and are mapped back at the end
    Z, z_shift = recentre(Z)
    valid_s = np.all(np.isfinite(Z), axis=1) & np.isfinite(D)
    D_v = D[valid_s]
    Z_v = Z[valid_s]

    # Probit via MLE (Newton-Raphson); return γ̂ AND V̂_γ for the
    # Heckman (1979) two-step SE correction below.
    gamma, V_gamma = _probit_fit(D_v, Z_v)
    Z_gamma = Z @ gamma  # for all observations (need IMR for selected)

    # Inverse Mills ratio: λ(Z'γ) = φ(Z'γ) / Φ(Z'γ)
    phi = stats.norm.pdf(Z_gamma)
    Phi = stats.norm.cdf(Z_gamma)
    Phi = np.clip(Phi, 1e-10, 1 - 1e-10)
    imr = phi / Phi

    # --- Step 2: OLS outcome equation with IMR ---
    selected = D == 1
    df_sel = df[selected].copy()
    imr_sel = imr[selected]
    Z_gamma_sel = Z_gamma[selected]
    Z_selected = Z[selected]
    n_sel = selected.sum()

    Y_sel = df_sel[y].values.astype(float)
    X_sel = np.column_stack(
        [np.ones(n_sel)] + [df_sel[v].values.astype(float) for v in x] + [imr_sel]
    )

    valid_o = np.all(np.isfinite(X_sel), axis=1) & np.isfinite(Y_sel)
    Y_v = Y_sel[valid_o]
    X_v, x_shift = recentre(X_sel[valid_o])
    Z_v = Z_selected[valid_o]
    Zg_v = Z_gamma_sel[valid_o]
    imr_v = imr_sel[valid_o]
    n_eff = len(Y_v)

    beta = _lstsq(X_v, Y_v, rcond=None)[0]
    resid = Y_v - X_v @ beta

    # --- Heckman (1979) two-step analytical variance ---
    #
    # The second-stage regressor λ̂ is a "generated regressor", so a
    # naive OLS / HC-style sandwich under-states true uncertainty by
    # ignoring the first-stage estimation error in γ̂ and misses the
    # heteroskedasticity Var(y|X, D=1) = σ²(1 − ρ² δ_i).
    #
    # Correct variance (Greene 2003 eq. 22-22; Heckman 1979 eq. 19;
    # Wooldridge 2010 §19.6):
    #
    #   V(β̂) = σ̂² (X*'X*)^{-1} [ X*'(I − ρ̂² D_δ) X* + ρ̂² F V̂_γ F' ]
    #          × (X*'X*)^{-1}
    #
    # with
    #   δ_i     = λ̂_i (λ̂_i + Z_iγ̂)        ≥ 0 (Mills' ratio inequality)
    #   D_δ     = diag(δ_i)
    #   F       = X*' D_δ Z                  (k × q)
    #   σ̂²     = u'u/n + β̂_λ² · mean(δ_i)  (Greene 22-21)
    #   ρ̂²     = β̂_λ² / σ̂²
    #
    # For 2SLS / k-class this is a different structural bug family
    # (fixed in v1.6.4/1.6.5); for Heckman the generated-regressor
    # correction is the canonical fix.
    delta_v = imr_v * (imr_v + Zg_v)
    beta_lambda = float(beta[-1])
    rss = float(np.sum(resid**2))
    sigma2 = rss / n_eff + beta_lambda**2 * float(np.mean(delta_v))
    rho2 = beta_lambda**2 / sigma2 if sigma2 > 0 else 0.0
    # The two-step estimate of rho is not confined to [-1, 1]. Beyond it
    # the weights 1 - rho^2 delta_i below can turn negative and the formula
    # is no longer a variance. Stata sets rho to +/-1 and sigma to |lambda|
    # (so that lambda = rho * sigma still holds) and says so; the same is
    # done here.
    rho_two_step = float(np.sign(beta_lambda) * np.sqrt(rho2))
    rho_truncated = rho2 > 1.0
    if rho_truncated:
        warnings.warn(
            f"heckman: the two-step estimate of rho is {rho_two_step:.4f}, "
            "outside [-1, 1]; it is set to "
            f"{np.sign(beta_lambda):+.0f} and sigma to |lambda| for the "
            "standard errors, as Stata does. An estimate this far out "
            "usually means the selection equation has no variable that is "
            "excluded from the outcome equation, or the model does not fit. "
            "method='ml' keeps rho inside the interval.",
            AssumptionWarning,
            stacklevel=2,
        )
        rho2 = 1.0
        sigma2 = beta_lambda**2

    XtX_inv = _pinv(X_v.T @ X_v)
    # Heteroskedastic contribution  X*'(I − ρ̂² D_δ) X*
    het_w = 1.0 - rho2 * delta_v
    M_het = X_v.T @ (het_w[:, None] * X_v)
    # Generated-regressor contribution  ρ̂² F V̂_γ F'  with F = X*' D_δ Z
    F = X_v.T @ (delta_v[:, None] * Z_v)
    Q = rho2 * (F @ V_gamma @ F.T)

    vcov = sigma2 * XtX_inv @ (M_het + Q) @ XtX_inv
    if x_shift is not None:
        beta, vcov = x_shift @ beta, x_shift @ vcov @ x_shift.T
    if z_shift is not None:
        gamma, V_gamma = z_shift @ gamma, z_shift @ V_gamma @ z_shift.T
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    if method == "ml":
        res = _heckman_ml_result(
            data,
            y,
            x,
            select,
            z,
            alpha=alpha,
            se_kind=se_kind,
            cluster=cluster,
            weights=weights,
            start={
                "beta": beta[:-1],
                "gamma": gamma,
                "rho": beta_lambda / np.sqrt(sigma2) if sigma2 > 0 else 0.0,
                "sigma": np.sqrt(sigma2),
            },
        )
        if dist == "t":
            refer_to_t(res, res.n_obs - len(gamma) - (len(beta) - 1) - 2)
        return res

    # Variable names
    # mills:lambda as Stata's heckman, twostep (``lambda (IMR)`` before 1.49)
    var_names = [INTERCEPT] + x + ["mills:lambda"]
    z_stats = beta / se
    pvals = 2 * stats.norm.sf(np.abs(z_stats))

    detail = pd.DataFrame(
        {
            "variable": var_names,
            "coefficient": beta,
            "se": se,
            "z": z_stats,
            "pvalue": pvals,
        }
    )

    # Lambda coefficient = rho * sigma (selection correction)
    lambda_coef = float(beta[-1])
    lambda_se = float(se[-1])
    lambda_z = lambda_coef / lambda_se if lambda_se > 0 else 0
    lambda_p = float(2 * stats.norm.sf(abs(lambda_z)))

    # Main estimate: first regressor's coefficient (after constant)
    main_coef = float(beta[1])
    main_se = float(se[1])
    z_crit = stats.norm.ppf(1 - alpha / 2)
    main_z = main_coef / main_se
    main_p = float(2 * stats.norm.sf(abs(main_z)))
    ci = (main_coef - z_crit * main_se, main_coef + z_crit * main_se)

    model_info = {
        "method": "Heckman Two-Step",
        "n_total": n_total,
        "n_selected": int(n_sel),
        "n_censored": int(n_total - n_sel),
        "selection_vars": z,
        "lambda_coef": lambda_coef,
        "lambda_se": lambda_se,
        "lambda_pvalue": lambda_p,
        "selection_bias": (
            "Yes (lambda significant)"
            if lambda_p < 0.05
            else "No evidence (lambda not significant)"
        ),
        "sigma": float(np.sqrt(sigma2)),
        "rho": float(lambda_coef / np.sqrt(sigma2)) if sigma2 > 0 else np.nan,
        "rho_two_step": rho_two_step,
        "rho_truncated": bool(rho_truncated),
    }
    if omitted:
        model_info["omitted"] = omitted
    # the first step, which Stata prints as the `select` equation
    se_gamma = np.sqrt(np.maximum(np.diag(V_gamma), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_gamma = gamma / se_gamma
    model_info["selection_equation"] = pd.DataFrame(
        {
            "variable": [INTERCEPT] + list(z),
            "coefficient": gamma,
            "se": se_gamma,
            "z": z_gamma,
            "pvalue": 2 * stats.norm.sf(np.abs(z_gamma)),
        }
    )
    # Wald test that the slopes of the outcome equation are jointly zero
    if x:
        slopes = slice(1, 1 + len(x))
        b_x, V_x = beta[slopes], vcov[slopes, slopes]
        wald = wald_or_nan(b_x, V_x)
        model_info["wald_chi2"] = wald
        model_info["wald_df"] = len(x)
        model_info["wald_pvalue"] = float(stats.chi2.sf(wald, len(x)))

    res = LimitedDepResult(
        method="Heckman (1979) Selection Model",
        estimand=f"beta_{x[0]}",
        estimate=main_coef,
        se=main_se,
        pvalue=main_p,
        ci=ci,
        alpha=alpha,
        # Stata e(N): the full sample; e(N_selected) is in model_info
        n_obs=int(n_total),
        detail=detail,
        model_info=model_info,
        _citation_key="heckman",
    )
    res._ml_state = {
        "model": "heckman_twostep",
        "theta": np.asarray(beta, dtype=float),
        "vcov": np.asarray(vcov, dtype=float),
        "out_terms": ["const"] + list(x),
        "y": y,
        "nobs": int(n_total),
    }
    if dist == "t":
        refer_to_t(res, n_total - len(gamma) - (len(beta) - 1) - 2)
    return attach_term_aliases(
        res,
        {**_RETIRED, "lambda (IMR)": "mills:lambda"},
        "sp.heckman",
        RENAMED_IN_SYSTEMS,
    )


def _heckman_usable_design(
    df: pd.DataFrame, y: str, x: List[str], select: str, z: List[str]
) -> Tuple[List[str], List[str], List[dict], np.ndarray]:
    """Announce the rows dropped, omit collinear regressors, return the sample.

    A row is used when ``select`` and every ``z`` are observed and, if it is
    selected, ``y`` and every ``x`` are observed too. A selected row that
    lacks one of these leaves the selection probit as well as the outcome
    regression, as in Stata ``heckman`` and R ``sampleSelection``. A missing
    ``y`` or ``x`` on an unselected row is the design, not a dropped row.
    The last element returned is the boolean row mask of that sample. Rows
    dropped for any other missing value were
    left out without a word, and a constant or perfectly collinear regressor
    gave the minimum-norm least-squares split of one coefficient over the
    dependent columns (two equal "estimates" for a constant and the
    intercept). Both are now reported, and the later member of a dependent
    set is omitted, as Stata's heckman does.
    """
    from ..core._collinear import drop_collinear_names

    sel_cols = [select] + [c for c in z if c != select]
    usable_s = df[sel_cols].notna().all(axis=1)
    selected = usable_s & (pd.to_numeric(df[select], errors="coerce") == 1)
    out_cols = [y] + [c for c in x if c != y]
    usable_o = selected & df[out_cols].notna().all(axis=1)
    n_drop = int((~usable_s).sum() + (selected & ~usable_o).sum())
    if n_drop:
        by_column = {
            c: int(n) for c, n in df.loc[~usable_s, sel_cols].isna().sum().items() if n
        }
        for c, n in df.loc[selected & ~usable_o, out_cols].isna().sum().items():
            if n:
                by_column[c] = by_column.get(c, 0) + int(n)
        warnings.warn(
            AssumptionWarning(
                f"heckman: {n_drop} of {len(df)} rows dropped for missing "
                f"values (listwise deletion) -- by column: {by_column}. A "
                "missing outcome on an unselected row is not counted.",
                recovery_hint=(
                    "Estimates use complete cases only, which is unbiased only "
                    "if missingness is unrelated to the outcome given the "
                    "model's variables. Impute with sp.mice to check, or pass "
                    "missing='raise' to refuse incomplete rows."
                ),
                diagnostics={
                    "n_rows_dropped_missing": n_drop,
                    "missing_by_column": by_column,
                },
            ),
            stacklevel=4,
        )
    usable = (usable_s & (~selected | usable_o)).to_numpy()
    z_kept, z_omitted = drop_collinear_names(
        df.loc[usable], z, "heckman (selection equation)", stacklevel=4
    )
    x_kept, x_omitted = drop_collinear_names(
        df.loc[usable_o], x, "heckman (outcome equation)", stacklevel=4
    )
    if x and not x_kept:
        raise MethodIncompatibility(
            "heckman: every regressor of the outcome equation is collinear "
            f"with the constant ({x}), so no slope is identified.",
            recovery_hint="Pass at least one x= variable that varies across "
            "the selected rows.",
            diagnostics={"omitted": x_omitted},
        )
    omitted = [dict(o, equation="selection") for o in z_omitted] + [
        dict(o, equation="outcome") for o in x_omitted
    ]
    return x_kept, z_kept, omitted, usable


def _heckman_ml_result(
    data: pd.DataFrame,
    y: str,
    x: List[str],
    select: str,
    z: List[str],
    *,
    alpha: float,
    se_kind: str,
    cluster: Optional[str],
    weights: Optional[str],
    start: dict,
) -> CausalResult:
    """Wrap :func:`._heckman_ml.heckman_ml` in the heckman result type."""
    from ._heckman_ml import heckman_ml

    fit = heckman_ml(
        data,
        y,
        x,
        select,
        z,
        se_kind=se_kind,
        cluster=cluster,
        weights=weights,
        start=start,
    )
    main_coef, main_se = float(fit["beta"][1]), float(fit["se_beta"][1])
    z_crit = stats.norm.ppf(1 - alpha / 2)
    lam_p = (
        float(2 * stats.norm.sf(abs(fit["lambda"] / fit["lambda_se"])))
        if fit["lambda_se"] > 0
        else np.nan
    )
    model_info = {
        "method": "Heckman ML",
        "n_total": fit["n_total"],
        "n_selected": fit["n_selected"],
        "n_censored": fit["n_total"] - fit["n_selected"],
        "selection_vars": z,
        "lambda_coef": fit["lambda"],
        "lambda_se": fit["lambda_se"],
        "lambda_pvalue": lam_p,
        "selection_bias": (
            "Yes (rho significant)"
            if fit["wald_rho0_p"] < 0.05
            else "No evidence (rho not significant)"
        ),
        "sigma": fit["sigma"],
        "rho": fit["rho"],
        "log_likelihood": fit["loglik"],
        "wald_rho0": fit["wald_rho0"],
        "wald_rho0_pvalue": fit["wald_rho0_p"],
        "converged": fit["converged"],
        "gradient_norm": fit["gradient_norm"],
        "vce": se_kind,
        "cluster": cluster if se_kind == "cluster" else None,
        "n_clusters": fit["n_clusters"],
        "weights": weights,
    }
    res = LimitedDepResult(
        method="Heckman (1979) Selection Model (ML)",
        estimand=f"beta_{x[0]}",
        estimate=main_coef,
        se=main_se,
        pvalue=float(2 * stats.norm.sf(abs(main_coef / main_se))),
        ci=(main_coef - z_crit * main_se, main_coef + z_crit * main_se),
        alpha=alpha,
        n_obs=fit["n_total"],
        detail=fit["detail"],
        model_info=model_info,
        _citation_key="heckman",
    )
    # What sp.margins needs: (beta, gamma, athrho, lnsigma) and their
    # covariance (Stata's e(b) / e(V) after heckman).
    res._ml_state = {
        "model": "heckman",
        "theta": np.asarray(fit["theta"], dtype=float),
        "vcov": np.asarray(fit["vcov"], dtype=float),
        "out_terms": ["const"] + list(x),
        "sel_terms": ["const"] + list(z),
        "select": select if select in data.columns else None,
        "y": y,
        "nobs": int(fit["n_total"]),
    }
    return attach_term_aliases(res, _RETIRED, "sp.heckman", RENAMED_IN_SYSTEMS)


def _probit_fit(
    D: np.ndarray,
    Z: np.ndarray,
    max_iter: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Probit MLE via Newton–Raphson.

    Returns
    -------
    gamma : (q,) ndarray
        Maximum-likelihood estimate of the probit coefficient vector.
    V_gamma : (q, q) ndarray
        Asymptotic variance-covariance matrix of γ̂: the inverse of the
        observed information (negative Hessian) at γ̂. Required by the
        Heckman (1979) two-step SE correction.
    """
    n, k = Z.shape
    gamma = np.zeros(k)
    H = None
    w = np.ones(n, dtype=float)

    for _ in range(max_iter):
        Zg = Z @ gamma
        Phi = np.clip(stats.norm.cdf(Zg), 1e-10, 1 - 1e-10)
        phi = stats.norm.pdf(Zg)

        # Score and Hessian (broadcast avoids allocating diag(w) n×n).
        w = phi**2 / (Phi * (1 - Phi))
        w = np.clip(w, 1e-10, 1e10)
        score = Z.T @ ((D - Phi) * phi / (Phi * (1 - Phi)))
        H = -(Z.T @ (w[:, None] * Z))

        try:
            delta = np.linalg.solve(H, score)
        except np.linalg.LinAlgError:
            delta = _lstsq(H, score, rcond=None)[0]

        gamma -= delta
        if np.max(np.abs(delta)) < 1e-8:
            break

    # V(γ̂) is the inverse of the observed information, as Stata's
    # ``probit`` (and so ``heckman, twostep``) reports it. With
    # q_i = 2 D_i − 1 and λ_i = q_i φ(q_i Z_iγ̂) / Φ(q_i Z_iγ̂) the Hessian
    # weight is λ_i (λ_i + Z_iγ̂); the Fisher-scoring weight ``w`` used in
    # the iterations is its expectation.
    Zg = Z @ gamma
    q = 2.0 * D - 1.0
    lam = q * np.exp(stats.norm.logpdf(q * Zg) - stats.norm.logcdf(q * Zg))
    w_obs = lam * (lam + Zg)
    try:
        V_gamma = np.linalg.inv(Z.T @ (w_obs[:, None] * Z))
    except np.linalg.LinAlgError:
        V_gamma = _pinv(Z.T @ (w_obs[:, None] * Z))
    return gamma, V_gamma


# Citation
CausalResult._CITATIONS["heckman"] = (
    "@article{heckman1979sample,\n"
    "  title={Sample Selection Bias as a Specification Error},\n"
    "  author={Heckman, James J.},\n"
    "  journal={Econometrica},\n"
    "  volume={47},\n"
    "  number={1},\n"
    "  pages={153--161},\n"
    "  year={1979},\n"
    "  publisher={Wiley}\n"
    "}"
)
