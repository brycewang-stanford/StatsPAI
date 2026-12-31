"""
Tobit (1958) censored regression model.

For outcomes censored at a lower and/or upper limit (e.g., wages
observed only if employed, expenditure ≥ 0).

    Y_i* = X_i'β + ε_i,    ε_i ~ N(0, σ²)
    Y_i  = max(Y_i*, L)     (left-censored at L)

References
----------
Tobin, J. (1958).
"Estimation of Relationships for Limited Dependent Variables."
*Econometrica*, 26(1), 24-36. [@tobin1958estimation]

Amemiya, T. (1984).
"Tobit Models: A Survey."
*Journal of Econometrics*, 24(1-2), 3-61. [@amemiya1984tobit]
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_aliases, accepts_formula_first
from .._deferred import stats
from .._input_validation import MissingPolicy, checks_input, missing_named_columns
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._reference_dist import critical_value, pick_crit_dist, two_sided_p
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._censored_result import CensoredRegResult, fit_factor_levels


@records_call("tobit")
@accepts_formula_first()
@accepts_aliases(robust="vce", covariates="x")
@checks_input("tobit", outcome=("formula", "y"))
@records_provenance("sp.tobit")
def tobit(
    data: pd.DataFrame,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    ll: Optional[float] = 0,
    ul: Optional[float] = None,
    alpha: float = 0.05,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    method: str = "mle",
    *,
    formula: Optional[str] = None,
    missing: MissingPolicy = "drop",
    crit_dist: Optional[str] = None,
) -> CausalResult:
    """
    Tobit (Type I) censored regression via MLE.

    Equivalent to Stata's ``tobit y x, ll(0)``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Censored outcome variable.
    x : list of str
        Regressors.
    method : {'mle', 'scls'}, default 'mle'
        ``'scls'`` is Powell's symmetrically censored least squares. It
        needs only a symmetric error around ``x'b`` and stays consistent
        under heteroskedasticity and non-normality, where the maximum
        likelihood estimator does not. It uses only observations with
        ``x'b`` above the limit, so it is less precise when the model is
        right, reports no ``sigma``, and is defined for a lower limit
        only. Its standard errors are Powell's sandwich (cluster-robust
        with ``cluster=``). Use it when :func:`cmtest` rejects.
    ll : float or None, default 0
        Lower censoring limit. Observations with Y ≤ ll are censored.
        ``None`` means no lower limit (Stata's ``tobit y x, ul(#)``); the
        default of 0 is this function's, not Stata's, where a limit applies
        only when it is written.
        Set to ``-np.inf`` for no lower censoring.
    ul : float, optional
        Upper censoring limit. Default: no upper censoring.
    alpha : float, default 0.05
    vce : str, optional
        Standard errors: ``None`` / ``'oim'`` (observed information, Stata's
        default), ``'robust'`` (``vce(robust)``, with Stata's ``N/(N-1)``)
        or ``'cluster'``; ``vce="cluster firm"`` also works. ``robust=`` is
        accepted as an alias.
    cluster : str, optional
        Cluster column (Stata ``vce(cluster c)``, factor ``G/(G-1)``).
    weights : str, optional
        Sampling-weight column (Stata ``[pw=]``): the log-likelihood is
        weighted and, as in Stata, the standard errors are robust.
    formula : str, optional
        ``"y ~ x1 + I(x1**2) + C(g)"`` in place of ``y=`` and ``x=``.
        Transformed, factor and interaction terms are built as columns
        and named as ``sp.regress`` names them.
        ``- 1`` or ``0 +`` fits the model without a constant.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    crit_dist : {'normal', 't'}, optional
        Reference distribution of the p-values and limits. ``'normal'``
        (default) is R's ``censReg`` and ``AER::tobit``; ``'t'`` is Stata's
        ``tobit``, t with ``e(df_r) = N - (number of slopes)`` degrees of
        freedom whatever the ``vce()``. Estimates and standard errors do not
        change.

    Returns
    -------
    CausalResult
        MLE coefficients and sigma. ``result.predict(newdata, what=)``
        gives Stata's ``predict`` statistics: ``'xb'`` (default),
        ``'ystar'`` (mean of the censored outcome), ``'e'`` (mean given
        uncensored), ``'pr'`` (probability of being uncensored), each also
        with limits as ``'ystar(a,b)'``, plus ``'stdp'`` and ``'stdf'``;
        ``se=True`` adds delta-method standard errors and intervals.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> wage = rng.uniform(5, 25, n)
    >>> education = rng.integers(8, 18, n)
    >>> children = rng.integers(0, 4, n)
    >>> latent = (-20 + 1.5 * wage + 2.0 * education
    ...           - 5.0 * children + rng.normal(0, 8, n))
    >>> df = pd.DataFrame({
    ...     'hours': np.maximum(latent, 0),  # weekly hours, censored at 0
    ...     'wage': wage, 'education': education, 'children': children,
    ... })
    >>> result = sp.tobit(df, y='hours',
    ...                   x=['wage', 'education', 'children'], ll=0)
    >>> print(result.summary())  # doctest: +SKIP

    Notes
    -----
    The Tobit log-likelihood for left-censoring at L:

    .. math::
        \\ell = \\sum_{y_i > L} \\left[
            -\\frac{1}{2}\\log(2\\pi\\sigma^2)
            - \\frac{(y_i - x_i'\\beta)^2}{2\\sigma^2}
        \\right]
        + \\sum_{y_i = L} \\log \\Phi\\left(
            \\frac{L - x_i'\\beta}{\\sigma}
        \\right)

    **Marginal effects**: The coefficient β does NOT directly give the
    marginal effect on E[Y|X]. The marginal effect on the observed
    (uncensored) mean is β × Φ(X'β/σ).

    See Tobin (1958, *Econometrica*).
    """
    from ..core._vcov_spec import parse_se_request

    dist = pick_crit_dist(
        crit_dist,
        function="tobit",
        default="normal",
        t_rule="N minus the number of slopes, Stata's tobit",
    )
    if ll is None:
        ll = -np.inf  # no lower limit
    se_req = parse_se_request(
        vce,
        cluster,
        function="tobit",
        supported=("nonrobust", "robust", "cluster"),
    )
    se_kind, cluster = se_req.kind, se_req.cluster
    if weights is not None and se_kind == "nonrobust":
        # Stata: pweights imply vce(robust); the OIM variance is not valid
        # for a pseudo-likelihood.
        se_kind = "robust"
    if formula is not None:
        if y is not None or x is not None:
            raise MethodIncompatibility(
                "tobit: pass a formula or y= and x=, not both.",
                diagnostics={"formula": formula},
            )
        from ..core.utils import formula_to_columns

        data, y, x = formula_to_columns(formula, data)
    if y is None or x is None:
        raise MethodIncompatibility(
            "tobit: the outcome and the regressors are needed.",
            recovery_hint="Pass formula='y ~ x1 + x2', or y= and x=.",
        )
    extra = [c for c in (cluster, weights) if isinstance(c, str)]
    named = missing_named_columns(
        {
            "y": y,
            "x": x if isinstance(x, str) else list(x),
            "cluster": cluster if isinstance(cluster, str) else None,
            "weights": weights if isinstance(weights, str) else None,
        },
        data.columns,
    )
    if named:
        raise ColumnNotFound.from_missing(
            named,
            list(data.columns),
            context="tobit",
            extra_diagnostics={"missing": list(named.values())},
        )
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, list(x), function="tobit")
    from ..core.utils import formula_has_constant

    has_const = formula_has_constant(formula, x, "tobit")
    lead = [INTERCEPT] if has_const else []
    df = data[list(dict.fromkeys([y] + list(x) + extra))].dropna()
    from ..core._collinear import drop_collinear_names

    x, collinear_omitted = drop_collinear_names(df, x, "tobit", constant=has_const)
    Y = df[y].values.astype(float)
    X = np.column_stack(
        [np.ones(len(df)) for _ in lead] + [df[v].values.astype(float) for v in x]
    )
    n, k = X.shape
    levels = fit_factor_levels(list(x), data.loc[data.index.isin(df.index)])
    method_key = str(method).lower()
    if method_key not in ("mle", "ml", "scls"):
        raise MethodIncompatibility(
            f"tobit: method={method!r} is not available; use 'mle' or 'scls'."
        )
    if method_key == "scls":
        if dist == "t":
            raise MethodIncompatibility(
                "tobit: crit_dist='t' is Stata's rule for the likelihood "
                "estimator; method='scls' reports normal inference.",
                recovery_hint="Drop crit_dist=, or use method='mle'.",
            )
        if not has_const:
            raise MethodIncompatibility(
                "tobit: method='scls' needs the constant, which absorbs the "
                f"censoring limit; the formula {formula!r} removes it.",
                recovery_hint="Drop '- 1' / '+ 0', or use method='mle'.",
            )
        scls = _tobit_scls(
            df,
            Y,
            X,
            list(x),
            ll,
            ul,
            cluster,
            weights,
            alpha,
            formula,
            levels,
        )
        if isinstance(formula, str):
            scls.model_info["formula"] = formula
        return scls
    # The fit uses weights rescaled to sum to n (the estimates and the
    # sandwich do not depend on the scale); the reported pseudo log
    # likelihood is Stata's sum of w_i * ll_i with the weights as given.
    ll_scale = 1.0
    wt = np.ones(n)
    if weights is not None:
        wt = df[weights].to_numpy(dtype=float)
        if not np.all(np.isfinite(wt)) or np.any(wt <= 0):
            raise MethodIncompatibility(
                "tobit: weights must be finite and strictly positive.",
                diagnostics={"weights": weights},
            )
        ll_scale = float(wt.sum() / n)
        wt = wt * (n / wt.sum())

    if ul is None:
        ul = np.inf

    censored_low = Y <= ll
    if np.isfinite(ul):
        censored_high = Y >= ul
    else:
        censored_high = np.zeros(len(Y), dtype=bool)
    uncensored = ~censored_low & ~censored_high

    n_censored = int(censored_low.sum() + censored_high.sum())
    n_uncensored = uncensored.sum()

    if n_uncensored < k + 1:
        raise DataInsufficient("Not enough uncensored observations.")

    # Fit in standardised units (outcome and limits divided by sd(y),
    # regressors centred and scaled) and map back exactly, so the fit does
    # not depend on the units of y or x. Before, BFGS ran on the raw scale
    # with a finite-difference gradient.
    from ._optim_helpers import (
        LocationScaleStandardiser,
        inverse_information,
        ml_fit,
        outcome_scale,
        se_from_vcov,
        warn_not_converged,
    )

    std = LocationScaleStandardiser(
        X, outcome_scale(Y), intercept=0 if has_const else None
    )
    X_std = std.X
    Y_std = Y / std.y_scale
    ll_std = ll / std.y_scale
    ul_std = ul / std.y_scale

    # Initial values from OLS on uncensored
    beta_init = _lstsq(X_std[uncensored], Y_std[uncensored], rcond=None)[0]
    resid_init = Y_std[uncensored] - X_std[uncensored] @ beta_init
    theta0 = np.concatenate([beta_init, [np.log(max(float(np.std(resid_init)), 1e-3))]])

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        """Per-observation weighted log-likelihood, complex-step safe."""
        xb = X_std @ theta[:k]
        ln_s = theta[k]
        s = np.exp(ln_s)
        out = np.zeros(n, dtype=np.result_type(theta, float))
        r = (Y_std[uncensored] - xb[uncensored]) / s
        out[uncensored] = -0.5 * np.log(2 * np.pi) - ln_s - 0.5 * r * r
        if censored_low.any():
            out[censored_low] = special.log_ndtr((ll_std - xb[censored_low]) / s)
        if censored_high.any():
            out[censored_high] = special.log_ndtr((xb[censored_high] - ul_std) / s)
        return wt * out

    # BFGS on exact scores, then Newton steps to the optimum Stata's
    # Newton-Raphson reaches.
    theta_std, scores, H, converged, grad_norm, n_iter = ml_fit(obs_loglik, theta0)
    if not converged:
        warn_not_converged("tobit", grad_norm)
    theta_hat = std.to_original(theta_std)
    with np.errstate(all="ignore"):
        loglik = std.loglik(
            float(np.sum(obs_loglik(theta_std))), float(wt[uncensored].sum())
        )
    beta = theta_hat[:k]
    sigma = np.exp(theta_hat[k])

    # Standard errors from the observed information of the polished fit.
    # Before 1.32 the second difference of the log-likelihood (~1e-5
    # accurate); earlier still `result.hess_inv` from BFGS, 13-30% off
    # R censReg::censReg and Stata `tobit` (parity finding #9).
    from ..core._vcov import ml_vcov

    clusters = df[cluster].to_numpy() if se_kind == "cluster" else None
    V_full = std.vcov(
        ml_vcov(
            inverse_information(H),
            scores if se_kind != "nonrobust" else None,
            kind=se_kind,
            clusters=clusters,
        )
    )
    se_full = se_from_vcov(V_full)

    se_beta = se_full[:k]
    se_sigma = se_full[k] * sigma  # delta method for exp transform
    sigma_jac = np.append(np.ones(k), sigma)

    var_names = lead + x
    z_stats = beta / se_beta
    # Stata's e(df_r) is N - e(df_m): the slopes only, clustered or not.
    df_ref = float(n - len(x)) if dist == "t" else math.inf
    pvals = np.array([two_sided_p(z, df_ref) for z in z_stats])
    z_crit = critical_value(alpha, df_ref)

    detail = pd.DataFrame(
        {
            "variable": var_names + ["sigma"],
            "coefficient": np.append(beta, sigma),
            "se": np.append(se_beta, se_sigma),
            "z": np.append(z_stats, np.nan),
            "pvalue": np.append(pvals, np.nan),
        }
    )

    # Main estimate: first regressor
    main_coef = float(beta[len(lead)])
    main_se = float(se_beta[len(lead)])
    main_p = float(pvals[len(lead)])
    ci = (main_coef - z_crit * main_se, main_coef + z_crit * main_se)

    model_info = {
        "omitted": collinear_omitted,
        "method": "Tobit MLE",
        "sigma": float(sigma),
        "n_censored": int(n_censored),
        "n_uncensored": int(n_uncensored),
        "censor_pct": round(n_censored / n * 100, 1),
        "lower_limit": ll,
        "upper_limit": ul if np.isfinite(ul) else None,
        "log_likelihood": ll_scale * loglik,
        "converged": converged,
        # quasi-Newton iterations before the Newton polish
        "n_iter": n_iter,
        "gradient_norm": grad_norm,
        "vce": se_kind,
        "cluster": cluster if se_kind == "cluster" else None,
        "n_clusters": (int(df[cluster].nunique()) if se_kind == "cluster" else None),
        "weights": weights,
        "conventions": {
            "crit_dist": dist,
            "crit_df": None if dist == "normal" else int(df_ref),
        },
        # covariance of the reported (b, sigma): the ML covariance of
        # (b, ln sigma) with the delta method on the sigma row and column,
        # so its diagonal is the squared reported SEs (vcov / test / nlcom)
        "var_cov": V_full * np.outer(sigma_jac, sigma_jac),
    }
    if isinstance(formula, str):
        model_info["formula"] = formula

    fit = CensoredRegResult(
        method="Tobit (Censored Regression)",
        estimand=f"beta_{x[0]}",
        estimate=main_coef,
        se=main_se,
        pvalue=main_p,
        ci=ci,
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="tobit",
    )
    # linear prediction x'b (Stata's default predict after tobit) and the
    # response residual y - x'b on the rows used
    xb_hat = X @ beta
    fit._store_fit(xb_hat, Y - xb_hat, df.index, "tobit")
    # What sp.margins needs: the estimation-scale parameters (b, ln sigma),
    # their full covariance and the censoring limits.
    fit._ml_state = {
        "model": "tobit",
        "theta": np.asarray(theta_hat, dtype=float),
        "vcov": np.asarray(V_full, dtype=float),
        "terms": list(var_names),
        "ll": float(ll) if np.isfinite(ll) else None,
        "ul": float(ul) if np.isfinite(ul) else None,
        "formula": formula,
        "nobs": int(n),
    }
    fit._censored_state = {
        "model": "tobit",
        "theta": np.asarray(theta_hat, dtype=float),
        "V": np.asarray(V_full, dtype=float),
        "terms": list(var_names),
        "ls_terms": [INTERCEPT],
        "limits": (float(ll), float(ul)),
        "formula": formula,
        "factor_levels": levels,
        "X": X,
        "Z": np.ones((n, 1)),
        "index": df.index,
    }
    if weights is None:
        # What sp.cmtest needs to rebuild the likelihood and its moments.
        fit._cm_design = {
            "model": "tobit",
            "y": Y,
            "X": X,
            "names": var_names,
            "theta": theta_hat,
            "ll": ll if np.isfinite(ll) else None,
            "ul": ul if np.isfinite(ul) else None,
        }
        # Unweighted per-observation log-likelihood (sp.vuong).
        # (weights are absent on this branch; densities carry -ln(y scale))
        fit._llobs = np.real(obs_loglik(theta_std)) - uncensored * np.log(std.y_scale)
    return attach_term_aliases(fit, {"const": INTERCEPT}, "sp.tobit")


def _tobit_scls(
    df: pd.DataFrame,
    Y: np.ndarray,
    X: np.ndarray,
    x: List[str],
    ll: float,
    ul: Optional[float],
    cluster: Optional[str],
    weights: Optional[str],
    alpha: float,
    formula: Optional[str],
    levels: Dict[str, Any],
) -> CausalResult:
    """Powell's (1986) symmetrically censored least squares.

    With the limit at zero, an observation with ``x'b > 0`` has its error
    censored from below at ``-x'b``. Censoring it from above at ``x'b`` as
    well, i.e. replacing ``y`` by ``min(y, 2 x'b)``, restores the symmetry
    of the error around ``x'b``, and least squares on those observations is
    consistent. The estimator is the fixed point of that regression.
    """
    if ul is not None and np.isfinite(ul):
        raise MethodIncompatibility(
            "tobit: method='scls' is defined for a lower limit only; set ul=None."
        )
    if ll is None or not np.isfinite(ll):
        raise MethodIncompatibility("tobit: method='scls' needs a finite ll.")
    if weights is not None:
        raise MethodIncompatibility("tobit: method='scls' does not take weights.")
    n, k = X.shape
    Ys = Y - ll  # limit at zero; the shift goes back into the constant
    mid = Ys > 0
    if int(mid.sum()) < k + 1:
        raise DataInsufficient("Not enough uncensored observations.")
    b = _lstsq(X[mid], Ys[mid], rcond=None)[0]
    converged = False
    for n_iter in range(1, 5001):
        xb = X @ b
        keep = xb > 0
        if int(keep.sum()) < k + 1:
            raise DataInsufficient(
                "tobit: symmetrically censored least squares ran out of "
                f"observations with a positive index ({int(keep.sum())} left "
                f"for {k} coefficients); the data are too heavily censored."
            )
        Xk = X[keep]
        b_new = np.linalg.solve(Xk.T @ Xk, Xk.T @ np.minimum(Ys[keep], 2.0 * xb[keep]))
        done = np.max(np.abs(b_new - b)) < 1e-12 * (1.0 + np.max(np.abs(b)))
        b = b_new
        if done:
            converged = True
            break
    if not converged:
        from ..exceptions import ConvergenceFailure

        raise ConvergenceFailure(
            "tobit: the symmetrically censored least squares iteration did "
            "not settle in 5000 steps."
        )
    xb = X @ b
    u = Ys - xb
    keep = xb > 0
    inner = keep & (np.abs(u) < xb)
    C = X[inner].T @ X[inner]
    psi = X * (keep * (np.minimum(Ys, 2.0 * xb) - xb))[:, None]
    if cluster is not None:
        codes = pd.factorize(df[cluster].to_numpy())[0]
        sums = np.zeros((codes.max() + 1, k))
        np.add.at(sums, codes, psi)
        g = sums.shape[0]
        D = sums.T @ sums * (g / (g - 1.0))
    else:
        D = psi.T @ psi
    C_inv = np.linalg.inv(C)
    V = C_inv @ D @ C_inv
    se = np.sqrt(np.diag(V))
    beta = b.copy()
    beta[0] += ll
    var_names = [INTERCEPT] + x
    z_stats = beta / se
    pvals = 2 * stats.norm.sf(np.abs(z_stats))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    detail = pd.DataFrame(
        {
            "variable": var_names,
            "coefficient": beta,
            "se": se,
            "z": z_stats,
            "pvalue": pvals,
        }
    )
    fit = CensoredRegResult(
        method="Tobit (symmetrically censored least squares)",
        estimand=f"beta_{x[0]}",
        estimate=float(beta[1]),
        se=float(se[1]),
        pvalue=float(pvals[1]),
        ci=(float(beta[1] - z_crit * se[1]), float(beta[1] + z_crit * se[1])),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info={
            "method": "Tobit SCLS",
            "n_censored": int((~mid).sum()),
            "n_uncensored": int(mid.sum()),
            "n_used": int(keep.sum()),
            "n_symmetric": int(inner.sum()),
            "censor_pct": round(float((~mid).mean()) * 100, 1),
            "lower_limit": ll,
            "upper_limit": None,
            "converged": True,
            "n_iter": n_iter,
            "vce": "cluster" if cluster is not None else "robust",
            "cluster": cluster,
            "n_clusters": (int(df[cluster].nunique()) if cluster is not None else None),
            "var_cov": V,
        },
        _citation_key="tobit_scls",
    )
    xb_hat = X @ beta
    fit._store_fit(xb_hat, Y - xb_hat, df.index, "tobit")
    fit._censored_state = {
        "model": "tobit",
        "theta": beta,
        "V": V,
        "terms": list(var_names),
        "ls_terms": None,
        "limits": (float(ll), np.inf),
        "formula": formula,
        "factor_levels": levels,
        "X": X,
        "Z": None,
        "index": df.index,
    }
    return attach_term_aliases(fit, {"const": INTERCEPT}, "sp.tobit")


CausalResult._CITATIONS["tobit_scls"] = (
    "@article{powell1986symmetrically,\n"
    "  title={Symmetrically Trimmed Least Squares Estimation for Tobit Models},\n"
    "  author={Powell, James L.},\n"
    "  journal={Econometrica},\n"
    "  volume={54},\n"
    "  number={6},\n"
    "  pages={1435--1460},\n"
    "  year={1986},\n"
    "  doi={10.2307/1914308}\n"
    "}"
)

# Citation
CausalResult._CITATIONS["tobit"] = (
    "@article{tobin1958estimation,\n"
    "  title={Estimation of Relationships for Limited Dependent Variables},\n"
    "  author={Tobin, James},\n"
    "  journal={Econometrica},\n"
    "  volume={26},\n"
    "  number={1},\n"
    "  pages={24--36},\n"
    "  year={1958},\n"
    "  publisher={Wiley}\n"
    "}"
)
