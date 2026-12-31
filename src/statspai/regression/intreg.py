"""Interval regression (Stata ``intreg``).

The outcome ``y* = x'b + e``, ``e ~ N(0, sigma^2)``, is known only to lie in
``[lo, hi]``: a point when ``lo == hi``, left-censored when ``lo`` is
missing, right-censored when ``hi`` is missing, an interval otherwise.
Rows with both bounds missing carry no information and are dropped, as in
Stata. The log-likelihood contributions are

* point: ``ln phi((y - x'b) / s) - ln s``;
* left-censored: ``ln Phi((hi - x'b) / s)``;
* right-censored: ``ln Phi((x'b - lo) / s)``;
* interval: ``ln [Phi((hi - x'b) / s) - Phi((lo - x'b) / s)]``,

maximised over ``(b, ln s)`` -- Stata's ``/lnsigma`` -- by BFGS from OLS on
the interval midpoints, then Newton on complex-step scores.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import weight_rule
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._term_names import INTERCEPT, attach_term_aliases
from ..core._vcov import ml_vcov
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._censored_result import CensoredRegResult, fit_factor_levels
from ._optim_helpers import (
    LocationScaleStandardiser,
    inverse_information,
    ml_fit,
    outcome_scale,
    require_two_clusters,
    se_from_vcov,
    warn_not_converged,
)

__all__ = ["intreg"]


def _log_prob_between(a: Any, b: Any) -> Any:
    """``ln(Phi(b) - Phi(a))`` for ``a < b``, accurate in both tails and
    complex-step safe (the branch is chosen on the real part)."""
    upper = np.real(a) > 0
    # lower tail: Phi(b) [1 - Phi(a)/Phi(b)]; upper tail: by symmetry.
    # Both sides are evaluated and the unused one may hit log1p(-1); the
    # side kept is finite whenever Phi(b) - Phi(a) is representable.
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_side = special.log_ndtr(b) + np.log1p(
            -np.exp(special.log_ndtr(a) - special.log_ndtr(b))
        )
        up_side = special.log_ndtr(-a) + np.log1p(
            -np.exp(special.log_ndtr(-b) - special.log_ndtr(-a))
        )
    return np.where(upper, up_side, lo_side)


def _open_infinite_bounds(
    lo: np.ndarray, hi: np.ndarray, lo_name: str, hi_name: str
) -> Any:
    """Read ``-inf`` lower and ``+inf`` upper bounds as open (missing).

    An infinite bound used to enter the likelihood as a finite interval
    end and made every estimate NaN without a word. ``-inf`` below and
    ``+inf`` above say "unbounded", which is what a missing bound means
    (Stata ``intreg`` with ``.``). A lower bound of ``+inf`` or an upper
    bound of ``-inf`` describes no interval and is refused.
    """
    bad_lo = np.isposinf(lo)
    bad_hi = np.isneginf(hi)
    if bad_lo.any() or bad_hi.any():
        raise MethodIncompatibility(
            f"intreg: {int(bad_lo.sum())} row(s) have {lo_name} = +inf and "
            f"{int(bad_hi.sum())} row(s) have {hi_name} = -inf; such a bound "
            "leaves no interval for the outcome.",
            recovery_hint="Use NaN (or -inf) for an open lower bound and NaN "
            "(or +inf) for an open upper bound.",
            diagnostics={
                "n_lower_posinf": int(bad_lo.sum()),
                "n_upper_neginf": int(bad_hi.sum()),
            },
        )
    return np.where(np.isneginf(lo), np.nan, lo), np.where(np.isposinf(hi), np.nan, hi)


def _rhs_columns(formula: str, data: pd.DataFrame) -> Any:
    """Regressor columns of ``'lo + hi ~ rhs'`` without dropping rows on the
    (partly missing) bounds."""
    from ..core.utils import formula_to_columns

    lhs, rhs = formula.split("~", 1)
    bounds = [t.strip() for t in lhs.split("+")]
    if len(bounds) != 2 or not all(bounds):
        raise MethodIncompatibility(
            f"intreg: the left-hand side of {formula!r} must name the lower "
            "and the upper bound, 'lo + hi ~ x1 + x2'.",
        )
    one = "_intreg_one"
    while one in data.columns:
        one = "_" + one
    frame, _, x = formula_to_columns(f"{one} ~ {rhs}", data.assign(**{one: 1.0}))
    return frame.drop(columns=[one]), bounds[0], bounds[1], x


@records_call("intreg")
@accepts_aliases(robust="vce")
@weight_rule("intreg")
def intreg(
    data: pd.DataFrame,
    y_lower: Optional[str] = None,
    y_upper: Optional[str] = None,
    x: Optional[List[str]] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    alpha: float = 0.05,
    *,
    formula: Optional[str] = None,
    het: Optional[List[str]] = None,
) -> CausalResult:
    """
    Interval regression: a linear model for an outcome observed as an
    interval, by maximum likelihood.

    Equivalent to Stata's ``intreg lo hi x``. Each row's outcome lies in
    ``[lo, hi]``: equal bounds are an exact value, a missing lower bound
    is left-censoring at ``hi``, a missing upper bound is right-censoring
    at ``lo``. Tobit is the special case with one censoring point.

    Parameters
    ----------
    data : pd.DataFrame
    y_lower, y_upper : str
        Columns with the lower and upper bounds (``NaN`` = unbounded; a
        lower bound of ``-inf`` or an upper bound of ``+inf`` means the
        same, while ``+inf`` below or ``-inf`` above is refused).
    x : list of str
        Regressors (a constant is added).
    vce : {None, 'oim', 'robust', 'cluster'}, optional
        Observed information (default), sandwich, or cluster sandwich
        (``vce='cluster firm'`` or ``cluster='firm'``).
    cluster : str, optional
    weights : str, optional
        Sampling weights (``[pw=]``), which imply robust standard errors.
    alpha : float, default 0.05
    formula : str, optional
        ``'lo + hi ~ x1 + C(g)'`` instead of ``y_lower`` / ``y_upper`` /
        ``x``; factor and transformed terms become columns.
        ``- 1`` or ``0 +`` fits the model without a constant.
    het : list of str, optional
        Variables of a heteroskedastic scale, ``ln sigma_i = z_i'g`` with a
        constant (Stata ``intreg ..., het(varlist)``). The result then
        reports ``lnsigma:<var>`` and ``lnsigma:Intercept`` rows instead
        of ``sigma``. With ``y_lower == y_upper`` on every row this is the
        heteroskedastic linear model, with one open bound a
        heteroskedastic tobit. ``sp.margins`` is not available after a
        ``het=`` fit.

    Returns
    -------
    CausalResult
        ``params`` holds the coefficients and ``sigma``; ``model_info``
        counts the uncensored, left-, right- and interval-censored rows and
        gives ``lnsigma``, the log-likelihood and the Wald test of the
        slopes. ``sp.margins`` reports Stata's ``predict`` statistics
        (``xb`` by default, ``e(a,b)``, ``ystar(a,b)``, ``pr(a,b)``);
        ``result.predict(newdata, what=, se=True)`` gives them row by row,
        with standard errors, also after ``het=`` (``sigma_i = exp(z'g)``).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=500)})
    >>> y = 1 + 2 * df["x"] + rng.normal(size=500)
    >>> df["lo"] = np.floor(y)          # income reported in bands of 1
    >>> df["hi"] = df["lo"] + 1
    >>> df.loc[y < -1, "lo"] = np.nan   # bottom band open
    >>> fit = sp.intreg(df, y_lower="lo", y_upper="hi", x=["x"])
    >>> round(float(fit.params["x"]), 1)  # doctest: +SKIP
    2.0
    """
    from ..core._vcov_spec import parse_se_request

    se_req = parse_se_request(
        vce, cluster, function="intreg", supported=("nonrobust", "robust", "cluster")
    )
    se_kind, cluster = se_req.kind, se_req.cluster
    if weights is not None and se_kind == "nonrobust":
        se_kind = "robust"  # Stata: pweights imply vce(robust)
    formula_text = formula
    if formula is not None:
        if y_lower is not None or y_upper is not None or x is not None:
            raise MethodIncompatibility(
                "intreg: pass formula= or y_lower= / y_upper= / x=, not both.",
            )
        data, y_lower, y_upper, x = _rhs_columns(formula, data)
    if y_lower is None or y_upper is None or x is None:
        raise MethodIncompatibility(
            "intreg: the two bounds and the regressors are needed.",
            recovery_hint="Pass y_lower=, y_upper= and x=, or "
            "formula='lo + hi ~ x1 + x2'.",
        )
    x = [x] if isinstance(x, str) else list(x)
    het_vars = [het] if isinstance(het, str) else (list(het) if het else [])
    if het is not None and not het_vars:
        raise MethodIncompatibility(
            "intreg: het= names no variable.",
            recovery_hint="Pass het=['z1', ...] or leave het=None.",
        )
    needed = [y_lower, y_upper] + x + het_vars + [c for c in (cluster, weights) if c]
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(missing, list(data.columns), context="intreg")
    df = data.loc[
        data[x + het_vars + [c for c in (cluster, weights) if c]].notna().all(axis=1)
    ]
    lo = df[y_lower].to_numpy(dtype=float)
    hi = df[y_upper].to_numpy(dtype=float)
    lo, hi = _open_infinite_bounds(lo, hi, y_lower, y_upper)
    keep = ~(np.isnan(lo) & np.isnan(hi))
    df, lo, hi = df.loc[keep], lo[keep], hi[keep]
    bad = ~np.isnan(lo) & ~np.isnan(hi) & (lo > hi)
    if bad.any():
        raise MethodIncompatibility(
            f"intreg: {int(bad.sum())} row(s) have {y_lower} > {y_upper}.",
            recovery_hint="Swap or fix the bounds; Stata drops these rows "
            "with a note, which hides a data error.",
            diagnostics={"n_inverted": int(bad.sum())},
        )
    from ..core._collinear import drop_collinear_names
    from ..core.utils import formula_has_constant

    has_const = formula_has_constant(formula_text, x, "intreg")
    lead = [INTERCEPT] if has_const else []
    x, omitted = drop_collinear_names(df, x, "intreg", constant=has_const)
    n = len(df)
    X_raw = np.column_stack(
        [np.ones(n) for _ in lead] + [df[v].to_numpy(dtype=float) for v in x]
    )
    k = X_raw.shape[1]
    point = lo == hi
    left = np.isnan(lo) & ~np.isnan(hi)
    right = ~np.isnan(lo) & np.isnan(hi)
    inter = ~point & ~left & ~right
    if int(point.sum() + inter.sum()) == 0 and n < k + 1:
        raise DataInsufficient("intreg: too few observations.")
    wt = np.ones(n)
    # The fit uses weights rescaled to sum to n (the estimates and the
    # sandwich do not depend on the scale); the reported pseudo log
    # likelihood is Stata's sum of w_i * ll_i with the weights as given.
    ll_scale = 1.0
    if weights is not None:
        wt = df[weights].to_numpy(dtype=float)
        if not np.all(np.isfinite(wt)) or np.any(wt <= 0):
            raise MethodIncompatibility(
                "intreg: weights must be finite and strictly positive.",
                diagnostics={"weights": weights},
            )
        ll_scale = float(wt.sum() / n)
        wt = wt * (n / wt.sum())
    # Fit in standardised units (bounds divided by the spread of the
    # outcome, regressors centred and scaled) and map back exactly, so the
    # fit does not depend on the units of the bounds or of x.
    mid_raw = np.where(
        point | inter,
        0.5 * (np.nan_to_num(lo) + np.nan_to_num(hi)),
        np.where(left, np.nan_to_num(hi), np.nan_to_num(lo)),
    )
    if het_vars:
        return _intreg_het_result(
            df,
            X_raw,
            x,
            het_vars,
            lo,
            hi,
            wt,
            ll_scale,
            outcome_scale(mid_raw),
            se_kind,
            cluster,
            weights,
            omitted,
            alpha,
            y_lower,
            y_upper,
            formula_text,
        )
    std = LocationScaleStandardiser(
        X_raw, outcome_scale(mid_raw), intercept=0 if has_const else None
    )
    X = std.X
    lo0 = np.where(np.isnan(lo), 0.0, lo) / std.y_scale
    hi0 = np.where(np.isnan(hi), 0.0, hi) / std.y_scale
    half_log_2pi = 0.5 * np.log(2 * np.pi)

    def obs_loglik(theta: np.ndarray) -> np.ndarray:
        xb = X @ theta[:k]
        ln_s = theta[k]
        s = np.exp(ln_s)
        out = np.zeros(n, dtype=np.result_type(theta, float))
        if point.any():
            r = (lo0[point] - xb[point]) / s
            out[point] = -half_log_2pi - ln_s - 0.5 * r * r
        if left.any():
            out[left] = special.log_ndtr((hi0[left] - xb[left]) / s)
        if right.any():
            out[right] = special.log_ndtr((xb[right] - lo0[right]) / s)
        if inter.any():
            out[inter] = _log_prob_between(
                (lo0[inter] - xb[inter]) / s, (hi0[inter] - xb[inter]) / s
            )
        return wt * out

    mid = np.where(point | inter, 0.5 * (lo0 + hi0), np.where(left, hi0, lo0))
    b0 = _lstsq(X, mid, rcond=None)[0]
    s0 = max(float(np.std(mid - X @ b0)), 1e-3)
    theta_std, scores, H, converged, grad_norm, _ = ml_fit(
        obs_loglik, np.append(b0, np.log(s0)), maxiter=2000, gtol=1e-5
    )
    if not converged:
        warn_not_converged("intreg", grad_norm)
    theta = std.to_original(theta_std)
    with np.errstate(all="ignore"):
        loglik = std.loglik(
            float(np.sum(obs_loglik(theta_std))), float(wt[point].sum())
        )
    clusters = df[cluster].to_numpy() if se_kind == "cluster" else None
    if clusters is not None:
        require_two_clusters(clusters, "intreg")
    V = std.vcov(
        ml_vcov(
            inverse_information(H),
            scores if se_kind != "nonrobust" else None,
            kind=se_kind,
            clusters=clusters,
        )
    )
    se = se_from_vcov(V)
    beta, sigma = theta[:k], float(np.exp(theta[k]))
    names = lead + x
    with np.errstate(divide="ignore", invalid="ignore"):
        z = beta / se[:k]
    pv = 2 * stats.norm.sf(np.abs(z))
    detail = pd.DataFrame(
        {
            "variable": names + ["sigma"],
            "coefficient": np.append(beta, sigma),
            "se": np.append(se[:k], se[k] * sigma),
            "z": np.append(z, np.nan),
            "pvalue": np.append(pv, np.nan),
        }
    )
    slopes = slice(len(lead), k)
    wald, wald_df, _ = wald_or_drop(
        beta[slopes], V[slopes, slopes], "sp.intreg: the model Wald test", names=x
    )
    model_info: Dict[str, Any] = {
        "omitted": omitted,
        "method": "Interval regression (ML)",
        "sigma": sigma,
        "lnsigma": float(theta[k]),
        "lnsigma_se": float(se[k]),
        "n_uncensored": int(point.sum()),
        "n_left_censored": int(left.sum()),
        "n_right_censored": int(right.sum()),
        "n_interval": int(inter.sum()),
        "log_likelihood": ll_scale * loglik,
        "wald_chi2": wald,
        "wald_df": wald_df,
        "wald_pvalue": float(stats.chi2.sf(wald, wald_df)) if x else np.nan,
        "converged": converged,
        "gradient_norm": grad_norm,
        "vce": se_kind,
        "cluster": cluster if se_kind == "cluster" else None,
        "n_clusters": (
            int(pd.Series(clusters).nunique()) if clusters is not None else None
        ),
        "weights": weights,
        # covariance of the reported (b, sigma): delta method on the
        # (b, ln sigma) covariance, diagonal = squared reported SEs
        "var_cov": V
        * np.outer(np.append(np.ones(k), sigma), np.append(np.ones(k), sigma)),
    }
    z_crit = stats.norm.ppf(1 - alpha / 2)
    j = len(lead) if x else 0
    est, s_e = float(beta[j]), float(se[j])
    res = CensoredRegResult(
        method="Interval regression",
        estimand=f"beta_{names[j]}",
        estimate=est,
        se=s_e,
        pvalue=float(pv[j]),
        ci=(est - z_crit * s_e, est + z_crit * s_e),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="intreg",
    )
    res._ml_state = {
        "model": "intreg",
        "theta": np.asarray(theta, dtype=float),
        "vcov": np.asarray(V, dtype=float),
        "terms": names,
        "ll": None,
        "ul": None,
        "bounds": [y_lower, y_upper],
        "formula": formula_text,
        "nobs": n,
    }
    res._censored_state = {
        "model": "intreg",
        "theta": np.asarray(theta, dtype=float),
        "V": np.asarray(V, dtype=float),
        "terms": names,
        "ls_terms": [INTERCEPT],
        "limits": (-np.inf, np.inf),
        "formula": formula_text,
        "factor_levels": fit_factor_levels(names, df),
        "X": X_raw,
        "Z": np.ones((n, 1)),
        "index": df.index,
    }
    return attach_term_aliases(res, {"const": INTERCEPT}, "sp.intreg")


def _intreg_het_result(
    df: pd.DataFrame,
    X_raw: np.ndarray,
    x: List[str],
    het_vars: List[str],
    lo: np.ndarray,
    hi: np.ndarray,
    wt: np.ndarray,
    ll_scale: float,
    y_scale: float,
    se_kind: str,
    cluster: Optional[str],
    weights: Optional[str],
    omitted: Any,
    alpha: float,
    y_lower: str,
    y_upper: str,
    formula: Optional[str],
) -> CausalResult:
    """``intreg ..., het()``: fit and the result object."""
    from ._intreg_het import fit_intreg_het

    n, k = X_raw.shape
    Z = np.column_stack([np.ones(n)] + [df[v].to_numpy(dtype=float) for v in het_vars])
    if _matrix_rank(Z) < Z.shape[1]:
        raise MethodIncompatibility(
            "intreg: the het= variables are collinear (with each other or "
            "the constant).",
            recovery_hint="Drop the redundant het= variable.",
        )
    clusters = df[cluster].to_numpy() if se_kind == "cluster" else None
    if clusters is not None:
        require_two_clusters(clusters, "intreg")
    fit = fit_intreg_het(X_raw, Z, lo, hi, wt, y_scale, se_kind, clusters)
    theta, V = fit["theta"], fit["V"]
    se = se_from_vcov(V)
    # one column more than regressors: the constant (absent after '- 1')
    lead = [INTERCEPT] if k > len(x) else []
    names = lead + x + [f"lnsigma:{v}" for v in [INTERCEPT] + list(het_vars)]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = theta / se
    pv = 2 * stats.norm.sf(np.abs(z))
    detail = pd.DataFrame(
        {"variable": names, "coefficient": theta, "se": se, "z": z, "pvalue": pv}
    )
    slopes = slice(len(lead), k)
    wald, wald_df, _ = wald_or_drop(
        theta[slopes], V[slopes, slopes], "sp.intreg: the model Wald test", names=x
    )
    point = lo == hi
    left = np.isnan(lo) & ~np.isnan(hi)
    right = ~np.isnan(lo) & np.isnan(hi)
    model_info: Dict[str, Any] = {
        "omitted": omitted,
        "method": "Interval regression (ML), heteroskedastic",
        "het": list(het_vars),
        "sigma": None,
        "n_uncensored": int(point.sum()),
        "n_left_censored": int(left.sum()),
        "n_right_censored": int(right.sum()),
        "n_interval": int((~point & ~left & ~right).sum()),
        "log_likelihood": ll_scale * fit["loglik"],
        "wald_chi2": wald,
        "wald_df": wald_df,
        "wald_pvalue": float(stats.chi2.sf(wald, wald_df)) if x else np.nan,
        "converged": fit["converged"],
        "gradient_norm": fit["grad_norm"],
        "vce": se_kind,
        "cluster": cluster if se_kind == "cluster" else None,
        "n_clusters": (
            int(pd.Series(clusters).nunique()) if clusters is not None else None
        ),
        "weights": weights,
        "var_cov": V,
    }
    z_crit = stats.norm.ppf(1 - alpha / 2)
    j = len(lead) if x else 0
    est, s_e = float(theta[j]), float(se[j])
    res = CensoredRegResult(
        method="Interval regression",
        estimand=f"beta_{names[j]}",
        estimate=est,
        se=s_e,
        pvalue=float(pv[j]),
        ci=(est - z_crit * s_e, est + z_crit * s_e),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="intreg",
    )
    res._censored_state = {
        "model": "intreg",
        "theta": np.asarray(theta, dtype=float),
        "V": np.asarray(V, dtype=float),
        "terms": names[:k],
        "ls_terms": [INTERCEPT] + list(het_vars),
        "limits": (-np.inf, np.inf),
        "formula": formula,
        "factor_levels": fit_factor_levels(names[:k], df),
        "X": X_raw,
        "Z": Z,
        "index": df.index,
    }
    return attach_term_aliases(res, {"const": INTERCEPT}, "sp.intreg")
