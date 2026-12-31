"""
Lee Bounds and Manski Bounds for partial identification.

Lee Bounds (Lee 2009):
  When treatment causes differential sample selection (attrition),
  standard ATE is not point-identified. Lee bounds trim the
  "excess" observations in the group with higher retention to
  produce sharp bounds on the ATE.

  If proportion observed is p1 in treated and p0 in control:
  - Always-observed proportion q = p0/p1 (if p1 > p0)
  - Lower bound: trim top q fraction of treated outcomes
  - Upper bound: trim bottom q fraction of treated outcomes

Manski Bounds (Manski 1990):
  Under no assumptions beyond bounded outcomes, the ATE lies in:
    [E[Y|D=1] - Y_max * P(D=0) - E[Y|D=0] * P(D=0),
     E[Y|D=1] - Y_min * P(D=0) - E[Y|D=0] * P(D=0)]
  Width = Y_max - Y_min (uninformative without further assumptions).

  With monotone treatment response (MTR) or monotone treatment
  selection (MTS), tighter bounds are obtained.

References
----------
Lee, D. S. (2009). "Training, Wages, and Sample Selection:
Estimating Sharp Bounds on Treatment Effects."
Review of Economic Studies, 76(3), 1071-1102. [@lee2009training]

Manski, C. F. (1990). "Nonparametric Bounds on Treatment Effects."
American Economic Review P&P, 80(2), 319-323. [@manski1990nonparametric]

Imbens, G. W. & Manski, C. F. (2004). "Confidence Intervals for Partially
Identified Parameters." Econometrica, 72(6), 1845-1857.
doi:10.1111/j.1468-0262.2004.00555.x.
(Confidence interval for the partially identified parameter used by
``lee_bounds``; refs verified via Crossref and RePEc/IDEAS.)
"""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats
from .._input_validation import check_columns
from ..core.results import CausalResult
from ..exceptions import AssumptionViolation, MethodIncompatibility


def _imbens_manski_cn(delta: float, sigma_max: float, alpha: float = 0.05) -> float:
    """Imbens & Manski (2004) critical value for a partially identified scalar.

    Solves ``Phi(C_n + delta / sigma_max) - Phi(-C_n) = 1 - alpha`` for ``C_n``,
    where ``delta`` is the width of the estimated identified set and
    ``sigma_max`` the larger of the two endpoint standard errors. The root lies
    in ``[z_{1-alpha}, z_{1-alpha/2}]`` and interpolates between the one-sided
    critical value (wide bounds) and the two-sided one (point identification).

    References
    ----------
    [@imbens2004confidence]
    """
    z_one = float(sp_stats.norm.ppf(1 - alpha))
    z_two = float(sp_stats.norm.ppf(1 - alpha / 2))
    if not np.isfinite(sigma_max) or sigma_max <= 0:
        return z_two if delta <= 0 else z_one
    ratio = float(delta) / float(sigma_max)

    def _eq(c: float) -> float:
        return float(sp_stats.norm.cdf(c + ratio) - sp_stats.norm.cdf(-c) - (1 - alpha))

    if _eq(z_two) <= 0:  # point-identified limit (delta -> 0)
        return z_two
    if _eq(z_one) >= 0:  # wide-bounds limit (delta / sigma_max -> inf)
        return z_one
    return float(brentq(_eq, z_one, z_two, xtol=1e-10))


def _bounds_pvalue(
    lb: float,
    ub: float,
    se_lb: float,
    se_ub: float,
    interval: str = "imbens_manski",
) -> float:
    """p-value of ``H0: effect = 0`` for a partially identified effect.

    It is the level at which the reported interval's nearer end reaches
    zero, so ``p < alpha`` exactly when the ``1 - alpha`` interval excludes
    zero. With zero inside the estimated identified set the data cannot
    reject it at any level and the p-value is 1.

    ``interval='imbens_manski'`` inverts the Imbens-Manski interval:
    ``p = 1 - Phi(c + width / sigma_max) + Phi(-c)`` with ``c`` the distance
    from zero to the nearer bound in units of that bound's standard error.
    ``interval='set'`` inverts the interval that puts ``z_{1-alpha/2}`` on
    each bound: ``p = 2 Phi(-c)``.
    """
    if lb <= 0.0 <= ub:
        return 1.0
    if lb > 0.0:
        dist, se = lb, se_lb
    else:
        dist, se = -ub, se_ub
    if not np.isfinite(se):
        return float("nan")
    if se <= 0.0:
        return 0.0
    c = dist / se
    if interval == "set":
        return float(min(1.0, 2.0 * sp_stats.norm.sf(c)))
    sigma_max = max(se_lb, se_ub)
    ratio = (ub - lb) / sigma_max
    p = 1.0 - sp_stats.norm.cdf(c + ratio) + sp_stats.norm.cdf(-c)
    return float(min(1.0, max(0.0, p)))


# ======================================================================
# Lee Bounds
# ======================================================================


@accepts_aliases(seed="random_state")
def lee_bounds(
    data: pd.DataFrame,
    y: str,
    treat: str,
    selection: Optional[str] = None,
    covariates: Optional[List[str]] = None,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    random_state: int = 42,
    se_method: str = "bootstrap",
    trimming: str = "quantile",
    weights: Optional[str] = None,
    quantile_type: int = 2,
) -> CausalResult:
    """
    Compute Lee (2009) bounds for ATE under sample selection.

    Parameters
    ----------
    data : pd.DataFrame
        Input data (including units with missing outcomes).
    y : str
        Outcome variable (may have NaN for selected-out units).
    treat : str
        Binary treatment variable (0/1).
    selection : str, optional
        Binary selection/retention indicator (1 = observed, 0 = missing).
        ``None`` (Stata ``leebounds`` without ``select()``) counts a unit as
        selected when its outcome is observed. Rows with a missing
        treatment or selection indicator, or selected with a missing
        outcome, are dropped with a warning, as ``leebounds`` drops them.
    covariates : list of str, optional
        Discrete covariates for Lee's (2009) tightened bounds (Stata
        ``leebounds, tight()``): each covariate cell is trimmed by its own
        share and the trimmed means are averaged over the covariate
        distribution of the always-observed (the retained units of the
        less-retained arm). Continuous covariates must be binned first.
        Cell-level results are in ``model_info['cells']``. Analytic SEs of
        tightened bounds follow ``leebounds``' approximation and need
        ``trimming='leebounds'``; the bootstrap works with every trimming.
    n_bootstrap : int, default 500
        Bootstrap iterations for inference.
    alpha : float, default 0.05
        Significance level.
    random_state : int, default 42
    se_method : {'bootstrap', 'analytic'}, default 'bootstrap'
        Standard errors of the two bounds. ``'analytic'`` is the
        asymptotic variance of Lee (2009, Proposition 3) with sample
        analogues; with ``trimming='leebounds'`` it equals Stata
        ``leebounds``' default ``vce(analytic)``. ``'bootstrap'`` resamples
        units ``n_bootstrap`` times.

    trimming : {'quantile', 'exact', 'leebounds'}, default 'quantile'
        How the ``p = |p1 - p0| / max(p1, p0)`` share is trimmed from the
        arm with higher retention. ``'quantile'`` is Lee's (2009) sample
        estimator: keep every retained outcome at or beyond the sample
        ``p``-quantile (Stata ``_pctile`` definition).
        ``'exact'`` keeps exactly ``(1 - p) n`` units of mass: the
        observations tied at the quantile share the mass still needed, the
        rule Tauchmann describes for ``leebounds`` with tied outcomes.
        On a binary or coarsely discrete outcome use ``'exact'``: the
        quantile rule keeps every observation tied at the quantile, so
        it trims too little and the two bounds collapse (a warning says
        so when that happens).
        ``'leebounds'`` reproduces Stata ``leebounds`` (Tauchmann) number
        for number, floating-point artefacts included -- use it to match a
        published ``leebounds`` table (see Notes).
    weights : str, optional
        Sampling (probability) weights, Stata ``leebounds [pw=]``: the
        retention rates, the trimming quantile, the kept mass, the means
        and the analytic variance are all weighted (weights rescaled to
        mean one). Needs ``trimming='leebounds'`` (which also holds the
        weights in single precision, as ``leebounds`` does) or
        ``'exact'``; not available with ``covariates``. The bootstrap
        resamples units together with their weights. One difference from
        ``leebounds``: when no observation sits at the threshold of the
        tail that keeps the upper outcomes, ``leebounds``' standard error
        of that bound uses the unweighted variance of the untrimmed arm;
        here that variance is weighted for both bounds
        (``tests/reference_parity/test_lee_bounds_weights_Stata_parity.py``
        rebuilds Stata's number).
    quantile_type : {2, 7}, default 2
        Definition of the trimming quantile under ``trimming='quantile'``:
        2 is Stata's ``_pctile``, 7 the interpolated default of R
        ``quantile()``, the threshold of the R script ``basic_lee_bound``
        (package leebounds). The two differ by one observation at most.

    Notes
    -----
    Before 1.29 StatsPAI kept ``floor((1 - p) n)`` whole observations,
    one fewer than Lee's quantile rule whenever ``p n`` is not an
    integer, so each bound was off by one observation's worth of mass.

    Run as a black box, ``leebounds`` behaves as if the trimming
    percentage and the quantile threshold were rounded to the 16 or fewer
    significant digits Stata keeps when it stores a number in a macro.
    When the rounded threshold still equals an observed outcome, the
    tied observations share the remaining mass (``trimming='exact'``);
    when it does not -- common for continuous outcomes stored as
    ``float`` -- every outcome at or beyond the rounded value is kept,
    which can drop the quantile observation itself. On the UCT
    replication (QJE 2016, Table III assets) that moves the lower bound
    from -2.51 (Lee's rule) to Stata's -3.38. ``trimming='leebounds'``
    reproduces this; ``docs/dev/cleanroom/leebounds.md`` records the
    experiments.
    Returns
    -------
    CausalResult
        ``estimate`` is the midpoint of the bounds and ``se`` the average
        of the two endpoint standard errors; neither is an estimate of
        the effect. ``ci`` is the Imbens-Manski confidence interval for
        the effect (not for the whole identified set). ``pvalue`` is the
        p-value of a zero effect that this interval implies: 1 when zero
        lies between the estimated bounds, and below ``alpha`` exactly
        when ``ci`` excludes zero. ``model_info`` contains
        ``'lower_bound'`` and ``'upper_bound'``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> training = rng.integers(0, 2, size=n)
    >>> # employment (selection) is higher among the treated -> differential attrition
    >>> employed = (rng.uniform(size=n)
    ...             < np.where(training == 1, 0.8, 0.6)).astype(int)
    >>> wage = 10.0 + 2.0 * training + rng.normal(size=n)
    >>> wage = np.where(employed == 1, wage, np.nan)   # wage missing if not employed
    >>> df = pd.DataFrame({'wage': wage, 'training': training, 'employed': employed})
    >>> result = sp.lee_bounds(df, y='wage', treat='training',
    ...                        selection='employed', n_bootstrap=100)
    >>> bool(result.model_info['lower_bound'] <= result.model_info['upper_bound'])
    True
    """
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "selection": selection,
            "covariates": list(covariates) if covariates else None,
        },
        function="sp.lee_bounds",
    )
    if se_method not in ("bootstrap", "analytic"):
        raise MethodIncompatibility(
            f"se_method must be 'bootstrap' or 'analytic', got {se_method!r}"
        )
    if trimming not in ("quantile", "exact", "leebounds"):
        raise MethodIncompatibility(
            "trimming must be 'quantile', 'exact' or 'leebounds', got " f"{trimming!r}"
        )
    rule = _trimming_rule(trimming, quantile_type, "lee_bounds")

    from ._lee_sample import lee_estimation_sample

    selection_arg = selection
    df, selection = lee_estimation_sample(data, y, treat, selection)
    if weights is not None:
        check_columns(df, {"weights": weights}, function="sp.lee_bounds")
        n_w = int(df[weights].isna().sum())
        if n_w:
            warnings.warn(
                f"lee_bounds: dropped {n_w} row(s) with a missing weight (as "
                "Stata leebounds does).",
                UserWarning,
                stacklevel=2,
            )
            df = df[df[weights].notna()]
        # Zero-weight rows are not in the estimation sample (Stata drops
        # them for every weight type); left in, they entered the mean-one
        # rescaling and the N of the analytic SE, which shrank by
        # sqrt(n_positive / n) (2026-10-20 probe).
        n_zero = int((df[weights] == 0).sum())
        if n_zero:
            warnings.warn(
                f"lee_bounds: dropped {n_zero} row(s) with a zero weight.",
                UserWarning,
                stacklevel=2,
            )
            df = df[df[weights] != 0]
    covariates = list(covariates) if covariates else []
    if covariates:
        n_before = len(df)
        df = df.dropna(subset=covariates)
        if len(df) < n_before:
            warnings.warn(
                f"lee_bounds: dropped {n_before - len(df)} row(s) with missing "
                "covariates. Stata leebounds, tight() keeps such rows in the "
                "untrimmed arm's mean while leaving them out of every cell, so "
                "its bounds differ here; drop the rows before calling it to "
                "compare.",
                UserWarning,
                stacklevel=2,
            )
        if se_method == "analytic" and trimming != "leebounds":
            raise MethodIncompatibility(
                "lee_bounds: analytic SEs of covariate-tightened bounds are "
                "available as Stata's leebounds approximates them "
                "(trimming='leebounds'); otherwise use the bootstrap.",
                recovery_hint="Use se_method='bootstrap', or trimming='leebounds'.",
            )
    D = df[treat].values.astype(float)
    S = df[selection].values.astype(float)

    # Retention rates by treatment status
    p1 = np.mean(S[D == 1])  # P(selected | treated)
    p0 = np.mean(S[D == 0])  # P(selected | control)

    if p1 == 0 or p0 == 0:
        raise ValueError("sp.lee_bounds: One treatment group has zero retention.")

    # Observed outcomes
    observed = S == 1

    Y_obs = df.loc[observed, y].values.astype(float)
    D_obs = D[observed]

    Y1 = Y_obs[D_obs == 1]
    Y0 = Y_obs[D_obs == 0]

    if weights is not None:
        from ._lee_weighted import weighted_bounds

        if covariates:
            raise MethodIncompatibility(
                "lee_bounds: weights with covariate-tightened bounds are not "
                "implemented.",
                recovery_hint="Drop covariates= or weights=.",
            )
        W = df[weights].to_numpy(dtype=float)
        wres = weighted_bounds(
            df[y].to_numpy(dtype=float),
            D,
            S,
            W,
            trimming,
            se_method,
            n_bootstrap,
            random_state,
        )
        lb, ub = wres["lower"], wres["upper"]
        se_lb, se_ub = wres["se_lower"], wres["se_upper"]
        p1, p0 = wres["p1"], wres["p0"]
        weighted_ties = wres["tie_branch"]
        tight = None
    else:
        tight: Optional[Dict[str, Any]] = None
        if covariates:
            from ._lee_tight import cell_codes, tightened_lee_bounds

            cells = cell_codes(df, covariates)
            Y_all = df[y].to_numpy(dtype=float)
            tight = tightened_lee_bounds(
                Y_all, D, S, cells, rule, analytic=(se_method == "analytic")
            )
            lb, ub = tight["lower"], tight["upper"]
            if tight["hetero"]:
                warnings.warn(
                    "lee_bounds: retention differs in opposite directions across "
                    "covariate cells; monotonicity is doubtful and the tightened "
                    "bounds may fail (Stata: 'heterogenous selection direction')."
                    + (
                        " Cells where the trimmed arm is less retained are "
                        "not trimmed."
                        if trimming != "leebounds"
                        else ""
                    ),
                    UserWarning,
                    stacklevel=2,
                )
        else:
            lb, ub = _compute_lee_bounds(Y1, Y0, p1, p0, rule)
            if trimming == "quantile" and p1 != p0:
                _warn_quantile_ties(
                    "lee_bounds", Y1 if p1 > p0 else Y0, abs(p1 - p0) / max(p1, p0)
                )

        if se_method == "analytic" and tight is not None:
            se_lb, se_ub = float(np.sqrt(tight["var_lower"])), float(
                np.sqrt(tight["var_upper"])
            )
        elif se_method == "analytic":
            se_lb, se_ub = _lee_analytic_se(Y_obs, D_obs, D, S, rule)
        else:
            rng = np.random.RandomState(random_state)
            n = len(D)
            boot_lb = np.zeros(n_bootstrap)
            boot_ub = np.zeros(n_bootstrap)

            for b in range(n_bootstrap):
                idx = rng.choice(n, size=n, replace=True)
                D_b = D[idx]
                S_b = S[idx]

                p1_b = np.mean(S_b[D_b == 1]) if np.sum(D_b == 1) > 0 else p1
                p0_b = np.mean(S_b[D_b == 0]) if np.sum(D_b == 0) > 0 else p0

                obs_b = S_b == 1
                Y_b_col = df[y].values[idx]
                Y_obs_b = Y_b_col[obs_b].astype(float)
                D_obs_b = D_b[obs_b]

                Y1_b = Y_obs_b[D_obs_b == 1]
                Y0_b = Y_obs_b[D_obs_b == 0]

                if tight is not None:
                    try:
                        tb = tightened_lee_bounds(
                            df[y].to_numpy(dtype=float)[idx],
                            D_b,
                            S_b,
                            cells[idx],
                            rule,
                        )
                        boot_lb[b], boot_ub[b] = tb["lower"], tb["upper"]
                    except MethodIncompatibility:
                        # A draw that empties a cell arm has no tightened bound.
                        boot_lb[b] = boot_ub[b] = np.nan
                elif len(Y1_b) > 0 and len(Y0_b) > 0 and p1_b > 0 and p0_b > 0:
                    boot_lb[b], boot_ub[b] = _compute_lee_bounds(
                        Y1_b, Y0_b, p1_b, p0_b, rule
                    )
                else:
                    boot_lb[b], boot_ub[b] = lb, ub

            # Imbens & Manski (2004) confidence interval for the *parameter* (not
            # the whole identified set). The critical value C_n solves
            #     Phi(C_n + Delta / sigma_max) - Phi(-C_n) = 1 - alpha,
            # where Delta = ub - lb is the estimated width of the identified set
            # and sigma_max = max(se_lb, se_ub). C_n interpolates between the
            # one-sided z_{1-alpha} (wide bounds, width >> SE) and the two-sided
            # z_{1-alpha/2} (point-identified, width -> 0). Applying the
            # two-sided z to *both* endpoints instead -- the previous code --
            # yields the Horowitz-Manski CI that covers the identified SET and
            # therefore over-covers the parameter.
            n_failed = int(np.isnan(boot_lb).sum())
            if n_failed:
                warnings.warn(
                    f"lee_bounds: {n_failed} of {n_bootstrap} bootstrap draws left "
                    "a covariate cell without one arm and were skipped.",
                    UserWarning,
                    stacklevel=2,
                )
                if n_bootstrap - n_failed < 20:
                    raise MethodIncompatibility(
                        "lee_bounds: too few usable bootstrap draws; use coarser "
                        "covariates."
                    )
            se_lb = float(np.nanstd(boot_lb, ddof=1))
            se_ub = float(np.nanstd(boot_ub, ddof=1))
    c_n = _imbens_manski_cn(float(ub - lb), max(se_lb, se_ub), alpha)
    ci_lower = float(lb - c_n * se_lb)
    ci_upper = float(ub + c_n * se_ub)

    midpoint = float((lb + ub) / 2)
    se_mid = float((se_lb + se_ub) / 2)

    # A test of the midpoint against zero tests nothing: the midpoint is not
    # the effect. The p-value is the one the reported interval implies.
    pvalue = _bounds_pvalue(lb, ub, se_lb, se_ub, "imbens_manski")

    model_info = {
        "lower_bound": float(lb),
        "upper_bound": float(ub),
        "bound_width": float(ub - lb),
        "retention_treated": float(p1),
        "retention_control": float(p0),
        "trimming_fraction": float(abs(p1 - p0) / max(p1, p0)),
        "n_treated_observed": len(Y1),
        "n_control_observed": len(Y0),
        "se_lower": float(se_lb),
        "se_upper": float(se_ub),
        "imbens_manski_cn": float(c_n),
        "se_method": se_method,
        "trimming": trimming,
        "quantile_type": int(quantile_type),
        "weights": weights,
    }
    if weights is not None:
        # which side had observations tied at its threshold (they share the
        # mass still to keep; docs/dev/cleanroom/leebounds.md)
        model_info["threshold_tie"] = weighted_ties
    if tight is not None:
        model_info["covariates"] = covariates
        model_info["tightened"] = True
        model_info["cells"] = tight["cells"]
        model_info["n_cells"] = int(len(tight["cells"]))
        model_info["cell_selection_direction"] = "hetero" if tight["hetero"] else "homo"
        if "between_cell_divisor" in tight:
            # K in the between-cell term of the tightened analytic variance
            model_info["between_cell_divisor"] = tight["between_cell_divisor"]
            # Deprecated name of the same number, kept for one minor
            # version (MIGRATION.md).
            model_info["leebounds_ntall"] = tight["between_cell_divisor"]

    _result = CausalResult(
        method="Lee Bounds (Lee 2009)",
        estimand="ATE (partially identified)",
        estimate=midpoint,
        se=se_mid,
        pvalue=pvalue,
        ci=(ci_lower, ci_upper),
        alpha=alpha,
        n_obs=int(np.sum(observed)),
        detail=None,
        model_info=model_info,
        _citation_key="lee_bounds",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bounds.lee_bounds",
            params={
                "y": y,
                "treat": treat,
                "selection": selection_arg,
                "covariates": list(covariates) if covariates else None,
                "n_bootstrap": n_bootstrap,
                "alpha": alpha,
                "random_state": random_state,
                "se_method": se_method,
                "trimming": trimming,
                "weights": weights,
                "quantile_type": quantile_type,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def _trimming_rule(trimming: str, quantile_type: int, context: str) -> str:
    """The rule ``_lee_trimmed`` reads: ``trimming``, or ``'quantile7'``."""
    if quantile_type not in (2, 7):
        raise MethodIncompatibility(
            f"{context}: quantile_type must be 2 or 7, got {quantile_type!r}.",
            recovery_hint="2 is Stata's _pctile, 7 the default of R quantile().",
        )
    if quantile_type == 2:
        return trimming
    if trimming != "quantile":
        raise MethodIncompatibility(
            f"{context}: quantile_type=7 applies to trimming='quantile' only.",
            recovery_hint="Drop quantile_type, or use trimming='quantile'.",
        )
    return "quantile7"


def _r_quantile7(y_sorted: np.ndarray, prop: float) -> float:
    """Type-7 sample quantile as R ``quantile()`` interpolates it."""
    n = len(y_sorted)
    at = (n - 1) * min(max(prop, 0.0), 1.0)
    lo = int(np.floor(at + 4 * np.finfo(float).eps))
    frac = at - lo
    if abs(frac) < 4 * np.finfo(float).eps * max(at, 1.0) or lo >= n - 1:
        return float(y_sorted[min(lo, n - 1)])
    return float(y_sorted[lo] + frac * (y_sorted[lo + 1] - y_sorted[lo]))


def _sample_quantile(y_sorted: np.ndarray, prop: float) -> float:
    """Sample ``prop``-quantile with Stata's ``_pctile`` definition.

    With ``P = prop * n``: ``x_(floor(P) + 1)`` when ``P`` is not a whole
    number, ``(x_(P) + x_(P + 1)) / 2`` when it is (1-based order
    statistics; whole up to a relative ``_LEE_RULE_TOL``).
    """
    return _stata_pctile(y_sorted, 100.0 * prop, tol=_LEE_RULE_TOL)


def _lee_trimmed(y: np.ndarray, p_trim: float, top: bool, trimming: str) -> tuple:
    """Trimmed mean of ``y`` after removing a ``p_trim`` share.

    ``top=True`` keeps the upper tail (trims the bottom ``p_trim``),
    ``top=False`` the lower tail.

    ``trimming='quantile'`` is Lee's (2009) sample estimator: keep every
    observation at or beyond the sample ``p_trim`` (resp. ``1 - p_trim``)
    quantile. ``trimming='exact'`` keeps exactly ``(1 - p_trim) n`` units
    of mass, giving the observations tied at the quantile the fractional
    weight that makes the kept mass exact. ``trimming='leebounds'`` is
    Stata ``leebounds`` (``_leebounds_trimmed``). ``trimming='floor'`` keeps
    the ``floor((1 - p_trim) n)`` outermost units (at least one).

    Returns ``(mean, threshold, kept_values, kept_weights)``; the threshold
    is the sample quantile.
    """
    if trimming == "leebounds":
        return _leebounds_trimmed(y, p_trim, top)[:4]
    y = np.sort(np.asarray(y, dtype=float))
    n = len(y)
    if n == 0:
        return float("nan"), float("nan"), y, np.ones(0)
    find = _r_quantile7 if trimming == "quantile7" else _sample_quantile
    quantile = find(y, p_trim if top else 1.0 - p_trim)
    if trimming == "floor":
        k = min(max(int(np.floor((1.0 - p_trim) * n + 1e-9)), 1), n)
        vals = y[n - k :] if top else y[:k]
        wts = np.ones(k)
    elif trimming == "exact" and np.any(y == quantile):
        vals, wts = _share_tied_mass(y, quantile, (1.0 - p_trim) * n, top)
    else:
        vals = y[y >= quantile] if top else y[y <= quantile]
        wts = np.ones(len(vals))
    return float(np.sum(wts * vals) / np.sum(wts)), quantile, vals, wts


def _share_tied_mass(
    y: np.ndarray,
    threshold: float,
    keep: float,
    top: bool,
    w: Optional[np.ndarray] = None,
) -> tuple:
    """Observations strictly beyond ``threshold`` with their full weight, plus
    those equal to it sharing the mass still needed to reach ``keep`` in
    proportion to their weights (Tauchmann's tie rule, generalised to a
    fractional share). Returns ``(values, weights)``."""
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    inside = y > threshold if top else y < threshold
    tied = y == threshold
    share = (keep - w[inside].sum()) / w[tied].sum()
    return np.r_[y[inside], y[tied]], np.r_[w[inside], w[tied] * share]


def _quantile_ties_block_trimming(y: np.ndarray, p_trim: float) -> bool:
    """Whether ties at the trimming quantile defeat the ``'quantile'`` rule.

    The rule keeps every observation tied at the quantile. On a continuous
    outcome that is one observation; on a binary or coarsely discrete one it
    can be most of the arm, and then little or nothing is trimmed and the
    two bounds collapse onto each other. True when, at either end, fewer
    than half of the ``p_trim * n`` observations that should go are removed
    (and at least two should).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0 or p_trim * n < 2:
        return False
    for top in (True, False):
        kept = len(_lee_trimmed(y, p_trim, top=top, trimming="quantile")[2])
        if n - kept < 0.5 * p_trim * n:
            return True
    return False


def _warn_quantile_ties(
    context: str, y_arm: np.ndarray, p_trim: float, stacklevel: int = 3
) -> bool:
    """Warn when ``trimming='quantile'`` cannot trim because of ties."""
    if not _quantile_ties_block_trimming(y_arm, p_trim):
        return False
    warnings.warn(
        f"{context}: the outcome is tied at the trimming quantile (binary or "
        f"discrete outcome), so trimming='quantile' removes far less than the "
        f"{p_trim:.1%} share it should and the bounds are too narrow -- on a "
        "binary outcome they collapse to a single number. Use "
        "trimming='exact', which splits the tied observations and gives the "
        "sharp bounds.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return True


def _stata_local_macro(v: float) -> float:
    """The number Stata holds after ``local m = v``, read back as a double.

    Stata prints a number into a macro in at most 17 characters (the sign
    not counted): fixed notation with at most 16 significant digits when it
    shows at least as many digits as scientific notation would (the leading
    zero of ``0.x`` dropped, trailing zeros removed), otherwise scientific
    notation ``d.ddd...e+XX`` filling the 17 characters. Decimal ties are
    rounded half away from zero on the exact binary value. Established by
    black-box runs of Stata 18 on 2,067 doubles, every one reproduced; see
    ``docs/dev/cleanroom/leebounds.md``.
    """
    from decimal import ROUND_HALF_UP, Decimal

    v = float(v)
    if v == 0.0 or not np.isfinite(v):
        return v
    width, max_digits = 17, 16
    exact = Decimal(abs(v))
    exponent = exact.adjusted()
    fixed = None
    fixed_digits = max_digits if exponent >= 0 else min(max_digits, width + exponent)
    if exponent < max_digits and fixed_digits >= 1:
        step = Decimal(1).scaleb(exponent - fixed_digits + 1)
        fixed = exact.quantize(step, rounding=ROUND_HALF_UP)
    exponent_chars = 2 + max(2, len(str(abs(exponent))))
    sci_digits = width - exponent_chars - 1
    if fixed is not None and fixed_digits >= sci_digits:
        shown = fixed
    else:
        mantissa = exact.scaleb(-exponent).quantize(
            Decimal(1).scaleb(-(sci_digits - 1)), rounding=ROUND_HALF_UP
        )
        shown = mantissa.scaleb(exponent)
    return float(-shown if v < 0 else shown)


def _stata_pctile(y_sorted: np.ndarray, pct: float, tol: float = 1e-15) -> float:
    """Stata ``_pctile`` of sorted values at ``pct`` percent (no weights).

    [D] pctile, Methods and formulas: with ``P = n pct / 100``, the
    ``(floor(P) + 1)``-th order statistic, or the average of the ``P``-th and
    ``(P + 1)``-th when ``P`` is a whole number. Stata treats ``P`` as whole
    when it lies within about ``1e-15 P`` of one (black-box runs, see
    ``docs/dev/cleanroom/leebounds.md``); ``tol`` sets that relative
    distance. A percentage at or beyond 0 / 100 gives the smallest /
    largest value.
    """
    y = np.asarray(y_sorted, dtype=float)
    n = len(y)
    if n == 0:
        return float("nan")
    P = n * pct / 100.0
    whole = _whole_number(P, tol)
    if whole is not None:
        if whole <= 0:
            return float(y[0])
        if whole >= n:
            return float(y[-1])
        return float((y[whole - 1] + y[whole]) / 2.0)
    rank = int(np.floor(P)) + 1
    return float(y[min(max(rank, 1), n) - 1])


def _whole_number(P: float, tol: float = 1e-15) -> Optional[int]:
    """``round(P)`` when ``P`` is a whole number up to relative ``tol``."""
    nearest = round(P)
    if abs(P - nearest) <= tol * max(abs(P), 1.0):
        return int(nearest)
    return None


# Lee's rule ('quantile' / 'exact') treats n p as whole up to this relative
# error: p comes from differences of retention rates, whose rounding can
# reach ~1e-14 relative, and a whole n p must not move to the next order
# statistic because of it. Stata's own _pctile is tighter (1e-15).
_LEE_RULE_TOL = 1e-12


def _leebounds_trimmed(y: np.ndarray, p_trim: float, top: bool) -> tuple:
    """Trimmed mean as Stata ``leebounds`` returns it (a black-box spec).

    The percentage ``100 p_trim`` (``100 (1 - p_trim)`` for the lower tail)
    and the ``_pctile`` threshold it gives both pass through a local macro
    (``_stata_local_macro``). When some observation equals the held
    threshold, the mass ``(1 - p_trim) n`` is kept exactly: observations
    strictly beyond the threshold in full, the tied ones sharing the rest
    (Tauchmann's rule for ties). Otherwise every observation at or beyond the
    held threshold is kept, which drops the quantile observation itself when
    rounding moved the threshold past it. See
    ``docs/dev/cleanroom/leebounds.md``.

    Returns ``(mean, quantile, kept_values, kept_weights, tie, threshold)``:
    ``quantile`` is the ``_pctile`` value, ``threshold`` the value held in
    the macro and ``tie`` whether the tie rule applied.
    """
    y = np.sort(np.asarray(y, dtype=float))
    n = len(y)
    if n == 0:
        return float("nan"), float("nan"), y, np.ones(0), False, float("nan")
    pct = 100.0 * p_trim if top else 100.0 * (1.0 - p_trim)
    quantile = _stata_pctile(y, _stata_local_macro(pct))
    threshold = _stata_local_macro(quantile)
    tie = bool(np.any(y == threshold))
    if tie:
        vals, wts = _share_tied_mass(y, threshold, (1.0 - p_trim) * n, top)
    else:
        vals = y[y >= threshold] if top else y[y <= threshold]
        wts = np.ones(len(vals))
    mean = float(np.sum(wts * vals) / np.sum(wts))
    return mean, quantile, vals, wts, tie, threshold


def _trimmed_arm_variance(
    y_trim: np.ndarray,
    q: float,
    top: bool,
    S: np.ndarray,
    T: np.ndarray,
    trimming: str,
) -> tuple:
    """``n`` times the trimmed-arm part of Lee's (2009, eq. 7) variance.

    ``T`` marks the trimmed (more retained) arm and ``S`` the selected units
    of the sample of size ``n``; ``y_trim`` holds the selected trimmed-arm
    outcomes. With the kept distribution (values ``v``, weights ``w``,
    ``W = sum(w)``), its mean ``mu`` and the threshold ``y_q``::

        V = s2 n / W + (y_q - mu)^2 q / (E[ST] (1 - q))
            + (y_q - mu)^2 ((1 - E[S|T=0]) - q (1 - E[T]))
              / (E[T] E[S|T=0] (1 - E[T]))

    ``s2`` divides by ``W - 1`` for a plain kept set and by ``W`` when the
    observations at the threshold carry a fractional share (black-box
    ``leebounds``; spec section "Analytic variance"). Returns ``(V, mu)``.
    """
    n = len(S)
    if trimming == "leebounds":
        mu, _, vals, wts, tie, y_q = _leebounds_trimmed(y_trim, q, top)
        fractional = tie
    else:
        mu, y_q, vals, wts = _lee_trimmed(y_trim, q, top, trimming)
        fractional = bool(np.any(wts != 1.0))
    # numpy scalars: a degenerate cell (one kept observation, an arm
    # without units) gives inf / NaN with a RuntimeWarning, not an exception
    W = np.float64(np.sum(wts))
    s2 = np.sum(wts * (vals - mu) ** 2) / (W - (0.0 if fractional else 1.0))
    e_st = np.float64(np.mean(S * T))
    e_t = np.float64(np.mean(T))
    s_other = np.float64(np.mean(S[T == 0]))
    gap2 = (np.float64(y_q) - mu) ** 2
    share_term = ((1.0 - s_other) - q * (1.0 - e_t)) / (e_t * s_other * (1.0 - e_t))
    V = s2 * n / W + gap2 * q / (e_st * (1.0 - q)) + gap2 * share_term
    return float(V), float(mu)


def _lee_analytic_se(
    Y_obs: np.ndarray,
    D_obs: np.ndarray,
    D: np.ndarray,
    S: np.ndarray,
    trimming: str = "quantile",
) -> tuple:
    """Lee (2009, Proposition 3) standard errors of (lower, upper).

    ``Var = (V_trim + Var(Y | S=1, other arm) / E[S (1 - T)]) / n`` with
    ``V_trim`` from ``_trimmed_arm_variance``, ``T`` the more retained
    (trimmed) arm and ``n`` the full sample including the non-selected.
    The untrimmed arm's variance divides by its count minus one. Lee's
    estimator replaces each population quantity by its sample analogue;
    the choices where that leaves room (divisors, the threshold value)
    follow Stata ``leebounds``' outputs (``docs/dev/cleanroom/leebounds.md``).
    """
    D = np.asarray(D, dtype=float)
    S = np.asarray(S, dtype=float)
    Y_obs = np.asarray(Y_obs, dtype=float)
    D_obs = np.asarray(D_obs, dtype=float)
    n = len(D)
    p1 = float(np.mean(S[D == 1]))
    p0 = float(np.mean(S[D == 0]))
    treated_trimmed = p1 >= p0
    T = D if treated_trimmed else 1.0 - D
    T_obs = D_obs if treated_trimmed else 1.0 - D_obs
    hi, lo = (p1, p0) if treated_trimmed else (p0, p1)
    q = (hi - lo) / hi
    y_trim = Y_obs[T_obs == 1]
    y_other = Y_obs[T_obs == 0]
    v_other = float(np.var(y_other, ddof=1)) / float(np.mean(S * (1.0 - T)))
    se = {}
    for top in (False, True):
        v_trim, _ = _trimmed_arm_variance(y_trim, q, top, S, T, trimming)
        se[top] = float(np.sqrt((v_trim + v_other) / n))
    # treated trimmed: lower bound keeps the bottom; control trimmed: the
    # lower bound subtracts the control mean that keeps the top
    if treated_trimmed:
        return se[False], se[True]
    return se[True], se[False]


def _compute_lee_bounds(
    Y1: np.ndarray,
    Y0: np.ndarray,
    p1: float,
    p0: float,
    trimming: str = "quantile",
) -> tuple[float, float]:
    """Compute Lee bounds given observed outcomes and retention rates."""
    mean_y0 = np.mean(Y0)

    if p1 > p0:
        # Treated group has higher retention => trim a (p1 - p0) / p1 share
        # of its retained outcomes.
        q = (p1 - p0) / p1
        lb = _lee_trimmed(Y1, q, top=False, trimming=trimming)[0] - mean_y0
        ub = _lee_trimmed(Y1, q, top=True, trimming=trimming)[0] - mean_y0
    elif p0 > p1:
        # Control group has higher retention => trim control
        q = (p0 - p1) / p0
        mean_y1 = np.mean(Y1)
        lb = mean_y1 - _lee_trimmed(Y0, q, top=True, trimming=trimming)[0]
        ub = mean_y1 - _lee_trimmed(Y0, q, top=False, trimming=trimming)[0]
    else:
        # Equal retention: point identified
        lb = np.mean(Y1) - mean_y0
        ub = lb

    return float(lb), float(ub)


# ======================================================================
# Manski Bounds
# ======================================================================


@accepts_aliases(seed="random_state")
def manski_bounds(
    data: pd.DataFrame,
    y: str,
    treat: str,
    y_lower: Optional[float] = None,
    y_upper: Optional[float] = None,
    assumption: str = "none",
    alpha: float = 0.05,
    n_bootstrap: int = 500,
    random_state: int = 42,
    *,
    ci_method: str = "bonferroni",
) -> CausalResult:
    """
    Compute Manski (1990) worst-case bounds on ATE.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable.
    treat : str
        Binary treatment variable (0/1).
    y_lower : float, optional
        Known lower bound of the outcome. If None, uses observed min.
    y_upper : float, optional
        Known upper bound of the outcome. If None, uses observed max.
    assumption : str, default 'none'
        Additional assumption:
        - 'none': no assumptions (widest bounds)
        - 'mtr': Monotone Treatment Response (Y(1) >= Y(0) for all):
          ``[0, worst-case upper]``.
        - 'mts': Monotone Treatment Selection with positive selection,
          ``E[Y(d) | D=1] >= E[Y(d) | D=0]`` (Manski & Pepper 2000):
          ``[worst-case lower, E[Y|D=1] - E[Y|D=0]]``.
        - 'mts_mtr': MTS and MTR jointly: ``[0, E[Y|D=1] - E[Y|D=0]]``.
          Raises ``ValueError`` when ``E[Y|D=1] < E[Y|D=0]``: the two
          assumptions are then jointly refuted and the identified set is
          empty.

        Before 1.29, ``'mts'`` returned the ``'mts_mtr'`` interval
        (i.e. silently imposed MTR as well) and, when the naive
        difference was negative, swapped its endpoints instead of
        reporting the empty set. These match the "worst case", "MTS
        positive selection" and "MTS and MTR positive selection" rows of
        Stata's ``tebounds`` at zero misclassification.
    alpha : float, default 0.05
    n_bootstrap : int, default 500
    random_state : int, default 42
    ci_method : {'bonferroni', 'imbens_manski'}, default 'bonferroni'
        ``'bonferroni'`` puts ``z_{1 - alpha/2}`` standard errors outside
        each bound. ``'imbens_manski'`` uses the smaller critical value of
        [@imbens2004confidence], for an interval that covers the effect
        rather than the whole identified set with probability ``1 - alpha``.

    Returns
    -------
    CausalResult
        ``estimate`` is the midpoint of the bounds and ``se`` the average
        of the two endpoint standard errors; neither is an estimate of
        the effect. With the default ``ci_method`` ``ci`` puts
        ``z_{1 - alpha/2}`` bootstrap standard
        errors outside each bound, so it covers the whole identified set
        (and therefore the effect) with probability at least
        ``1 - alpha``. ``pvalue`` is the p-value of a zero effect that
        this interval implies: 1 when zero lies between the estimated
        bounds, and below ``alpha`` exactly when ``ci`` excludes zero.
        ``model_info`` contains ``'lower_bound'``, ``'upper_bound'`` and
        their standard errors ``'se_lower'`` and ``'se_upper'``.

    Notes
    -----
    These bounds assume the outcome is observed for every unit and leave
    the treatment assignment unrestricted. Rows with a missing outcome or
    treatment are dropped with a warning: when outcomes are missing
    because subjects attrited from a randomized experiment, the relevant
    bounds are the extreme-value (Horowitz-Manski) attrition bounds of
    :func:`sp.attrition_bounds` with ``method='manski'``, which fill the
    missing outcomes with ``y_lower`` / ``y_upper``, or the trimming bounds
    of :func:`sp.lee_bounds` under monotone attrition.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> n = 600
    >>> training = rng.integers(0, 2, size=n)
    >>> employed = (rng.uniform(size=n)
    ...            < np.where(training == 1, 0.7, 0.5)).astype(int)
    >>> df = pd.DataFrame({'employed': employed, 'training': training})
    >>> result = sp.manski_bounds(df, y='employed', treat='training',
    ...                           y_lower=0, y_upper=1, n_bootstrap=100)
    >>> bool(result.model_info['lower_bound'] <= result.model_info['upper_bound'])
    True
    """
    from ..experimental._extreme_bounds import bounds_interval, check_ci_method

    check_ci_method(ci_method, "manski_bounds")
    cols = [y, treat]
    check_columns(data, {"y": y, "treat": treat}, function="sp.manski_bounds")

    clean = data[cols].dropna()
    n_miss_y = int((data[y].isna() & data[treat].notna()).sum())
    n_miss_d = int(data[treat].isna().sum())
    if n_miss_y or n_miss_d:
        parts = []
        if n_miss_y:
            parts.append(f"{n_miss_y} with a missing outcome {y!r}")
        if n_miss_d:
            parts.append(f"{n_miss_d} with a missing treatment {treat!r}")
        warnings.warn(
            "manski_bounds: dropped "
            + " and ".join(parts)
            + f" row(s) of {len(data)}. These are the worst-case bounds for a "
            "treatment that was not randomized, computed on the rows whose "
            "outcome is observed; they are not bounds for missing outcomes. "
            "For outcomes lost to attrition use sp.attrition_bounds(..., "
            "method='manski', y_lower=, y_upper=) (extreme-value bounds that "
            "fill the missing outcomes with the support limits) or "
            "sp.lee_bounds (trimming bounds under monotone attrition).",
            UserWarning,
            stacklevel=2,
        )
    Y = clean[y].values.astype(np.float64)
    D = clean[treat].values.astype(np.float64)
    n = len(Y)

    if not np.isin(D, (0.0, 1.0)).all() or len(np.unique(D)) < 2:
        raise MethodIncompatibility(
            f"manski_bounds: treatment {treat!r} must be coded 0/1 with both "
            f"values present; found {sorted(np.unique(D).tolist())[:6]}.",
            recovery_hint=f"Recode {treat!r} to 0/1 (1 = treated).",
        )
    if y_lower is None:
        y_lower = float(Y.min())
    if y_upper is None:
        y_upper = float(Y.max())
    if y_lower > Y.min() or y_upper < Y.max():
        raise MethodIncompatibility(
            f"manski_bounds: the outcome support [{y_lower}, {y_upper}] does not "
            f"contain the observed range [{Y.min()}, {Y.max()}]; worst-case "
            "bounds need the true support of the outcome.",
            recovery_hint="Widen y_lower / y_upper, or leave them as None to "
            "use the observed minimum and maximum.",
        )

    Y1 = Y[D == 1]
    Y0 = Y[D == 0]
    p = np.mean(D)  # P(D=1)

    lb, ub = _compute_manski_bounds(Y1, Y0, p, y_lower, y_upper, assumption)

    # Bootstrap
    rng = np.random.RandomState(random_state)
    boot_lb = np.zeros(n_bootstrap)
    boot_ub = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        Y_b, D_b = Y[idx], D[idx]
        Y1_b = Y_b[D_b == 1]
        Y0_b = Y_b[D_b == 0]
        p_b = np.mean(D_b)

        if len(Y1_b) > 0 and len(Y0_b) > 0:
            try:
                boot_lb[b], boot_ub[b] = _compute_manski_bounds(
                    Y1_b, Y0_b, p_b, y_lower, y_upper, assumption
                )
            except ValueError:
                # 'mts_mtr' refuted on this resample: no bound to record.
                boot_lb[b], boot_ub[b] = np.nan, np.nan
        else:
            boot_lb[b], boot_ub[b] = lb, ub

    n_refuted = int(np.sum(np.isnan(boot_lb)))
    if n_refuted:
        warnings.warn(
            f"manski_bounds: {n_refuted}/{n_bootstrap} bootstrap resamples "
            f"refute assumption={assumption!r} (empty identified set); the "
            "SEs use the remaining resamples.",
            RuntimeWarning,
            stacklevel=2,
        )
        boot_lb = boot_lb[~np.isnan(boot_lb)]
        boot_ub = boot_ub[~np.isnan(boot_ub)]

    se_lb = float(np.std(boot_lb, ddof=1))
    se_ub = float(np.std(boot_ub, ddof=1))
    ci_lower, ci_upper = bounds_interval(lb, ub, se_lb, se_ub, alpha, ci_method)

    midpoint = float((lb + ub) / 2)
    se_mid = float((se_lb + se_ub) / 2)

    # The p-value the reported interval implies (see _bounds_pvalue); a test
    # of the midpoint against zero tests nothing.
    pvalue = _bounds_pvalue(
        lb, ub, se_lb, se_ub, "set" if ci_method == "bonferroni" else ci_method
    )

    model_info = {
        "lower_bound": float(lb),
        "upper_bound": float(ub),
        "bound_width": float(ub - lb),
        "se_lower": se_lb,
        "se_upper": se_ub,
        "ci_method": ci_method,
        "y_lower": y_lower,
        "y_upper": y_upper,
        "assumption": assumption,
        "p_treated": float(p),
        "mean_y_treated": float(np.mean(Y1)),
        "mean_y_control": float(np.mean(Y0)),
        "n_dropped": int(len(data) - n),
    }

    _result = CausalResult(
        method=f"Manski Bounds (assumption={assumption})",
        estimand="ATE (partially identified)",
        estimate=midpoint,
        se=se_mid,
        pvalue=pvalue,
        ci=(ci_lower, ci_upper),
        alpha=alpha,
        n_obs=n,
        detail=None,
        model_info=model_info,
        _citation_key="manski_bounds",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bounds.manski_bounds",
            params={
                "y": y,
                "treat": treat,
                "y_lower": y_lower,
                "y_upper": y_upper,
                "assumption": assumption,
                "alpha": alpha,
                "n_bootstrap": n_bootstrap,
                "random_state": random_state,
                "ci_method": ci_method,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def _compute_manski_bounds(
    Y1: np.ndarray,
    Y0: np.ndarray,
    p: float,
    y_lo: float,
    y_hi: float,
    assumption: str,
) -> tuple[float, float]:
    """Compute Manski bounds under given assumption."""
    e1 = np.mean(Y1)  # E[Y|D=1]
    e0 = np.mean(Y0)  # E[Y|D=0]

    if assumption == "none":
        # No-assumption (worst-case) bounds for the ATE.
        lb = p * e1 + (1 - p) * y_lo - (p * y_hi + (1 - p) * e0)
        ub = p * e1 + (1 - p) * y_hi - (p * y_lo + (1 - p) * e0)
    elif assumption == "mtr":
        # Monotone Treatment Response: Y(1) >= Y(0)
        # Tighter: ATE >= 0
        lb_raw = p * e1 + (1 - p) * y_lo - (p * y_hi + (1 - p) * e0)
        ub_raw = p * e1 + (1 - p) * y_hi - (p * y_lo + (1 - p) * e0)
        lb = max(lb_raw, 0)
        ub = ub_raw
    elif assumption == "mts":
        # Monotone Treatment Selection (positive): E[Y(d)|D=1] >= E[Y(d)|D=0]
        # caps E[Y(1)] at e1 and floors E[Y(0)] at e0, so the upper bound
        # is the naive contrast; the lower bound is the worst case.
        lb = p * e1 + (1 - p) * y_lo - (p * y_hi + (1 - p) * e0)
        ub = e1 - e0
    elif assumption == "mts_mtr":
        # MTS (positive) and MTR (Y(1) >= Y(0)) together: [0, e1 - e0].
        if e1 - e0 < 0:
            raise AssumptionViolation(
                "manski_bounds(assumption='mts_mtr'): E[Y|D=1] - E[Y|D=0] = "
                f"{e1 - e0:.6g} < 0, so MTR (ATE >= 0) and positive MTS "
                "(ATE <= naive difference) are jointly refuted by the data; "
                "the identified set is empty.",
                recovery_hint="Drop the MTR or the MTS assumption.",
            )
        lb = 0.0
        ub = e1 - e0
    else:
        raise ValueError(f"Unknown assumption: {assumption}")

    return float(lb), float(ub)


# ======================================================================
# Citations
# ======================================================================

CausalResult._CITATIONS["lee_bounds"] = (
    "@article{lee2009training,\n"
    "  title={Training, Wages, and Sample Selection: Estimating Sharp "
    "Bounds on Treatment Effects},\n"
    "  author={Lee, David S},\n"
    "  journal={The Review of Economic Studies},\n"
    "  volume={76},\n"
    "  number={3},\n"
    "  pages={1071--1102},\n"
    "  year={2009},\n"
    "  publisher={Oxford University Press}\n"
    "}"
)

CausalResult._CITATIONS["manski_bounds"] = (
    "@article{manski1990nonparametric,\n"
    "  title={Nonparametric Bounds on Treatment Effects},\n"
    "  author={Manski, Charles F},\n"
    "  journal={The American Economic Review},\n"
    "  volume={80},\n"
    "  number={2},\n"
    "  pages={319--323},\n"
    "  year={1990}\n"
    "}"
)
