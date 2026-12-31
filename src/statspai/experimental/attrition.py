"""
Attrition analysis for RCTs.

Tests for differential attrition and computes bounds on treatment effects
under various attrition assumptions.

References
----------
Lee, D.S. (2009).
"Training, Wages, and Sample Selection: Estimating Sharp Bounds
on Treatment Effects." *RES*, 76(3), 1071-1102. [@lee2009training]
"""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility, StatsPAIWarning


class AttritionResult(ResultProtocolMixin):
    """Results from attrition analysis.

    Produced by :func:`attrition_test`. Exposes overall / arm-specific
    attrition rates, the differential-attrition chi-squared test, and an
    optional table of covariate predictors of attrition via ``.summary()``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> treated = rng.integers(0, 2, n)
    >>> observed = (rng.random(n) < np.where(treated == 1, 0.9, 0.75)).astype(int)
    >>> age = rng.normal(40, 10, n)
    >>> df = pd.DataFrame({"treated": treated,
    ...                    "endline_observed": observed, "age": age})
    >>> res = sp.attrition_test(df, treatment="treated",
    ...                         observed="endline_observed", covariates=["age"])
    >>> type(res).__name__
    'AttritionResult'
    >>> res.n_total
    400
    >>> isinstance(res.summary(), str)
    True
    """

    def __init__(
        self,
        overall_rate: Any,
        treat_rate: Any,
        control_rate: Any,
        diff_test_stat: Any,
        diff_p_value: Any,
        covariate_tests: Any,
        n_total: Any,
        n_attrit: Any,
    ) -> None:
        self.overall_rate = overall_rate
        self.treat_rate = treat_rate
        self.control_rate = control_rate
        self.diff_test_stat = diff_test_stat
        self.diff_p_value = diff_p_value
        self.covariate_tests = covariate_tests
        self.n_total = n_total
        self.n_attrit = n_attrit

    def summary(self) -> str:
        lines = [
            "Attrition Analysis",
            "=" * 55,
            f"Total sample: {self.n_total}   Attrited: {self.n_attrit} "
            f"({self.overall_rate:.1%})",
            f"Treatment attrition: {self.treat_rate:.1%}",
            f"Control attrition:   {self.control_rate:.1%}",
            f"Differential attrition test: chi2 = {self.diff_test_stat:.3f}, "
            f"p = {self.diff_p_value:.4f}",
        ]
        if self.diff_p_value < 0.05:
            lines.append("WARNING: Significant differential attrition detected!")
        if self.covariate_tests is not None:
            lines.append("\nCovariate predictors of attrition:")
            lines.append(f"{'Variable':<20s} {'Coef':>10s} {'p-value':>10s}")
            lines.append("-" * 42)
            for _, row in self.covariate_tests.iterrows():
                lines.append(
                    f"{row['variable']:<20s} {row['coef']:>10.4f} "
                    f"{row['p_value']:>10.4f}"
                )
        lines.append("=" * 55)
        return "\n".join(lines)


@accepts_aliases(treat="treatment")
def attrition_test(
    data: pd.DataFrame,
    treatment: str,
    observed: str,
    covariates: Optional[List[str]] = None,
    correction: bool = True,
) -> AttritionResult:
    """
    Test for differential attrition in an RCT.

    Parameters
    ----------
    data : pd.DataFrame
    treatment : str
        Treatment indicator (0/1).
    observed : str
        Indicator for whether outcome is observed (1) or missing (0).
    covariates : list of str, optional
        Baseline covariates to test as predictors of attrition.
    correction : bool, default True
        Yates' continuity correction for the 2x2 differential-attrition
        test (R ``chisq.test``'s default). ``False`` gives Pearson's chi2,
        which is what Stata ``tabulate treat observed, chi2`` reports.

    Returns
    -------
    AttritionResult

    Notes
    -----
    If the attrition-predictor regression for a covariate fails (e.g.
    constant or degenerate values), its row in ``covariate_tests`` is
    reported as NaN and a ``StatsPAIWarning`` names the covariate.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> treated = rng.integers(0, 2, n)
    >>> # attrition slightly higher in the control arm
    >>> p_obs = 0.9 - 0.1 * (treated == 0)
    >>> df = pd.DataFrame({
    ...     "treated": treated,
    ...     "endline_observed": (rng.uniform(size=n) < p_obs).astype(int),
    ...     "age": rng.normal(40, 10, n),
    ...     "income": rng.normal(50, 15, n),
    ...     "education": rng.integers(8, 18, n).astype(float),
    ... })
    >>> result = sp.attrition_test(df, treatment='treated',
    ...                            observed='endline_observed',
    ...                            covariates=['age', 'income', 'education'])
    >>> _ = result.summary()
    """
    from ..core._validate import require_binary_treatment

    # Codes other than 0/1 used to pass: with 1/2 coding arm 1 was taken as
    # treated and the control rate came out NaN.
    require_binary_treatment(
        data[treatment], function="attrition_test", argument="treatment"
    )
    require_binary_treatment(
        data[observed], function="attrition_test", argument="observed"
    )
    n = len(data)
    attrit = 1 - data[observed].values
    treat = data[treatment].values

    overall_rate = attrit.mean()
    treat_rate = attrit[treat == 1].mean()
    control_rate = attrit[treat == 0].mean()

    # Chi-squared test for differential attrition
    table = pd.crosstab(data[treatment], data[observed])
    chi2, p_val = stats.chi2_contingency(table, correction=correction)[:2]

    # Covariate predictors of attrition
    cov_tests = None
    if covariates is not None:
        rows = []
        for var in covariates:
            x = data[var].values
            valid = np.isfinite(x)
            x_v, a_v = x[valid], attrit[valid]
            X = np.column_stack([np.ones(len(x_v)), x_v])
            try:
                beta = _lstsq(X, a_v, rcond=None)[0]
                resid = a_v - X @ beta
                se = np.sqrt(
                    np.sum(resid**2) / (len(a_v) - 2) * np.linalg.inv(X.T @ X)[1, 1]
                )
                t = beta[1] / se
                p = 2 * stats.t.sf(abs(t), len(a_v) - 2)
                rows.append({"variable": var, "coef": beta[1], "se": se, "p_value": p})
            except Exception as e:
                warnings.warn(
                    f"attrition_test: attrition-predictor regression for "
                    f"covariate {var!r} failed ({type(e).__name__}: {e}); "
                    f"row reported as NaN",
                    StatsPAIWarning,
                    stacklevel=2,
                )
                rows.append(
                    {"variable": var, "coef": np.nan, "se": np.nan, "p_value": np.nan}
                )
        cov_tests = pd.DataFrame(rows)

    return AttritionResult(
        overall_rate=overall_rate,
        treat_rate=treat_rate,
        control_rate=control_rate,
        diff_test_stat=chi2,
        diff_p_value=p_val,
        covariate_tests=cov_tests,
        n_total=n,
        n_attrit=int(attrit.sum()),
    )


@accepts_aliases(treat="treatment")
def attrition_bounds(
    data: pd.DataFrame,
    y: str,
    treatment: str,
    observed: Optional[str] = None,
    method: str = "lee",
    trimming: str = "quantile",
    y_lower: Optional[float] = None,
    y_upper: Optional[float] = None,
    *,
    attempted: Optional[str] = None,
    followup: Optional[str] = None,
    strata: Optional[str] = None,
    alpha: float = 0.05,
    ci_method: str = "imbens_manski",
    se_method: str = "two_sample",
) -> Dict[str, Any]:
    """
    Compute bounds on treatment effects under attrition.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome variable.
    treatment : str
        Treatment indicator (0/1).
    observed : str, optional
        Indicator for observed outcome. If None, uses non-missing y.
    method : str, default 'lee'
        Bounding method: 'lee' (Lee 2009), 'manski' (worst-case),
        'double_sampling' (worst-case after an intensive follow-up).
        ``'manski'`` gives the extreme-value (Horowitz-Manski) attrition
        bounds: the missing outcomes of each arm are filled with the lowest
        and the highest value the outcome can take
        [@horowitz2000nonparametric].
        ``'double_sampling'`` uses a second round of data collection in a
        random sample of the initial nonrespondents: those who answer stand
        for the nonrespondents who would, so only the share that refuses
        twice is filled with the extremes [@coppock2017combining]. It needs
        ``attempted``, with ``observed`` the response to the first round.
    trimming : {'quantile', 'exact'}, default 'quantile'
        Lee trimming rule, as in :func:`sp.lee_bounds`: Lee's
        sample-quantile estimator, or fractional trimming of the
        observations tied at the quantile (what Stata ``leebounds`` is
        written to compute). The Lee bounds equal ``sp.lee_bounds``'
        exactly.

        .. versionchanged:: 1.43
            ``alpha=`` (deprecated in 1.42, never used: no interval is
            computed) is removed, so ``trimming`` moves up one place. For
            an interval around Lee's bounds use :func:`sp.lee_bounds`. It
            came back, keyword-only, with the intervals of the two
            extreme-value methods.
    y_lower, y_upper : float, optional
        For ``method='manski'`` and ``'double_sampling'``: the logical
        limits of the outcome (0 and 1 for a binary outcome) used to fill
        the missing outcomes. Default
        ``None`` uses the observed minimum / maximum, which is narrower
        than the worst case whenever the observed outcomes do not reach
        the limits. They must contain the observed range.
    attempted : str, optional
        For ``method='double_sampling'``: 1 for the initial nonrespondents
        drawn at random for the follow-up, else 0.
    followup : str, optional
        For ``method='double_sampling'``: 1 if the follow-up obtained the
        outcome. Default: the outcome of an attempted unit is not missing.
    strata : str, optional
        For ``method='manski'`` and ``'double_sampling'``: compute the bounds
        within the levels of this column and average them by sample share.
    alpha : float, default 0.05
        One minus the level of the confidence interval (not for ``'lee'``).
    ci_method : {'imbens_manski', 'bonferroni'}, default 'imbens_manski'
        ``'imbens_manski'`` covers the effect with probability
        ``1 - alpha`` [@imbens2004confidence]; ``'bonferroni'`` puts
        ``z_{1 - alpha/2}`` standard errors outside each bound and covers the
        whole identified set (``bonf.ci`` of R ``experiment::ATEbounds``).
        Not for ``'lee'``: see :func:`sp.lee_bounds`.
    se_method : {'two_sample', 'mixture'}, default 'two_sample'
        Standard errors of ``method='manski'``. ``'two_sample'`` takes the
        sample variance of the filled outcomes, divisor ``n - 1`` (R
        ``experiment::ATEbounds``). ``'mixture'`` builds it from the
        respondents' variance ``s1^2``, divisor ``n1 - 1``, as ``[p s1^2 +
        p (1 - p) (m1 - c)^2] / n`` with ``p`` the response rate and ``c``
        the filled value (R ``attrition::estimator_ev``). They differ by a
        factor of order ``1 / n``.

    Returns
    -------
    dict
        Keys: 'lower_bound', 'upper_bound', 'naive_ate', 'method', 'n_obs',
        'n_total', 'attrition_rate'. ``'manski'`` and ``'double_sampling'``
        add 'se_lower', 'se_upper', 'ci_lower', 'ci_upper', 'ci_method' and
        'alpha', and double sampling 'n_attempted' and 'n_followup'.
        'naive_ate' compares the units that responded at first.

    Notes
    -----
    Rows with a missing ``treatment`` or ``observed`` value, and rows with
    ``observed == 1`` but a missing outcome, are dropped with a warning
    (the estimation sample of :func:`sp.lee_bounds`). ``treatment`` and
    ``observed`` must be coded 0/1.

    Standard errors come from a formula and treat the arms as independent
    samples. For ``'manski'`` it is the two-sample error of the filled
    outcomes (R ``experiment::ATEbounds``). For ``'double_sampling'`` each
    arm's mean has the variance ``[p s1^2 + p (1 - p) (m1 - m2)^2] / n +
    (1 - p)^2 v2 / m``, with ``p`` the first-round response rate, ``m1`` and
    ``s1^2`` the respondents' mean and variance, and ``m2`` and ``v2`` those of
    the ``m`` units followed up (R ``attrition::estimator_ds``). The limits
    of the outcome are taken as known: with the defaults, which are sample
    extremes, the interval ignores their sampling error.

    Before 1.30 ``method='lee'`` kept ``n - ceil(q n)`` observations,
    one fewer than Lee's sample-quantile rule whenever ``q n`` is not an
    integer, and disagreed with ``sp.lee_bounds`` on the same data.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> treated = rng.integers(0, 2, n)
    >>> y = 1.0 * treated + rng.normal(size=n)
    >>> observed = (rng.random(n) < np.where(treated == 1, 0.9, 0.75)).astype(int)
    >>> y = np.where(observed == 1, y, np.nan)
    >>> df = pd.DataFrame({"y": y, "treated": treated, "observed": observed})
    >>> res = sp.attrition_bounds(df, y="y", treatment="treated",
    ...                           observed="observed", method="lee")
    >>> sorted(res.keys())  # doctest: +NORMALIZE_WHITESPACE
    ['attrition_rate', 'lower_bound', 'method', 'n_obs', 'n_total',
     'naive_ate', 'upper_bound']
    >>> bool(res["lower_bound"] <= res["naive_ate"] <= res["upper_bound"])
    True

    Half of the units lost at first are called back:

    >>> df["called"] = ((observed == 0) & (rng.random(n) < 0.5)).astype(int)
    >>> late = (df["called"] == 1) & (rng.random(n) < 0.8)
    >>> df.loc[late, "y"] = rng.normal(size=int(late.sum()))
    >>> res = sp.attrition_bounds(df, y="y", treatment="treated",
    ...                           observed="observed", attempted="called",
    ...                           method="double_sampling", y_lower=-4, y_upper=5)
    >>> bool(res["ci_lower"] < res["lower_bound"] < res["upper_bound"])
    True

    References
    ----------
    [@lee2009training; @horowitz2000nonparametric; @coppock2017combining;
    @imbens2004confidence]
    """
    from ..core._validate import require_binary_treatment
    from ._extreme_bounds import bounds_interval, check_ci_method

    if method not in ("lee", "manski", "double_sampling"):
        raise MethodIncompatibility(
            "attrition_bounds: method must be 'lee', 'manski' or "
            f"'double_sampling'; got {method!r}.",
            recovery_hint="Unknown method: choose one of the three.",
        )
    if method == "lee" and (y_lower is not None or y_upper is not None):
        raise MethodIncompatibility(
            "attrition_bounds: y_lower / y_upper are used by method='manski' only, "
            "or by 'double_sampling'.",
            recovery_hint="Drop them, or pass method='manski'.",
        )
    if method == "lee" and (
        strata is not None or alpha != 0.05 or ci_method != "imbens_manski"
    ):
        raise MethodIncompatibility(
            "attrition_bounds: method='lee' has no strata=, alpha= or ci_method= "
            "here (no interval is computed).",
            recovery_hint="Use sp.lee_bounds for an interval around Lee's bounds.",
        )
    if se_method not in ("two_sample", "mixture") or (
        se_method != "two_sample" and method != "manski"
    ):
        raise MethodIncompatibility(
            "attrition_bounds: se_method is 'two_sample' or 'mixture', the latter "
            f"with method='manski' only; got {se_method!r} with {method!r}.",
            recovery_hint="Drop se_method=, or pass method='manski'.",
        )
    if (method == "double_sampling") != (attempted is not None) or (
        followup is not None and method != "double_sampling"
    ):
        raise MethodIncompatibility(
            "attrition_bounds: method='double_sampling' needs attempted=, the "
            "column that marks the nonrespondents drawn for the follow-up; the "
            "other methods take neither attempted= nor followup=.",
            recovery_hint="Pass attempted= with method='double_sampling'.",
        )
    if method == "double_sampling" and observed is None:
        raise MethodIncompatibility(
            "attrition_bounds: method='double_sampling' needs observed=, the "
            "response to the first round.",
            recovery_hint="The outcome column also holds the follow-up answers, "
            "so it does not say who responded at first.",
        )
    check_ci_method(ci_method, "attrition_bounds")
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"attrition_bounds: alpha must be between 0 and 1; got {alpha}.",
            recovery_hint="Use alpha=0.05 for a 95% interval.",
        )
    df = data.copy()
    if observed is None:
        df["_observed"] = df[y].notna().astype(int)
        observed = "_observed"

    # Estimation sample of sp.lee_bounds (Stata leebounds): rows with a
    # missing treatment or retention indicator, and retained rows with a
    # missing outcome, are dropped with a warning. Missing treatment used
    # to count as control and a retained missing outcome made naive_ate NaN.
    n0 = len(df)
    df = df[df[treatment].notna() & df[observed].notna()]
    n_ind = n0 - len(df)
    require_binary_treatment(
        df[treatment], function="attrition_bounds", argument="treatment"
    )
    require_binary_treatment(
        df[observed], function="attrition_bounds", argument="observed"
    )
    sel_no_y = (df[observed] == 1).to_numpy() & df[y].isna().to_numpy()
    n_y = int(sel_no_y.sum())
    if n_y:
        df = df[~sel_no_y]
    if n_ind or n_y:
        parts = []
        if n_ind:
            parts.append(f"{n_ind} with a missing treatment or observed indicator")
        if n_y:
            parts.append(f"{n_y} observed but with a missing outcome")
        warnings.warn(
            "attrition_bounds: dropped " + " and ".join(parts) + " row(s), as "
            "sp.lee_bounds and Stata leebounds do.",
            UserWarning,
            stacklevel=2,
        )

    obs_mask = df[observed] == 1
    treat_mask = df[treatment] == 1

    extra: Dict[str, Any] = {}
    # Naive ATE (complete cases only)
    y_treat = df.loc[obs_mask & treat_mask, y].values
    y_control = df.loc[obs_mask & ~treat_mask, y].values
    naive_ate = y_treat.mean() - y_control.mean()

    if method == "lee":
        # Lee (2009) trimming bounds, through the shared helper that
        # sp.lee_bounds uses (Lee's sample-quantile rule, as Stata
        # `leebounds` computes it). This used to be a second implementation
        # that kept n - ceil(q n) observations -- one fewer than Lee's rule
        # whenever q n is not an integer.
        from ..bounds.lee_manski import _compute_lee_bounds

        p_treat = float(obs_mask[treat_mask].mean())
        p_control = float(obs_mask[~treat_mask].mean())
        if p_treat == 0 or p_control == 0:
            raise DataInsufficient(
                "One arm has no observed outcomes.",
                recovery_hint="Lee bounds need observed outcomes in both arms.",
            )
        if trimming not in ("quantile", "exact"):
            raise MethodIncompatibility(
                f"trimming must be 'quantile' or 'exact', got {trimming!r}"
            )
        lower, upper = _compute_lee_bounds(
            y_treat, y_control, p_treat, p_control, trimming
        )
        if trimming == "quantile" and p_treat != p_control:
            from ..bounds.lee_manski import _warn_quantile_ties

            _warn_quantile_ties(
                "attrition_bounds",
                y_treat if p_treat > p_control else y_control,
                abs(p_treat - p_control) / max(p_treat, p_control),
            )

    else:
        extra = _filled_bounds(
            df,
            y,
            obs_mask.to_numpy(),
            treat_mask.to_numpy(),
            y_lower,
            y_upper,
            attempted,
            followup,
            strata,
            se_method == "mixture",
        )
        lower, upper = extra.pop("lower_bound"), extra.pop("upper_bound")
        ci = bounds_interval(
            lower, upper, extra["se_lower"], extra["se_upper"], alpha, ci_method
        )
        extra.update(ci_lower=ci[0], ci_upper=ci[1], ci_method=ci_method, alpha=alpha)

    if lower > upper:
        lower, upper = upper, lower

    return {
        "lower_bound": lower,
        "upper_bound": upper,
        "naive_ate": naive_ate,
        "method": method,
        "n_obs": obs_mask.sum(),
        "n_total": len(df),
        "attrition_rate": 1 - obs_mask.mean(),
        **extra,
    }


def _filled_bounds(
    df: pd.DataFrame,
    y: str,
    observed: np.ndarray,
    treated: np.ndarray,
    y_lower: Optional[float],
    y_upper: Optional[float],
    attempted: Optional[str],
    followup: Optional[str],
    strata: Optional[str],
    mixture: bool = False,
) -> Dict[str, Any]:
    """Bounds that fill the missing outcomes with the outcome's limits."""
    from ..core._validate import require_binary_treatment
    from ._extreme_bounds import extreme_bounds

    values = df[y].to_numpy(dtype=float)
    tried = reached = None
    known = observed.copy()
    counts: Dict[str, Any] = {}
    if attempted is not None:
        flag = df[attempted].fillna(0)
        if not flag.isin([0, 1]).all():
            require_binary_treatment(
                flag, function="attrition_bounds", argument="attempted"
            )
        tried = flag.to_numpy(dtype=float) == 1
        if (tried & observed).any():
            raise MethodIncompatibility(
                f"attrition_bounds: {int((tried & observed).sum())} units in "
                f"{attempted!r} had responded in the first round.",
                recovery_hint="Only initial nonrespondents belong to the "
                "follow-up sample; set the others to 0.",
            )
        answered = ~np.isnan(values)
        if followup is not None:
            answered = df[followup].fillna(0).to_numpy(dtype=float) == 1
        reached = tried & answered
        if np.isnan(values[reached]).any():
            raise MethodIncompatibility(
                f"attrition_bounds: {int(np.isnan(values[reached]).sum())} units "
                f"have {followup!r} == 1 but no outcome.",
                recovery_hint=f"Fill {y!r} with the follow-up answers.",
            )
        known |= reached
        counts = {"n_attempted": int(tried.sum()), "n_followup": int(reached.sum())}
    y_min, y_max = float(values[known].min()), float(values[known].max())
    if (y_lower is not None and y_lower > y_min) or (
        y_upper is not None and y_upper < y_max
    ):
        raise MethodIncompatibility(
            f"attrition_bounds: the outcome limits [{y_lower}, {y_upper}] "
            f"do not contain the observed range [{y_min}, {y_max}].",
            recovery_hint="Pass the logical limits of the outcome, or leave "
            "y_lower / y_upper as None to use the observed range.",
        )
    codes = None
    if strata is not None:
        codes, _ = pd.factorize(df[strata])
        if (codes < 0).any():
            raise MethodIncompatibility(
                f"attrition_bounds: {strata!r} has missing values.",
                recovery_hint="Give every unit a stratum.",
            )
    out = extreme_bounds(
        values,
        treated.astype(int),
        observed,
        y_min if y_lower is None else float(y_lower),
        y_max if y_upper is None else float(y_upper),
        attempted=tried,
        r2=reached,
        strata=codes,
        mixture=mixture,
    )
    return {**out, **counts}
