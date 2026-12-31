"""
Mendelian Randomization (MR) methods.

Uses genetic variants as instrumental variables to estimate causal effects
of exposures on outcomes. Implements IVW, MR-Egger, weighted median,
and MR-PRESSO for outlier detection.

Equivalent to R's ``MendelianRandomization`` and ``TwoSampleMR`` packages.

References
----------
Burgess, S. et al. (2013).
"Mendelian randomization analysis with multiple genetic variants using
summarized data." *Genetic Epidemiology*, 37(7), 658-665. [@burgess2013mendelian]

Bowden, J. et al. (2015).
"Mendelian randomization with invalid instruments: effect estimation and
bias detection through Egger regression." *IJE*, 44(2), 512-525. [@bowden2015mendelian]

Bowden, J. et al. (2016).
"Consistent estimation in Mendelian randomization with some invalid
instruments using a weighted median estimator." *Genetic Epidemiology*,
40(4), 304-314. [@bowden2016consistent]
"""

from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._critical import level_label
from ..exceptions import MethodIncompatibility


class MRResult(ResultProtocolMixin):
    """Results from Mendelian Randomization analysis.

    Returned by :func:`mendelian_randomization`. Holds the per-method
    ``estimates`` table plus heterogeneity (Cochran's Q) and pleiotropy
    (MR-Egger intercept) diagnostics; render with ``.summary()`` or
    ``.plot()``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n_snps = 15
    >>> bx = rng.uniform(0.1, 0.5, n_snps)
    >>> by = 0.3 * bx + rng.normal(0, 0.02, n_snps)
    >>> snp_stats = pd.DataFrame({
    ...     "beta_x": bx, "beta_y": by,
    ...     "se_x": rng.uniform(0.01, 0.05, n_snps),
    ...     "se_y": rng.uniform(0.01, 0.05, n_snps),
    ... })
    >>> res = sp.mendelian_randomization(
    ...     data=snp_stats, beta_exposure="beta_x", beta_outcome="beta_y",
    ...     se_exposure="se_x", se_outcome="se_y",
    ...     exposure_name="BMI", outcome_name="T2D", seed=0)
    >>> isinstance(res, sp.MRResult)
    True
    >>> res.n_snps
    15
    >>> list(res.estimates["method"])
    ['IVW', 'MR-Egger', 'Weighted Median']
    """

    def __init__(
        self,
        estimates: pd.DataFrame,
        heterogeneity: Dict[str, Any],
        pleiotropy: Optional[Dict[str, float]],
        n_snps: int,
        exposure: str,
        outcome: str,
        alpha: float = 0.05,
    ) -> None:
        self.alpha = alpha  # the intervals have level 1 - alpha
        self.estimates = estimates  # DataFrame with methods and results
        self.heterogeneity = heterogeneity  # Q-statistic
        self.pleiotropy = pleiotropy  # MR-Egger intercept test
        self.n_snps = n_snps
        self.exposure = exposure
        self.outcome = outcome

    def summary(self) -> str:
        lines = [
            "Mendelian Randomization Analysis",
            "=" * 65,
            f"Exposure: {self.exposure}",
            f"Outcome:  {self.outcome}",
            f"Number of SNPs: {self.n_snps}",
            "",
            f"{'Method':<25s} {'Estimate':>10s} {'SE':>10s} {level_label(self.alpha) + ' CI':>22s} "
            f"{'p-value':>10s}",
            "-" * 65,
        ]
        for _, row in self.estimates.iterrows():
            ci = f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
            lines.append(
                f"{row['method']:<25s} {row['estimate']:>10.4f} "
                f"{row['se']:>10.4f} {ci:>22s} {row['p_value']:>10.4f}"
            )

        lines.append("")
        lines.append("Heterogeneity:")
        lines.append(
            f"  Cochran's Q = {self.heterogeneity['Q']:.3f} "
            f"(p = {self.heterogeneity['Q_p']:.4f})"
        )
        lines.append(f"  I² = {self.heterogeneity['I2']:.1f}%")

        if self.pleiotropy is not None:
            lines.append("\nPleiotropy (MR-Egger intercept):")
            lines.append(
                f"  Intercept = {self.pleiotropy['intercept']:.4f} "
                f"(p = {self.pleiotropy['p_value']:.4f})"
            )

        lines.append("=" * 65)
        return "\n".join(lines)

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Scatter plot of SNP effects with MR lines."""
        return mr_plot(self, ax=ax, **kwargs)


def mr_ivw(
    beta_exposure: np.ndarray,
    beta_outcome: np.ndarray,
    se_exposure: np.ndarray,
    se_outcome: np.ndarray,
    alpha: float = 0.05,
    model: str = "default",
) -> Dict[str, float]:
    """
    Inverse-Variance Weighted (IVW) MR estimator.

    Weighted regression of the variant-outcome associations on the
    variant-exposure associations through the origin (equivalently, an
    inverse-variance-weighted mean of the Wald ratios).

    ``model`` follows ``MendelianRandomization::mr_ivw``:

    * ``"fixed"`` -- standard error ``sqrt(1 / sum(w bx^2))``;
    * ``"random"`` -- multiplicative random effects: the fixed-effect
      standard error times ``max(1, RSE)``, ``RSE = sqrt(Q / (n - 1))``;
    * ``"default"`` -- random with more than three variants, fixed
      otherwise (the package's own rule; TwoSampleMR's ``mr_ivw`` is the
      same multiplicative random-effects form).

    ``se_exposure`` is not used: the weights are first order, from
    ``se_outcome`` alone, the default of both R packages.

    .. versionchanged:: 1.28.0
       The standard error used to be the fixed-effect one regardless of
       heterogeneity. On ``MendelianRandomization``'s own LDL-cholesterol /
       CHD example (28 variants, Cochran's Q p = 3e-10) that is 0.276
       against the reference's 0.530 -- about half. The point estimate is
       unchanged.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n_snps = 15
    >>> beta_exposure = rng.uniform(0.1, 0.5, n_snps)
    >>> beta_outcome = 0.3 * beta_exposure + rng.normal(0, 0.02, n_snps)
    >>> se_exposure = rng.uniform(0.01, 0.05, n_snps)
    >>> se_outcome = rng.uniform(0.01, 0.05, n_snps)
    >>> res = sp.mr_ivw(beta_exposure, beta_outcome, se_exposure, se_outcome)
    >>> sorted(res.keys())  # doctest: +NORMALIZE_WHITESPACE
    ['I2', 'Q', 'Q_df', 'Q_p', 'ci_lower', 'ci_upper', 'estimate', 'model',
     'p_value', 'rse', 'se']
    >>> bool(0.0 < res["estimate"] < 0.6)
    True

    References
    ----------
    burgess2013mendelian
    """
    if model not in ("default", "fixed", "random"):
        raise ValueError(f"model must be 'default', 'fixed' or 'random', got {model!r}")
    # Positional arrays: pandas Series would align on their labels and their
    # sums skip NaN while n still counted the row.
    beta_exposure = np.asarray(beta_exposure, dtype=float)
    beta_outcome = np.asarray(beta_outcome, dtype=float)
    se_outcome = np.asarray(se_outcome, dtype=float)
    if not (beta_exposure.shape == beta_outcome.shape == se_outcome.shape):
        raise MethodIncompatibility(
            "mr_ivw: beta_exposure, beta_outcome and se_outcome must have the "
            "same length.",
            recovery_hint="Pass one value per variant in each array.",
        )
    if not (
        np.isfinite(beta_exposure).all()
        and np.isfinite(beta_outcome).all()
        and np.isfinite(se_outcome).all()
    ):
        raise MethodIncompatibility(
            "mr_ivw: the associations and standard errors must be finite.",
            recovery_hint="Drop the variants with missing summary statistics.",
        )
    # Weighted regression of beta_Y on beta_X through the origin.
    w = 1 / se_outcome**2
    n = len(beta_exposure)
    estimate_wls = np.sum(w * beta_exposure * beta_outcome) / np.sum(
        w * beta_exposure**2
    )
    se_fixed = np.sqrt(1 / np.sum(w * beta_exposure**2))

    # Cochran's Q
    Q = np.sum(w * (beta_outcome - estimate_wls * beta_exposure) ** 2)
    Q_df = n - 1
    Q_p = stats.chi2.sf(Q, Q_df)
    I2 = max(0, (Q - Q_df) / Q * 100) if Q > 0 else 0
    rse = float(np.sqrt(Q / Q_df)) if Q_df > 0 else float("nan")

    resolved = model if model != "default" else ("random" if n > 3 else "fixed")
    se_wls = se_fixed * max(1.0, rse) if resolved == "random" else se_fixed

    z = estimate_wls / se_wls
    p_value = 2 * stats.norm.sf(abs(z))
    z_crit = stats.norm.ppf(1 - alpha / 2)

    return {
        "estimate": estimate_wls,
        "se": se_wls,
        "ci_lower": estimate_wls - z_crit * se_wls,
        "ci_upper": estimate_wls + z_crit * se_wls,
        "p_value": p_value,
        "Q": Q,
        "Q_df": Q_df,
        "Q_p": Q_p,
        "I2": I2,
        "model": resolved,
        "rse": rse,
    }


def mr_egger(
    beta_exposure: np.ndarray,
    beta_outcome: np.ndarray,
    se_exposure: np.ndarray,
    se_outcome: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    MR-Egger regression.

    Allows for directional pleiotropy via a non-zero intercept. Variants
    are oriented to a positive exposure association before fitting, and the
    standard errors use multiplicative random effects with the residual
    standard error floored at 1 -- both as in ``MendelianRandomization`` and
    ``TwoSampleMR``, which this matches to machine precision.
    ``se_exposure`` is not used (first-order weights, as both packages).

    .. versionchanged:: 1.28.0
       Variants were not oriented, so the result depended on which allele
       each variant was coded against: on the LDL-C / CHD example shipped
       with ``MendelianRandomization`` the slope was 14% off and the
       intercept -- the pleiotropy test -- 38% off. The residual standard
       error was also not floored at 1, which shrinks the standard errors
       below the fixed-effect ones under under-dispersion.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n_snps = 15
    >>> beta_exposure = rng.uniform(0.1, 0.5, n_snps)
    >>> beta_outcome = 0.3 * beta_exposure + rng.normal(0, 0.02, n_snps)
    >>> se_exposure = rng.uniform(0.01, 0.05, n_snps)
    >>> se_outcome = rng.uniform(0.01, 0.05, n_snps)
    >>> res = sp.mr_egger(beta_exposure, beta_outcome, se_exposure, se_outcome)
    >>> sorted(res.keys())
    ['ci_lower', 'ci_upper', 'estimate', 'intercept', 'intercept_p', 'intercept_se', 'p_value', 'se']
    >>> bool("intercept" in res)
    True

    References
    ----------
    bowden2015mendelian
    """
    w = 1 / se_outcome**2
    n = len(beta_exposure)

    # Orient every variant so its exposure association is positive. The
    # Egger intercept is not invariant to allele coding: flipping one
    # variant's reference allele negates both of its associations, which
    # leaves every Wald ratio unchanged but moves the variant to the other
    # side of the origin in the (bx, by) plane and changes the fitted
    # intercept. Bowden et al. define the estimator on oriented data, and
    # both MendelianRandomization and TwoSampleMR orient before fitting.
    # Before 1.28.0 this did not, and on MendelianRandomization's own
    # LDL-C / CHD example -- 16 of 28 variants with negative bx -- the slope
    # came out 14% off and the intercept (the pleiotropy test) 38% off.
    sign = np.where(np.asarray(beta_exposure) < 0, -1.0, 1.0)
    beta_exposure = np.abs(np.asarray(beta_exposure, dtype=float))
    beta_outcome = np.asarray(beta_outcome, dtype=float) * sign

    # Weighted regression: beta_Y = alpha + beta * beta_X
    X = np.column_stack([np.ones(n), beta_exposure])
    W = np.diag(w)

    try:
        XtWX_inv = np.linalg.inv(X.T @ W @ X)
        beta_hat = XtWX_inv @ X.T @ W @ beta_outcome
    except np.linalg.LinAlgError:
        return {
            "estimate": np.nan,
            "se": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value": np.nan,
            "intercept": np.nan,
            "intercept_se": np.nan,
            "intercept_p": np.nan,
        }

    resid = beta_outcome - X @ beta_hat
    sigma2 = np.sum(w * resid**2) / (n - 2)
    # Multiplicative random effects with the residual standard error
    # floored at 1, as both reference packages do: under-dispersion must not
    # make the Egger standard errors SMALLER than the fixed-effect ones.
    # This used sigma2 unfloored, which shrinks them whenever sigma < 1.
    se_hat = np.sqrt(max(1.0, sigma2) * np.diag(XtWX_inv))

    estimate = beta_hat[1]
    se_est = se_hat[1]
    intercept = beta_hat[0]
    intercept_se = se_hat[0]

    # Egger σ² is plug-in estimated, so both slope and intercept
    # inference follow t(n - 2), matching TwoSampleMR and
    # mr_pleiotropy_egger below. (MendelianRandomization::mr_egger defaults
    # to distribution = "normal" instead; the estimate and standard errors
    # agree with it either way, only the reference distribution differs.)  Prior
    # versions (< v1.5) used Normal for the slope and t for the
    # intercept; the inconsistency produced anti-conservative slope CIs
    # at small n_snps (e.g. n=5 gave p=7e-6 vs the correct p ~ 1e-3).
    df = max(n - 2, 1)
    t_crit = stats.t.ppf(1 - alpha / 2, df=df)
    z_slope = estimate / se_est if se_est > 0 else 0.0
    z_intercept = intercept / intercept_se if intercept_se > 0 else 0.0

    return {
        "estimate": estimate,
        "se": se_est,
        "ci_lower": estimate - t_crit * se_est,
        "ci_upper": estimate + t_crit * se_est,
        "p_value": float(2 * stats.t.sf(abs(z_slope), df=df)),
        "intercept": intercept,
        "intercept_se": intercept_se,
        "intercept_p": float(2 * stats.t.sf(abs(z_intercept), df=df)),
    }


def _weighted_median(theta: np.ndarray, weights: np.ndarray) -> float:
    """Bowden et al.'s interpolated weighted median.

    Sort the ratios, place each at the midpoint of its weight mass
    (``cumsum(w) - w / 2``, normalised), and interpolate linearly between
    the two ratios bracketing 0.5. This is the definition in the paper's
    appendix code and in ``MendelianRandomization:::weighted.median``; the
    step median it replaces returned whichever ratio first reached half the
    weight, which is not a consistent estimator of the same quantity.
    """
    order = np.argsort(theta, kind="mergesort")
    th = np.asarray(theta, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    cum = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    below = int(np.sum(cum < 0.5))
    if below <= 0:
        return float(th[0])
    if below >= len(th):
        return float(th[-1])
    k = below - 1
    frac = (0.5 - cum[k]) / (cum[k + 1] - cum[k])
    return float(th[k] + (th[k + 1] - th[k]) * frac)


def mr_median(
    beta_exposure: np.ndarray,
    beta_outcome: np.ndarray,
    se_exposure: np.ndarray,
    se_outcome: np.ndarray,
    penalized: bool = False,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: Optional[int] = None,
    weighting: Optional[str] = None,
    penalty_center: Literal["median", "ivw"] = "median",
) -> Dict[str, float]:
    """
    Weighted median MR estimator.

    Consistent when at least 50% of the weight comes from valid instruments.
    Matches ``MendelianRandomization::mr_median`` in all three weightings.

    .. versionchanged:: 1.28.0
       Three corrections, found against ``MendelianRandomization``:

       * the weighted median was a step function (first ratio reaching half
         the weight) instead of Bowden et al.'s interpolated definition --
         0.8% on the package's LDL-C / CHD example;
       * the penalty used the LOWER-tail chi-square probability, so it
         up-weighted exactly the heterogeneous variants it exists to
         suppress, had no ``min(1, 20 q)`` cap, and centred on the IVW
         estimate rather than the weighted median -- 38% off;
       * the bootstrap recomputed the weights from every draw instead of
         holding them fixed.

    Parameters
    ----------
    weighting : {"weighted", "simple", "penalized"}, optional
        ``"weighted"`` uses ``(bx / se_y)^2``; ``"simple"`` equal weights;
        ``"penalized"`` multiplies the weighted weights by
        ``min(1, 20 q_j)``, where ``q_j`` is the upper-tail chi-square(1)
        p-value of variant j's heterogeneity about the weighted median.
        Defaults to ``"penalized"`` if ``penalized=True`` else
        ``"weighted"``.
    penalized : bool, default False
        Kept for backward compatibility; equivalent to
        ``weighting="penalized"``.
    penalty_center : {"median", "ivw"}, default "median"
        With ``weighting="penalized"``, the estimate the heterogeneity of
        each variant is measured from: the weighted median
        (``MendelianRandomization::mr_median``) or the inverse-variance
        weighted estimate (Stata ``mrmedian, penweighted`` of mrrobust).
    n_boot, seed
        Parametric bootstrap for the standard error: draw ``bx`` and ``by``
        from their normal sampling distributions and take the weighted
        median of the resampled ratios with the ORIGINAL weights, as the
        reference does. The standard error is stochastic; the estimate is
        not.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n_snps = 15
    >>> beta_exposure = rng.uniform(0.1, 0.5, n_snps)
    >>> beta_outcome = 0.3 * beta_exposure + rng.normal(0, 0.02, n_snps)
    >>> se_exposure = rng.uniform(0.01, 0.05, n_snps)
    >>> se_outcome = rng.uniform(0.01, 0.05, n_snps)
    >>> res = sp.mr_median(beta_exposure, beta_outcome, se_exposure,
    ...                    se_outcome, n_boot=200, seed=0)
    >>> sorted(res.keys())
    ['ci_lower', 'ci_upper', 'estimate', 'p_value', 'se', 'weighting']
    >>> bool(0.0 < res["estimate"] < 0.6)
    True

    References
    ----------
    bowden2016consistent
    """
    if weighting is None:
        weighting = "penalized" if penalized else "weighted"
    if weighting not in ("weighted", "simple", "penalized"):
        raise ValueError(
            f"weighting must be 'weighted', 'simple' or 'penalized', got {weighting!r}"
        )
    if penalty_center not in ("median", "ivw"):
        raise MethodIncompatibility(
            f"penalty_center must be 'median' or 'ivw', got {penalty_center!r}",
            recovery_hint="Pass penalty_center='median' or 'ivw'.",
        )
    bx = np.asarray(beta_exposure, dtype=float)
    by = np.asarray(beta_outcome, dtype=float)
    sx = np.asarray(se_exposure, dtype=float)
    sy = np.asarray(se_outcome, dtype=float)
    rng = np.random.default_rng(seed)

    ratio = by / bx
    weighted = (bx / sy) ** 2
    if weighting == "simple":
        weights = np.full(len(bx), 1.0 / len(bx))
    elif weighting == "weighted":
        weights = weighted
    else:
        if penalty_center == "ivw":
            centre = float(np.sum(weighted * ratio) / np.sum(weighted))
        else:
            centre = _weighted_median(ratio, weighted)
        q = stats.chi2.sf(weighted * (ratio - centre) ** 2, df=1)
        weights = weighted * np.minimum(1.0, 20.0 * q)

    estimate = _weighted_median(ratio, weights)

    boot_estimates = np.empty(n_boot)
    for b in range(n_boot):
        bx_b = rng.normal(bx, sx)
        by_b = rng.normal(by, sy)
        boot_estimates[b] = _weighted_median(by_b / bx_b, weights)
    se = float(np.std(boot_estimates, ddof=1)) if n_boot > 1 else float("nan")
    z = estimate / se if se > 0 else 0.0
    z_crit = stats.norm.ppf(1 - alpha / 2)

    return {
        "estimate": estimate,
        "se": se,
        "ci_lower": estimate - z_crit * se,
        "ci_upper": estimate + z_crit * se,
        "p_value": 2 * stats.norm.sf(abs(z)),
        "weighting": weighting,
    }


def mendelian_randomization(
    data: Optional[pd.DataFrame] = None,
    beta_exposure: Optional[str] = None,
    beta_outcome: Optional[str] = None,
    se_exposure: Optional[str] = None,
    se_outcome: Optional[str] = None,
    exposure_name: str = "Exposure",
    outcome_name: str = "Outcome",
    methods: Optional[List[str]] = None,
    alpha: float = 0.05,
    seed: Optional[int] = None,
) -> MRResult:
    """
    Mendelian Randomization analysis using summary statistics.

    Equivalent to R's ``MendelianRandomization::mr_allmethods()``
    and ``TwoSampleMR::mr()``.

    Parameters
    ----------
    data : pd.DataFrame, optional
        Summary statistics with one row per SNP/instrument. Without it,
        pass the four statistics below as arrays (one value per SNP)
        instead of column names.
    beta_exposure : str
        Column name for SNP-exposure association beta.
    beta_outcome : str
        Column name for SNP-outcome association beta.
    se_exposure : str
        Column name for SNP-exposure SE.
    se_outcome : str
        Column name for SNP-outcome SE.
    exposure_name : str, default 'Exposure'
    outcome_name : str, default 'Outcome'
    methods : list of str, optional
        MR methods to use. Default: ['ivw', 'egger', 'weighted_median'].
    alpha : float, default 0.05
    seed : int, optional

    Returns
    -------
    MRResult
        Results with .summary(), .plot(), estimates table.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n_snps = 25
    >>> bx = rng.uniform(0.05, 0.25, n_snps)          # SNP-exposure effects
    >>> by = 0.4 * bx + rng.normal(0, 0.01, n_snps)   # causal effect ~ 0.4
    >>> snp_stats = pd.DataFrame({
    ...     'beta_x': bx, 'beta_y': by,
    ...     'se_x': rng.uniform(0.01, 0.03, n_snps),
    ...     'se_y': rng.uniform(0.01, 0.03, n_snps),
    ... })
    >>> result = sp.mendelian_randomization(
    ...     data=snp_stats,
    ...     beta_exposure='beta_x', beta_outcome='beta_y',
    ...     se_exposure='se_x', se_outcome='se_y',
    ...     exposure_name='BMI', outcome_name='T2D',
    ... )
    >>> bool(result.n_snps == 25)
    True
    >>> summary_text = result.summary()
    >>> ax = result.plot()
    """
    if (
        beta_exposure is None
        or beta_outcome is None
        or se_exposure is None
        or se_outcome is None
    ):
        raise ValueError(
            "beta_exposure, beta_outcome, se_exposure, and se_outcome "
            "must all be provided."
        )
    if data is None:
        # The four summary statistics as arrays, the way every single
        # method of the family takes them.
        given = {
            "beta_exposure": beta_exposure,
            "beta_outcome": beta_outcome,
            "se_exposure": se_exposure,
            "se_outcome": se_outcome,
        }
        names = [k for k, v in given.items() if isinstance(v, str)]
        if names:
            raise MethodIncompatibility(
                "mendelian_randomization: "
                + ", ".join(f"{k}={given[k]!r}" for k in names)
                + " name columns, but no data= was passed.",
                recovery_hint=(
                    "Pass data=<DataFrame> with those columns, or pass the "
                    "four summary statistics as arrays."
                ),
            )
        arrays = {k: np.asarray(v, dtype=float) for k, v in given.items()}
        lengths = {k: a.shape for k, a in arrays.items()}
        if any(a.ndim != 1 for a in arrays.values()) or len(set(lengths.values())) != 1:
            raise MethodIncompatibility(
                "mendelian_randomization: the four summary-statistic arrays "
                f"must be one-dimensional and of equal length; got {lengths}.",
                recovery_hint="Pass one value per SNP in each array.",
            )
        data = pd.DataFrame(arrays)
        beta_exposure, beta_outcome = "beta_exposure", "beta_outcome"
        se_exposure, se_outcome = "se_exposure", "se_outcome"
    if methods is None:
        methods = ["ivw", "egger", "weighted_median"]
    known = ("ivw", "egger", "weighted_median", "penalized_median")
    unknown = [m for m in methods if m not in known]
    if unknown:
        # these used to be skipped without a word, so the table silently
        # lacked the rows the caller asked for
        raise MethodIncompatibility(
            f"mendelian_randomization: unknown method(s) {unknown}; "
            f"methods= takes {list(known)}.",
            recovery_hint=(
                "Use those names, or sp.mr(method=...) / sp.mr_mode for the "
                "other estimators."
            ),
            diagnostics={"unknown": unknown, "known": list(known)},
        )

    bx = data[beta_exposure].values.astype(float)
    by = data[beta_outcome].values.astype(float)
    sx = data[se_exposure].values.astype(float)
    sy = data[se_outcome].values.astype(float)

    # Harmonize: ensure positive beta_exposure
    flip = bx < 0
    bx[flip] = -bx[flip]
    by[flip] = -by[flip]

    n_snps = len(bx)
    results_rows: List[Dict[str, Any]] = []
    heterogeneity: Dict[str, Any] = {"Q": np.nan, "Q_p": np.nan, "I2": np.nan}
    pleiotropy: Optional[Dict[str, float]] = None

    for method in methods:
        if method == "ivw":
            res = mr_ivw(bx, by, sx, sy, alpha)
            heterogeneity = {
                "Q": res["Q"],
                "Q_p": res["Q_p"],
                "Q_df": res["Q_df"],
                "I2": res["I2"],
            }
            results_rows.append(
                {
                    "method": "IVW",
                    "estimate": res["estimate"],
                    "se": res["se"],
                    "ci_lower": res["ci_lower"],
                    "ci_upper": res["ci_upper"],
                    "p_value": res["p_value"],
                }
            )

        elif method == "egger":
            res = mr_egger(bx, by, sx, sy, alpha)
            pleiotropy = {
                "intercept": res["intercept"],
                "se": res["intercept_se"],
                "p_value": res["intercept_p"],
            }
            results_rows.append(
                {
                    "method": "MR-Egger",
                    "estimate": res["estimate"],
                    "se": res["se"],
                    "ci_lower": res["ci_lower"],
                    "ci_upper": res["ci_upper"],
                    "p_value": res["p_value"],
                }
            )

        elif method == "weighted_median":
            res = mr_median(bx, by, sx, sy, seed=seed, alpha=alpha)
            results_rows.append(
                {
                    "method": "Weighted Median",
                    "estimate": res["estimate"],
                    "se": res["se"],
                    "ci_lower": res["ci_lower"],
                    "ci_upper": res["ci_upper"],
                    "p_value": res["p_value"],
                }
            )

        elif method == "penalized_median":
            res = mr_median(bx, by, sx, sy, penalized=True, seed=seed, alpha=alpha)
            results_rows.append(
                {
                    "method": "Penalized Median",
                    "estimate": res["estimate"],
                    "se": res["se"],
                    "ci_lower": res["ci_lower"],
                    "ci_upper": res["ci_upper"],
                    "p_value": res["p_value"],
                }
            )

    estimates = pd.DataFrame(results_rows)

    return MRResult(
        estimates=estimates,
        heterogeneity=heterogeneity,
        pleiotropy=pleiotropy,
        n_snps=n_snps,
        exposure=exposure_name,
        outcome=outcome_name,
        alpha=float(alpha),
    )


def mr_plot(
    result: Optional[MRResult] = None,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """
    Scatter plot of SNP-exposure vs SNP-outcome effects with MR lines.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib required for plotting")

    if result is None:
        raise ValueError("result must be provided.")

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # This is a convenience function — actual data would need to be passed
    # For now, plot the estimate lines
    for _, row in result.estimates.iterrows():
        x_range = np.array([0, 1])
        y_range = row["estimate"] * x_range
        ax.plot(
            x_range, y_range, label=f"{row['method']}: {row['estimate']:.3f}", lw=1.5
        )

    ax.axhline(0, color="gray", ls="--", lw=0.5)
    ax.set_xlabel(f"SNP effect on {result.exposure}")
    ax.set_ylabel(f"SNP effect on {result.outcome}")
    ax.set_title("Mendelian Randomization")
    ax.legend()
    return ax
