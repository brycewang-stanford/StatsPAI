"""Limits that are not ``centre + q(alpha) se``, and what they are instead.

``tests/_level_scan.py`` recognises a limit built from a normal or t quantile
and a standard error (on eleven scales), a percentile and a bootstrap critical
value. Every other number that moves with the level, and every number that is
named like a limit and does not move, needs an entry here. ``EXCEPTIONS[name]``
is a list of ``(pattern, reason)``; the pattern must match ``"<kind> <entry>"``
of the scan from end to end. An entry that is not needed any more fails
``tests/test_level_contract.py``, and so does a number no entry covers.

The definitions behind the reasons are checked in
``tests/test_level_identities.py`` or against R and Stata.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from statspai.did.pretrends import _cdf_takes_rng

# ------------------------------------------------- limits of another kind
INVERTED = "the end of the set of null values the test does not reject"
EXACT = "a quantile of the binomial, Poisson, F, chi-squared or noncentral t"
POSTERIOR = "a quantile of a posterior that is not normal"
ORDER = "an order statistic of residuals or replicates, taken without interpolation"
FOLDED = "the quantile of a folded normal, which allows for the worst-case bias"
RANGE = "a quantile of the studentized range"
BANDWIDTH = "the bandwidth of the standard error depends on the level, as in Stata"
TRUNCATED = "a normal limit cut off at the end of the parameter space"
SIMULATED = "a simulated in-sample bound plus a Gaussian out-of-sample bound"
IMBENS_MANSKI = "Imbens and Manski: between one and two tails, here one"
VEIN = "median over sample splits of conditional intervals at half the level"
TF = "the tF critical values are tabulated for 95% and 99% intervals only"
# --------------------------------------------- numbers that are no limits
CRITICAL = "the critical value of a test at this level"
POWER = "the power, the size or the effect found with a given power at this level"
TIPPING = "the value of a sensitivity parameter at which significance is lost"
STEPS = "the number of steps, breaks or blocks the tests at this level lead to"
TAIL = "expected shortfall: the mean beyond the quantile at this level"
VIOLATIONS = "the tests of a VaR whose nominal violation rate is this tail probability"
NOMINAL = "the nominal level written in another form"
DERIVED = "a statistic whose standard error is read off the interval"
# ------------------------------------------------ named like a limit, fixed
SET = "the ends of the identified set or of the assumed support; the interval moves"
FIXED = "a parameter fixed by the model: its limits are its value"
CELL = "the edges of a bin, a ring or a grid cell, not a confidence limit"
GRID = "the last point of the grid of null values; the set is not bounded there"
BOUND = "the range of a p-value or an estimate over hidden bias, not over sampling"
RMSEA = "RMSEA has a 90% interval at every level, as lavaan and Stata print it"
ONE_FIT = "the interval of the estimator inside each simulated study, at its own level"
COARSE = "one point of the grid is not rejected at any of the three levels"

Reasons = List[Tuple[str, str]]


def _all(reason: str) -> Reasons:
    return [(r"other .*", reason)]


EXCEPTIONS: Dict[str, Reasons] = {
    **{
        name: _all(INVERTED)
        for name in (
            "anderson_rubin_ci",
            "anderson_rubin_test",
            "boxcox",
            "boxcox_ar",
            "breakdown_m",
            "coherent_signed_rank",
            "conditional_lr_ci",
            "crosscut_test",
            "fisher_exact",
            "fisher_test",
            "honest_did",
            "icp",
            "informed_sensitivity",
            "iv_wild_bootstrap",
            "msprt",
            "noether_test",
            "rate_split",
            "rdrandinf",
            "rdsensitivity",
            "replay_correction",
            "rosenbaum_mstat",
            "rosenbaum_stratified",
            "sensitivity_rr",
            "twostep_weakiv",
            "weighted_rank",
            "wild_cluster_ci_inv",
        )
    },
    **{
        name: _all(EXACT)
        for name in (
            "bitest",
            "cross_spectrum",
            "diagnostic_test",
            "direct_standardize",
            "esize",
            "gelman_rubin",
            "incidence_rate_ratio",
            "indirect_standardize",
            "periodogram",
            "sdtest",
            "sensitivity_specificity",
        )
    },
    **{
        name: _all(POSTERIOR)
        for name in (
            "bayes_changepoint",
            "bayes_conjugate",
            "bayes_quadrature",
            "bf_correlation",
            "bf_ttest",
            "dirichlet_multinomial",
            "importance_sampling",
            "inla",
            "particle_filter",
            "smc_filter",
        )
    },
    **{
        name: _all(ORDER)
        for name in (
            "conformal_cate",
            "conformal_continuous",
            "conformal_debiased_ml",
            "conformal_density_ite",
            "conformal_regression",
            "dea_boot",
            "krippendorff_alpha",
        )
    },
    **{
        name: _all(FOLDED)
        for name in ("rd_bias_aware_fuzzy", "rd_discrete", "rd_honest", "rd_optimized")
    },
    **{
        name: _all(CRITICAL)
        for name in (
            "arima_outliers",
            "cumulative_periodogram_test",
            "cusum_test",
            "effective_f_test",
            "engle_granger",
            "planned_scheffe",
            "rescaled_range_test",
            "xtevent_smpath",
        )
    },
    **{
        name: _all(POWER)
        for name in (
            "did_calibrated_simulation",
            "power_case_control",
            "power_cluster_rct",
            "power_did",
            "power_iv",
            "power_logistic",
            "power_logrank",
            "power_ols",
            "power_rct",
            "power_rd",
            "power_ttest",
            "power_two_proportions",
            "pretrends_power",
            "pretrends_slope_for_power",
            "rdpower",
            "retrodesign",
            "synth_power",
            "weighted_rank_power",
        )
    },
    **{
        name: _all(TIPPING)
        for name in (
            "copula_sensitivity",
            "evalue_rd",
            "itcv",
            "sensemakr",
            "survival_sensitivity",
        )
    },
    "attrition_bounds": [(r"one-sided plain .*", IMBENS_MANSKI)],
    "bayes_mixture": [(r"frozen .*", FIXED)],
    "bayes_mvn_mixture": [(r"frozen .*", FIXED)],
    "bayes_tar": [(r"frozen .*upper\[\d+\]|frozen conf_int\(\)\.limit1\[\d+\]", FIXED)],
    "breakdown_frontier": [
        (r"frozen (model_info\.frontier_)?(lower|upper)(\[\d+\])?", SET),
        (r"other model_info\.breakdown_point_ci", TRUNCATED),
    ],
    "causal_gap": [
        (r"other result\.(critical_gap|share_of_estimate)\[\d+\]", TRUNCATED)
    ],
    "conformal_counterfactual": [(r"other marginal_coverage_estimate", NOMINAL)],
    "conformal_synth": [(r"other (tvalues|tidy\(\)\.statistic).*", DERIVED)],
    "cuminc": [(r"other cif_table\.ci_lower\[\d+\]", TRUNCATED)],
    "diagnose_design": [
        (r"other tidy\(\)\.(value|mcse)\[\d+\]", POWER),
        (r"frozen simulations\.ci_(lower|upper)\[\d+\]", ONE_FIT),
    ],
    "dlm": [(r"other (variances\.lower|tidy\(\)\.conf_low)\[\d+\]", TRUNCATED)],
    "forest_policy_tree": [(r"(halved plain|other) result\..*\.ci_(low|high)", VEIN)],
    "group_sequential": [(r"other .*|one-sided plain z_fixed", CRITICAL)],
    "horowitz_manski": [(r"frozen (model_info\.y_)?(lower|upper)", SET)],
    "iv_bounds": [(r"frozen (lower|upper)", SET)],
    "iv_diag": [
        (r"other (diagnostics\.)?ar_ci\[\d\]", INVERTED),
        (r"lost (diagnostics\.)?tF_adjusted_ci\[\d\]", TF),
    ],
    "lee_bounds": [(r"one-sided plain .*", IMBENS_MANSKI)],
    "oster_delta": [(r"frozen (lower|upper)", SET)],
    "path_analysis": [
        (r"frozen (params|tidy\(\)).*", FIXED),
        (r"frozen fit\.rmsea_ci_upper", RMSEA),
    ],
    "pscore": [
        (r"other unbalanced\.pvalue\[\d+\]", STEPS),
        (r"frozen blocks\.(lower|upper)\[\d+\]", CELL),
    ],
    "pwcompare": _all(RANGE),
    "qreg": _all(BANDWIDTH),
    "rdit": [(r"other .*approx_coverage", NOMINAL)],
    "value_at_risk": [(r"other result\.es", TAIL)],
    "var_backtest": [(r"other result\..*", VIOLATIONS)],
    "rolling_var": [(r"other result\.(es|var|forecasts\.es\[\d+\])", TAIL)],
    "rosenbaum_bounds": [
        (r"other gamma_critical", INVERTED),
        (r"frozen pvalue_(lower|upper)\[\d+\]", BOUND),
    ],
    "rosenbaum_gamma": [
        (r"other detail\.ci_(lower|upper)\[\d+\]", INVERTED),
        (r"frozen (detail\.hl|pvalue)_(lower|upper)\[\d+\]", BOUND),
    ],
    "rotemberg_summary": [
        (r"other result\.panel_d\.ci_(lower|upper)\[\d+\]", INVERTED),
        (r"frozen result\.panel_d\.ci_(lower|upper)\[\d+\]", GRID),
    ],
    "scm_order": [(r"other tests\..*", STEPS)],
    "scpi": _all(SIMULATED),
    "selection_bounds": [(r"frozen (lower|upper)", SET)],
    "snaft": [
        (r"other ci\[\d\]", INVERTED),
        (r"frozen profile\.(lower|upper)\[\d+\]", CELL),
    ],
    "spatial_treatment": [(r"frozen (table|tidy\(\))\.(lower|upper)\[\d+\]", CELL)],
    "spillover_did": [(r"frozen rings\.upper\[\d+\]", CELL)],
    "structural_break": [
        (r"other (bic|rss_segments)", STEPS),
        (r"other (critical_values\[\d+\]|sequential_tests.*critical_value)", CRITICAL),
    ],
    "survivor_average_causal_effect": [(r"frozen .*sace_(lower|upper)", SET)],
    "threshold": [
        (r"other model_info\.lr_critical", CRITICAL),
        (r"frozen model_info\.threshold_ci\[\d\]", COARSE),
    ],
}

if not _cdf_takes_rng():  # SciPy before 1.16 integrates with draws nothing can seed
    EXCEPTIONS["pretrends_slope_for_power"].append(
        (r"unseeded result\.achieved_power", "the integral moves in the eighth digit")
    )
