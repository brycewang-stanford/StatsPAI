"""Which artifacts compare p-values and confidence limits, not only the SE.

A standard error that equals the reference's says nothing about the p-value:
t(G - 1), t(N - K) and the normal give different limits from the same number.
The files listed in ``CHECKED`` settle it for every fit they make. Their
module-level ``every_fit(...)`` fixture (``tests/reference_parity/
_intervals.py``), or an explicit ``follows`` / ``table_follows`` call, requires
that the attributes, ``conf_int`` and ``tidy`` at 95% and 90%, and the detail
tables equal the estimate and standard error referred to the distribution of
the reference command. That distribution is read off the p-values and limits
the command itself prints, in ``tests/reference_parity/_fixtures/
intervals_*.csv`` (written by ``_generate_intervals_*.{do,R}``).

This module credits ``interval`` to the rows of those files. It is registered
last, because it rewrites rows of the other maps.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Mapping, Tuple

_RP = "tests/reference_parity/"
_EX = "tests/external_parity/"
_INT = _RP + "test_intervals_{}_parity.py"

_IV = ("iv", "ivreg")
_CS = ("callaway_santanna",)
_ML = ("logit", "probit", "poisson", "nbreg", "glm")
_RD = ("rdrobust",)
_LPDID = ("lp_did",)

#: artifact -> the functions whose fits it holds to the reference distribution
CHECKED: Dict[str, Tuple[str, ...]] = {
    # linear and IV
    _RP + "test_vce_menu_parity.py": ("regress", *_IV),
    _RP + "test_vce_grammar_stata_parity.py": ("regress", *_ML),
    _RP + "test_regress_vce_weights_stata_parity.py": ("regress",),
    _RP + "test_linear_model_extensions_parity.py": ("regress", "glm", "qreg"),
    _RP + "test_convention_switches_parity.py": ("regress", *_IV, "probit", "nbreg"),
    _RP + "test_iv_card_aer_parity.py": _IV,
    _RP + "test_iv_gmm_stata_parity.py": _IV,
    _RP + "test_iv_hdfe_stata_parity.py": _IV,
    _RP + "test_iv_small_Stata_parity.py": _IV,
    _RP + "test_iv_twoway_conventions_parity.py": _IV,
    _RP + "test_validation_entry_points.py": _IV,
    _RP + "test_panel_ssc_stata_parity.py": ("panel",),
    _RP + "test_fast_feols_weights_fixest_parity.py": ("fast.feols",),
    _RP + "test_feols_grid_fixest_parity.py": ("feols",),
    _RP + "test_feols_multiref_R_parity.py": ("feols",),
    _RP + "test_castle_stata_parity.py": ("feols",),
    _RP + "test_sasp_within_parity.py": ("feols",),
    _RP + "test_ssc_presets_Stata_parity.py": ("feols",),
    _RP + "test_accounting_research_parity.py": ("feols", "poisson"),
    _EX + "test_gow_ding_accounting.py": ("feols",),
    # limited dependent variables, quantiles
    _RP + "test_ml_sandwich_r_parity.py": _ML,
    _RP + "test_count_weights_stata_parity.py": (*_ML, "ppmlhdfe"),
    _RP + "test_glm_parity.py": ("glm",),
    _RP + "test_glm_dispersion_stata_r_parity.py": ("glm",),
    _RP + "test_logit_perfect_prediction_Stata_parity.py": _ML,
    _RP + "test_regression_stories_r_parity.py": _ML,
    _RP + "test_count_quantile_parity.py": ("tobit", "qreg", "nbreg"),
    _RP + "test_ldv_design_stata_parity.py": ("tobit", "qreg", "heckman"),
    _RP + "test_ldv_gaps_stata_parity.py": ("tobit", "qreg"),
    _RP
    + "test_ldv2_options_parity.py": (
        "ologit",
        "oprobit",
        "mlogit",
        "clogit",
        "zip_model",
        "zinb",
        "hurdle",
        "truncreg",
        "betareg",
        "biprobit",
        "liml",
        "sureg",
    ),
    _RP + "test_betareg_information_parity.py": ("betareg",),
    _RP + "test_qreg_cluster_stata_parity.py": ("qreg",),
    _RP + "test_ppmlhdfe_singletons_Stata_parity.py": ("ppmlhdfe",),
    _RP + "test_ppmlhdfe_twoway_parity.py": ("ppmlhdfe",),
    # difference-in-differences
    _RP + "test_aggte_mpdta_parity.py": _CS,
    _RP + "test_cs_balance_full_did_parity.py": _CS,
    _RP + "test_cs_cluster_analytic_parity.py": _CS,
    _RP + "test_cs_gaps_parity.py": _CS,
    _RP + "test_cs_no_never_unbalanced_parity.py": _CS,
    _RP + "test_cs_notyet_cutoff_parity.py": _CS,
    _RP + "test_cs_options_R_parity.py": _CS,
    _RP + "test_cs_parity_rc_unbal.py": _CS,
    _RP + "test_cs_parity_switch.py": _CS,
    _RP + "test_cs_rc_cluster_csdid_parity.py": _CS,
    _RP + "test_cs_rc_weighted_aggte_did_parity.py": _CS,
    _RP + "test_cs_rcs_parity.py": _CS,
    _RP + "test_cs_weighted_parity.py": _CS,
    _RP + "test_csdid2_Stata_parity.py": _CS,
    _RP + "test_csdid_options_stata_parity.py": _CS,
    _RP + "test_stata_did_commands_parity.py": (*_CS, "gardner_did"),
    _RP + "test_event_study_vcov_R_parity.py": ("gardner_did", "event_study"),
    _RP + "test_event_study_grid_R_parity.py": ("event_study",),
    _RP + "test_event_study_options_R_parity.py": ("event_study",),
    _RP + "test_sunab_options_parity.py": ("sun_abraham",),
    _RP + "test_sunab_control_cohort_parity.py": ("sun_abraham",),
    _RP + "test_sunab_event_time_aggregate_parity.py": ("sun_abraham",),
    _RP
    + "test_dcdh_textbook_stata_parity.py": (
        "sun_abraham",
        "did_multiplegt_dyn",
    ),
    _RP + "test_dcdh_option_values_stata_parity.py": ("did_multiplegt_dyn",),
    _RP + "test_multiplegt_dyn_parity.py": ("did_multiplegt_dyn",),
    _RP + "test_bjs_options_parity.py": ("did_imputation",),
    _RP + "test_option_fixture_bindings.py": ("did_imputation",),
    _RP + "test_etwfe_linear_jwdid_parity.py": ("etwfe", "etwfe_glm"),
    _RP + "test_etwfe_poisson_jwdid_parity.py": ("etwfe", "etwfe_glm"),
    _RP + "test_etwfe_options_parity.py": ("etwfe", "etwfe_glm"),
    _RP + "test_etwfe_jacobian_parity.py": ("etwfe", "etwfe_glm"),
    "tests/test_etwfe_weights_reference.py": ("etwfe",),
    "tests/test_etwfe_emfx_reference.py": ("etwfe",),
    _RP + "test_did2x2_ddd_weighted_robust_parity.py": ("did_2x2",),
    _RP + "test_survey_did_parity.py": ("did_2x2",),
    _RP + "test_survey_replicate_parity.py": ("did_2x2",),
    _RP + "test_drdid_family_parity.py": ("drdid",),
    _RP + "test_drdid_cluster_parity.py": ("drdid",),
    _RP + "test_scope_did2_options_parity.py": ("drdid",),
    _RP + "test_stacked_did_events_Stata_parity.py": ("stacked_did",),
    _RP + "test_stacked_did_prebuilt_weights_Stata_parity.py": ("stacked_did",),
    _RP + "test_stacked_ppml_Stata_parity.py": ("stacked_did",),
    _RP + "test_sdid_staggered_parity.py": ("sdid",),
    _RP + "test_lp_did_covariates_stata.py": _LPDID,
    _RP + "test_lp_did_fixed_sample_stata.py": _LPDID,
    _RP + "test_lp_did_nonabsorbing_stata.py": _LPDID,
    _RP + "test_lp_did_one_off_stata.py": _LPDID,
    _RP + "test_lp_did_pre_mean_stata.py": _LPDID,
    _RP + "test_lp_did_reweight_stata.py": _LPDID,
    # regression discontinuity
    _RP + "test_rdrobust_parity.py": _RD,
    _RP + "test_rdrobust_params_parity.py": _RD,
    _RP + "test_rdrobust_comb_parity.py": _RD,
    _RP + "test_rdrobust_fuzzy_parity.py": _RD,
    _RP + "test_rd_vce_parity.py": _RD,
    _RP + "test_rd_weights_parity.py": _RD,
    _RP + "test_rd_cluster_cer_parity.py": _RD,
    _RP + "test_rd_iv_rd_R_parity.py": _RD,
    # treatment effects and double machine learning
    _RP + "test_teffects_design_stata_parity.py": ("aipw", "ipw"),
    _RP + "test_teffects_probit_stata.py": ("aipw", "ipw"),
    _RP + "test_teffects_R_parity.py": ("aipw",),
    _RP + "test_aipw_outcome_models_stata_parity.py": ("aipw",),
    _RP + "test_yuksel_aydede_causal_ml_parity.py": ("aipw",),
    _RP + "test_barrett_causal_inference_in_r_parity.py": ("ipw",),
    _RP + "test_tmle_parity.py": ("tmle",),
    _RP + "test_tmle_design_R_parity.py": ("tmle",),
    _RP + "test_tmle_parameters_R_parity.py": ("tmle",),
    _RP + "test_ebalance_weightit_parity.py": ("ebalance",),
    _RP + "test_nnmatch_teffects_parity.py": ("nnmatch",),
    _RP + "test_psm_options_parity.py": ("nnmatch", "psm"),
    _RP + "test_dml_options_doubleml_parity.py": ("dml",),
    "tests/test_dml_ivtype_reference.py": ("dml",),
    _EX + "test_dml_classifier_nuisance_and_irm_sensitivity.py": ("dml",),
    # dynamic panels, multilevel, survival, time series, decomposition
    _RP + "test_dynpanel_abdata_parity.py": ("xtabond", "xtdpdsys"),
    _RP + "test_hansen_methods_stata_parity.py": ("xtabond", "xtdpdsys"),
    _RP + "test_xtabond_options_parity.py": ("xtabond", "xtdpdsys"),
    _RP + "test_mixed_residuals_parity.py": ("mixed",),
    _RP + "test_glmm_multilevel_parity.py": ("melogit",),
    _RP + "test_scope_multilevel_parity.py": ("melogit",),
    _RP + "test_cox_tvc_parity.py": ("cox",),
    _RP + "test_survreg_streg_stata_parity.py": ("survreg",),
    _RP + "test_survreg_gompertz_frailty_stata_parity.py": ("survreg",),
    _RP + "test_survreg_shared_streg_parity.py": ("survreg",),
    _RP + "test_survreg_ggamma_parity.py": ("survreg",),
    _RP
    + "test_scope_timeseries_parity.py": (
        "arima",
        "local_projections",
        "var",
    ),
    _RP + "test_ts_causal_parity.py": ("local_projections",),
    _RP + "test_scope_decomposition_parity.py": ("rifreg",),
    # post-estimation
    _RP + "test_margins_ext_parity.py": ("margins",),
    _RP + "test_r2_postest_parity.py": ("contrast",),
    "tests/test_b6_margins_stata.py": ("margins",),
    "tests/test_ldv_margins_stata.py": ("margins",),
    "tests/test_margins_fe_delta.py": ("margins",),
}

#: (function, dimension, values): rows of a checked file whose reference
#: prints no p-value or limit for the configuration, or another one.
NOT_CREDITED: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    # the wild bootstrap has limits of its own, which are a random draw
    ("regress", "vce", ("wild",)),
    ("iv", "vce", ("wild",)),
    ("ivreg", "vce", ("wild",)),
    # psmatch2 and atts print a t-statistic, no p-value and no limits
    ("psm", "se_method", ("abadie_imbens", "psmatch2", "analytic")),
    # method='ols' has a row of its own below (reg3, ols: t)
    ("sureg", "method", ("ols",)),
)

_NOTES: Mapping[str, str] = {
    "sureg": "No program prints normal limits for the equation-by-equation fit, "
    "so method='ols' with small=False credits none.",
    "psm": "psmatch2 and atts print a t-statistic without a p-value or limits, "
    "so their rows credit no interval; ours are normal, as teffects psmatch and "
    "the p-value of Matching::Match.",
    "synth": "The reference reports no p-value or interval for the placebo SD.",
    "sdid": "R synthdid prints no interval; the limits follow Stata sdid (normal).",
    "rddensity": "rddensity reports a statistic and its p-value, no interval; "
    "both are in the diagnostic output.",
    "mccrary_test": "rdd::DCdensity returns z and its p-value, which are compared; "
    "it reports no interval.",
    "metalearner": "The references are lm / glm / sandwich scripts, which report "
    "no interval; the limits are normal.",
    "gardner_did": "The default limits are normal, as Stata did2s; R did2s uses "
    "t with the residual degrees of freedom of the second stage, "
    "crit_dist='t' (test_intervals_did_parity.py). With vce='stage2' they "
    "are t(G - 1), as regress, vce(cluster) on the imputed outcome.",
    "local_projections": "Stata lpirf prints normal limits. R lpirfs takes the "
    "multiplier from the user (confint=1.96), and only its bands at the normal "
    "quantile are ours.",
    "cox": "With design= the limits are t with the design degrees of freedom, as "
    "svy: stcox; survey::svycoxph is normal, crit_dist='normal' "
    "(test_intervals_misc_parity.py).",
    "tobit": "The default limits are normal, as censReg and AER::tobit; Stata "
    "tobit uses t(N - number of slopes), crit_dist='t'.",
    "glm": "The default limits are normal, as Stata glm; R summary.glm uses "
    "t(N - K) where the dispersion is estimated, crit_dist='t'.",
    "heckman": "The default limits are normal, as Stata heckman; R "
    "sampleSelection uses t(N - parameters), crit_dist='t'.",
    "kaplan_meier": "With design= the limits are t with the design degrees of "
    "freedom, a rule no program prints for this curve (Stata has no survey "
    "sts). R confint(svykm) is conf_type='log' with crit_dist='normal'.",
    "rdrobust": "Rows with zero weight: Stata removes them first, R and sp keep "
    "them in the unweighted steps of the bandwidth selector; pass data with "
    "w > 0 for Stata's numbers (test_intervals_rd_parity.py).",
}


def _limits_config(name: str, row: Any) -> Mapping[str, Any]:
    """The reference distribution a checked row ran.

    ``crit_dist`` does not enter estimates or SEs, so ``lp_did`` rows were
    written with every value of it; the p-values and limits were compared
    under the default only.
    """
    if name != "lp_did":
        return dict(row.config)
    adjusted = "none" not in row.config["covariates"]
    normal = adjusted and "true" in row.config["reweight"]
    value = "normal" if normal else "t"
    return {**row.config, "crit_dist": frozenset({value})}


def _credit(scopes: Dict[str, Any]) -> None:
    skipped: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = {}
    for function, dim, values in NOT_CREDITED:
        skipped.setdefault(function, []).append((dim, values))
    for name, scope in list(scopes.items()):
        rows = []
        for row in scope.rows:
            credited = (
                name in CHECKED.get(row.artifact, ())
                and row.kind == "T2"
                and "se" in row.outputs
                and "interval" not in row.outputs
                and not any(
                    row.config[dim] & set(values)
                    for dim, values in skipped.get(name, ())
                )
            )
            if credited:
                row = dataclasses.replace(
                    row,
                    config=_limits_config(name, row),
                    outputs=(*row.outputs, "interval"),
                    compares=row.compares
                    + "; p-values and 95% / 90% limits on the reference's "
                    "distribution",
                )
            rows.append(row)
        note = " ".join(t for t in (scope.note, _NOTES.get(name, "")) if t)
        scopes[name] = dataclasses.replace(scope, rows=tuple(rows), note=note)


def register(vs: Any) -> None:
    """Credit ``interval`` where a file compares it, and add its own rows."""
    scopes = vs.SCOPES
    _credit(scopes)
    _add_rows(vs)
    scopes["ivreg"] = scopes["iv"]


_Spec = Tuple[str, str, Mapping[str, Any], str, str]

#: matching on the score, one neighbour: the fit of Matching::Match
_MATCH = {
    "method": "nearest",
    "distance": "propensity",
    "n_matches": "1",
    "replace": "true",
    "caliper": "none",
    "bias_correction": ("false", "true"),
    "se_method": "abadie_imbens",
}

_DML_CALL = "sp.dml(df, n_folds=5, fold_indices=folds)"
_DML_WHAT = "theta, SE, p-value and limits vs doubleml-for-py on five folds: normal"


def _dml(model: str, score: str, ipw: str) -> _Spec:
    config = {
        "model": model,
        "score": score,
        "learners": "linear",
        "n_folds": "5",
        "n_rep": "1",
        "ipw": ipw,
    }
    file = _RP + "test_dml_options_doubleml_parity.py"
    return ("dml", file, config, _DML_CALL, _DML_WHAT)


#: function, family of test_intervals_<family>_parity.py (or a path),
#: configuration, call, comparison
ROWS: Tuple[_Spec, ...] = (
    (
        "psm",
        "te",
        _MATCH,
        "sp.match(d, ..., bias_correction=...)",
        "ATT, SE and p-value vs R Matching::Match, whose summary prints a normal "
        "p-value and no limits, 1e-9",
    ),
    _dml("plr", "partialling out", "n/a"),
    _dml("pliv", "partialling out", "n/a"),
    _dml("irm", "ate", "trim1e-12"),
    _dml("iivm", "late", "trim1e-12"),
    (
        "sun_abraham",
        "did",
        {
            "control_group": "nevertreated",
            "aggregation": "fixest_att",
            "share_variance": "fixed",
            "window_rule": "report",
            "crit_dist": "t_cluster",
        },
        "sp.sun_abraham(..., aggregation='fixest_att')",
        "the cohort-size-weighted ATT, its SE, p-value and limits vs "
        "fixest::sunab, agg = 'att': t(G - 1)",
    ),
    (
        "did_imputation",
        "did",
        {
            "fe": "unit_time",
            "covariates": "none",
            "vce": "analytic",
            "weights": "none",
            "horizon": "horizons",
        },
        "sp.did_imputation(..., horizon=[...])",
        "horizons with p-values and limits vs Stata did_imputation: normal",
    ),
    (
        "gardner_did",
        "did",
        {
            "vce": "analytic",
            "weights": ("none", "set"),
            "covariates": "none",
            "event_study": "off",
            "form": "first_treat",
        },
        "sp.gardner_did(...)",
        "ATT, SE, p-value and limits vs Stata did2s: normal",
    ),
    (
        "rdrobust",
        "rd",
        {
            "design": "sharp",
            "bwselect": "manual",
            "kernel": "triangular",
            "p": "1",
            "vce": "nn",
            "covariates": "none",
            "code_path": "native",
            "weights": "none",
        },
        "sp.rdrobust(df, ..., h=0.4)",
        "the robust row at a given bandwidth, with its p-value and limits, vs R "
        "and Stata rdrobust: normal",
    ),
    (
        "heckman",
        "ldv",
        {"method": "twostep", "vce": "classical", "weights": "none"},
        "sp.heckman(...)",
        "two-step coefficients, SEs, p-values and limits vs Stata heckman, "
        "twostep: normal",
    ),
    (
        "ppmlhdfe",
        "ldv",
        {
            "fe": ("one", "multi"),
            "vce": "robust",
            "weights": "none",
            "ssc": "stata",
        },
        "sp.ppmlhdfe(...)",
        "coefficients, SEs, p-values and limits vs Stata ppmlhdfe: normal",
    ),
    (
        "xtabond",
        "misc",
        {
            "model": "difference",
            "steps": "onestep",
            "robust": "true",
            "cluster": "unit",
            "transform": "fd",
            "collapse": "false",
            "gmm_window": "default",
            "regressors": "x",
            "lags": "1",
            "panel": "gap_free",
        },
        "sp.xtabond(...)",
        "coefficients, SEs, p-values and limits vs Stata xtabond, vce(robust): "
        "normal",
    ),
    (
        "cox",
        "misc",
        {
            "ties": "breslow",
            "strata": "none",
            "entry": "none",
            "vce": "survey",
            "ssc": "none",
            "weights": "none",
            "tvc": "none",
        },
        "sp.cox(..., design=des, ties='breslow')",
        "coefficients, SEs, p-values and limits vs Stata svy: stcox: t with the "
        "design degrees of freedom",
    ),
    (
        "sureg",
        "linear",
        {
            "method": "ols",
            "dfk": "false",
            "small": "true",
            "constraints": "none",
        },
        "sp.sureg(..., method='ols')",
        "coefficients, SEs, p-values and limits vs Stata reg3, ols: t(M N - sum "
        "of K)",
    ),
)


def _add_rows(vs: Any) -> None:
    for function, family, config, call, compares in ROWS:
        scope = vs.SCOPES[function]
        cells = {**scope.defaults, **config}
        row = vs._Row(
            "T2",
            family if "/" in family else _INT.format(family),
            {d: frozenset([v] if isinstance(v, str) else v) for d, v in cells.items()},
            ("estimate", "se", "interval"),
            compares,
            call,
        )
        vs.SCOPES[function] = dataclasses.replace(scope, rows=(*scope.rows, row))
