"""Closed choice lists the registry could not derive on its own.

:func:`statspai.registry._apply_schema_enrichment` fills ``enum`` from a
``Literal`` annotation, a dispatcher registry, or a docstring list that the
module source confirms. That leaves the selector arguments whose accepted
values are stated only by the code: a validation a few lines into the body, a
module constant, or a callee the argument is handed to unchanged. Without an
``enum`` an agent sees ``"Estimator or algorithm variant to use."`` and has to
guess the spelling.

Every entry here names *where the code states the set*, and
``tests/test_enum_seeds.py`` re-reads that place:

``DIRECT``
    The function validates the argument against these literals; each value
    must be spelled as a string literal in the function's own source.
``CONSTANT``
    The accepted set is a module-level constant next to the function; the
    seeded list must equal it.
``FORWARDED``
    The function passes the argument unchanged to another registered
    function (``target_param=param`` in its source); the target's ``enum``
    is reused, less the values in ``NOT_FORWARDED``, for which the function
    raises.
``SAME_CALL``
    The name is a thin alias (``return target(*args, **kwargs)``) or the same
    object under a second name; every ``enum`` of the target is reused.
``KERNEL_USERS``
    The argument goes straight to ``rd._core._kernel_fn``; the kernels that
    function implements are the set.

Arguments left without an ``enum`` on purpose: grammars (``vce='cluster
firm'``, lavaan model text, ETS letter codes), model identifiers of external
services, and Python objects.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

Key = Tuple[str, str]

DIRECT: Dict[Key, List[str]] = {
    ("structural_break", "method"): ["bai-perron", "global", "sup-f", "chow"],
    ("cusum_test", "method"): [
        "recursive",
        "ols",
        "recursive-estimates",
        "moving-estimates",
        "ols-mosum",
    ],
    ("honest_did", "method"): [
        "smoothness",
        "relative_magnitude",
        "smoothness_relative_magnitude",
    ],
    ("breakdown_m", "method"): [
        "smoothness",
        "relative_magnitude",
        "smoothness_relative_magnitude",
    ],
    ("mr_ivw", "model"): ["default", "fixed", "random"],
    ("etregress", "method"): ["mle", "twostep"],
    ("rlasso_effect", "method"): ["partialling out", "double selection"],
    ("interactive_fe", "method"): ["iterative", "pca"],
    ("rd2d_bw", "method"): ["dpi", "rot"],
    ("zisf", "dist"): ["half-normal"],
    ("zisf", "vce"): ["oim", "opg", "robust"],
    ("lcsf", "dist"): ["half-normal"],
    ("lcsf", "vce"): ["oim", "opg", "robust"],
    ("causal_discovery", "method"): ["notears", "pc", "ges", "lingam", "fci"],
    ("hurdle", "count_model"): ["poisson", "negbin", "nb1"],
    ("survreg", "dist"): [
        "weibull",
        "exponential",
        "lognormal",
        "loglogistic",
        "gompertz",
        "ggamma",
    ],
    ("partial_identification", "method"): ["manski", "lee", "horowitz_manski", "iv"],
    ("adjust_pvalues", "method"): [
        "bonferroni",
        "sidak",
        "holm",
        "hochberg",
        "hommel",
        "bh",
        "by",
        "bky",
    ],
}

#: ``(function, param) -> (module constant, values)``. A mapping constant
#: contributes its keys (``_FAMILIES``) or its distinct values
#: (``_KERNEL_ALIASES``, alias -> canonical name).
CONSTANT: Dict[Key, Tuple[str, List[str]]] = {
    ("rd2d_bw", "bwselect"): (
        "_BWSELECTS",
        [
            "mserd",
            "cerrd",
            "imserd",
            "icerrd",
            "msetwo",
            "certwo",
            "imsetwo",
            "icertwo",
        ],
    ),
    ("fit_distribution", "dist"): (
        "_ALL_DISTS",
        [
            "normal",
            "t",
            "std",
            "ged",
            "sstd",
            "sged",
            "gamma",
            "lognormal",
            "exponential",
            "weibull",
            "pareto",
            "beta",
            "chi2",
            "logistic",
            "cauchy",
            "poisson",
            "negative binomial",
            "geometric",
            "ghyp",
            "hyp",
            "nig",
            "vg",
            "gld",
            "gld_rs",
        ],
    ),
    ("rd2d_bw", "vce"): ("_VCES", ["hc0", "hc1", "hc2", "hc3"]),
    ("meglm", "family"): (
        "_FAMILIES",
        ["gaussian", "binomial", "poisson", "gamma", "nbinomial"],
    ),
}

#: ``(function, param) -> (target function, target param)``.
FORWARDED: Dict[Key, Key] = {
    ("distributional_did", "estimator"): ("callaway_santanna", "estimator"),
    ("distributional_did", "control_group"): ("callaway_santanna", "control_group"),
    ("functional_form_test", "estimator"): ("callaway_santanna", "estimator"),
    ("functional_form_test", "control_group"): (
        "callaway_santanna",
        "control_group",
    ),
    ("honest_did_from_moments", "method"): ("honest_did", "method"),
    ("overlap_plot", "method"): ("propensity_score", "method"),
    ("ps_balance", "method"): ("propensity_score", "method"),
    ("geolift", "method"): ("synth", "method"),
    ("synth_report", "method"): ("synth", "method"),
    ("synth_report_to_file", "method"): ("synth_report", "method"),
    ("margins_table", "method"): ("margins", "method"),
    ("rlasso_effects", "method"): ("rlasso_effect", "method"),
    ("metafrontier", "dist"): ("frontier", "dist"),
    ("malmquist", "dist"): ("frontier", "dist"),
    ("rdbwsensitivity", "kernel"): ("rdrobust", "kernel"),
    ("rdbalance", "kernel"): ("rdrobust", "kernel"),
    ("rdplacebo", "kernel"): ("rdrobust", "kernel"),
    ("rdsummary", "kernel"): ("rdrobust", "kernel"),
    ("rdms", "kernel"): ("rdrobust", "kernel"),
    ("rd_flex", "bwselect"): ("rdrobust", "bwselect"),
}

#: Values of the target that the forwarding function refuses.
NOT_FORWARDED: Dict[Key, List[str]] = {
    ("geolift", "method"): ["discos", "distributional"],
}

#: ``(function, param) -> (module:object, values)``: words an argument accepts
#: next to other forms (a number, a list, ``'cluster firm'``), or checks in a
#: helper, where its documentation does not name them. They are appended to
#: the description and are no ``enum``, which would forbid the other forms.
#: ``object`` is where the code states them: a constant that equals the list,
#: or a function that spells each word.
ACCEPTS: Dict[Key, Tuple[str, List[str]]] = {
    ("ancova", "robust"): (
        "regression.ols:regress",
        [
            "nonrobust",
            "robust",
            "hc0",
            "hc1",
            "hc2",
            "hc3",
            "hc4",
            "hac",
            "ewc",
            "cluster",
            "cr0",
            "cr2",
            "cr3",
            "conley",
            "jackknife",
            "wild",
        ],
    ),
    ("negd", "robust"): (
        "regression.ols:regress",
        [
            "nonrobust",
            "robust",
            "hc0",
            "hc1",
            "hc2",
            "hc3",
            "hc4",
            "hac",
            "ewc",
            "cluster",
            "cr0",
            "cr2",
            "cr3",
            "conley",
            "jackknife",
            "wild",
        ],
    ),
    ("lasso_iv", "robust"): (
        "regression.iv:iv",
        ["nonrobust", "robust", "hc0", "hc1", "hc2", "hc3", "hac", "cluster"],
    ),
    ("conformal", "kind"): (
        "conformal_causal.dispatcher:_REGISTRY",
        [
            "cate",
            "cluster",
            "conformal_cate",
            "conformal_continuous",
            "conformal_counterfactual",
            "conformal_debiased_ml",
            "conformal_density_ite",
            "conformal_fair_ite",
            "conformal_interference",
            "conformal_ite_interval",
            "conformal_ite_multidp",
            "conformal_regression",
            "continuous",
            "counterfactual",
            "debiased",
            "debiased_ml",
            "density",
            "density_ite",
            "dose",
            "dose_response",
            "fair",
            "fair_ite",
            "interference",
            "ite",
            "ite_interval",
            "multi_stage",
            "multidp",
            "regression",
            "wcp",
            "weighted",
            "weighted_conformal_prediction",
        ],
    ),
    ("rif_decomposition", "statistic"): (
        "decomposition.rif:StatisticKind",
        [
            "quantile",
            "mean",
            "variance",
            "std",
            "log_var",
            "iqr",
            "gini",
            "theil_t",
            "theil_l",
            "atkinson",
        ],
    ),
    ("betareg", "robust"): (
        "regression.fracreg:betareg",
        ["nonrobust", "robust", "hc0", "hc1", "cluster"],
    ),
    ("biprobit", "robust"): (
        "regression.selection:biprobit",
        ["nonrobust", "robust", "hc0", "hc1", "cluster"],
    ),
    ("truncreg", "robust"): (
        "regression.truncreg:truncreg",
        ["nonrobust", "robust", "hc0", "hc1", "cluster"],
    ),
    ("fracreg", "robust"): (
        "regression.fracreg:fracreg",
        ["robust", "hc0", "hc1", "cluster"],
    ),
    ("clogit", "robust"): (
        "regression.multinomial:_SE_KINDS",
        ["nonrobust", "robust", "hc0", "hc1", "cluster"],
    ),
    ("ologit", "robust"): (
        "regression.multinomial:_SE_KINDS",
        ["nonrobust", "robust", "hc0", "hc1", "cluster"],
    ),
    ("oprobit", "robust"): (
        "regression.multinomial:_SE_KINDS",
        ["nonrobust", "robust", "hc0", "hc1", "cluster"],
    ),
    ("jive", "robust"): (
        "regression.advanced_iv:_JIVE_SE_KINDS",
        ["nonrobust", "robust", "hc0", "cluster"],
    ),
    ("subgroup_analysis", "robust"): (
        "robustness.subgroup:_SUBGROUP_SE_KINDS",
        ["nonrobust", "robust", "hc0", "hc1", "hc2", "hc3"],
    ),
    ("gate_test", "vce"): (
        "metalearners._cddf:VCOV_TYPES",
        ["const", "HC0", "HC1", "HC2", "HC3"],
    ),
    ("gate_test", "proxy"): (
        "metalearners._cddf:resolve_proxy",
        ["cross_fit", "in_sample"],
    ),
    ("gam", "link"): (
        "regression.glm:LINK_FUNCTIONS",
        [
            "identity",
            "log",
            "logit",
            "probit",
            "inverse",
            "cloglog",
            "loglog",
            "cauchit",
            "power",
            "sqrt",
        ],
    ),
    ("gee", "link"): (
        "regression.glm:LINK_FUNCTIONS",
        [
            "identity",
            "log",
            "logit",
            "probit",
            "inverse",
            "cloglog",
            "loglog",
            "cauchit",
            "power",
            "sqrt",
        ],
    ),
    ("custom_family", "default_link"): (
        "regression.glm:LINK_FUNCTIONS",
        [
            "identity",
            "log",
            "logit",
            "probit",
            "inverse",
            "cloglog",
            "loglog",
            "cauchit",
            "power",
            "sqrt",
        ],
    ),
    ("bayes_its", "inference"): (
        "bayes._base:_sample_model",
        ["nuts", "advi", "pathfinder", "smc"],
    ),
    ("bayes_synth", "inference"): (
        "bayes._base:_sample_model",
        ["nuts", "advi", "pathfinder", "smc"],
    ),
    ("rdbwhte", "bwselect"): (
        "rd._cct_bandwidth:BW_SELECTORS",
        [
            "mserd",
            "msetwo",
            "msesum",
            "msecomb1",
            "msecomb2",
            "cerrd",
            "certwo",
            "cersum",
            "cercomb1",
            "cercomb2",
        ],
    ),
    ("rdhte", "bwselect"): (
        "rd._cct_bandwidth:BW_SELECTORS",
        [
            "mserd",
            "msetwo",
            "msesum",
            "msecomb1",
            "msecomb2",
            "cerrd",
            "certwo",
            "cersum",
            "cercomb1",
            "cercomb2",
        ],
    ),
    ("rd2d", "bwselect"): (
        "rd._rd2d_inputs:_BWSELECTS",
        [
            "mserd",
            "cerrd",
            "imserd",
            "icerrd",
            "msetwo",
            "certwo",
            "imsetwo",
            "icertwo",
        ],
    ),
    ("boundary_rd", "bwselect"): (
        "rd._rd2d_inputs:_BWSELECTS",
        [
            "mserd",
            "cerrd",
            "imserd",
            "icerrd",
            "msetwo",
            "certwo",
            "imsetwo",
            "icertwo",
        ],
    ),
    ("rdmc", "kernel"): (
        "rd._core:_kernel_fn",
        ["triangular", "uniform", "epanechnikov", "gaussian"],
    ),
    ("multi_cutoff_rd", "kernel"): (
        "rd._core:_kernel_fn",
        ["triangular", "uniform", "epanechnikov", "gaussian"],
    ),
    ("rdwinselect", "kernel"): (
        "rd._locrand_core:canonical_kernel",
        ["uniform", "triangular", "epanechnikov"],
    ),
    ("rdsensitivity", "statistic"): (
        "rd.locrand:_STAT_FUNCS",
        ["diffmeans", "ksmirnov", "ranksum"],
    ),
    ("iv_wild_bootstrap", "weight_type"): (
        "inference.wild_bootstrap:_draw_weights",
        ["rademacher", "webb", "mammen"],
    ),
    ("wild_cluster_ci_inv", "weight_type"): (
        "inference.wild_bootstrap:_draw_weights",
        ["rademacher", "webb", "mammen"],
    ),
    ("did", "wild_weight_type"): (
        "inference.wild_bootstrap:_draw_weights",
        ["rademacher", "webb", "mammen"],
    ),
    ("did_2x2", "wild_weight_type"): (
        "inference.wild_bootstrap:_draw_weights",
        ["rademacher", "webb", "mammen"],
    ),
    ("ppmlhdfe", "wild_weight_type"): (
        "inference._score_wild:_multipliers",
        ["rademacher", "webb"],
    ),
    ("demean", "solver"): ("panel.hdfe:_VALID_SOLVERS", ["map", "lsmr", "lsqr"]),
    ("trimming", "ps_method"): (
        "matching.ps_diagnostics:propensity_score",
        ["logit", "probit", "gbm"],
    ),
    ("honest_did_from_moments", "backend"): (
        "did.honest_did:honest_did",
        ["native", "honestdid", "r"],
    ),
    ("synth", "backend"): ("synth.scm:_dispatch_synth_impl", ["native", "synth", "r"]),
    ("did_report", "methods"): (
        "did.summary:did_summary",
        ["auto", "all", "cs", "sa", "bjs", "etwfe", "stacked"],
    ),
    ("meologit", "cov_type"): (
        "multilevel._ordinal:_meologit_impl",
        ["unstructured", "diagonal", "identity"],
    ),
    ("diagnostic_test", "ci_method"): (
        "epi.diagnostic:sensitivity_specificity",
        ["wilson", "exact"],
    ),
    ("svydesign", "missing"): ("survey.design:SurveyDesign", ["error", "drop"]),
    ("weighted_rank_power", "phi"): (
        "diagnostics.weighted_rank:_PHI_ALIASES",
        ["wilcoxon", "wilc", "quade", "mixed", "u868", "u878", "u888", "u858"],
    ),
    ("panel_compare", "robust"): (
        "panel.panel_reg:panel",
        ["nonrobust", "robust", "cluster"],
    ),
}

#: ``alias -> target``: the same call under another name.
SAME_CALL: Dict[str, str] = {
    "bjs": "did_imputation",
    "borusyak_jaravel_spiess": "did_imputation",
    "boundary_rd": "rd2d",
    "geographic_rd": "rdms",
    "multi_score_rd": "rd_multi_score",
}

#: Functions whose ``kernel`` argument is evaluated by ``rd._core._kernel_fn``.
KERNEL_USERS: Tuple[str, ...] = (
    "rd_lasso",
    "rd_distribution",
    "rd_interference",
    "rd_multi_score",
    "rd_bayes_hte",
    "rd_distributional_design",
)
KERNEL_FN_CHOICES: List[str] = ["triangular", "uniform", "epanechnikov", "gaussian"]

__all__ = [
    "DIRECT",
    "CONSTANT",
    "FORWARDED",
    "NOT_FORWARDED",
    "ACCEPTS",
    "SAME_CALL",
    "KERNEL_USERS",
    "KERNEL_FN_CHOICES",
]
