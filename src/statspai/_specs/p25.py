"""Specs: mediation beyond one linear mediator, and sequences of treatments."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..registry import FailureMode, FunctionSpec, ParamSpec

_REFUSED = "statspai.MethodIncompatibility"
_FEW = "statspai.DataInsufficient"
_CHECK = "statspai.AssumptionWarning"
_UNIDENTIFIED = "statspai.IdentificationFailure"

#: (name, type, default, text) or (name, type, default, text, choices)
_Row = Tuple[Any, ...]


def _params(required: Sequence[_Row], optional: Sequence[_Row]) -> List[ParamSpec]:
    out = [ParamSpec(n, kind, True, None, text) for n, kind, text in required]
    for row in optional:
        name, kind, default, text = row[:4]
        choices: Optional[List[Any]] = list(row[4]) if len(row) > 4 else None
        out.append(ParamSpec(name, kind, False, default, text, choices))
    return out


_FRAME = ("data", "DataFrame", "One row per unit")
_Y = ("y", "str", "Outcome column")
_D01 = ("treat", "str", "Binary treatment column (0/1)")
_MED = (
    "mediators",
    "str | list",
    "Mediator column(s); with effect='paths' in causal order, first cause first",
)
_COV = (
    "covariates",
    "list[str]",
    None,
    "Baseline confounders; text columns and I(x**2) terms are expanded",
)
_WEIGHTS = ("weights", "str", None, "Sampling-weight column")
_CLUSTER = ("cluster", "str", None, "Cluster column for the standard errors")
_ALPHA = ("alpha", "float", 0.05, "One minus the confidence level")
_SEED = ("seed", "int", 42, "Seed of the folds and of the bootstrap")
_STATE = ("random_state", "int", 42, "Seed of the folds and of the learners")
_BOOT = ("n_boot", "int", 500, "Bootstrap replications")
_DXC = (
    "treat_by_covariates",
    "bool | list[str]",
    False,
    "Treatment x covariate products: all covariates, or the ones named (cmed cxd)",
)
_MXC = (
    "mediator_by_covariates",
    "bool | list[str]",
    False,
    "Mediator x covariate products: all covariates, or the ones named (cmed cxm)",
)
_FOLD_IDS = (
    "fold_indices",
    "array",
    None,
    "Fold of every row (0..K-1) in place of random folds",
)
_AUTO_FOLDS = (
    "n_folds",
    "int",
    None,
    "Cross-fitting folds; default 5 when a learner is given, else 1",
)
_NESTED = (
    "nested_folds",
    "int",
    2,
    "Inner folds that predict the response of the nested regression out of fold",
)
_CENSOR = (
    "censor",
    "tuple[float, float]",
    None,
    "Pull the weights back to these quantiles in each arm, e.g. (0.01, 0.99)",
)
_CENSOR_Q = (
    "censor_quantile",
    "str",
    "centile",
    "Quantile definition of censor: Stata centile, or R quantile (cmedR)",
    ("centile", "linear"),
)
_WORKING = (
    "outcome_model",
    "str",
    "linear",
    "Working model of the outcome when no outcome learner is given",
    ("linear", "logit"),
)
_INTERACT = (
    "interaction",
    "bool",
    True,
    "Treatment x mediator products in the outcome model",
)
_LEARN = (
    "'linear' (OLS or logit), a scikit-learn estimator, a list (Super Learner) "
    "or None (Super Learner over a linear model, boosted trees and the mean)"
)
_BOUNDS = (
    "propensity_bounds",
    "tuple[float, float]",
    (0.01, 0.99),
    "Truncation of the estimated treatment probabilities",
)
_FOLDS5 = (
    "n_folds",
    "int",
    5,
    "Cross-fitting folds; 1 fits and predicts on the same rows",
)

_NO_CONFOUNDING = [
    "No unmeasured confounding of treatment and outcome, of treatment and "
    "mediator, and of mediator and outcome, given the covariates",
    "Positivity: every treatment and mediator value has positive probability "
    "at each covariate value",
]
_L_MODE = FailureMode(
    "Natural or path-specific effects requested with post_confounders",
    _REFUSED,
    "They are not identified with a treatment-induced confounder; use "
    "effect='interventional' or 'cde'",
    "sp.mediate_interventional",
)
_WEIGHT_MODE = FailureMode(
    "A treatment or mediator probability is close to zero, weights explode",
    _CHECK,
    "Set censor=(0.01, 0.99), drop covariates that determine the treatment, or "
    "use a regression estimator",
    "sp.mediate_linear",
)

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="mediate_linear",
        category="causal",
        description=(
            "Causal mediation with linear models and any number of mediators: "
            "joint natural effects, path-specific effects through causally "
            "ordered mediators, controlled direct effects, and interventional "
            "effects by regression-with-residuals when a mediator-outcome "
            "confounder is itself affected by the treatment. Treatment x "
            "mediator and covariate products. Stata cmed linear and rwrmed; R "
            "cmedR::linmed, linpath and rwrlite."
        ),
        params=_params(
            [
                _FRAME,
                _Y,
                ("treat", "str", "Treatment column, 0/1 or continuous"),
                _MED,
            ],
            [
                _COV,
                (
                    "effect",
                    "str",
                    None,
                    "Estimand; default natural, or interventional when "
                    "post_confounders is given",
                    ("natural", "paths", "cde", "interventional"),
                ),
                (
                    "post_confounders",
                    "list[str]",
                    None,
                    "Mediator-outcome confounders affected by the treatment; "
                    "entered as residuals",
                ),
                ("m", "float | list", 0.0, "Mediator value(s) of effect='cde'"),
                _INTERACT,
                _DXC,
                _MXC,
                (
                    "mediator_by_confounders",
                    "bool | list[str]",
                    False,
                    "Mediator x residualized post-treatment confounder products "
                    "(cmed lxm)",
                ),
                (
                    "confounder_models",
                    "str | dict",
                    "linear",
                    "Model that residualizes each post-treatment confounder; a "
                    "dict sets it by column",
                    ("linear", "logit"),
                ),
                (
                    "treat_values",
                    "tuple[float, float]",
                    (0.0, 1.0),
                    "Control and treated level of the treatment",
                ),
                (
                    "at",
                    "str",
                    "average",
                    "Effects of the sample average, or of a unit at the "
                    "covariate means as cmed reports",
                    ("average", "means"),
                ),
                _WEIGHTS,
                _CLUSTER,
                (
                    "inference",
                    "str",
                    "robust",
                    "Sandwich of the stacked equations, or the percentile bootstrap",
                    ("robust", "bootstrap"),
                ),
                _BOOT,
                _ALPHA,
                _SEED,
            ],
        ),
        returns=(
            "CausalResult: .detail has one row per effect with estimate, se, "
            "p-value and interval; .model_info holds the outcome and mediator "
            "coefficients and the covariance of the effects"
        ),
        example=(
            "sp.mediate_linear(df, y='y', treat='d', mediators=['m1', 'm2'], "
            "covariates=['x'], effect='paths')"
        ),
        tags=["mediation", "natural effects", "path-specific", "rwr", "cmed"],
        reference="wodtke2026causal; wodtke2020effect",
        assumptions=_NO_CONFOUNDING
        + ["The outcome and mediator regressions are linear in their parameters"],
        pre_conditions=[
            "Mediators listed in causal order for effect='paths'",
            "Post-treatment confounders are not listed among the covariates",
        ],
        failure_modes=[
            _L_MODE,
            FailureMode(
                "A column is a linear combination of others",
                _REFUSED,
                "Drop the redundant covariate or product",
            ),
        ],
        alternatives=["mediate", "mediate_ipw", "mediate_mr", "mediate_paths"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Equal to Stata cmed 0.5.1 and R cmedR 0.1.1 to 1e-9 for natural, "
            "path-specific, controlled direct and interventional effects with "
            "and without products (test_mediation_cmed_parity.py).",
            "Robust standard errors agree with the bootstrap "
            "(test_mediate_several_mediators.py); the two packages report "
            "bootstrap errors only.",
        ],
    ),
    FunctionSpec(
        name="mediate_ipw",
        category="causal",
        description=(
            "Causal mediation by inverse probability weighting, without an "
            "outcome model: natural effects of one or several mediators, "
            "path-specific effects, the controlled direct effect, and "
            "interventional effects with a treatment-induced confounder; also "
            "ratio-of-mediator-probability weights. Stata cmed ipw; R "
            "cmedR::ipwmed, ipwpath, ipwcde and ipwvent."
        ),
        params=_params(
            [_FRAME, _Y, _D01, _MED],
            [
                _COV,
                (
                    "effect",
                    "str",
                    None,
                    "Estimand; default natural, or interventional when "
                    "post_confounders is given",
                    ("natural", "paths", "cde", "interventional"),
                ),
                (
                    "post_confounders",
                    "list[str]",
                    None,
                    "Mediator-outcome confounders affected by the treatment (one "
                    "discrete variable for effect='interventional')",
                ),
                ("m", "float", 0.0, "Mediator value of effect='cde'"),
                (
                    "density",
                    "str",
                    "treatment",
                    "Build the cross-world weight from P(D | C, M), or from the "
                    "mediator model P(M | D, C) (rmpw)",
                    ("treatment", "mediator"),
                ),
                (
                    "mediator_model",
                    "str",
                    None,
                    "Mediator model; default logit for a 0/1 mediator, else linear",
                    ("logit", "ologit", "poisson", "linear"),
                ),
                (
                    "confounder_model",
                    "str",
                    None,
                    "Model of the post-treatment confounder; default logit if "
                    "0/1, else ordered logit",
                    ("logit", "ologit", "poisson"),
                ),
                _INTERACT,
                _DXC,
                (
                    "treat_by_confounders",
                    "bool",
                    False,
                    "Treatment x post-treatment confounder products in the "
                    "mediator model (cmed lxd)",
                ),
                _CENSOR,
                _CENSOR_Q,
                _WEIGHTS,
                _CLUSTER,
                (
                    "inference",
                    "str",
                    "bootstrap",
                    "Percentile bootstrap, or the sandwich of the logits and the "
                    "weighted means (natural and path effects, no censoring)",
                    ("bootstrap", "robust"),
                ),
                _BOOT,
                _ALPHA,
                _SEED,
            ],
        ),
        returns=(
            "CausalResult: .detail has one row per effect; .model_info holds "
            "weight summaries and the model coefficients"
        ),
        example=(
            "sp.mediate_ipw(df, y='y', treat='d', mediators='m', "
            "covariates=['x'], censor=(0.01, 0.99), n_boot=200)"
        ),
        tags=["mediation", "ipw", "rmpw", "cmed", "path-specific"],
        reference="huber2014identifying; hong2015ratio; wodtke2026causal",
        assumptions=_NO_CONFOUNDING
        + ["The treatment (and, where used, mediator) models are right"],
        pre_conditions=["The treatment is 0/1", "Overlap given the mediators too"],
        failure_modes=[_WEIGHT_MODE, _L_MODE],
        alternatives=["mediate_mr", "mediate_linear", "mediate"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Point estimates equal Stata cmed ipw 0.5.1 and R cmedR 0.1.1 to "
            "2e-7, the size of the stopping rules of the logits "
            "(test_mediation_cmed_parity.py).",
            "The sandwich agrees with the bootstrap "
            "(test_mediate_several_mediators.py).",
        ],
    ),
    FunctionSpec(
        name="mediate_mr",
        category="causal",
        description=(
            "Multiply robust causal mediation from the efficient influence "
            "function, with parametric working models or cross-fitted machine "
            "learning (DML): natural effects, path-specific effects through "
            "ordered mediators, and interventional effects with a "
            "treatment-induced confounder; one-step or TMLE. Stata cmed mr and "
            "cmed dml; R causalweight::medDML, cmedR::mrmed and dmlmed, medoutcon."
        ),
        params=_params(
            [_FRAME, _Y, _D01, _MED],
            [
                _COV,
                (
                    "effect",
                    "str",
                    None,
                    "Estimand; default natural, or interventional when "
                    "post_confounders is given",
                    ("natural", "paths", "interventional"),
                ),
                (
                    "post_confounders",
                    "list[str]",
                    None,
                    "One discrete mediator-outcome confounder affected by the "
                    "treatment",
                ),
                (
                    "outcome_learner",
                    "estimator",
                    None,
                    "scikit-learn learner of the outcome, fitted by arm; default "
                    "a regression (see outcome_model)",
                ),
                (
                    "treat_learner",
                    "estimator",
                    None,
                    "scikit-learn classifier of the treatment; default logit",
                ),
                (
                    "confounder_learner",
                    "estimator",
                    None,
                    "scikit-learn classifier of the post-treatment confounder",
                ),
                (
                    "nested_learner",
                    "estimator",
                    None,
                    "scikit-learn regressor of the second regression; default "
                    "outcome_learner",
                ),
                _AUTO_FOLDS,
                _FOLD_IDS,
                _NESTED,
                _WORKING,
                (
                    "density",
                    "str",
                    "treatment",
                    "Score written with P(D | M, C), or with a logit of one 0/1 "
                    "mediator (cmed mr, rmpw)",
                    ("treatment", "mediator"),
                ),
                _INTERACT,
                _DXC,
                _MXC,
                (
                    "estimator",
                    "str",
                    "onestep",
                    "Mean of the scores, or targeted regressions",
                    ("onestep", "tmle"),
                ),
                (
                    "normalize",
                    "bool",
                    False,
                    "Divide each probability weight by its mean",
                ),
                (
                    "propensity_bounds",
                    "tuple[float, float]",
                    None,
                    "Limits of every fitted probability; default (0.01, 0.99) "
                    "with a treat_learner, else none",
                ),
                _CENSOR,
                _CENSOR_Q,
                _WEIGHTS,
                _CLUSTER,
                (
                    "inference",
                    "str",
                    "influence",
                    "Influence function, or bootstrap of the working models",
                    ("influence", "bootstrap"),
                ),
                _BOOT,
                _ALPHA,
                _SEED,
            ],
        ),
        returns=(
            "CausalResult: .detail has one row per effect; .model_info holds the "
            "influence functions, the folds and the smallest probabilities"
        ),
        example=(
            "sp.mediate_mr(df, y='y', treat='d', mediators=['m1', 'm2'], "
            "covariates=['x'], estimator='tmle')"
        ),
        tags=["mediation", "dml", "tmle", "multiply robust", "medoutcon", "cmed"],
        reference="tchetgen2012semiparametric; zhou2022semiparametric; "
        "farbmacher2022causal; diaz2021nonparametric; zheng2012targeted",
        assumptions=_NO_CONFOUNDING,
        pre_conditions=[
            "The treatment is 0/1",
            "Overlap holds given the covariates and the mediators together",
        ],
        failure_modes=[_WEIGHT_MODE, _L_MODE],
        alternatives=["mediate_linear", "mediate_ipw", "mediate_shift", "dml"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Point estimates equal Stata cmed mr 0.5.1 and the book's program "
            "to 2e-7 (test_mediation_cmed_parity.py).",
            "Cross-fitted effects lie within half a standard error of R "
            "causalweight::medDML and medoutcon, which draw their own folds "
            "(test_mediation_dml_parity.py).",
            "Multiple robustness, the efficient score equation and coverage on "
            "a known truth (test_mediate_several_mediators.py).",
        ],
    ),
    FunctionSpec(
        name="mediate_shift",
        category="causal",
        description=(
            "Population intervention mediation: direct and indirect effects of "
            "multiplying every unit's odds of treatment by delta (incremental "
            "propensity score intervention), with no positivity assumption for "
            "the treatment and no cross-world counterfactuals; parametric or "
            "cross-fitted. R medshift."
        ),
        params=_params(
            [
                _FRAME,
                _Y,
                _D01,
                ("mediators", "str | list", "Mediator column(s), taken as one set"),
                ("covariates", "list[str]", "Baseline confounders"),
            ],
            [
                (
                    "delta",
                    "float | list",
                    2.0,
                    "Factor(s) on the odds of treatment; 1 changes nothing",
                ),
                (
                    "outcome_learner",
                    "estimator",
                    None,
                    "scikit-learn learner of the outcome, fitted by arm",
                ),
                (
                    "treat_learner",
                    "estimator",
                    None,
                    "scikit-learn classifier of the treatment; default logit",
                ),
                (
                    "nested_learner",
                    "estimator",
                    None,
                    "Learner of the regression of the predicted contrast on the "
                    "covariates",
                ),
                _AUTO_FOLDS,
                _FOLD_IDS,
                _NESTED,
                _WORKING,
                _INTERACT,
                _MXC,
                (
                    "normalize",
                    "bool",
                    False,
                    "Divide the density ratios by their mean in each fold, as R "
                    "medshift does",
                ),
                _WEIGHTS,
                _CLUSTER,
                _ALPHA,
                _SEED,
            ],
        ),
        returns=(
            "CausalResult: .detail has the direct, indirect and total effect "
            "(shifted minus observed) for every delta"
        ),
        example=(
            "sp.mediate_shift(df, y='y', treat='d', mediators='m', "
            "covariates=['x'], delta=[0.5, 2.0])"
        ),
        tags=["mediation", "stochastic intervention", "ipsi", "medshift"],
        reference="diaz2020causal; kennedy2019nonparametric",
        assumptions=_NO_CONFOUNDING[:1]
        + ["No mediator-outcome confounder is affected by the treatment"],
        pre_conditions=["The treatment is 0/1", "At least one covariate"],
        failure_modes=[
            FailureMode(
                "covariates is empty",
                _REFUSED,
                "Pass the baseline covariates of the trial",
            ),
            FailureMode(
                "delta is not positive",
                _REFUSED,
                "Odds factors are positive; use 0.5 to halve the odds",
            ),
        ],
        alternatives=["mediate_mr", "lmtp", "tmle_shift"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Shifted means equal R medshift 0.1.4 on the same folds to 1e-7, "
            "standard errors to 1e-6 (test_mediation_dml_parity.py).",
            "Known truth and coverage (test_mediate_several_mediators.py).",
        ],
    ),
    FunctionSpec(
        name="dml_sequence",
        category="causal",
        description=(
            "Debiased machine learning for treatment sequences: mean outcomes "
            "and contrasts of whole sequences of discrete treatments over any "
            "number of periods, with confounders that earlier treatment may "
            "have moved; doubly robust and cross-fitted. R "
            "causalweight::dyntreatDML."
        ),
        params=_params(
            [
                ("data", "DataFrame", "Wide data, one row per unit"),
                ("y", "str", "Outcome after the last treatment"),
                ("treats", "list[str]", "Treatment columns in time order"),
                (
                    "covariates",
                    "list[list[str]]",
                    "One list per period: confounders first observed before that "
                    "period's treatment",
                ),
            ],
            [
                (
                    "sequences",
                    "list[tuple]",
                    None,
                    "Sequences to compare, the last is the reference; default "
                    "always against never treated",
                ),
                (
                    "outcome_learner",
                    "estimator",
                    None,
                    "scikit-learn learner of the outcome; default least squares",
                ),
                (
                    "treat_learner",
                    "estimator",
                    None,
                    "scikit-learn classifier of each treatment; default logit",
                ),
                (
                    "nested_learner",
                    "estimator",
                    None,
                    "Learner of the earlier-period regressions; default "
                    "outcome_learner",
                ),
                _AUTO_FOLDS,
                _FOLD_IDS,
                _NESTED,
                ("normalize", "bool", True, "Divide each period's weights by the mean"),
                (
                    "trim",
                    "float",
                    0.01,
                    "Drop units whose probability of following a sequence is below "
                    "this value",
                ),
                _WEIGHTS,
                _CLUSTER,
                _ALPHA,
                _SEED,
            ],
        ),
        returns=(
            "CausalResult: .detail has E[Y] of every sequence and the contrasts "
            "with the reference; .model_info the influence functions, the number "
            "of followers and of trimmed units"
        ),
        example=(
            "sp.dml_sequence(df, y='y', treats=['d1', 'd2'], "
            "covariates=[['x0'], ['x1']])"
        ),
        tags=["dml", "dynamic treatment", "sequence", "longitudinal"],
        reference="bodory2022evaluating",
        assumptions=[
            "Sequential ignorability: each treatment is as good as random given "
            "the covariates and treatments before it",
            "Positivity of every step of the compared sequences",
        ],
        pre_conditions=[
            "Wide data, treatments discrete",
            "Some units follow each compared sequence",
        ],
        failure_modes=[
            FailureMode(
                "No unit, or every unit, continues a sequence in some period",
                _UNIDENTIFIED,
                "Compare sequences that occur in the data",
                "sp.ltmle",
            ),
            FailureMode(
                "Units with a small probability of following a sequence are dropped",
                _CHECK,
                "Report the trimmed share, or set trim=0",
            ),
        ],
        alternatives=["ltmle", "dynamic_dml", "lmtp"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Within a quarter of a standard error of R "
            "causalweight::dyntreatDML 1.1.6 and ltmle 1.3-0, standard errors "
            "within 5% (test_dml_sequence_parity.py); neither is the same "
            "arithmetic.",
            "Double robustness, coverage and the one-period AIPW identity "
            "(test_dml_sequence.py).",
        ],
    ),
]

_REF = "tests/reference_parity/"
#: Test files that back each claim, read by the evidence index.
EVIDENCE: Dict[str, List[str]] = {
    "mediate_linear": [
        _REF + "test_mediation_cmed_parity.py",
        "tests/test_mediate_several_mediators.py",
    ],
    "mediate_ipw": [
        _REF + "test_mediation_cmed_parity.py",
        "tests/test_mediate_several_mediators.py",
    ],
    "mediate_mr": [
        _REF + "test_mediation_cmed_parity.py",
        _REF + "test_mediation_dml_parity.py",
        "tests/test_mediate_several_mediators.py",
    ],
    "mediate_shift": [
        _REF + "test_mediation_dml_parity.py",
        "tests/test_mediate_several_mediators.py",
    ],
    "dml_sequence": [
        _REF + "test_dml_sequence_parity.py",
        "tests/test_dml_sequence.py",
    ],
}
