"""Specs: targeted learning of rules, shifts, densities and survival curves,
and the Super Learner tools (folds, screeners, importance)."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec
from .p25 import (
    _ALPHA,
    _BOUNDS,
    _CHECK,
    _CLUSTER,
    _FEW,
    _FOLD_IDS,
    _FOLDS5,
    _FRAME,
    _LEARN,
    _REF,
    _REFUSED,
    _STATE,
    _WEIGHTS,
    _params,
)

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="optimal_rule",
        category="causal",
        description=(
            "Optimal individualised treatment rule: learns who gains from which "
            "arm (Super Learner of the blip, any number of arms) and estimates "
            "the mean outcome under the rule by cross-validated TMLE, with its "
            "gain over every fixed arm; budget constraint on the treated share, "
            "realistic rules, rules on a subset of the covariates. R "
            "tmle3mopttx and polle."
        ),
        params=_params(
            [
                _FRAME,
                ("y", "str", "Outcome column, continuous or 0/1"),
                ("treat", "str", "Discrete treatment column, two or more levels"),
                ("covariates", "list[str]", "Confounders"),
            ],
            [
                (
                    "rule_covariates",
                    "list[str]",
                    None,
                    "Covariates the rule may use; default all",
                ),
                ("maximize", "bool", True, "False when a smaller outcome is better"),
                (
                    "budget",
                    "float",
                    None,
                    "Largest share of units treated with another arm than reference",
                ),
                (
                    "min_propensity",
                    "float",
                    None,
                    "Realistic rules: only arms with at least this estimated "
                    "probability",
                ),
                (
                    "reference",
                    "level",
                    None,
                    "Arm that gains are measured against; default the smallest level",
                ),
                (
                    "outcome_learner",
                    "str | estimator | list",
                    None,
                    "Outcome regression by arm: " + _LEARN,
                ),
                (
                    "propensity_learner",
                    "str | estimator | list",
                    None,
                    "Treatment model: " + _LEARN,
                ),
                (
                    "blip_learner",
                    "str | estimator | list",
                    None,
                    "Regression of the gains on the rule covariates: " + _LEARN,
                ),
                (
                    "propensity",
                    "float | array",
                    None,
                    "Known treatment probabilities of an experiment",
                ),
                (
                    "estimator",
                    "str",
                    "tmle",
                    "Targeted, or the mean of the doubly robust scores (polle)",
                    ("tmle", "onestep"),
                ),
                (
                    "n_folds",
                    "int",
                    5,
                    "Folds of the evaluation; 1 judges the rule on its own "
                    "training rows",
                ),
                (
                    "inner_folds",
                    "int",
                    3,
                    "Folds for the scores that train the rule; 1 is in sample",
                ),
                _FOLD_IDS,
                _BOUNDS,
                _WEIGHTS,
                _CLUSTER,
                _ALPHA,
                _STATE,
            ],
        ),
        returns=(
            "OptimalRuleResult: .detail has the value of the rule, of every "
            "fixed arm and the differences; .assignment the cross-fitted choice "
            "of every row; .predict(newdata) the rule fitted on all rows"
        ),
        example=(
            "sp.optimal_rule(df, y='y', treat='d', covariates=['x1', 'x2'], "
            "budget=0.3)"
        ),
        tags=["policy learning", "tmle", "individualised rule", "blip", "cv-tmle"],
        reference="luedtke2016super; luedtke2016optimal; vanderlaan2015targeted",
        assumptions=[
            "No unmeasured confounding given the covariates",
            "Every arm the rule may choose has positive probability",
            "For the normal interval of the best rule: few units are indifferent",
        ],
        pre_conditions=["Discrete treatment", "At least 5 rows per arm and fold"],
        failure_modes=[
            FailureMode(
                "The rule uses arms that are rare at some covariate values",
                _CHECK,
                "Set min_propensity for a realistic rule",
            ),
            FailureMode(
                "An arm has fewer than 5 rows in a training fold",
                _FEW,
                "Use fewer folds or merge sparse arms",
            ),
        ],
        alternatives=["policy_tree", "policy_value", "tmle"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Value and standard error of the one-step estimator equal R polle "
            "1.6.7 on the same folds to 2e-9 (test_optimal_rule_parity.py).",
            "TMLE, budgets, realistic rules and three arms against known truths"
            " (test_optimal_rule.py). R tmle3mopttx was not run.",
        ],
    ),
    FunctionSpec(
        name="tmle_shift",
        category="causal",
        description=(
            "Effect of shifting a continuous treatment by a given amount "
            "(stochastic / modified treatment policy), by TMLE or one-step with "
            "an estimated conditional density; a grid of shifts gives the "
            "response curve with simultaneous bands and a line (MSM) through it. "
            "R txshift and tmle3shift."
        ),
        params=_params(
            [
                _FRAME,
                ("y", "str", "Outcome column, continuous or 0/1"),
                ("treat", "str", "Continuous treatment column"),
                ("covariates", "list[str]", "Confounders"),
            ],
            [
                (
                    "shift",
                    "float | list",
                    1.0,
                    "Amount(s) added to the treatment, or factor(s)",
                ),
                (
                    "shift_type",
                    "str",
                    "additive",
                    "Add the shift, or multiply by it",
                    ("additive", "multiplicative"),
                ),
                (
                    "bounds",
                    "tuple",
                    None,
                    "Range the shifted treatment must stay in, None for no limit "
                    "on a side; default the observed range",
                ),
                (
                    "estimator",
                    "str",
                    "tmle",
                    "Targeted, or one-step",
                    ("tmle", "onestep"),
                ),
                (
                    "fluctuation",
                    "str",
                    "weighted",
                    "Density ratio as weight or as covariate of the targeting "
                    "regression",
                    ("weighted", "standard"),
                ),
                (
                    "outcome_learner",
                    "str | estimator | list",
                    None,
                    "Outcome regression: " + _LEARN,
                ),
                (
                    "density_method",
                    "str",
                    "hazard",
                    "Construction of the conditional density, see "
                    "conditional_density",
                    ("hazard", "location_scale"),
                ),
                (
                    "density_learner",
                    "str | estimator | list",
                    None,
                    "Learner behind the density: " + _LEARN,
                ),
                (
                    "scale_learner",
                    "str | estimator | list",
                    None,
                    "Learner of the residual variance (location_scale)",
                ),
                (
                    "n_bins",
                    "int | list",
                    None,
                    "Bins of the hazard density; a list is searched by CV",
                ),
                (
                    "trim",
                    "float",
                    0.999,
                    "Density ratios above this quantile are set to it; 1 keeps all",
                ),
                (
                    "msm_weights",
                    "str",
                    "identity",
                    "Weights of the shifts in the line through the means",
                    ("identity", "variance"),
                ),
                _FOLDS5,
                _FOLD_IDS,
                _WEIGHTS,
                _CLUSTER,
                _ALPHA,
                _STATE,
            ],
        ),
        returns=(
            "CausalResult: .estimate is E[Y(shifted)] - E[Y] at the first shift; "
            ".detail has mean and effect per shift with intervals and bands; "
            ".model_info['msm'] the line when there are several shifts"
        ),
        example=(
            "sp.tmle_shift(df, y='y', treat='dose', covariates=['x1', 'x2'], "
            "shift=[-0.5, 0.5, 1.0])"
        ),
        tags=["tmle", "continuous treatment", "stochastic intervention", "txshift"],
        reference="diaz2012population; hejazi2020txshift",
        assumptions=[
            "No unmeasured confounding given the covariates",
            "Units with the same covariates received the shifted treatment too",
        ],
        pre_conditions=["Continuous treatment (10 distinct values or more)"],
        failure_modes=[
            FailureMode(
                "Density ratios above 50",
                _CHECK,
                "Use a smaller shift, bounds, or a lower trim",
                "sp.lmtp",
            ),
            FailureMode(
                "More than 5% of the shifted treatments outside the observed range",
                _CHECK,
                "Use a smaller shift, or the default bounds",
                "sp.tmle_shift",
            ),
            FailureMode(
                "The treatment is discrete",
                _REFUSED,
                "Use sp.tmle(estimand='TSM')",
                "sp.tmle",
            ),
        ],
        alternatives=["lmtp", "dose_response", "mediate_shift"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Equal to R txshift 0.4.0 to 1e-8, estimate and standard error, "
            "when both use the same density and outcome regression "
            "(test_tmle_shift_parity.py).",
            "Known truth, double robustness and agreement with sp.lmtp with the"
            " estimated density (test_tmle_shift.py).",
        ],
    ),
    FunctionSpec(
        name="conditional_density",
        category="causal",
        description=(
            "Conditional density of a continuous variable from any regression "
            "learner, by pooled hazards over bins or by a location-scale model "
            "with kernel residuals: the generalised propensity score of a "
            "continuous treatment. R haldensify and the density learners of sl3."
        ),
        params=_params(
            [
                _FRAME,
                ("y", "str", "The continuous variable"),
                ("covariates", "list[str]", "Conditioning variables"),
            ],
            [
                (
                    "method",
                    "str",
                    "hazard",
                    "Bin-wise hazards, or mean (and variance) model with a kernel "
                    "density of the residuals",
                    ("hazard", "location_scale"),
                ),
                (
                    "learner",
                    "str | estimator | list",
                    None,
                    "Learner of the hazards or of the mean: " + _LEARN,
                ),
                (
                    "scale_learner",
                    "str | estimator | list",
                    None,
                    "Learner of the residual variance (location_scale); default "
                    "constant",
                ),
                (
                    "n_bins",
                    "int | list",
                    None,
                    "Number of bins; a list is searched by cross-validated "
                    "likelihood; default 5, 10, 15 or 25",
                ),
                (
                    "bins",
                    "str",
                    "equal_mass",
                    "Bin limits at quantiles or evenly spaced",
                    ("equal_mass", "equal_range"),
                ),
                (
                    "smooth",
                    "bool",
                    True,
                    "Interpolate the distribution function between bin limits; "
                    "False gives a histogram",
                ),
                ("n_folds", "int", 5, "Folds for the choice of n_bins"),
                _WEIGHTS,
                _STATE,
            ],
        ),
        returns=(
            "ConditionalDensity: .predict(newdata, at=None) evaluates the "
            "density; .n_bins and .cv_table report the search"
        ),
        example=(
            "sp.conditional_density(df, y='dose', covariates=['x1', 'x2'])"
            ".predict(df)"
        ),
        tags=["density", "generalised propensity score", "haldensify"],
        reference="diaz2011super; hejazi2022haldensify",
        assumptions=["The variable is continuous given the covariates"],
        pre_conditions=["30 complete rows or more", "10 distinct values or more"],
        failure_modes=[
            FailureMode(
                "The variable has few distinct values",
                _REFUSED,
                "Model its levels instead",
                "sp.mlogit",
            ),
            FailureMode(
                "The mean learner fits without error (location_scale)",
                _REFUSED,
                "Use method='hazard' or a less flexible learner",
            ),
        ],
        alternatives=["kdensity", "tmle_shift", "dose_response"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Pooled hazards equal R glm on the long table to 1e-9; the "
            "location-scale density equals sl3 1.4.5 to 1e-4, which "
            "interpolates its kernel density (test_tmle_shift_parity.py).",
            "Integrates to one and approaches the true density (test_tmle_shift.py).",
        ],
    ),
    FunctionSpec(
        name="survival_tmle",
        category="causal",
        description=(
            "Treatment-specific survival curves by targeted maximum likelihood "
            "with a treatment at time zero: covariate-adjusted survival, "
            "cumulative incidence with competing events, and restricted mean "
            "survival time, with confounded treatment and covariate-dependent "
            "censoring. R survtmle, MOSS and tmle3 tmle_survival."
        ),
        params=_params(
            [
                _FRAME,
                ("duration", "str", "Time to the event or to censoring, positive"),
                ("event", "str", "0 censored, 1 event; 1, 2, ... competing events"),
                ("treat", "str", "Treatment at time zero, 2 to 10 levels"),
                (
                    "covariates",
                    "list[str]",
                    "Baseline covariates; an empty list gives Kaplan-Meier",
                ),
            ],
            [
                ("times", "list[float]", None, "Times to report; default all periods"),
                (
                    "time_grid",
                    "list[float]",
                    None,
                    "Upper limits of the periods; default whole numbers, or 20 "
                    "periods with equal numbers of events",
                ),
                (
                    "cause",
                    "int",
                    None,
                    "Event type of the headline effect with competing events",
                ),
                (
                    "reference",
                    "level",
                    None,
                    "Arm the others are compared with; default the smallest level",
                ),
                (
                    "estimator",
                    "str",
                    "tmle",
                    "Targeted hazards, or plug-in plus mean influence function",
                    ("tmle", "onestep"),
                ),
                (
                    "outcome_learner",
                    "str | estimator | list",
                    None,
                    "Event hazards by arm: " + _LEARN,
                ),
                (
                    "propensity_learner",
                    "str | estimator | list",
                    None,
                    "Treatment model: " + _LEARN,
                ),
                (
                    "censoring_learner",
                    "str | estimator | list",
                    None,
                    "Censoring hazards by arm: " + _LEARN,
                ),
                _BOUNDS,
                (
                    "censoring_bound",
                    "float",
                    0.01,
                    "Smallest probability of remaining uncensored",
                ),
                _FOLDS5,
                _FOLD_IDS,
                _WEIGHTS,
                _CLUSTER,
                ("max_iter", "int", 100, "Most targeting steps per curve point"),
                _ALPHA,
                _STATE,
                (
                    "fluctuation",
                    "str",
                    "hazard",
                    "Submodel of the targeting step with several event types; "
                    "'conditional' is that of R survtmle",
                    ("hazard", "conditional"),
                ),
            ],
        ),
        returns=(
            "CausalResult: .estimate is the survival (or incidence) difference "
            "at the last time; .detail a long table of survival, cuminc, rmst "
            "and their differences by arm and time"
        ),
        example=(
            "sp.survival_tmle(df, duration='time', event='status', treat='d', "
            "covariates=['x1', 'x2'], times=[12, 24])"
        ),
        tags=["tmle", "survival", "competing risks", "rmst", "survtmle"],
        reference="moore2009increasing; benkeser2018improved",
        assumptions=[
            "No unmeasured confounding of the treatment given the covariates",
            "Censoring is independent of the event time given treatment and "
            "covariates",
            "Every unit could receive every arm and remain uncensored",
        ],
        pre_conditions=["One row per unit", "At least 5 events in each arm"],
        failure_modes=[
            FailureMode(
                "The targeting step does not converge at some times",
                _CHECK,
                "Raise max_iter or censoring_bound, or use estimator='onestep'",
            ),
            FailureMode(
                "An arm has fewer than 5 events",
                _FEW,
                "Widen time_grid or merge arms",
                "sp.kaplan_meier",
            ),
        ],
        alternatives=["ltmle_survival", "kaplan_meier", "cox"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "One event type: equal to R survtmle 1.1.3.9000 to 5e-7, standard "
            "errors to 1e-6 after its divisor n "
            "(test_survival_tmle_parity.py).",
            "Two event types: within a tenth of a standard error of survtmle, "
            "which stops its fluctuations elsewhere.",
            "Kaplan-Meier with Greenwood errors without covariates, known truth"
            " under confounding and dependent censoring "
            "(test_survival_tmle.py).",
        ],
    ),
    FunctionSpec(
        name="cv_folds",
        category="causal",
        description=(
            "Cross-validation folds for rows, clusters and time series: V-fold "
            "(stratified, clustered), leave-one-out, Monte Carlo, bootstrap, "
            "rolling origin and rolling window, also pooled over a panel and "
            "crossed with folds of units. Works as scikit-learn cv= and as "
            "fold_indices of sp.super_learner. R origami."
        ),
        params=_params(
            [],
            [
                ("n", "int", None, "Number of rows; optional when a column is given"),
                (
                    "scheme",
                    "str",
                    "kfold",
                    "How rows are split",
                    (
                        "kfold",
                        "loo",
                        "montecarlo",
                        "bootstrap",
                        "resubstitution",
                        "rolling_origin",
                        "rolling_window",
                    ),
                ),
                (
                    "n_folds",
                    "int",
                    None,
                    "Folds; default 5 (kfold) or 100 (montecarlo, bootstrap). With "
                    "id in a rolling scheme: folds of units",
                ),
                ("id", "array", None, "Unit of every row (rolling schemes)"),
                ("time", "array", None, "Period of every row (rolling schemes)"),
                ("cluster", "array", None, "Clusters that are never split"),
                ("strata", "array", None, "Values balanced over the folds (kfold)"),
                (
                    "validation_share",
                    "float",
                    0.2,
                    "Share of rows in a Monte Carlo validation set",
                ),
                (
                    "first_window",
                    "int",
                    None,
                    "Training periods of the first rolling-origin fold",
                ),
                (
                    "window_size",
                    "int",
                    None,
                    "Training periods of every rolling-window fold",
                ),
                ("validation_size", "int", 1, "Validation periods of a rolling fold"),
                ("gap", "int", 0, "Periods skipped between training and validation"),
                ("batch", "int", 1, "Periods the origin moves from fold to fold"),
                ("random_state", "int", 42, "Seed of the random schemes"),
            ],
        ),
        returns=(
            "CVFolds: a sequence of (training rows, validation rows) with "
            ".fold_indices, .split, .get_n_splits and .to_frame"
        ),
        example=(
            "sp.cv_folds(120, scheme='rolling_origin', first_window=60, "
            "validation_size=12, batch=12)"
        ),
        tags=["cross-validation", "folds", "time series", "origami"],
        reference="coyle2018origami",
        assumptions=[
            "Units (or clusters) are exchangeable outside the rolling schemes"
        ],
        pre_conditions=["id and time have one value per row"],
        failure_modes=[
            FailureMode(
                "fold_indices asked of a scheme that does not split the sample",
                _REFUSED,
                "Iterate over the pairs, or use scheme='kfold'",
            ),
            FailureMode(
                "The first window does not fit in the sample",
                _FEW,
                "Shorten the training window or validation_size",
            ),
        ],
        alternatives=["kfold_split", "super_learner"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            "Leave-one-out, resubstitution and rolling folds identical to R "
            "origami 1.0.8; random schemes checked by their defining properties"
            " (test_cv_folds.py).",
        ],
    ),
    FunctionSpec(
        name="sl_screener",
        category="causal",
        description=(
            "Covariate screener for a Super Learner library: a pipeline step "
            "that keeps columns by correlation p-value, correlation rank, "
            "coefficients of a lasso or importance in a forest, refitted in "
            "every training fold. R SuperLearner screen.* and sl3 "
            "Lrnr_screener_*."
        ),
        params=_params(
            [],
            [
                (
                    "method",
                    "str",
                    "correlation_pvalue",
                    "Screening rule",
                    ("correlation_pvalue", "correlation_rank", "coefs", "importance"),
                ),
                (
                    "threshold",
                    "float",
                    None,
                    "Largest p-value (default 0.1) or smallest |coefficient| "
                    "(default 0.001) that is kept",
                ),
                (
                    "n_keep",
                    "int",
                    None,
                    "Columns kept by the ranking methods (default 2); the most the "
                    "others keep",
                ),
                ("min_keep", "int", 2, "Fewest columns the threshold methods keep"),
                (
                    "learner",
                    "estimator",
                    None,
                    "Learner behind 'coefs' (default lasso) and 'importance' "
                    "(default random forest)",
                ),
                ("always", "list[int]", None, "Column positions that are always kept"),
            ],
        ),
        returns=(
            "LearnerScreener: a scikit-learn transformer with .selected_ and "
            ".scores_ after fitting"
        ),
        example="sp.sl_screener('correlation_rank', n_keep=10)",
        tags=["super learner", "screening", "pipeline", "variable selection"],
        reference="vanderlaan2007super",
        assumptions=["Screened-out covariates add little to the prediction"],
        pre_conditions=["Used inside a pipeline, so that it sees training rows only"],
        failure_modes=[
            FailureMode(
                "threshold given to a ranking method",
                _REFUSED,
                "Set n_keep",
            ),
            FailureMode(
                "The learner has neither coef_ nor feature_importances_",
                _REFUSED,
                "Use a lasso, a linear model or a tree ensemble",
            ),
        ],
        alternatives=["super_learner", "sl_importance"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "Correlation screeners select the columns of R SuperLearner 2.0.40;"
            " an ensemble with a screener has the weights and risks of sl3 1.4.5 "
            "to 1e-10 (test_sl_tools_parity.py).",
            "Coefficient and importance screeners recover a known signal "
            "(test_sl_tools.py).",
        ],
    ),
    FunctionSpec(
        name="sl_importance",
        category="causal",
        description=(
            "Variable importance of a Super Learner: the rise of its "
            "cross-validated risk when a covariate (or a group) is permuted, or "
            "when the ensemble is refitted without it; as a difference or a "
            "ratio. R sl3::importance."
        ),
        params=_params(
            [
                ("learner", "SuperLearner", "The ensemble; it is fitted again"),
                ("X", "DataFrame | array", "Covariates"),
                ("y", "array", "Outcome"),
            ],
            [
                (
                    "by",
                    "str",
                    "permute",
                    "Shuffle the covariate, or refit without it",
                    ("permute", "remove"),
                ),
                (
                    "metric",
                    "str",
                    "difference",
                    "Compare the risks by difference or ratio",
                    ("difference", "ratio"),
                ),
                (
                    "loss",
                    "str | callable",
                    "squared",
                    "Squared error, negative log-likelihood, or a function of "
                    "(y, prediction)",
                    ("squared", "log"),
                ),
                ("groups", "dict", None, "Named sets of columns handled together"),
                ("n_repeats", "int", 5, "Permutations averaged per covariate"),
                ("sample_weight", "array", None, "Observation weights"),
                ("random_state", "int", 42, "Seed of the permutations"),
            ],
        ),
        returns=(
            "DataFrame: feature, importance and risk, largest importance first; "
            ".attrs['risk'] is the risk of the full ensemble"
        ),
        example=(
            "sp.sl_importance(sp.SuperLearner(n_folds=3), df[['x1', 'x2']], "
            "df['y'], by='remove')"
        ),
        tags=["super learner", "variable importance", "permutation"],
        reference="vanderlaan2007super",
        assumptions=["Importance describes prediction, not a causal effect"],
        pre_conditions=["learner is a SuperLearner; wrap a single learner in one"],
        failure_modes=[
            FailureMode(
                "by='remove' with a group that holds every covariate",
                _REFUSED,
                "Use smaller groups or by='permute'",
            ),
            FailureMode(
                "learner is a scikit-learn estimator",
                _REFUSED,
                "Wrap it as sp.SuperLearner(library=[learner])",
            ),
        ],
        alternatives=["super_learner", "sl_screener"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Removal importance equals R sl3 1.4.5 to 1e-10 on the same folds "
            "(test_sl_tools_parity.py).",
            "Permutation importance has its closed form in a linear model "
            "(test_sl_tools.py).",
        ],
    ),
]

#: Test files that back each claim, read by the evidence index.
EVIDENCE: Dict[str, List[str]] = {
    "optimal_rule": [
        _REF + "test_optimal_rule_parity.py",
        "tests/test_optimal_rule.py",
    ],
    "tmle_shift": [_REF + "test_tmle_shift_parity.py", "tests/test_tmle_shift.py"],
    "conditional_density": [
        _REF + "test_tmle_shift_parity.py",
        "tests/test_tmle_shift.py",
    ],
    "survival_tmle": [
        _REF + "test_survival_tmle_parity.py",
        "tests/test_survival_tmle.py",
    ],
    "cv_folds": ["tests/test_cv_folds.py"],
    "sl_screener": [_REF + "test_sl_tools_parity.py", "tests/test_sl_tools.py"],
    "sl_importance": [_REF + "test_sl_tools_parity.py", "tests/test_sl_tools.py"],
}
