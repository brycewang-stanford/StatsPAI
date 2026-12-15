"""Specs of the marginal-effects toolkit: datagrid, inferences, profile_ci."""

from __future__ import annotations

from ..registry import FailureMode, FunctionSpec, ParamSpec

_SUMMARIES = "mean, median, mode, min, max, range, unique, fivenum, threenum"


def _summary(name: str, what: str) -> ParamSpec:
    return ParamSpec(
        name,
        "str | callable",
        False,
        None,
        f"Summary for {what} that at does not name: one of {_SUMMARIES}, or a "
        "function of the column",
    )


SPECS = [
    FunctionSpec(
        name="datagrid",
        category="postestimation",
        description=(
            "Grid of regressor values for newdata= of sp.predictions / "
            "comparisons / slopes (R marginaleffects::datagrid, Stata margins, "
            "at()): every combination of the values given by keyword, "
            "sp.datagrid(model=fit, age=[30, 40], female=[0, 1]), with the "
            "other variables at their mean or mode, at every level "
            "('balanced') or at their observed values ('counterfactual')."
        ),
        params=[
            ParamSpec(
                "model",
                "result",
                False,
                None,
                "Fitted model whose variables and estimation sample are used",
            ),
            ParamSpec(
                "newdata",
                "DataFrame",
                False,
                None,
                "Rows to summarise instead of the sample of model; pass one of "
                "the two",
            ),
            ParamSpec(
                "by",
                "str | list[str]",
                False,
                None,
                "Compute the typical values within each group of these columns",
            ),
            ParamSpec(
                "grid_type",
                "str",
                False,
                "mean_or_mode",
                "What the variables without given values get: mean or mode; every "
                "level of the discrete ones (balanced); their observed values, "
                "the data repeated per combination (counterfactual); or bind the "
                "given vectors side by side (dataframe)",
                ["mean_or_mode", "balanced", "counterfactual", "dataframe"],
            ),
            ParamSpec(
                "response",
                "bool",
                False,
                False,
                "With model=, include the outcome column",
            ),
            _summary("FUN", "every variable"),
            _summary("FUN_character", "string variables"),
            _summary("FUN_factor", "categorical variables"),
            _summary("FUN_logical", "boolean variables"),
            _summary("FUN_numeric", "numeric variables"),
            _summary("FUN_integer", "whole-numbered variables"),
            _summary("FUN_binary", "0/1 variables"),
            _summary("FUN_other", "variables of any other type"),
        ],
        returns="DataFrame",
        example='sp.predictions(fit, newdata=sp.datagrid(model=fit, g=["a", "b"]))',
        tags=["postestimation", "marginaleffects", "counterfactual", "r"],
        reference="arelbundock2024marginaleffects",
        assumptions=[
            "The profile in the grid is one the model can speak to: a mean of "
            "several regressors can be a combination no observation is near",
        ],
        pre_conditions=[
            "The DataFrame the model was fitted on still exists, or newdata= is "
            "given",
        ],
        failure_modes=[
            FailureMode(
                symptom="A keyword is not a variable of the model",
                exception="MethodIncompatibility",
                remedy="Use the column names of the data, not the names of "
                "coefficients such as C(g)[T.b].",
                alternative="",
            ),
            FailureMode(
                symptom="The data the model was fitted on cannot be reached",
                exception="MethodIncompatibility",
                remedy="Pass newdata=<the estimation data> instead of model=.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "An average effect in the population is wanted: average over the "
            "sample (sp.avg_comparisons), an effect at the mean differs from "
            "the mean effect in a non-linear model",
        ],
        alternatives=["predictions", "margins_at", "avg_predictions"],
        validation_status="validated",
        validation_notes=[
            "Grids equal R marginaleffects 0.32.0 datagrid() for every "
            "grid_type, by= and the FUN arguments on committed data "
            "(tests/reference_parity/test_me_toolkit_parity.py).",
        ],
    ),
    FunctionSpec(
        name="inferences",
        category="postestimation",
        description=(
            "Bootstrap, simulation (Krinsky-Robb) or conformal inference for a "
            "table of predictions, comparisons, slopes or hypotheses (R "
            "marginaleffects::inferences; Stata bootstrap: margins). Gives "
            "standard errors to the marginal effects of a machine-learning "
            "model, percentile / BCa intervals to any of them, and prediction "
            "intervals or class sets with guaranteed coverage."
        ),
        params=[
            ParamSpec(
                "x",
                "DataFrame",
                True,
                None,
                "Table from sp.predictions / comparisons / slopes / hypotheses",
            ),
            ParamSpec(
                "method",
                "str",
                True,
                None,
                "Resample and refit; draw the coefficients from their normal "
                "distribution without refitting; or conformal prediction with a "
                "calibration set or with cross-validation folds",
                ["bootstrap", "simulation", "conformal_split", "conformal_cv+"],
            ),
            ParamSpec("R", "int", False, 1000, "Number of resamples or draws"),
            ParamSpec(
                "conf_type",
                "str",
                False,
                None,
                "Interval from the draws: quantiles (default), normal, reflected "
                "quantiles, or bias-corrected accelerated; the last two need the "
                "bootstrap",
                ["perc", "norm", "basic", "bca"],
            ),
            ParamSpec(
                "conf_level",
                "float",
                False,
                None,
                "Confidence level or target coverage; default that of the table",
            ),
            ParamSpec(
                "seed", "int", False, None, "Seed of the draws, resamples or folds"
            ),
            ParamSpec(
                "cluster",
                "str",
                False,
                None,
                "Column whose groups are resampled whole; default the cluster "
                "variable of the fit",
            ),
            ParamSpec(
                "estimator",
                "callable",
                False,
                None,
                "Function of a DataFrame returning the fitted model, when it "
                "cannot be refitted from its recorded call",
            ),
            ParamSpec(
                "data_train",
                "DataFrame",
                False,
                None,
                "Rows the model was fitted on; needed for a machine-learning model",
            ),
            ParamSpec(
                "data_calib",
                "DataFrame",
                False,
                None,
                "Calibration rows with the outcome, not used in the fit "
                "(conformal_split)",
            ),
            ParamSpec(
                "y",
                "str",
                False,
                None,
                "Outcome column; needed for a machine-learning model",
            ),
            ParamSpec(
                "conformal_score",
                "str",
                False,
                None,
                "Absolute residual (intervals) or one minus the probability of "
                "the observed class (sets); default by the type of the outcome",
                ["residual_abs", "softmax"],
            ),
            ParamSpec("folds", "int", False, 10, "Folds of conformal_cv+"),
        ],
        returns="DataFrame",
        example='sp.inferences(sp.avg_comparisons(fit, "treat"), "bootstrap", '
        "R=1000, seed=1)",
        tags=[
            "postestimation",
            "marginaleffects",
            "bootstrap",
            "simulation",
            "conformal",
            "machine learning",
            "r",
        ],
        reference="krinsky1986approximating; davison1997bootstrap; "
        "lei2018distribution; barber2021predictive",
        assumptions=[
            "Bootstrap: rows (or clusters) are independent draws and the estimator "
            "is smooth enough for its bootstrap distribution to converge",
            "Simulation: the coefficients are approximately normal with the "
            "reported covariance",
            "Conformal: calibration rows are exchangeable with the new rows",
        ],
        pre_conditions=[
            "The table comes directly from one of the marginal-effects functions "
            "(a subset of its rows is fine, a re-built DataFrame is not)",
            "For a machine-learning model: data_train= and y=",
        ],
        failure_modes=[
            FailureMode(
                symptom="The call that fitted the model was not recorded",
                exception="MethodIncompatibility",
                remedy="Pass estimator=lambda d: sp.logit('y ~ x', data=d).",
                alternative="",
            ),
            FailureMode(
                symptom="Some resamples cannot be fitted (a rare level or class "
                "is missing from them)",
                exception="UserWarning",
                remedy="Read .attrs['failed']; merge rare levels, resample "
                "clusters, or use method='simulation'.",
                alternative="",
            ),
            FailureMode(
                symptom="Simulation after a multinomial or ordered model",
                exception="MethodIncompatibility",
                remedy="Use method='bootstrap'.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "The treatment effect itself comes from a flexible learner: the "
            "bootstrap of a regularised model does not remove its bias; use "
            "sp.dml",
            "Few clusters: the cluster bootstrap inherits the problem; see "
            "sp.wild_cluster_boot",
        ],
        alternatives=["bootstrap", "hypotheses", "conformal_regression", "dml"],
        typical_n_min=50,
        cost_profile=(
            "bootstrap refits the model R times (about 20 ms per logit on a few "
            "hundred rows); simulation evaluates the table R times; conformal_cv+ "
            "fits folds models."
        ),
        validation_status="validated",
        validation_notes=[
            "The four intervals equal R boot::boot.ci on the same draws; the "
            "simulation and the bootstrap reach the closed-form standard error "
            "of linear cases within Monte Carlo error.",
            "Split intervals equal R marginaleffects 0.32.0 and CV+ intervals and "
            "jackknife+ equal MAPIE 1.6.0 "
            "(tests/reference_parity/test_inferences_parity.py).",
        ],
    ),
    FunctionSpec(
        name="profile_ci",
        category="postestimation",
        description=(
            "Profile-likelihood confidence intervals for the coefficients of a "
            "logit, probit, cloglog, Poisson, negative binomial or GLM fit (R "
            "confint(glm)): the values a likelihood-ratio test does "
            "not reject. Better than the Wald interval in small samples, with "
            "rare outcomes and near separation."
        ),
        params=[
            ParamSpec(
                "result",
                "result",
                True,
                None,
                "Fit of sp.logit / probit / cloglog / poisson / nbreg / glm with "
                "model-based standard errors",
            ),
            ParamSpec(
                "parm",
                "str | list[str]",
                False,
                None,
                "Coefficients to profile; default all",
            ),
            ParamSpec(
                "alpha",
                "float",
                False,
                None,
                "One minus the confidence level; default the level of the fit",
            ),
        ],
        returns="DataFrame",
        example='sp.profile_ci(sp.logit("y ~ x", data=df), "x")',
        tags=["postestimation", "inference", "likelihood", "logit", "glm", "r"],
        reference="venables2002modern",
        assumptions=[
            "The likelihood is that of the data: independent observations and a "
            "correct distribution, not only a correct mean",
        ],
        pre_conditions=["The fit has the model-based variance (no robust= / cluster=)"],
        failure_modes=[
            FailureMode(
                symptom="The fit has robust or clustered standard errors",
                exception="MethodIncompatibility",
                remedy="A likelihood interval has no robust version: use "
                "result.conf_int(), or refit with the model-based variance.",
                alternative="sp.inferences",
            ),
            FailureMode(
                symptom="One end is infinite",
                exception="",
                remedy="The likelihood never falls below the cut-off on that side "
                "(separation): report the finite end as a one-sided bound.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "Sampling weights, clusters or misspecified variance: the likelihood "
            "ratio is then not chi-squared",
        ],
        alternatives=["inferences", "lincom", "test"],
        typical_n_min=10,
        cost_profile=(
            "About ten constrained fits per end: milliseconds on a few hundred "
            "rows, 4 s for a 9-coefficient logit on 100,000 rows (21 s nbreg)."
        ),
        validation_status="validated",
        validation_notes=[
            "Ends equal the roots of the deviance difference over full R 4.5.2 "
            "glm() refits to 1e-7 for 15 family / link / weight / offset cases, "
            "and confint(glm) to its spline error of 4e-4 "
            "(tests/reference_parity/test_profile_ci_parity.py).",
        ],
    ),
]

EVIDENCE = {
    "datagrid": ["tests/reference_parity/test_me_toolkit_parity.py"],
    "inferences": ["tests/reference_parity/test_inferences_parity.py"],
    "profile_ci": ["tests/reference_parity/test_profile_ci_parity.py"],
}
