"""Specs: penalised regression and the honest causal tree."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="lasso_linear",
        category="regression",
        description=(
            "Lasso for a linear model with the conventions of Stata's lasso "
            "linear: plug-in penalty (heteroskedastic or homoskedastic "
            "loadings), smallest BIC, or any penalty of Stata's grid as "
            "lassoselect does, with unpenalised regressors. Stata lasso linear, "
            "selection(plugin | bic | none), lassoselect, lassocoef."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame",
                True,
                None,
                "Rows with a missing value in the columns used are dropped.",
            ),
            ParamSpec("y", "str", True, None, "Outcome."),
            ParamSpec(
                "x", "list", True, None, "Penalised regressors, in their own units."
            ),
            ParamSpec(
                "unpenalized",
                "list",
                False,
                None,
                "Regressors always in the model (Stata: the list in parentheses).",
            ),
            ParamSpec(
                "selection",
                "str",
                False,
                "plugin",
                (
                    "'plugin' takes the penalty from a formula and iterates its "
                    "loadings; 'bic' searches the grid; 'none' fits the grid and "
                    "leaves the choice to fit.select(lambda_=...), reporting the "
                    "last penalty meanwhile. Cross-validation is in sp.glmnet."
                ),
                ["plugin", "bic", "none"],
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                "robust",
                (
                    "Errors assumed by the plug-in formula: 'robust' is Stata's "
                    "selection(plugin, heteroskedastic) (its default), 'iid' is "
                    "selection(plugin, homoskedastic). Cluster loadings are not "
                    "available here; sp.rlasso has them."
                ),
                ["robust", "iid"],
            ),
            ParamSpec(
                "lambda_",
                "float or list",
                False,
                None,
                (
                    "Penalties to fit instead of the grid. A single value is fitted "
                    "exactly and selected."
                ),
            ),
            ParamSpec("n_lambda", "int", False, 100, "Length of the grid."),
            ParamSpec(
                "lambda_min_ratio",
                "float",
                False,
                None,
                (
                    "Smallest over largest penalty of the grid: 1e-4 with more rows "
                    "than regressors, else 1e-2."
                ),
            ),
            ParamSpec(
                "stop",
                "float",
                False,
                1e-05,
                (
                    "The grid ends early once the deviance ratio rises by less than "
                    "this, relative to its level (Stata's stop()); 0 fits the whole "
                    "grid."
                ),
            ),
            ParamSpec(
                "tol",
                "float",
                False,
                1e-18,
                (
                    "Convergence threshold of coordinate descent: the largest "
                    "squared change of a standardised coefficient over the variance "
                    "of the outcome."
                ),
            ),
        ],
        returns="LassoLinearResult",
        example=('sp.lasso_linear(df, "y", ["x1", "x2", "x3"], ' 'selection="plugin")'),
        tags=["lasso", "penalized", "variable selection", "plugin", "stata", "bic"],
        reference="belloni2012sparse",
        assumptions=[
            (
                "Approximate sparsity: a small number of regressors captures "
                "most of the signal"
            )
        ],
        pre_conditions=["Numeric regressors; complete rows are used"],
        failure_modes=[
            FailureMode(
                symptom="The selected set alternates between two sets",
                exception="statspai.ConvergenceWarning",
                remedy="Use selection='bic' or fix lambda_.",
                alternative="sp.rlasso",
            ),
            FailureMode(
                symptom="A listed regressor holds text",
                exception="statspai.MethodIncompatibility",
                remedy="Encode it with pd.get_dummies first.",
                alternative="",
            ),
            FailureMode(
                symptom=("selection, vce or a penalty outside the allowed " "values"),
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "selection is 'plugin', 'bic' or 'none'; penalties " "are positive."
                ),
                alternative="",
            ),
        ],
        alternatives=["rlasso", "glmnet", "gamma_lasso", "lasso_select"],
        typical_n_min=50,
        not_recommended_when=[
            (
                "You need standard errors for a coefficient: use "
                "sp.rlasso_effect or sp.dml"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_stata_lasso_parity.py: 13 lassos of "
                "a Stata 18 run, plug-in penalties to 1e-15 and coefficients to "
                "1e-6"
            )
        ],
    ),
    FunctionSpec(
        name="gamma_lasso",
        category="regression",
        description=(
            "Gamma lasso: a regularisation path whose penalty weights fall with "
            "the size of the coefficient, for Gaussian, binomial and Poisson "
            "outcomes, with AICc, AIC, BIC or cross-validation to choose the "
            "penalty. Accepts a DataFrame or a scipy sparse matrix. R "
            "gamlr::gamlr, gamlr::cv.gamlr."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame",
                True,
                None,
                (
                    "With a DataFrame, rows with a missing value are dropped and "
                    "sparse columns are kept sparse. With a matrix (one column per "
                    "predictor) pass the outcome as a vector."
                ),
            ),
            ParamSpec(
                "y",
                "any",
                True,
                None,
                (
                    "Outcome: a column name with a DataFrame, a vector with a "
                    "matrix. For family='binomial' values in [0, 1], for 'poisson' "
                    "non-negative counts."
                ),
            ),
            ParamSpec(
                "x",
                "list",
                False,
                None,
                (
                    "Predictors. Required with a DataFrame; with a matrix the names "
                    "of its columns (default x0, x1, ...)."
                ),
            ),
            ParamSpec(
                "gamma",
                "float",
                False,
                0.0,
                "Concavity of the penalty. 0 is the lasso; 1 to 10 are common.",
            ),
            ParamSpec(
                "family",
                "str",
                False,
                "gaussian",
                "Distribution of the outcome",
                ["gaussian", "binomial", "poisson"],
            ),
            ParamSpec(
                "select",
                "str",
                False,
                "aicc",
                (
                    "Rule for the reported penalty: the corrected AIC, AIC, BIC, the "
                    "smallest cross-validated deviance, or the largest penalty "
                    "within one standard error of it. The last two run n_folds-fold "
                    "cross-validation."
                ),
                ["aicc", "aic", "bic", "min", "1se"],
            ),
            ParamSpec(
                "lambda_",
                "float or list",
                False,
                None,
                (
                    "Penalties to fit instead of the default path. With gamma > 0 "
                    "the fit at a penalty depends on the penalties before it."
                ),
            ),
            ParamSpec("n_lambda", "int", False, 100, "Penalties on the path"),
            ParamSpec(
                "lambda_min_ratio",
                "float",
                False,
                0.01,
                "Last over first penalty of the default path.",
            ),
            ParamSpec(
                "free", "list", False, None, "Predictors that are not penalised."
            ),
            ParamSpec(
                "penalty_factor",
                "list",
                False,
                None,
                (
                    "Multiplier of the penalty of each predictor (gamlr varweight), "
                    "used as given."
                ),
            ),
            ParamSpec(
                "standardize",
                "bool",
                False,
                True,
                (
                    "Multiply the penalty of each predictor by its standard "
                    "deviation (divisor n)."
                ),
            ),
            ParamSpec(
                "offset",
                "float, str or list",
                False,
                None,
                "Known term of the linear index (a column or a vector).",
            ),
            ParamSpec(
                "n_folds", "int", False, 5, "Folds when select is 'min' or '1se'"
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                "Fold of each row. Without it folds are drawn with seed.",
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
            ParamSpec(
                "tol",
                "float",
                False,
                1e-10,
                (
                    "Convergence threshold, on the change of the linear index in "
                    "standard deviations. gamlr stops at 1e-7 of the null deviance."
                ),
            ),
            ParamSpec("max_iter", "int", False, 100000, "Largest number of iterations"),
        ],
        returns="GammaLassoResult",
        example=(
            'sp.gamma_lasso(df, "y", ["x1", "x2", "x3"], gamma=1, ' 'select="aicc")'
        ),
        tags=["lasso", "penalized", "concave penalty", "aicc", "sparse", "gamlr"],
        reference="taddy2017onestep",
        assumptions=["Approximate sparsity"],
        pre_conditions=[
            "Numeric predictors; a 0/1 outcome for binomial, counts for " "poisson"
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "The outcome does not vary, in the sample or in a " "training fold"
                ),
                exception="statspai.DataInsufficient",
                remedy="Use fewer folds, or select='aicc'.",
                alternative="",
            ),
            FailureMode(
                symptom="The outcome does not fit the family",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Use 0/1 for 'binomial' and non-negative values for " "'poisson'."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="Coordinate descent stops at max_iter",
                exception="statspai.ConvergenceWarning",
                remedy="Raise lambda_min_ratio or max_iter.",
                alternative="",
            ),
        ],
        alternatives=["glmnet", "lasso_linear", "dmr"],
        typical_n_min=50,
        not_recommended_when=["You need inference on a coefficient"],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_penalised_r_parity.py: three "
                "families by three gammas against gamlr 1.13-9, coefficients to "
                "5e-8"
            )
        ],
    ),
    FunctionSpec(
        name="dmr",
        category="regression",
        description=(
            "Distributed multinomial regression: a sparse multinomial logit with "
            "many categories (words of a vocabulary), one penalised Poisson "
            "regression per category, and the sufficient-reduction projection of "
            "multinomial inverse regression. R distrom::dmr, textir::mnlm, "
            "textir::srproj."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame",
                True,
                None,
                "The covariates: a DataFrame with the columns x, or a matrix.",
            ),
            ParamSpec(
                "counts",
                "any",
                True,
                None,
                (
                    "The outcome: the count columns of data, the name of one "
                    "categorical column (each row then counts one), or a separate "
                    "DataFrame or (sparse) matrix of counts with one row per row of "
                    "data."
                ),
            ),
            ParamSpec(
                "x", "list", False, None, "Covariates. Required with a DataFrame."
            ),
            ParamSpec(
                "gamma",
                "float",
                False,
                0.0,
                "Concavity of the penalty, see sp.gamma_lasso.",
            ),
            ParamSpec(
                "select",
                "str",
                False,
                "aicc",
                "Criterion that picks the penalty of each category.",
                ["aicc", "aic", "bic"],
            ),
            ParamSpec(
                "offset",
                "float, str or list",
                False,
                None,
                (
                    "Replaces the log row total as the fixed effect of each "
                    "observation. Not combined with bins."
                ),
            ),
            ParamSpec(
                "bins",
                "int",
                False,
                None,
                (
                    "Add up rows whose covariates fall in the same quantile bins "
                    "(this many for each covariate) before fitting. Sums of "
                    "multinomial counts with equal probabilities are multinomial, so "
                    "little is lost, and the fit costs the number of cells."
                ),
            ),
            ParamSpec("n_lambda", "int", False, 100, "Penalties on each path"),
            ParamSpec(
                "lambda_min_ratio",
                "float",
                False,
                0.01,
                "Smallest over largest penalty of a path",
            ),
            ParamSpec(
                "free", "list", False, None, "Covariates that are not penalised."
            ),
            ParamSpec(
                "standardize",
                "bool",
                False,
                True,
                (
                    "Penalise each coefficient by the standard deviation of its "
                    "covariate"
                ),
            ),
            ParamSpec(
                "tol",
                "float",
                False,
                1e-08,
                "Convergence threshold of coordinate descent",
            ),
            ParamSpec("max_iter", "int", False, 100000, "Largest number of iterations"),
        ],
        returns="DMRResult",
        example='sp.dmr(df, counts=["tax", "war", "jobs"], x=["party"])',
        tags=["text", "multinomial", "counts", "lasso", "inverse regression", "mnir"],
        reference="taddy2015distributed; taddy2013multinomial",
        assumptions=[
            "Given the covariates and the row total, the counts are " "multinomial"
        ],
        pre_conditions=[
            "Non-negative counts, one column per category",
            "Numeric covariates",
        ],
        failure_modes=[
            FailureMode(
                symptom="Counts are negative or not numbers",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Pass one numeric column per category, with 0 where "
                    "it does not occur."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="A category of the fit is missing from new counts",
                exception="statspai.ColumnNotFound",
                remedy="Pass every category; add a column of zeros.",
                alternative="",
            ),
            FailureMode(
                symptom="Fewer than three usable rows",
                exception="statspai.DataInsufficient",
                remedy="Drop rows without counts before the call.",
                alternative="",
            ),
        ],
        alternatives=["glmnet", "mlogit", "topic_model"],
        typical_n_min=50,
        not_recommended_when=[],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_penalised_r_parity.py: "
                "coefficients, penalties and projections against distrom 1.0-2 "
                "and textir 2.0-5 to 2e-8"
            )
        ],
    ),
    FunctionSpec(
        name="causal_tree",
        category="causal",
        description=(
            "Honest causal tree: subgroups with different treatment effects, "
            "split on one part of the sample and estimated with standard errors "
            "on the other. Honest or adaptive, three split rules, "
            "cross-validated pruning, known or estimated propensity. R "
            "causalTree::honest.causalTree."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame",
                True,
                None,
                (
                    "Table with one row per observation; rows with a missing value "
                    "in a column used are dropped"
                ),
            ),
            ParamSpec("y", "str", True, None, "Outcome."),
            ParamSpec(
                "treat",
                "str",
                True,
                None,
                "Treatment, coded 0/1. Random, or random given propensity.",
            ),
            ParamSpec(
                "covariates",
                "list",
                True,
                None,
                "Variables to split on: numbers or categories.",
            ),
            ParamSpec(
                "honest",
                "bool",
                False,
                True,
                (
                    "Split the sample in two and use the honest criterion. False "
                    "uses all rows for both steps; the intervals are then too narrow."
                ),
            ),
            ParamSpec(
                "est_sample",
                "float, str or list",
                False,
                None,
                (
                    "The estimation sample: a share drawn at random within each arm "
                    "(default 0.5), or a column or mask that is true for its rows."
                ),
            ),
            ParamSpec(
                "split_rule",
                "str",
                False,
                "ct",
                (
                    "What a split should achieve: effects that differ, less their "
                    "sampling variance (causal tree); a better fit of the outcome in "
                    "both arms; the largest squared t statistic of the difference of "
                    "the two effects."
                ),
                ["ct", "fit", "tstat"],
            ),
            ParamSpec(
                "split_alpha",
                "float",
                False,
                0.5,
                (
                    "Weight of the differences against the variance in the honest "
                    "criterion. One half is the criterion of the paper, 1 ignores "
                    "the variance."
                ),
            ),
            ParamSpec(
                "min_leaf",
                "int",
                False,
                10,
                (
                    "Smallest number of treated and of control rows in a leaf of the "
                    "training sample. The estimation sample keeps at least two of "
                    "each."
                ),
            ),
            ParamSpec(
                "max_depth", "int", False, 10, "Largest number of splits above a leaf"
            ),
            ParamSpec(
                "prune",
                "str",
                False,
                "min",
                (
                    "Size of the tree: the best cross-validated criterion, the "
                    "smallest tree within a standard error of it, or everything "
                    "grown."
                ),
                ["min", "1se", "none"],
            ),
            ParamSpec(
                "n_folds",
                "int",
                False,
                10,
                "Folds of the cross-validation that prunes the tree",
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                (
                    "Fold of each row for the cross-validation in the training "
                    "sample."
                ),
            ),
            ParamSpec(
                "propensity",
                "str",
                False,
                None,
                (
                    "Column with the probability of treatment. Rows are then "
                    "weighted by its inverse within every leaf. Without it the "
                    "treatment is taken to be random."
                ),
            ),
            ParamSpec(
                "alpha", "float", False, 0.05, "One minus the level of the intervals."
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
        ],
        returns="CausalTreeResult",
        example=(
            'sp.causal_tree(df, "y", treat="w", covariates=["age", '
            '"income"], seed=1)'
        ),
        tags=["heterogeneity", "cate", "subgroups", "honest", "tree", "experiment"],
        reference="athey2016recursive",
        assumptions=[
            ("Treatment is random, or random given the propensity score " "passed in"),
            "Overlap: every leaf has treated and control rows",
            "No interference between units",
        ],
        pre_conditions=["0/1 treatment", "Numeric outcome"],
        failure_modes=[
            FailureMode(
                symptom="The treatment is not 0/1",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Recode it, or use sp.causal_forest for a continuous " "treatment."
                ),
                alternative="sp.causal_forest",
            ),
            FailureMode(
                symptom=("A half of the sample has too few treated or control " "rows"),
                exception="statspai.DataInsufficient",
                remedy="Change est_sample or pool the sample.",
                alternative="sp.causal_forest",
            ),
            FailureMode(
                symptom="A propensity score of 0 or 1",
                exception="statspai.MethodIncompatibility",
                remedy="Trim the sample with sp.trimming first.",
                alternative="sp.trimming",
            ),
        ],
        alternatives=[
            "causal_forest",
            "metalearner",
            "policy_tree",
            "regression_forest",
        ],
        typical_n_min=500,
        not_recommended_when=[
            "You want a smooth effect per unit with intervals: use " "sp.causal_forest"
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_causal_tree_parity.py: leaves, "
                "gains and honest estimates against causalTree to 1e-8"
            )
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "lasso_linear": [
        "tests/reference_parity/test_stata_lasso_parity.py",
        "tests/test_lasso_linear.py",
    ],
    "gamma_lasso": [
        "tests/reference_parity/test_penalised_r_parity.py",
        "tests/test_gamma_lasso_dmr.py",
    ],
    "dmr": [
        "tests/reference_parity/test_penalised_r_parity.py",
        "tests/test_gamma_lasso_dmr.py",
    ],
    "causal_tree": [
        "tests/reference_parity/test_causal_tree_parity.py",
        "tests/test_causal_tree.py",
    ],
}
