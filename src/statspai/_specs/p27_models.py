"""Specs: prediction models."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="tree",
        category="nonparametric",
        description=(
            "CART regression or classification tree with cost-complexity pruning "
            "and cross-validation: the table of nested subtrees, prune by cp, "
            "size, minimum or one-standard-error rule, importance, rules of the "
            "leaves, predictions on a DataFrame. R rpart::rpart, rpart::prune, "
            "tree::tree."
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
            ParamSpec(
                "y",
                "str",
                False,
                None,
                (
                    "Outcome column. Text, categorical and boolean outcomes are "
                    "classes, numbers a regression; see task."
                ),
            ),
            ParamSpec(
                "x",
                "str or list",
                False,
                None,
                (
                    "Predictors: numbers, or categories (text, boolean, "
                    "categorical), which are split into two sets of levels."
                ),
            ),
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                (
                    "'y ~ a + b', 'y ~ .' (all other columns), 'y ~ . - id', with "
                    "C(name) for a coded category and expressions such as log(a), in "
                    "place of y and x."
                ),
            ),
            ParamSpec(
                "task",
                "str",
                False,
                "auto",
                (
                    "'auto' treats text, categories and booleans as classes and "
                    "numbers as a number"
                ),
                ["auto", "regression", "classification"],
            ),
            ParamSpec(
                "criterion",
                "str",
                False,
                "gini",
                "Impurity of a node for classes: the Gini index or the entropy.",
                ["gini", "information"],
            ),
            ParamSpec(
                "cp",
                "float",
                False,
                0.01,
                (
                    "Complexity parameter: the smallest decrease of the error, "
                    "relative to the root, that pays for one more leaf. 0 keeps "
                    "every split that lowers the error."
                ),
            ),
            ParamSpec(
                "min_split", "int", False, 20, "A node with fewer rows is not split."
            ),
            ParamSpec(
                "min_leaf",
                "int",
                False,
                None,
                "Smallest leaf; default a third of min_split, rounded.",
            ),
            ParamSpec(
                "max_depth", "int", False, 30, "Largest number of splits above a leaf"
            ),
            ParamSpec("weights", "str", False, None, "Column of case weights."),
            ParamSpec(
                "n_folds",
                "int",
                False,
                10,
                "Folds of the cross-validation; 0 leaves it out.",
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                "Fold of each row, in place of random ones.",
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random folds."),
        ],
        returns="TreeResult",
        example='sp.tree(df, formula="y ~ x1 + x2 + region", n_folds=10, seed=1)',
        tags=["cart", "tree", "prediction", "classification", "pruning", "rpart"],
        reference="breiman1984classification",
        assumptions=[
            (
                "The rows are exchangeable draws from the population the "
                "predictions are for"
            )
        ],
        pre_conditions=[
            "A DataFrame with one row per observation",
            "Outcome numeric, or text / categorical / boolean for classes",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
            FailureMode(
                symptom=("A predictor is a date, or the formula has an " "interaction"),
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Pass a number (year, days since) and list the "
                    "predictors joined by '+'; the model finds "
                    "interactions."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="prune() after a fit without cross-validation",
                exception="statspai.MethodIncompatibility",
                remedy="Fit with n_folds=10, or prune by cp= or n_leaves=.",
                alternative="",
            ),
        ],
        alternatives=["ctree", "random_forest", "boosting", "causal_tree"],
        typical_n_min=50,
        not_recommended_when=[
            (
                "The question is an effect: a predictor that matters for "
                "prediction need not be a cause; use sp.dml, sp.causal_forest or "
                "a design"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_ml_r_parity.py: nodes, risks, "
                "importance and the cp table with cross-validated errors against "
                "rpart 4.1.24 to 1e-10"
            )
        ],
    ),
    FunctionSpec(
        name="random_forest",
        category="nonparametric",
        description=(
            "Breiman random forest for a number or for classes: out-of-bag error "
            "and confusion matrix, permutation and impurity importance per "
            "variable, partial dependence. R randomForest::randomForest."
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
            ParamSpec(
                "y",
                "str",
                False,
                None,
                (
                    "Outcome column. Text, categorical and boolean outcomes are "
                    "classes."
                ),
            ),
            ParamSpec(
                "x", "str or list", False, None, "Predictors, numbers or categories."
            ),
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'y ~ a + b' or 'y ~ .' in place of y and x.",
            ),
            ParamSpec(
                "task",
                "str",
                False,
                "auto",
                (
                    "'auto' treats text, categories and booleans as classes and "
                    "numbers as a number"
                ),
                ["auto", "regression", "classification"],
            ),
            ParamSpec("n_trees", "int", False, 500, "Number of trees"),
            ParamSpec(
                "max_features",
                "int or float",
                False,
                None,
                (
                    "Predictors tried at each split (mtry): a number, or a share of "
                    "them. Default a third for a regression and the square root for "
                    "classes. All of them gives bagging."
                ),
            ),
            ParamSpec(
                "min_node",
                "int",
                False,
                None,
                (
                    "A node is split only with more rows than this (nodesize). "
                    "Default 5 for a regression, 1 for classes."
                ),
            ),
            ParamSpec(
                "max_leaves", "int", False, None, "Largest number of leaves per tree."
            ),
            ParamSpec("replace", "bool", False, True, "Sample rows with replacement."),
            ParamSpec(
                "sample_size",
                "int or float",
                False,
                None,
                (
                    "Rows drawn for each tree, as a number or a share. Default all "
                    "of them with replacement, 0.632 of them without."
                ),
            ),
            ParamSpec(
                "weights",
                "str",
                False,
                None,
                "Column of sampling weights: rows are drawn in proportion to it.",
            ),
            ParamSpec(
                "importance",
                "bool",
                False,
                True,
                "Compute the permutation importance as well.",
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
            ParamSpec(
                "n_jobs",
                "int",
                False,
                1,
                "Threads that grow trees. Results do not depend on it.",
            ),
        ],
        returns="RandomForestResult",
        example=(
            'sp.random_forest(df, formula="y ~ x1 + x2 + region", n_trees=500, '
            "seed=1)"
        ),
        tags=[
            "random forest",
            "prediction",
            "classification",
            "importance",
            "bagging",
            "out-of-bag",
        ],
        reference="breiman2001random",
        assumptions=[
            (
                "The rows are exchangeable draws from the population the "
                "predictions are for"
            )
        ],
        pre_conditions=[
            "A DataFrame with one row per observation",
            "Outcome numeric, or text / categorical / boolean for classes",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
            FailureMode(
                symptom=("A predictor is a date, or the formula has an " "interaction"),
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Pass a number (year, days since) and list the "
                    "predictors joined by '+'; the model finds "
                    "interactions."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="Some rows were never out of bag",
                exception="UserWarning",
                remedy="Raise n_trees.",
                alternative="",
            ),
        ],
        alternatives=["boosting", "tree", "regression_forest", "causal_forest"],
        typical_n_min=100,
        not_recommended_when=[
            (
                "The question is an effect: a predictor that matters for "
                "prediction need not be a cause; use sp.dml, sp.causal_forest or "
                "a design"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_ml_r_parity.py: one tree without "
                "sampling equals randomForest 4.7-1.2 exactly; out-of-bag error "
                "and importance lie within the spread of R forests over seeds"
            )
        ],
    ),
    FunctionSpec(
        name="boosting",
        category="nonparametric",
        description=(
            "Gradient boosting of small trees for a number, a quantile, counts "
            "or classes, with the number of trees chosen by cross-validation and "
            "the relative influence of each predictor. R gbm::gbm, gbm::gbm.perf."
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
            ParamSpec(
                "y",
                "str",
                False,
                None,
                (
                    "Outcome column. Text, categorical and boolean outcomes are "
                    "classes."
                ),
            ),
            ParamSpec(
                "x", "str or list", False, None, "Predictors, numbers or categories."
            ),
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'y ~ a + b' or 'y ~ .' in place of y and x.",
            ),
            ParamSpec(
                "task",
                "str",
                False,
                "auto",
                (
                    "'auto' treats text, categories and booleans as classes and "
                    "numbers as a number"
                ),
                ["auto", "regression", "classification"],
            ),
            ParamSpec(
                "loss",
                "str",
                False,
                None,
                (
                    "Default 'squared' for a number and 'logistic' (multinomial with "
                    "more than two classes) for classes. 'exponential' is AdaBoost, "
                    "for two classes."
                ),
                ["squared", "absolute", "huber", "quantile", "logistic", "exponential"],
            ),
            ParamSpec(
                "quantile",
                "float",
                False,
                0.5,
                (
                    "Quantile for loss='quantile'; for 'huber' the quantile of the "
                    "absolute residuals beyond which they count linearly (0.9 is "
                    "usual)."
                ),
            ),
            ParamSpec(
                "n_trees",
                "int",
                False,
                100,
                (
                    "Trees fitted. More are needed with a smaller learning_rate; "
                    "cross-validation says how many to use."
                ),
            ),
            ParamSpec(
                "interaction_depth",
                "int",
                False,
                1,
                "Splits in each tree; 1 gives an additive model.",
            ),
            ParamSpec(
                "learning_rate",
                "float",
                False,
                0.1,
                "Factor on the contribution of every tree (shrinkage)",
            ),
            ParamSpec("min_leaf", "int", False, 10, "Smallest leaf."),
            ParamSpec(
                "subsample",
                "float",
                False,
                0.5,
                (
                    "Share of the rows drawn, without replacement, for each tree. 1 "
                    "makes the fit deterministic."
                ),
            ),
            ParamSpec("weights", "str", False, None, "Column of case weights."),
            ParamSpec(
                "n_folds",
                "int",
                False,
                0,
                (
                    "With 2 or more, cross-validate and use the number of trees with "
                    "the smallest loss."
                ),
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                "Fold of each row, in place of random ones.",
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
        ],
        returns="BoostingResult",
        example=(
            'sp.boosting(df, formula="y ~ x1 + x2", n_trees=2000, '
            "learning_rate=0.01, n_folds=5, seed=1)"
        ),
        tags=[
            "boosting",
            "gbm",
            "prediction",
            "classification",
            "quantile",
            "influence",
        ],
        reference="friedman2001greedy",
        assumptions=[
            (
                "The rows are exchangeable draws from the population the "
                "predictions are for"
            )
        ],
        pre_conditions=[
            "A DataFrame with one row per observation",
            "Outcome numeric, or text / categorical / boolean for classes",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
            FailureMode(
                symptom=("A predictor is a date, or the formula has an " "interaction"),
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Pass a number (year, days since) and list the "
                    "predictors joined by '+'; the model finds "
                    "interactions."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="A training fold lacks one of the classes",
                exception="statspai.MethodIncompatibility",
                remedy="Use fewer folds or merge rare classes.",
                alternative="",
            ),
            FailureMode(
                symptom="loss does not fit the outcome",
                exception="statspai.MethodIncompatibility",
                remedy=("Use a loss for numbers or leave loss=None for " "classes."),
                alternative="",
            ),
        ],
        alternatives=["random_forest", "tree", "neural_net"],
        typical_n_min=200,
        not_recommended_when=[
            (
                "The question is an effect: a predictor that matters for "
                "prediction need not be a cause; use sp.dml, sp.causal_forest or "
                "a design"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_ml_r_parity.py: predictions and "
                "influence against gbm 2.3.1 with bag.fraction = 1 to 1e-9"
            )
        ],
    ),
    FunctionSpec(
        name="knn",
        category="nonparametric",
        description=(
            "k-nearest-neighbour regression or classification with scaling, ties "
            "handled, and k chosen by cross-validation or leave-one-out. R "
            "class::knn, class::knn.cv, FNN::knn.reg; Stata discrim knn."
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
            ParamSpec(
                "y",
                "str",
                False,
                None,
                (
                    "Outcome column. Text, categorical and boolean outcomes are "
                    "classes."
                ),
            ),
            ParamSpec(
                "x",
                "str or list",
                False,
                None,
                "Predictors. A category enters as one indicator per level.",
            ),
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'y ~ a + b' or 'y ~ .' in place of y and x.",
            ),
            ParamSpec(
                "task",
                "str",
                False,
                "auto",
                (
                    "'auto' treats text, categories and booleans as classes and "
                    "numbers as a number"
                ),
                ["auto", "regression", "classification"],
            ),
            ParamSpec(
                "k",
                "int or list",
                False,
                5,
                (
                    "Neighbours. From several values the one with the smallest "
                    "cross-validated error is used (of equal ones the largest)."
                ),
            ),
            ParamSpec(
                "kernel",
                "str",
                False,
                "uniform",
                "Weight of a neighbour: equal, or one over its distance.",
                ["uniform", "distance"],
            ),
            ParamSpec(
                "scale",
                "bool",
                False,
                True,
                (
                    "Centre each column and divide it by its standard deviation "
                    "(divisor n - 1), so that the units do not decide who is close. "
                    "The R functions do not do this: pass False, or scale there as "
                    "well."
                ),
            ),
            ParamSpec(
                "n_folds",
                "int",
                False,
                0,
                (
                    "Folds of the cross-validation; needed for several k unless loo "
                    "or foldid is given."
                ),
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                "Fold of each row, in place of random ones.",
            ),
            ParamSpec("loo", "bool", False, False, "Leave one out instead of folds."),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
        ],
        returns="KNNResult",
        example=(
            'sp.knn(df, "y", ["x1", "x2"], k=[1, 5, 15, 45], n_folds=10, ' "seed=1)"
        ),
        tags=["nearest neighbours", "prediction", "classification", "knn"],
        reference="cover1967nearest",
        assumptions=[
            (
                "The rows are exchangeable draws from the population the "
                "predictions are for"
            )
        ],
        pre_conditions=[
            "A DataFrame with one row per observation",
            "Outcome numeric, or text / categorical / boolean for classes",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "Several values of a tuning parameter and no " "cross-validation"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Pass n_folds=10 (or foldid=).",
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
            FailureMode(
                symptom="k is larger than the training set",
                exception="statspai.MethodIncompatibility",
                remedy="Use a smaller k.",
                alternative="",
            ),
        ],
        alternatives=["tree", "random_forest", "svm", "discrim"],
        typical_n_min=50,
        not_recommended_when=[
            (
                "The question is an effect: a predictor that matters for "
                "prediction need not be a cause; use sp.dml, sp.causal_forest or "
                "a design"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_ml_r_parity.py: classes and means "
                "equal class 7.3-23 and FNN 1.1.4.1"
            )
        ],
    ),
    FunctionSpec(
        name="svm",
        category="nonparametric",
        description=(
            "Support vector machine: classification or epsilon regression with "
            "radial, linear, polynomial and sigmoid kernels, class weights, and "
            "a cross-validated grid over cost and gamma. R e1071::svm, "
            "e1071::tune.svm (both run LIBSVM)."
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
            ParamSpec(
                "y",
                "str",
                False,
                None,
                (
                    "Outcome column. Text, categorical and boolean outcomes are "
                    "classes."
                ),
            ),
            ParamSpec(
                "x",
                "str or list",
                False,
                None,
                (
                    "Predictors. A category enters as one indicator per level (one "
                    "indicator for two levels), not scaled."
                ),
            ),
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'y ~ a + b' or 'y ~ .' in place of y and x.",
            ),
            ParamSpec(
                "task",
                "str",
                False,
                "auto",
                (
                    "'auto' treats text, categories and booleans as classes and "
                    "numbers as a number"
                ),
                ["auto", "regression", "classification"],
            ),
            ParamSpec(
                "kernel",
                "str",
                False,
                "radial",
                "Kernel; the formulas are in the docstring",
                ["radial", "linear", "polynomial", "sigmoid"],
            ),
            ParamSpec(
                "cost",
                "float or list",
                False,
                1.0,
                (
                    "Price of a violation of the margin. A large value fits the "
                    "training data closely."
                ),
            ),
            ParamSpec(
                "gamma",
                "float or list",
                False,
                None,
                (
                    "Width of the radial, polynomial and sigmoid kernels; default "
                    "one over the number of columns."
                ),
            ),
            ParamSpec("degree", "int", False, 3, "Degree of the polynomial kernel"),
            ParamSpec(
                "coef0",
                "float",
                False,
                0.0,
                "Constant of the polynomial and sigmoid kernels",
            ),
            ParamSpec(
                "epsilon",
                "float",
                False,
                0.1,
                (
                    "Half-width of the tube of a regression, in standard deviations "
                    "of the outcome when scale is on."
                ),
            ),
            ParamSpec(
                "class_weights",
                "dict",
                False,
                None,
                "Multiplier of the cost of each class, {'default': 5}.",
            ),
            ParamSpec(
                "scale",
                "bool",
                False,
                True,
                (
                    "Centre numeric columns, and the outcome of a regression, and "
                    "divide them by their standard deviation (divisor n - 1)."
                ),
            ),
            ParamSpec(
                "n_folds",
                "int",
                False,
                0,
                (
                    "Folds of the cross-validation that picks cost and gamma from "
                    "the values given (e1071::tune.svm)."
                ),
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                "Fold of each row, in place of random ones.",
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
            ParamSpec("tol", "float", False, 0.001, "Stopping tolerance of LIBSVM."),
        ],
        returns="SVMResult",
        example=(
            'sp.svm(df, "group", ["x1", "x2"], cost=[0.1, 1, 10], '
            "gamma=[0.5, 1, 2], n_folds=10, seed=1)"
        ),
        tags=["svm", "kernel", "prediction", "classification", "margin"],
        reference="cortes1995support; chang2011libsvm",
        assumptions=[
            (
                "The rows are exchangeable draws from the population the "
                "predictions are for"
            )
        ],
        pre_conditions=[
            "A DataFrame with one row per observation",
            "Outcome numeric, or text / categorical / boolean for classes",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "Several values of a tuning parameter and no " "cross-validation"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Pass n_folds=10 (or foldid=).",
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
            FailureMode(
                symptom=("class_weights names a class that is not in the " "outcome"),
                exception="statspai.MethodIncompatibility",
                remedy="Use the class labels as keys.",
                alternative="",
            ),
        ],
        alternatives=["logit", "random_forest", "knn", "discrim"],
        typical_n_min=50,
        not_recommended_when=[
            (
                "The question is an effect: a predictor that matters for "
                "prediction need not be a cause; use sp.dml, sp.causal_forest or "
                "a design"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_ml_r_parity.py: decision values "
                "against e1071 1.7-17 to 1e-6"
            )
        ],
    ),
    FunctionSpec(
        name="neural_net",
        category="nonparametric",
        description=(
            "Feed-forward neural network for tabular data: one or more hidden "
            "layers, weight decay, several starts, quasi-Newton fitting, "
            "cross-validated size and decay. R nnet::nnet."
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
            ParamSpec(
                "y",
                "str",
                False,
                None,
                (
                    "Outcome column. Text, categorical and boolean outcomes are "
                    "classes."
                ),
            ),
            ParamSpec(
                "x",
                "str or list",
                False,
                None,
                (
                    "Predictors. A category enters as indicators of all levels but "
                    "the first."
                ),
            ),
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'y ~ a + b' or 'y ~ .' in place of y and x.",
            ),
            ParamSpec(
                "task",
                "str",
                False,
                "auto",
                (
                    "'auto' treats text, categories and booleans as classes and "
                    "numbers as a number"
                ),
                ["auto", "regression", "classification"],
            ),
            ParamSpec(
                "hidden",
                "int, tuple or list",
                False,
                5,
                (
                    "Units of the hidden layer; a tuple for several layers; a list "
                    "of networks to choose from by cross-validation."
                ),
            ),
            ParamSpec(
                "decay",
                "float or list",
                False,
                0.01,
                (
                    "Penalty on the sum of squared weights, biases included. Several "
                    "values are chosen from by cross-validation."
                ),
            ),
            ParamSpec(
                "activation",
                "str",
                False,
                "logistic",
                "Function of the hidden units",
                ["logistic", "tanh", "relu"],
            ),
            ParamSpec(
                "scale",
                "bool",
                False,
                True,
                (
                    "Centre the columns, and the outcome of a regression, and divide "
                    "them by their standard deviation. nnet does not, and its "
                    "objective is then that of scale=False."
                ),
            ),
            ParamSpec("weights", "str", False, None, "Column of case weights."),
            ParamSpec(
                "n_starts",
                "int",
                False,
                5,
                (
                    "Random starts; the best end point is kept. The criterion has "
                    "local minima, so compare starts."
                ),
            ),
            ParamSpec(
                "start",
                "list",
                False,
                None,
                "Starting weights in the order of params, instead of random ones.",
            ),
            ParamSpec(
                "n_folds",
                "int",
                False,
                0,
                "Folds of the cross-validation over hidden and decay.",
            ),
            ParamSpec(
                "foldid",
                "str or list",
                False,
                None,
                "Fold of each row, in place of random ones.",
            ),
            ParamSpec("seed", "int", False, None, "Seed of the random draws"),
            ParamSpec("max_iter", "int", False, 1000, "Largest number of iterations"),
            ParamSpec(
                "tol",
                "float",
                False,
                1e-08,
                (
                    "Largest component of the gradient at the solution, relative to "
                    "the criterion per observation."
                ),
            ),
        ],
        returns="NeuralNetResult",
        example=(
            'sp.neural_net(df, "y", ["x1", "x2"], hidden=5, decay=0.01, ' "seed=1)"
        ),
        tags=["neural network", "mlp", "prediction", "classification", "nnet"],
        reference="rumelhart1986learning",
        assumptions=[
            (
                "The rows are exchangeable draws from the population the "
                "predictions are for"
            )
        ],
        pre_conditions=[
            "A DataFrame with one row per observation",
            "Outcome numeric, or text / categorical / boolean for classes",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "Several values of a tuning parameter and no " "cross-validation"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Pass n_folds=10 (or foldid=).",
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
            FailureMode(
                symptom="The optimiser stops at max_iter",
                exception="statspai.ConvergenceWarning",
                remedy="Raise max_iter or decay.",
                alternative="",
            ),
            FailureMode(
                symptom="start has the wrong number of weights",
                exception="statspai.MethodIncompatibility",
                remedy="Use the length given in the message.",
                alternative="",
            ),
        ],
        alternatives=["boosting", "random_forest", "svm"],
        typical_n_min=200,
        not_recommended_when=[
            (
                "The question is an effect: a predictor that matters for "
                "prediction need not be a cause; use sp.dml, sp.causal_forest or "
                "a design"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_ml_r_parity.py: the criterion at "
                "the weights of nnet 7.3-20 to 1e-9, and an optimum no worse "
                "than R's"
            )
        ],
    ),
    FunctionSpec(
        name="local_gp",
        category="nonparametric",
        description=(
            "Local approximate Gaussian process regression for large samples: "
            "each prediction uses a small design chosen by active learning (ALC) "
            "or nearest neighbours, with a local lengthscale and optional "
            "nugget, and Student t intervals. R laGP::laGP, laGP::aGP."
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
            ParamSpec("y", "str", False, None, "Numeric outcome."),
            ParamSpec(
                "x",
                "str or list",
                False,
                None,
                "Predictors. A category enters as one indicator per level.",
            ),
            ParamSpec(
                "formula", "str", False, None, "'y ~ a + b' in place of y and x."
            ),
            ParamSpec(
                "design",
                "str",
                False,
                "alc",
                (
                    "'alc' (active learning Cohn) starts from the start nearest rows "
                    "and then adds, one at a time, the row that lowers the "
                    "predictive variance at the point the most. 'nn' takes the "
                    "nearest rows; faster, and usually less accurate at equal end."
                ),
                ["alc", "nn"],
            ),
            ParamSpec("start", "int", False, 6, "First and final size of the design."),
            ParamSpec("end", "int", False, 50, "First and final size of the design."),
            ParamSpec(
                "close",
                "int",
                False,
                None,
                "Nearest rows the search looks at; by default 1000 + end.",
            ),
            ParamSpec(
                "lengthscale",
                "float or str",
                False,
                "estimate",
                (
                    "d in the correlation exp(-distance2 / d). Estimated at each "
                    "point by its posterior mode under a Gamma prior; a number is "
                    "used as it is."
                ),
            ),
            ParamSpec(
                "nugget",
                "float or str",
                False,
                0.0001,
                (
                    "Noise variance over the variance of the process. The default is "
                    "meant for the output of a computer model, which has no noise. "
                    "For survey or experimental data pass 'estimate'."
                ),
            ),
            ParamSpec(
                "scale",
                "bool",
                False,
                True,
                (
                    "Put every predictor on the unit interval first. There is one "
                    "lengthscale for all predictors, so their units matter. The R "
                    "functions do not do this; False reproduces them."
                ),
            ),
            ParamSpec(
                "demean",
                "bool",
                False,
                True,
                (
                    "Subtract the mean of the outcome, since the process has mean "
                    "zero. False reproduces the R functions."
                ),
            ),
            ParamSpec(
                "seed",
                "int",
                False,
                0,
                (
                    "Used only to draw the 1,000 rows that set the prior of the "
                    "lengthscale in larger samples."
                ),
            ),
        ],
        returns="LocalGPResult",
        example=(
            'sp.local_gp(df, "y", ["x1", "x2"], '
            'nugget="estimate").predict_table(df.head())'
        ),
        tags=["gaussian process", "kriging", "prediction", "large n", "surrogate"],
        reference="gramacy2015local",
        assumptions=[
            (
                "The regression function is smooth; one lengthscale serves all "
                "(scaled) predictors near a point"
            )
        ],
        pre_conditions=["Numeric outcome"],
        failure_modes=[
            FailureMode(
                symptom="end is larger than the number of rows",
                exception="statspai.DataInsufficient",
                remedy="Use a smaller end.",
                alternative="sp.gp_regress",
            ),
            FailureMode(
                symptom="The covariance matrix of a local design is singular",
                exception="statspai.NumericalInstability",
                remedy="Use a larger nugget.",
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "A predictor takes a level in the new data that the "
                    "training data did not have"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Drop those rows or refit with them.",
                alternative="",
            ),
        ],
        alternatives=["gp_regress", "random_forest", "boosting"],
        typical_n_min=200,
        not_recommended_when=[
            "A few hundred rows: sp.gp_regress fits the full process",
            "Noisy data with the default nugget: pass nugget='estimate'",
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_local_gp_parity.py: the same local "
                "designs as laGP 1.5-10, predictions to 1e-6, variances to 3e-6"
            )
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "tree": ["tests/reference_parity/test_ml_r_parity.py", "tests/test_ml_models.py"],
    "random_forest": [
        "tests/reference_parity/test_ml_r_parity.py",
        "tests/test_ml_models.py",
    ],
    "boosting": [
        "tests/reference_parity/test_ml_r_parity.py",
        "tests/test_ml_models.py",
    ],
    "knn": ["tests/reference_parity/test_ml_r_parity.py", "tests/test_ml_models.py"],
    "svm": ["tests/reference_parity/test_ml_r_parity.py", "tests/test_ml_models.py"],
    "neural_net": [
        "tests/reference_parity/test_ml_r_parity.py",
        "tests/test_ml_models.py",
    ],
    "local_gp": [
        "tests/reference_parity/test_local_gp_parity.py",
        "tests/test_local_gp.py",
    ],
}
