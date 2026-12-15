"""Specs: topics, association rules and matrix completion."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="topic_model",
        category="multivariate",
        description=(
            "Topic model (latent Dirichlet allocation) of a matrix of counts by "
            "joint posterior maximisation, with the number of topics compared by "
            "Bayes factor or residual dispersion, top words by lift, and topic "
            "shares of new documents. R maptpx::topics."
        ),
        params=[
            ParamSpec(
                "counts",
                "DataFrame",
                True,
                None,
                (
                    "Rows by words. From raw texts, build it with "
                    "sklearn.feature_extraction.text.CountVectorizer."
                ),
            ),
            ParamSpec(
                "n_topics",
                "int or list",
                True,
                None,
                "Number of topics. Several values are compared by select.",
            ),
            ParamSpec(
                "select",
                "str",
                False,
                "bayes_factor",
                (
                    "'bayes_factor' keeps the number with the largest approximate "
                    "Bayes factor, as maptpx. 'dispersion' keeps the smallest one "
                    "that is not rejected at 5 percent by the test of residual "
                    "dispersion, or the largest one tried."
                ),
                ["bayes_factor", "dispersion"],
            ),
            ParamSpec(
                "words",
                "list",
                False,
                None,
                (
                    "Columns of the DataFrame that hold the counts (default all), or "
                    "the names of the columns of a matrix."
                ),
            ),
            ParamSpec(
                "prior",
                "float",
                False,
                None,
                (
                    "Concentration of the Dirichlet prior of each topic; by default "
                    "1 / (n_topics * n_words). The weights of a row have "
                    "concentration 1 / n_topics."
                ),
            ),
            ParamSpec(
                "start",
                "any",
                False,
                None,
                "Words by topics, starting probabilities, for a single n_topics.",
            ),
            ParamSpec(
                "n_init",
                "int",
                False,
                5,
                (
                    "Random starts; the best solution is kept. The posterior has "
                    "many modes."
                ),
            ),
            ParamSpec(
                "tol",
                "float",
                False,
                1e-07,
                "Stop when no probability moves by more than this.",
            ),
            ParamSpec("max_iter", "int", False, 5000, "Largest number of iterations"),
            ParamSpec("seed", "int", False, 0, "Seed of the random draws"),
        ],
        returns="TopicModelResult",
        example=(
            "sp.topic_model(counts_df, n_topics=[5, 10, 15], " 'select="dispersion")'
        ),
        tags=["text", "topics", "lda", "counts", "clustering"],
        reference="taddy2012estimation",
        assumptions=[
            (
                "Given its topic weights, a row of counts is multinomial: word "
                "order does not matter"
            )
        ],
        pre_conditions=["Rows by words, non-negative counts; scipy sparse accepted"],
        failure_modes=[
            FailureMode(
                symptom="Counts are negative, missing or text",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Build the matrix with sklearn CountVectorizer and "
                    "fill gaps with 0."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="EM stops at max_iter",
                exception="statspai.ConvergenceWarning",
                remedy="Raise max_iter or tol.",
                alternative="",
            ),
            FailureMode(
                symptom="More topics than rows or words",
                exception="statspai.MethodIncompatibility",
                remedy="Use fewer topics.",
                alternative="sp.pca",
            ),
        ],
        alternatives=["dmr", "pca", "factor", "kmeans"],
        typical_n_min=50,
        not_recommended_when=[
            (
                "The topics will be used as an outcome or a regressor as if "
                "observed: the weights are estimates"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_topics_parity.py: topics and "
                "weights at the mode of maptpx 1.9-7 to 1e-7; its Bayes factor "
                "is not reproduced"
            )
        ],
    ),
    FunctionSpec(
        name="association_rules",
        category="multivariate",
        description=(
            "Association rules and frequent item sets of transactions (market "
            "baskets): support, confidence, coverage, lift, leverage, conviction "
            "and Fisher's exact test, from a list of baskets, a long table or a "
            "0/1 table. R arules::apriori."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame",
                True,
                None,
                (
                    "One of three shapes. A list of baskets, each a list of items. A "
                    "long table with a row per item bought, with id and item. A wide "
                    "table with a row per transaction: each 0/1 or boolean column is "
                    "an item, and each text or categorical column gives one item "
                    "'column=level' per level."
                ),
            ),
            ParamSpec(
                "id",
                "str",
                False,
                None,
                "Columns of a long table: the transaction, and the item.",
            ),
            ParamSpec(
                "item",
                "str",
                False,
                None,
                "Columns of a long table: the transaction, and the item.",
            ),
            ParamSpec(
                "items",
                "list",
                False,
                None,
                "Columns to use of a wide table; by default all.",
            ),
            ParamSpec(
                "min_support",
                "float",
                False,
                0.1,
                "Least share of the transactions that hold all items of the rule.",
            ),
            ParamSpec(
                "min_confidence",
                "float",
                False,
                0.8,
                "Least share of the transactions with lhs that also hold rhs.",
            ),
            ParamSpec(
                "min_length",
                "int",
                False,
                1,
                (
                    "Items in a rule, both sides counted. With 1, as in R, rules "
                    "with an empty left side are listed; their confidence is the "
                    "share of rhs. Use 2 to leave them out."
                ),
            ),
            ParamSpec(
                "max_length",
                "int",
                False,
                10,
                (
                    "Items in a rule, both sides counted. With 1, as in R, rules "
                    "with an empty left side are listed; their confidence is the "
                    "share of rhs. Use 2 to leave them out."
                ),
            ),
            ParamSpec(
                "lhs",
                "str or list",
                False,
                None,
                "Only these items may stand on that side.",
            ),
            ParamSpec(
                "rhs",
                "str or list",
                False,
                None,
                "Only these items may stand on that side.",
            ),
            ParamSpec(
                "drop_redundant",
                "bool",
                False,
                False,
                (
                    "Leave out a rule when one with fewer items on the left has at "
                    "least the same confidence."
                ),
            ),
            ParamSpec(
                "max_itemsets",
                "int",
                False,
                1000000,
                "Stop with an error beyond this many frequent item sets.",
            ),
        ],
        returns="AssociationRulesResult",
        example=(
            'sp.association_rules(df, id="basket", item="product", '
            "min_support=0.01, min_confidence=0.5)"
        ),
        tags=["market basket", "apriori", "itemsets", "lift", "unsupervised"],
        reference="agrawal1993mining",
        assumptions=[
            (
                "Transactions are exchangeable; rules describe co-occurrence, "
                "not effects"
            )
        ],
        pre_conditions=[
            (
                "One of: list of lists, long table with id= and item=, table of "
                "0/1, boolean or categorical columns"
            )
        ],
        failure_modes=[
            FailureMode(
                symptom="Too many frequent item sets",
                exception="statspai.MethodIncompatibility",
                remedy="Raise min_support or lower max_length.",
                alternative="",
            ),
            FailureMode(
                symptom="A column holds numbers other than 0 and 1",
                exception="statspai.MethodIncompatibility",
                remedy="Cut it with pd.cut, or pass counts > 0.",
                alternative="",
            ),
            FailureMode(
                symptom="An item named in lhs or rhs does not occur",
                exception="statspai.ColumnNotFound",
                remedy=(
                    "Check the spelling; a categorical column gives " "'column=level'."
                ),
                alternative="",
            ),
        ],
        alternatives=["kmeans", "pca"],
        typical_n_min=50,
        not_recommended_when=[],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_rules_parity.py: rules and measures "
                "of arules 1.7-15 to 1e-12"
            )
        ],
    ),
    FunctionSpec(
        name="pca_impute",
        category="multivariate",
        description=(
            "Fill in missing cells from a low-rank approximation of the table "
            "(matrix completion by iterated principal components), with an "
            "optional nuclear-norm penalty and the rank chosen on held-out "
            "cells. R softImpute::softImpute."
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
                "variables",
                "list",
                False,
                None,
                "Numeric columns to use; by default all numeric columns.",
            ),
            ParamSpec(
                "n_components",
                "int or list",
                False,
                2,
                (
                    "Rank of the approximation. From several values the one with the "
                    "smallest error on held-out cells is used."
                ),
            ),
            ParamSpec(
                "penalty",
                "float or list",
                False,
                0.0,
                (
                    "Amount taken off every singular value (lambda in softImpute), "
                    "in the units of the standardised table. Several values are "
                    "compared in the same way."
                ),
            ),
            ParamSpec(
                "center",
                "bool",
                False,
                True,
                (
                    "Subtract the mean of the observed values of each column and "
                    "divide by their standard deviation (divisor n - 1) first. "
                    "softImpute does neither unless the table went through biScale."
                ),
            ),
            ParamSpec(
                "scale",
                "bool",
                False,
                True,
                (
                    "Subtract the mean of the observed values of each column and "
                    "divide by their standard deviation (divisor n - 1) first. "
                    "softImpute does neither unless the table went through biScale."
                ),
            ),
            ParamSpec(
                "recenter",
                "bool",
                False,
                False,
                (
                    "Estimate the column means again from the completed table at "
                    "every step instead of keeping those of the observed cells. The "
                    "fit is then a mean per column plus components, estimated "
                    'together, as in missMDA::imputePCA(method = "EM"); better '
                    "when many cells are missing."
                ),
            ),
            ParamSpec(
                "n_folds",
                "int",
                False,
                5,
                (
                    "Parts into which the observed cells are divided to compare "
                    "settings."
                ),
            ),
            ParamSpec(
                "tol",
                "float",
                False,
                1e-08,
                (
                    "Stop when the imputed cells move by less than this relative to "
                    "the norm of the observed ones. The comparison of settings stops "
                    "at 1e-5."
                ),
            ),
            ParamSpec("max_iter", "int", False, 2000, "Largest number of iterations"),
            ParamSpec("seed", "int", False, 0, "Draws the folds."),
        ],
        returns="PCAImputeResult",
        example="sp.pca_impute(df, n_components=[1, 2, 3]).completed",
        tags=["missing data", "matrix completion", "imputation", "pca", "svd"],
        reference="troyanskaya2001missing; mazumder2010spectral",
        assumptions=[
            "The table is close to low rank",
            "Cells are missing at random given the observed cells",
        ],
        pre_conditions=["At least two numeric columns, each with two observed values"],
        failure_modes=[
            FailureMode(
                symptom="n_components is as large as the number of columns",
                exception="statspai.MethodIncompatibility",
                remedy=("Use fewer components; with all of them any filling " "fits."),
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "A column has fewer than two observed values, or " "does not vary"
                ),
                exception="statspai.DataInsufficient",
                remedy="Leave it out of variables=.",
                alternative="",
            ),
            FailureMode(
                symptom="The iteration stops at max_iter",
                exception="statspai.ConvergenceWarning",
                remedy="Use fewer components or a positive penalty.",
                alternative="",
            ),
        ],
        alternatives=["mice", "pca", "mc_panel"],
        typical_n_min=30,
        not_recommended_when=[
            (
                "A regression will treat the filled cells as data: the standard "
                "errors would be too small; use sp.mice"
            )
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_pca_impute_parity.py: completed "
                "table of softImpute 1.4-3 to 1e-6, the precision at which it "
                "stops; optimality conditions checked to 1e-6 in "
                "tests/test_pca_impute.py"
            )
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "topic_model": [
        "tests/reference_parity/test_topics_parity.py",
        "tests/test_topic_model.py",
    ],
    "association_rules": [
        "tests/reference_parity/test_rules_parity.py",
        "tests/test_association_rules.py",
    ],
    "pca_impute": [
        "tests/reference_parity/test_pca_impute_parity.py",
        "tests/test_pca_impute.py",
    ],
}
