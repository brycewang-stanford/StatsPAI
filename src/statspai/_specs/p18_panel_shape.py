"""Specs of the nonparametric panel, shape-constrained and triangular
estimators."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

KERNELS = [
    "gaussian",
    "epan",
    "epanechnikov",
    "uniform",
    "triangular",
    "biweight",
    "triweight",
    "cosine",
    "parzen",
]


def _need(name: str, type_: str, text: str) -> ParamSpec:
    return ParamSpec(name, type_, True, description=text)


def _opt(
    name: str, type_: str, default: Any, text: str, enum: Optional[List[Any]] = None
) -> ParamSpec:
    return ParamSpec(name, type_, False, default, text, enum)


EVIDENCE = {
    "nppanel": [
        "tests/test_np_panel_shape.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "npshape": [
        "tests/test_np_panel_shape.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "isotonic": [
        "tests/test_np_panel_shape.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "npiv_cf": [
        "tests/test_npiv_triangular.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
}

SPECS = [
    FunctionSpec(
        name="nppanel",
        category="nonparametric",
        description=(
            "Nonparametric panel regression y_it = m(x_it) + u_i + e_it: fixed effects"
            " (Henderson-Carroll-Li, or profile least squares), random effects (Lin-"
            "Carroll, Wang), pooled; partial effects, standard errors clustered by "
            "unit, bootstrap test of random against fixed effects via "
            "result.hausman()."
        ),
        params=[
            _need("data", "DataFrame", "Panel in long form; it may be unbalanced"),
            _need("y", "str", "Outcome"),
            _need("x", "str | list[str]", "Regressors, continuous or categorical"),
            _need("id", "str", "Unit identifier"),
            _opt(
                "method",
                "str",
                "fe",
                (
                    "'fe': fixed effects removed by the within projection and 'm' "
                    "from the kernel likelihood equations of Henderson, Carroll and "
                    "Li (2008). 'profile': fixed effects as parameters, concentrated"
                    " out of the local regression (Su and Ullah 2006). 're': local "
                    "least squares with the random effects covariance between the "
                    "kernel-weighted errors of a unit (Lin and Carroll 2000; "
                    "Henderson and Ullah 2005). 'wang': the estimator of Wang "
                    "(2003), which uses the other observations of the unit through "
                    "their residuals and has a smaller variance than 're'. 'pooled':"
                    " no effects in the estimation, errors clustered by unit"
                ),
                ["fe", "profile", "re", "wang", "pooled"],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv",
                (
                    "'rot': '1.06 sd n^(-1/(4 + q))'. 'cv': the multiple of it that "
                    "predicts units left out best (deviations from unit means for "
                    "the fixed effects estimators). Or the bandwidths"
                ),
            ),
            _opt("degree", "int", 1, "Degree of the local polynomial", [0, 1, 2]),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel of the continuous regressors",
                KERNELS,
            ),
            _opt(
                "unordered",
                "list[str]",
                None,
                (
                    "Categorical regressors. With 'cv' and 'rot' their cells are "
                    "kept apart"
                ),
            ),
            _opt(
                "ordered",
                "list[str]",
                None,
                (
                    "Categorical regressors. With 'cv' and 'rot' their cells are "
                    "kept apart"
                ),
            ),
            _opt(
                "variance_components",
                "Tuple[float, float]",
                None,
                (
                    "'(s_u^2, s_e^2)' for 're' and 'wang'. Default: analysis of "
                    "variance of the residuals of the pooled fit"
                ),
            ),
            _opt("n_folds", "int", 10, "Groups of units in the cross-validation"),
            _opt("seed", "int", 0, "Seed of the assignment of units to groups"),
            _opt("alpha", "float", 0.05, "Significance level of the intervals"),
        ],
        returns="NPPanelResult",
        example=(
            'sp.nppanel(df, "lwage", ["exper", "hours"], id="person", ' 'method="fe")'
        ),
        tags=[
            "panel data",
            "fixed effects",
            "random effects",
            "local linear",
            "kernel regression",
            "nonparametric hausman",
        ],
        reference="henderson2008nonparametric",
        assumptions=[
            "Effects enter additively",
            "Strictly exogenous regressors",
            "Units are independent",
        ],
        pre_conditions=[
            (
                "Two or more observations for most units; regressors that vary "
                "within units with fixed effects"
            ),
            "At most 12,000 rows",
        ],
        failure_modes=[
            FailureMode(
                symptom="'does not vary within units'",
                exception="MethodIncompatibility",
                remedy=(
                    "Its effect is not separable from the fixed effects: drop it"
                    " or use method='re'."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="'every unit has one observation'",
                exception="DataInsufficient",
                remedy="Check id=; a panel is needed.",
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "'fewer complete observations than needed', or 'too few "
                    "neighbours within the bandwidth'"
                ),
                exception="DataInsufficient",
                remedy=(
                    "Check missing values; use a larger bandwidth or the "
                    "gaussian kernel, which has no empty neighbourhoods."
                ),
                alternative="",
            ),
        ],
        alternatives=["sp.feols", "sp.panel", "sp.npregress"],
        typical_n_min=100,
        cost_profile=(
            "Time O(n^3), memory O(n^2): dense n x n matrices; about 1 GB at n = "
            "5,000. Cross-validation repeats the fit about 180 times; set bandwidth= "
            "above 2,000 rows."
        ),
        validation_status="validated",
        validation_notes=[
            (
                "Pooled, Lin-Carroll and Henderson-Carroll-Li estimates equal base R"
                " implementations of the definitions to 1e-10 and, for the first "
                "two, the replication code of Henderson and Parmeter (2015) to 1e-14"
            ),
            (
                "hausman(): rejection rates 0.073 (5%) and 0.153 (10%), 40 units, 3 "
                "periods, 150 samples"
            ),
        ],
    ),
    FunctionSpec(
        name="npshape",
        category="nonparametric",
        description=(
            "Kernel regression under shape constraints: increasing, decreasing, "
            "convex, concave, bounded, per regressor. Observation weights are changed "
            "as little as possible until the constraints hold (Du, Parmeter and Racine"
            " 2013), with a bootstrap test of the constraints."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need("x", "str | list[str]", "Regressors"),
            _opt(
                "shape",
                "str | list[str] | dict",
                "increasing",
                (
                    "'increasing', 'decreasing', 'convex', 'concave' or a list of "
                    "them; with several regressors a dict, such as '{'k': "
                    "['increasing', 'concave'], 'l': 'increasing'}'. Curvature is in"
                    " each regressor with the others held fixed. 'None' for bounds "
                    "only"
                ),
            ),
            _opt("lower", "float", None, "Bounds on the function"),
            _opt("upper", "float", None, "Bounds on the function"),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv",
                "Bandwidths of the unconstrained estimate, as in 'sp.npregress'",
            ),
            _opt("degree", "int", 1, "Degree of the local polynomial", [0, 1, 2]),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel. Curvature constraints need a smooth one",
                KERNELS,
            ),
            _opt("unordered", "list[str]", None, "Categorical regressors"),
            _opt("ordered", "list[str]", None, "Categorical regressors"),
            _opt(
                "adjust",
                "str",
                "weights",
                (
                    "'weights': as above. The result then depends on the origin of "
                    "'y', since a weight moves a large outcome more. 'response': the"
                    " least change 'sum d_i^2' of the outcomes 'y_i + d_i' (data "
                    "sharpening, Braun and Hall 2001), which does not"
                ),
                ["weights", "response"],
            ),
            _opt(
                "points",
                "int | DataFrame",
                None,
                (
                    "Where the constraints are imposed: the size of a grid over the "
                    "range of a single regressor (default 100), the number of "
                    "observations used with several (default 250), or the points"
                ),
            ),
            _opt(
                "n_boot",
                "int",
                0,
                (
                    "Replications of the bootstrap test of the constraints, which "
                    "also gives standard errors of the constrained estimate"
                ),
            ),
            _opt(
                "boot",
                "str",
                "rademacher",
                "Wild bootstrap weights",
                ["rademacher", "mammen"],
            ),
            _opt("seed", "int", 0, "Seed of the bootstrap and of the subset of points"),
            _opt("alpha", "float", 0.05, "Significance level of the intervals"),
        ],
        returns="NPShapeResult",
        example=(
            'sp.npshape(df, "cost", "output", ["increasing", "concave"], ' "n_boot=199)"
        ),
        tags=[
            "shape constraints",
            "monotone regression",
            "concave",
            "convex",
            "kernel regression",
            "quadratic programming",
        ],
        reference="du2013nonparametric",
        assumptions=[
            (
                "The constraints are true, for the constrained estimate to improve "
                "on the unconstrained one"
            )
        ],
        pre_conditions=["Constrained regressors are continuous"],
        failure_modes=[
            FailureMode(
                symptom="'the constraints cannot be met'",
                exception="MethodIncompatibility",
                remedy="Use a larger bandwidth or adjust='response'.",
                alternative="",
            ),
            FailureMode(
                symptom="The estimate changes when a constant is added to y",
                exception="",
                remedy=(
                    "A property of weighting observations: use " "adjust='response'."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="The test rejects a flat function too often",
                exception="",
                remedy=(
                    "At a function on the boundary of the constraints (constant,"
                    " for 'increasing') the bootstrap rejected 19% at 5%; 7% for"
                    " a linear one."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="Takes minutes with many thousand rows",
                exception="",
                remedy=(
                    "Cost grows with n^2 (times n_boot for the bootstrap): test "
                    "a random subsample, or set the bandwidth."
                ),
                alternative="",
            ),
        ],
        alternatives=["sp.isotonic", "sp.npregress", "sp.gam"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "Weights and distance equal the quadratic program solved by R "
                "quadprog 1.5-8 to 1e-7"
            ),
            (
                "Bootstrap test: rejection rates 0.07 (5%) for a linear function, "
                "1.00 for a hump, n = 100, 200 samples"
            ),
        ],
    ),
    FunctionSpec(
        name="isotonic",
        category="nonparametric",
        description=(
            "Isotonic regression: the weighted least squares monotone step function of"
            " one regressor by pooling adjacent violators, ties averaged. R stats "
            "isoreg."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome and regressor"),
            _need("x", "str", "Outcome and regressor"),
            _opt("increasing", "bool", True, "Direction"),
            _opt(
                "weights",
                "str",
                None,
                "Column of weights; zero or missing drops the row",
            ),
        ],
        returns="IsotonicResult",
        example='sp.isotonic(df, "response", "dose")',
        tags=[
            "isotonic regression",
            "monotone",
            "pava",
            "pool adjacent violators",
            "isoreg",
        ],
        reference="barlow1972isotonic",
        assumptions=["The regression function is monotone"],
        pre_conditions=["One numeric regressor"],
        failure_modes=[
            FailureMode(
                symptom="'weights must be positive'",
                exception="MethodIncompatibility",
                remedy="Recode the negative or infinite weights.",
                alternative="",
            ),
            FailureMode(
                symptom="The fit is constant",
                exception="",
                remedy=(
                    "The data are monotone in the other direction: set "
                    "increasing=False."
                ),
                alternative="",
            ),
        ],
        alternatives=["sp.npshape", "sp.npregress"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            (
                "Equal to R stats::isoreg to 1e-12 and to the min-max formula with "
                "ties and weights"
            )
        ],
    ),
    FunctionSpec(
        name="npiv_cf",
        category="iv",
        description=(
            "Nonparametric triangular instrumental variables by a control function: "
            "series estimator of Newey, Powell and Vella (1999) or local polynomial "
            "estimator of Su and Ullah (2008) of g in y = g(d, x) + u, for several "
            "endogenous regressors, with partial effects, a test of exogeneity and "
            "standard errors that include the first stage."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need("endog", "str | list[str]", "Continuous endogenous regressors 'D'"),
            _need(
                "instruments",
                "str | list[str]",
                (
                    "Excluded instruments 'Z'; at least as many as endogenous "
                    "regressors"
                ),
            ),
            _opt(
                "exog",
                "str | list[str]",
                None,
                "Exogenous regressors 'X' (numeric, dummies allowed)",
            ),
            _opt(
                "method",
                "str",
                "series",
                (
                    "'series': polynomials, with 'g' and 'lambda' additive. 'local':"
                    " local polynomial regression of 'Y' on '(D, X, V)' averaged "
                    "over the sample distribution of 'V'; it needs data at every "
                    "combination of the evaluation points and the values of 'V'"
                ),
                ["series", "local"],
            ),
            _opt(
                "at",
                "DataFrame | list[float]",
                None,
                (
                    "Evaluation points, a column for each variable of 'endog' and "
                    "'exog'. Default: 25 points of the first endogenous regressor "
                    "between its 5th and 95th percentiles, others at their medians"
                ),
            ),
            _opt(
                "k_g",
                "int | str",
                "cv",
                (
                    "Total degree of the polynomials of 'g' (1 to 6) and 'lambda' (1"
                    " to 5), by default the pair with the smallest leave-one-out "
                    "error"
                ),
            ),
            _opt(
                "k_v",
                "int | str",
                "cv",
                (
                    "Total degree of the polynomials of 'g' (1 to 6) and 'lambda' (1"
                    " to 5), by default the pair with the smallest leave-one-out "
                    "error"
                ),
            ),
            _opt(
                "k_first",
                "int",
                3,
                "Total degree of the first-stage polynomial in '(Z, X)'",
            ),
            _opt(
                "exog_form",
                "str",
                "full",
                (
                    "Series method: polynomials in 'D' and 'X' jointly, or 'X' "
                    "entering both equations linearly"
                ),
                ["full", "linear"],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                None,
                (
                    "Local method: bandwidths of '(D, X)', optionally followed by "
                    "those of 'V' (default: those of 'D'), and of '(Z, X)'. Default:"
                    " '1.06 sd n^(-1/(4 + q))'"
                ),
            ),
            _opt(
                "bandwidth_first",
                "str | float | list[float] | dict",
                None,
                (
                    "Local method: bandwidths of '(D, X)', optionally followed by "
                    "those of 'V' (default: those of 'D'), and of '(Z, X)'. Default:"
                    " '1.06 sd n^(-1/(4 + q))'"
                ),
            ),
            _opt(
                "degree",
                "int",
                1,
                "Degrees of the local polynomials of the two stages",
                [0, 1, 2],
            ),
            _opt(
                "degree_first",
                "int",
                1,
                "Degrees of the local polynomials of the two stages",
                [0, 1, 2, 3],
            ),
            _opt("kernel", "str", "gaussian", "Kernel of the local method", KERNELS),
            _opt("cluster", "str", None, "Cluster variable for the standard errors"),
            _opt(
                "max_points",
                "int",
                1000,
                (
                    "Largest number of values of 'V' averaged over in the local "
                    "method (a random subset above it)"
                ),
            ),
            _opt("seed", "int", 0, "Seed of that subset"),
            _opt(
                "alpha", "float", 0.05, "Significance level of the pointwise intervals"
            ),
        ],
        returns="NPTriangularResult",
        example='sp.npiv_cf(df, "y", "d", ["z1", "z2"], exog="x")',
        tags=[
            "nonparametric iv",
            "control function",
            "triangular model",
            "endogeneity",
            "newey-powell-vella",
            "su-ullah",
        ],
        reference="newey1999nonparametric",
        assumptions=[
            "First stage additive in its error: d = m(z, x) + V",
            "E[u | z, x, V] = E[u | V]",
            "Instruments shift d at each value of V (common support)",
        ],
        pre_conditions=[
            "Continuous endogenous regressors; at least as many instruments"
        ],
        failure_modes=[
            FailureMode(
                symptom="'instruments for ... endogenous regressors'",
                exception="IdentificationFailure",
                remedy="Add instruments.",
                alternative="",
            ),
            FailureMode(
                symptom="'exact function of the instruments'",
                exception="IdentificationFailure",
                remedy=(
                    "There is no first-stage residual: treat the regressor as "
                    "exogenous or lower k_first."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="'series is collinear'",
                exception="IdentificationFailure",
                remedy="Lower k_g, k_v or k_first.",
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "'fewer complete observations than needed', or 'too few "
                    "neighbours within the bandwidth'"
                ),
                exception="DataInsufficient",
                remedy=(
                    "Check missing values; use a larger bandwidth or the "
                    "gaussian kernel, which has no empty neighbourhoods."
                ),
                alternative="",
            ),
        ],
        alternatives=["sp.kernel_iv", "sp.iv", "sp.deepiv"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            (
                "With all degrees 1 the estimate and its standard errors equal two-"
                "stage least squares with HC0 to 1e-8; the local method equals base "
                "R code of the definition to 1e-10"
            ),
            (
                "Series method: 95% intervals covered 91 to 97% (n = 500, 200 "
                "samples); exogeneity test rejected 7% at 5%"
            ),
        ],
    ),
]
