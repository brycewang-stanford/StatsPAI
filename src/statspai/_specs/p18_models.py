"""Specs of the semiparametric and additive regression models."""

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
    "semipar": [
        "tests/test_semiparametric_models.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "single_index": [
        "tests/test_semiparametric_models.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "npadditive": ["tests/test_semiparametric_models.py"],
    "smooth_coef": [
        "tests/test_semiparametric_models.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
}

SPECS = [
    FunctionSpec(
        name="semipar",
        category="nonparametric",
        description=(
            "Partially linear regression y = x'b + g(z) + e by Robinson's double "
            "residual estimator, with the curve g and its standard errors, several or "
            "categorical z, robust and clustered variances. Stata semipar (SSC), R np "
            "npplreg."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need(
                "x",
                "str | list[str]",
                (
                    "Regressors that enter linearly (numeric; no constant, which is "
                    "part of 'g'). They must vary given 'z'"
                ),
            ),
            _need(
                "z",
                "str | list[str]",
                "Variables of the nonparametric part, continuous or categorical",
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv",
                (
                    "'cv' (default): least-squares cross-validation, separately for "
                    "'y' and each column of 'x', as R 'np::npplregbw'. 'rot': '1.06 "
                    "sd n^(-1/(4 + q))'. 'stata': the rule of thumb of 'lpoly' for "
                    "each regression, the choice of Stata 'semipar' (one continuous "
                    "'z'). Numbers apply to every regression; a dict such as '{'y': "
                    "0.3, 'x1': 0.4, 'x2': 0.5, 'g': 0.3}' sets them one by one; "
                    "'g', the regression of 'y - x'b', defaults to the one of 'y' "
                    "there and follows the same rule as the others elsewhere"
                ),
            ),
            _opt(
                "degree",
                "int",
                1,
                (
                    "Local constant, linear or quadratic regressions. Stata "
                    "'semipar' uses 1, 'npplreg' 0"
                ),
                [0, 1],
            ),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel, as in 'sp.npregress' and 'sp.lpoly'",
                KERNELS,
            ),
            _opt("unordered", "list[str]", None, "Categorical variables of 'z'"),
            _opt("ordered", "list[str]", None, "Categorical variables of 'z'"),
            _opt(
                "vce",
                "str",
                "nonrobust",
                (
                    "'nonrobust', 'robust' (HC1), 'hc0', 'hc2', 'hc3' or 'cluster' "
                    "covariance of the second-stage regression"
                ),
                ["nonrobust", "robust", "cluster"],
            ),
            _opt("cluster", "str", None, "Cluster column; implies 'vce='cluster'"),
            _opt(
                "trim",
                "float",
                0.0,
                (
                    "Share of the observations with the lowest estimated density of "
                    "'z' left out of the least-squares step (Robinson's trimming)"
                ),
            ),
            _opt("alpha", "float", 0.05, "Significance level of the intervals"),
        ],
        returns="SemiparResult",
        example='sp.semipar(df, "lwage", ["educ", "female"], "exper")',
        tags=[
            "partially linear",
            "robinson",
            "double residual",
            "semiparametric",
            "semipar",
            "npplreg",
        ],
        reference="robinson1988root",
        assumptions=["E[e | x, z] = 0", "x varies given z"],
        pre_conditions=["x numeric; z continuous or categorical"],
        failure_modes=[
            FailureMode(
                symptom="'not identified': a regressor is a function of z",
                exception="IdentificationFailure",
                remedy="Drop it from x: its effect is part of g(z).",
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
            FailureMode(
                symptom=(
                    "The cross-validated bandwidth is far larger than the range of a"
                    " variable"
                ),
                exception="",
                remedy=(
                    "The fit is then (locally) linear in that variable; this is "
                    "evidence of linearity, not an error."
                ),
                alternative="",
            ),
        ],
        alternatives=["sp.npadditive", "sp.smooth_coef", "sp.gam", "sp.dml"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "Coefficients and conventional, robust and clustered standard errors"
                " equal Stata semipar to 1e-10 with bandwidth='stata'; coefficients "
                "equal np 0.70-5 npplreg to 1e-11 at given bandwidths"
            )
        ],
    ),
    FunctionSpec(
        name="single_index",
        category="nonparametric",
        description=(
            "Semiparametric single-index model E[y | x] = G(x'b) with unknown G: "
            "Ichimura's least squares, or the Klein-Spady likelihood for a binary "
            "outcome; average partial effects that do not depend on the normalisation."
            " Stata sls (SSC), R np npindex."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome; 0/1 for 'klein-spady'"),
            _need(
                "x",
                "list[str]",
                (
                    "Two or more numeric regressors, no constant (location and scale"
                    " are not identified)"
                ),
            ),
            _opt("method", "str", "ichimura", "Criterion", ["ichimura", "klein-spady"]),
            _opt(
                "bandwidth",
                "str | float",
                "cv",
                (
                    "'cv' minimises the criterion over the coefficients and the "
                    "bandwidth together. A number fixes the bandwidth"
                ),
            ),
            _opt(
                "base",
                "str",
                None,
                (
                    "Regressor whose coefficient is set to 1: continuous, and known "
                    "to matter. Default: the first of 'x'"
                ),
            ),
            _opt("kernel", "str", "gaussian", "Kernel of the index", KERNELS),
            _opt(
                "vce",
                "str",
                None,
                (
                    "'robust' (default for 'ichimura'), 'nonrobust' (error variance "
                    "constant; for 'klein-spady', its default, the inverse "
                    "information) or 'cluster'"
                ),
                ["nonrobust", "robust", "cluster"],
            ),
            _opt("cluster", "str", None, "Cluster column; implies 'vce='cluster'"),
            _opt(
                "start",
                "Sequence[float]",
                None,
                (
                    "Starting values of the free coefficients, in the order of 'x' "
                    "without 'base'"
                ),
            ),
            _opt(
                "n_starts",
                "int",
                4,
                (
                    "Local searches. The candidates are the least-squares ratios, "
                    "the signs and a fixed set of directions; the criterion often "
                    "has several minima"
                ),
            ),
            _opt("alpha", "float", 0.05, "Significance level of the intervals"),
            _opt(
                "search",
                "str",
                "local",
                (
                    "Search for the maximum of the Klein-Spady likelihood: "
                    "'local' from n_starts candidates, 'global' from a screen of "
                    "the whole sphere of directions. The highest maximum is often "
                    "at a very small bandwidth in small samples, with standard "
                    "errors that are far too short"
                ),
                ["local", "global"],
            ),
        ],
        returns="SingleIndexResult",
        example='sp.single_index(df, "y", ["x1", "x2", "x3"])',
        tags=[
            "single index",
            "ichimura",
            "klein-spady",
            "semiparametric binary choice",
            "sls",
            "npindex",
        ],
        reference="ichimura1993semiparametric",
        assumptions=[
            "The mean depends on x through one linear index",
            "The base variable is continuous and has a non-zero coefficient",
        ],
        pre_conditions=["Two or more regressors, at least one continuous"],
        failure_modes=[
            FailureMode(
                symptom="Coefficients very large, or the search does not converge",
                exception="ConvergenceWarning",
                remedy=(
                    "The base variable (first in x) has little effect: pass "
                    "base= with a regressor that matters."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="'information matrix is singular'",
                exception="IdentificationFailure",
                remedy=(
                    "The estimated link is flat: check the regressors or set "
                    "bandwidth=."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="Intervals too short in small samples",
                exception="",
                remedy=(
                    "With the cross-validated bandwidth and n = 150 the 95% "
                    "intervals covered 86%, at n = 400 91%; a bandwidth of 1.06 "
                    "sd n^(-1/5) covered 95%."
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
        alternatives=["sp.logit", "sp.probit", "sp.semipar"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            (
                "Estimates, bandwidth, criterion and variance equal np 0.70-5 "
                "npindex (ichimura) to 1e-6, the tolerance of its simplex search; "
                "Klein-Spady estimates and criterion equal np"
            ),
            (
                "At a given bandwidth equal Stata sls to 1e-8 (sum of squares "
                "1e-12); its variance uses a Hessian and differs"
            ),
        ],
    ),
    FunctionSpec(
        name="npadditive",
        category="nonparametric",
        description=(
            "Additive nonparametric regression y = c + f1(x1) + ... + fq(xq): "
            "backfitting, marginal integration (Linton-Nielsen), or the two-step "
            "efficient estimator (Kim-Linton-Hengartner), with component curves and "
            "standard errors."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need("x", "list[str]", "Two or more regressors"),
            _opt(
                "method",
                "str",
                "backfitting",
                (
                    "'backfitting': solution of the normal equations of the additive"
                    " model with local polynomial smoothers, found by Gauss-Seidel "
                    "iteration (Buja, Hastie and Tibshirani 1989). 'integration': "
                    "marginal integration, the average of the full 'q'-dimensional "
                    "regression over the other regressors (Linton and Nielsen 1995);"
                    " without additivity it still estimates that average, but it "
                    "needs a sample large enough for the 'q'-dimensional fit. 'two-"
                    "step': a pilot by density-weighted marginal averages, then one "
                    "smoother per regressor on 'y' minus the other pilots, as "
                    "precise as if the others were known (Kim, Linton and Hengartner"
                    " 1999)"
                ),
                ["backfitting", "two-step", "integration"],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "gcv",
                (
                    "Bandwidth of each component. 'gcv' minimises 'n SSR / (n - 1 - "
                    "sum_j (tr S_j - 1))^2' of the backfitting fit; 'rot' is '1.06 "
                    "sd n^(-1/5)'"
                ),
            ),
            _opt(
                "bandwidth_first",
                "str | float | list[float] | dict",
                "rot",
                (
                    "Bandwidths of the first stage of 'integration' (of the other "
                    "regressors) and 'two-step'"
                ),
            ),
            _opt("degree", "int", 1, "Degree of the smoothers", [0, 1, 2]),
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
                    "Categorical regressors; their component is the vector of cell "
                    "means ('backfitting' only)"
                ),
            ),
            _opt(
                "ordered",
                "list[str]",
                None,
                (
                    "Categorical regressors; their component is the vector of cell "
                    "means ('backfitting' only)"
                ),
            ),
            _opt("alpha", "float", 0.05, "Significance level of the intervals"),
        ],
        returns="NPAdditiveResult",
        example='sp.npadditive(df, "y", ["x1", "x2"])',
        tags=[
            "additive model",
            "backfitting",
            "marginal integration",
            "gam",
            "kernel regression",
        ],
        reference="buja1989linear",
        assumptions=[
            "The regression function is additive",
            "The regressors are not functions of each other",
        ],
        pre_conditions=[
            "Two or more regressors; continuous for 'integration' and 'two-step'"
        ],
        failure_modes=[
            FailureMode(
                symptom="Backfitting did not converge",
                exception="ConvergenceWarning",
                remedy=(
                    "The regressors are close to a nonlinear collinearity: drop " "one."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="'two-step' differs from 'backfitting'",
                exception="",
                remedy=(
                    "In small samples the pilot of the two-step estimator is "
                    "biased: prefer method='backfitting'."
                ),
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
        alternatives=["sp.gam", "sp.npregress", "sp.semipar"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            (
                "Backfitting solves the block normal equations to 1e-8; marginal "
                "integration equals the average of the pointwise joint fits"
            ),
            (
                "Pointwise 95% intervals covered 93% at an undersmoothing bandwidth "
                "and 84 to 89% at the GCV one (n = 150)"
            ),
        ],
    ),
    FunctionSpec(
        name="smooth_coef",
        category="nonparametric",
        description=(
            "Smooth (varying) coefficient regression y = a(z) + x'b(z) + e: linear in "
            "x with coefficients that are unknown functions of z, local constant or "
            "local linear, cross-validated bandwidth, pointwise intervals. R np "
            "npscoef."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need(
                "x", "str | list[str]", "Regressors with varying coefficients (numeric)"
            ),
            _need(
                "z",
                "str | list[str]",
                "Variables the coefficients depend on, continuous or categorical",
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv",
                (
                    "Bandwidths of 'z': least-squares cross-validation (the choice "
                    "of 'npscoef'), the corrected AIC, '1.06 sd n^(-1/(4 + q))' or "
                    "numbers"
                ),
            ),
            _opt(
                "degree",
                "int",
                0,
                (
                    "Local constant (as 'npscoef') or local linear coefficients. The"
                    " latter have a smaller bias at the ends of the range of 'z'"
                ),
                [0, 1],
            ),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel of the continuous variables of 'z'",
                KERNELS,
            ),
            _opt("unordered", "list[str]", None, "Categorical variables of 'z'"),
            _opt("ordered", "list[str]", None, "Categorical variables of 'z'"),
            _opt("intercept", "bool", True, "Include the varying intercept 'a(z)'"),
            _opt("alpha", "float", 0.05, "Significance level of the intervals"),
        ],
        returns="SmoothCoefResult",
        example='sp.smooth_coef(df, "y", "price", "income", degree=1).curve("price")',
        tags=[
            "varying coefficient",
            "smooth coefficient",
            "functional coefficient",
            "interaction",
            "npscoef",
        ],
        reference="li2002semiparametric",
        assumptions=["The coefficients are smooth in z", "E[e | x, z] = 0"],
        pre_conditions=["x numeric and varying at each value of z"],
        failure_modes=[
            FailureMode(
                symptom="'the local regression is not identified'",
                exception="DataInsufficient",
                remedy=(
                    "x does not vary near some z: use a larger bandwidth or "
                    "fewer regressors."
                ),
                alternative="",
            ),
            FailureMode(
                symptom=(
                    "The cross-validated bandwidth is far larger than the range of a"
                    " variable"
                ),
                exception="",
                remedy=(
                    "The fit is then (locally) linear in that variable; this is "
                    "evidence of linearity, not an error."
                ),
                alternative="",
            ),
        ],
        alternatives=["sp.interflex", "sp.semipar", "sp.npregress"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            (
                "Coefficients equal np 0.70-5 npscoef to 1e-11 at a given bandwidth;"
                " cross-validated bandwidth to 1e-6 and criterion to 1e-12"
            ),
            "Pointwise 95% intervals covered 90 to 96% (n = 200, local linear)",
        ],
    ),
]
