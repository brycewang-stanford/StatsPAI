"""Specs of the kernel tests about regressions."""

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
    "npspec_test": [
        "tests/test_np_hypothesis_tests.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "npsig_test": [
        "tests/test_np_hypothesis_tests.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "nphet_test": ["tests/test_np_hypothesis_tests.py"],
}

SPECS = [
    FunctionSpec(
        name="npspec_test",
        category="nonparametric",
        description=(
            "Test of a parametric or semiparametric regression model against a "
            "nonparametric alternative: Li-Wang / Zheng conditional moment test (R np "
            "npcmstest), Ullah's F-type comparison of residual sums, Horowitz-Haerdle,"
            " Haerdle-Mammen; wild bootstrap. The null may be a formula, a function, "
            "or a fitted sp.semipar / sp.single_index / sp.npadditive / sp.smooth_coef"
            " result."
        ),
        params=[
            _opt(
                "data",
                "DataFrame",
                None,
                "Needed when 'null' is a formula or a function",
            ),
            _opt(
                "null",
                "str | callable | result",
                None,
                (
                    "The model under the null: a formula estimated by OLS ('y ~ x1 +"
                    " I(x1**2)'), a function that takes the outcomes and returns the"
                    " fitted values (any other estimator; give 'y' and 'x'), or the "
                    "result of 'sp.semipar', 'sp.single_index', 'sp.npadditive' or "
                    "'sp.smooth_coef'"
                ),
            ),
            _opt(
                "x",
                "str | list[str]",
                None,
                "Variables of the alternative. Default: those of the null model",
            ),
            _opt("y", "str", None, "Outcome, when 'null' is a function"),
            _opt(
                "method",
                "str",
                "li-wang",
                (
                    "'li-wang': the kernel moment statistic 'sum_{i != j} u_i u_j "
                    "K_ij' of Zheng (1996) and Li and Wang (1998), R "
                    "'np::npcmstest'; no smoothing of the outcome is involved. "
                    "'ullah': '(SSR0 - SSR1) / SSR1' with the sums of squared "
                    "residuals of the two models (Ullah 1985). 'horowitz-hardle': "
                    "'sum (y - m0)(m1 - m0)', the moment of Horowitz and Hardle "
                    "(1994) between the residuals of the null and the gap between "
                    "the two fits. 'hardle-mammen': 'h^(q/2) sum (m1 - S m0)^2' with"
                    " the null fit smoothed like the alternative (Hardle and Mammen "
                    "1993), Stata 'semipar, test()'"
                ),
                ["li-wang", "ullah", "horowitz-hardle", "hardle-mammen"],
            ),
            _opt(
                "alternative",
                "str | result",
                None,
                (
                    "A semiparametric alternative (parametric against "
                    "semiparametric), for 'ullah' and 'horowitz-hardle'. Default: "
                    "local polynomial regression on 'x'"
                ),
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "rot",
                (
                    "Bandwidths of the kernel or of the alternative. 'rot' is '1.06 "
                    "sd n^(-1/(4 + q))'; 'cv' and 'aicc' minimise the criterion for "
                    "the regression of 'y' on 'x' (the choice of 'npcmstest')"
                ),
            ),
            _opt(
                "degree",
                "int",
                0,
                "Local constant, linear or quadratic alternative",
                [0, 1],
            ),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel of the continuous variables",
                KERNELS,
            ),
            _opt("unordered", "list[str]", None, "Categorical variables of 'x'"),
            _opt("ordered", "list[str]", None, "Categorical variables of 'x'"),
            _opt(
                "boot",
                "str",
                "mammen",
                (
                    "Wild bootstrap (valid under heteroskedasticity) or resampling "
                    "of the centred residuals"
                ),
                ["mammen", "rademacher"],
            ),
            _opt("cluster", "str", None, "One wild weight per cluster"),
            _opt(
                "n_boot",
                "int",
                399,
                "Bootstrap samples. 0 reports the normal p-value of 'li-wang'",
            ),
            _opt("seed", "int", 0, "Seed of the bootstrap"),
        ],
        returns="KernelTestResult",
        example=(
            'sp.npspec_test(df, "lwage ~ educ + exper + expersq", x=["educ", '
            '"exper"])'
        ),
        tags=[
            "specification test",
            "functional form",
            "reset",
            "conditional moment test",
            "wild bootstrap",
            "np",
        ],
        reference="li1998simple",
        assumptions=["Independent observations, or independent clusters with cluster="],
        pre_conditions=["The variables x of the alternative include those of the null"],
        failure_modes=[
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
                symptom="The p-value sits at its floor 1 / (n_boot + 1)",
                exception="",
                remedy=(
                    "Raise n_boot; with 399 draws the smallest p-value is " "0.0025."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="'horowitz-hardle' refused: no single index",
                exception="MethodIncompatibility",
                remedy=(
                    "That test compares the model with a smooth of y on its own "
                    "index; use method='li-wang'."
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
        alternatives=["sp.npsig_test", "sp.reset_test", "sp.npregress"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "Li-Wang statistic equals np 0.70-5 npcmstest to 1e-10 after the "
                "factor (n - 1) / n between n^2 and n (n - 1)"
            ),
            (
                "Monte Carlo rejection rates at 5%, n = 80, heteroskedastic errors, "
                "400 samples: 0.070 li-wang, 0.055 ullah, 0.035 horowitz-hardle, "
                "0.045 hardle-mammen; 0.010 with the normal approximation"
            ),
        ],
    ),
    FunctionSpec(
        name="npsig_test",
        category="nonparametric",
        description=(
            "Significance of one or several regressors in a nonparametric regression: "
            "mean squared derivative (or change across categories) with a bootstrap "
            "(Racine 1997; R np npsigtest), or the Lavergne-Vuong test of omitted "
            "variables, which does not estimate the full regression."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need("x", "str | list[str]", "All regressors"),
            _need(
                "variables",
                "str | list[str]",
                (
                    "The regressors whose joint significance is tested; the others "
                    "are kept"
                ),
            ),
            _opt(
                "method",
                "str",
                "racine",
                (
                    "'racine': the mean squared partial effect (Racine 1997; Racine,"
                    " Hart and Li 2006 for categorical variables), R "
                    "'np::npsigtest'. 'lavergne-vuong': the kernel moment of "
                    "Lavergne and Vuong (2000), which estimates the restricted "
                    "regression only and has a normal limit"
                ),
                ["racine", "lavergne-vuong"],
            ),
            _opt(
                "degree",
                "int",
                1,
                (
                    "Local constant or local linear regression ('racine'). "
                    "'lavergne-vuong' uses density-weighted local constant fits"
                ),
                [0, 1],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv",
                "Bandwidths of the regression on 'x'",
            ),
            _opt(
                "bandwidth_null",
                "str | float | list[float] | dict",
                "cv",
                (
                    "Bandwidths of the regression on the kept variables ('lavergne-"
                    "vuong')"
                ),
            ),
            _opt(
                "pivot",
                "bool",
                True,
                (
                    "Divide each partial effect by its standard error ('racine'). "
                    "With 'False' the test rejects too often: a true null 22% of the"
                    " time at a nominal 5% ('n = 80'), against 5% with the default"
                ),
            ),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel of the continuous variables",
                KERNELS,
            ),
            _opt("unordered", "list[str]", None, "Categorical regressors"),
            _opt("ordered", "list[str]", None, "Categorical regressors"),
            _opt(
                "boot",
                "str",
                None,
                (
                    "Default 'iid' for 'racine' (as 'npsigtest') and 'mammen' for "
                    "'lavergne-vuong'"
                ),
                ["mammen", "rademacher", "residual"],
            ),
            _opt(
                "n_boot",
                "int",
                399,
                (
                    "Bootstrap samples. 0 reports the normal p-value of 'lavergne-"
                    "vuong'"
                ),
            ),
            _opt("seed", "int", 0, "Seed of the bootstrap"),
        ],
        returns="KernelTestResult",
        example=(
            'sp.npsig_test(df, "lwage", ["educ", "exper", "female"], "female", '
            'unordered=["female"])'
        ),
        tags=[
            "significance test",
            "variable selection",
            "omitted variables",
            "bootstrap",
            "np",
        ],
        reference="racine1997consistent",
        assumptions=["Independent observations"],
        pre_conditions=["The tested variables are among x"],
        failure_modes=[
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
                symptom="The p-value sits at its floor 1 / (n_boot + 1)",
                exception="",
                remedy=(
                    "Raise n_boot; with 399 draws the smallest p-value is " "0.0025."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="pivot=False rejects too often",
                exception="",
                remedy=(
                    "The unstudentised statistic rejected a true null 22% of the"
                    " time at 5% (n = 80); keep pivot=True."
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
        alternatives=["sp.npspec_test", "sp.npregress"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "Unstudentised statistic equals np 0.70-5 npsigtest(pivot=FALSE) to "
                "1e-11, local constant and linear; Lavergne-Vuong statistic equals "
                "the average over quadruples"
            ),
            (
                "Monte Carlo rejection rates at 5%, n = 80: 0.048 racine (pivot), "
                "0.063 lavergne-vuong, 0.043 at n = 200"
            ),
        ],
    ),
    FunctionSpec(
        name="nphet_test",
        category="nonparametric",
        description=(
            "Test of homoskedasticity with power against any smooth form of "
            "heteroskedasticity: conditional moment test of the squared residuals of a"
            " nonparametric (or linear) regression, bootstrap p-value."
        ),
        params=[
            _need("data", "DataFrame", "The sample"),
            _need("y", "str", "Outcome"),
            _need(
                "x",
                "str | list[str]",
                (
                    "Variables the variance may depend on (and the regressors of the"
                    " nonparametric mean)"
                ),
            ),
            _opt(
                "mean",
                "str",
                "nonparametric",
                "'nonparametric', or a formula estimated by OLS",
            ),
            _opt("degree", "int", 1, "Degree of the nonparametric mean", [0, 1]),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "rot",
                "Bandwidths of the mean and of the test statistic",
            ),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel of the continuous variables",
                KERNELS,
            ),
            _opt("unordered", "list[str]", None, "Categorical variables of 'x'"),
            _opt("ordered", "list[str]", None, "Categorical variables of 'x'"),
            _opt(
                "n_boot",
                "int",
                399,
                (
                    "Samples with errors drawn from the centred residuals, which "
                    "imposes homoskedasticity. 0 reports the normal p-value"
                ),
            ),
            _opt("seed", "int", 0, "Seed of the bootstrap"),
        ],
        returns="KernelTestResult",
        example='sp.nphet_test(df, "lwage", ["educ", "exper"])',
        tags=[
            "heteroskedasticity",
            "conditional moment test",
            "breusch-pagan",
            "bootstrap",
        ],
        reference="zheng1996consistent",
        assumptions=["Independent observations"],
        pre_conditions=["Continuous outcome"],
        failure_modes=[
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
                symptom="The p-value sits at its floor 1 / (n_boot + 1)",
                exception="",
                remedy=(
                    "Raise n_boot; with 399 draws the smallest p-value is " "0.0025."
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
        alternatives=["sp.estat", "sp.het_test"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "Monte Carlo rejection rates 0.045 (5%) and 0.090 (10%), n = 80, 400"
                " samples; the statistic is that of npspec_test applied to squared "
                "residuals"
            )
        ],
    ),
]
