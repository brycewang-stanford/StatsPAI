"""Specs of the kernel tests about densities."""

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
    "npdeneq_test": [
        "tests/test_np_hypothesis_tests.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
    "npdens_test": ["tests/test_np_hypothesis_tests.py"],
    "npindep_test": ["tests/test_np_hypothesis_tests.py"],
    "npsym_test": ["tests/test_np_hypothesis_tests.py"],
    "silverman_test": [
        "tests/test_np_hypothesis_tests.py",
        "tests/reference_parity/test_np_semi_parity.py",
    ],
}

SPECS = [
    FunctionSpec(
        name="npdeneq_test",
        category="nonparametric",
        description=(
            "Test that two samples come from the same density, univariate or joint, "
            "continuous or mixed: integrated squared difference of the kernel "
            "densities (Li 1996) or metric entropy, p-value by resampling the pooled "
            "sample. R np npdeneqtest / npunitest. Unlike Kolmogorov-Smirnov it "
            "handles several variables and categories."
        ),
        params=[
            _need(
                "x",
                "str | array | DataFrame",
                (
                    "The two samples, with the same variables. Their sizes may "
                    "differ. With column names, 'data' holds both ('x' and 'y' then "
                    "are two numeric columns, such as two years side by side)"
                ),
            ),
            _need(
                "y",
                "str | array | DataFrame",
                (
                    "The two samples, with the same variables. Their sizes may "
                    "differ. With column names, 'data' holds both ('x' and 'y' then "
                    "are two numeric columns, such as two years side by side)"
                ),
            ),
            _opt("data", "DataFrame", None, "Frame the names refer to"),
            _opt(
                "statistic",
                "str",
                "isd",
                (
                    "Integrated squared difference, or metric entropy 'S_rho' (one "
                    "continuous variable)"
                ),
                ["isd", "entropy"],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "rot",
                (
                    "One bandwidth per variable, the same in both samples. 'rot' is "
                    "'1.06 sd n^(-1/(4 + q))' on the pooled sample with categorical "
                    "cells kept apart, 'sj' the Sheather-Jones plug-in (one "
                    "variable)"
                ),
            ),
            _opt(
                "kernel",
                "str",
                "gaussian",
                "Kernel of the continuous variables, as in 'sp.npregress'",
                KERNELS,
            ),
            _opt(
                "unordered",
                "list[str]",
                None,
                (
                    "Categorical variables. Text, boolean and categorical columns "
                    "are recognised without it"
                ),
            ),
            _opt(
                "ordered",
                "list[str]",
                None,
                (
                    "Categorical variables. Text, boolean and categorical columns "
                    "are recognised without it"
                ),
            ),
            _opt(
                "n_boot",
                "int",
                399,
                "Resamples of the pooled sample. 0 reports the normal p-value",
            ),
            _opt("seed", "int", 0, "Seed of the resampling"),
        ],
        returns="KernelTestResult",
        example=(
            'sp.npdeneq_test(df.loc[df.treated == 1, "wage"], df.loc[df.treated '
            '== 0, "wage"])'
        ),
        tags=[
            "kernel density",
            "equality of distributions",
            "two-sample test",
            "entropy",
            "bootstrap",
            "np",
        ],
        reference="li1996nonparametric",
        assumptions=["Independent observations within and between samples"],
        pre_conditions=["Two vectors, columns or data frames with the same variables"],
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
        alternatives=["sp.npdensity", "sp.npindep_test"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            (
                "Statistic and its standardised form equal np 0.70-5 npdeneqtest to "
                "1e-11 at a given bandwidth; equal to the double sum of the "
                "definition"
            ),
            (
                "Monte Carlo rejection rates 0.068 (5%) and 0.125 (10%), n = 80 and "
                "60, 400 samples"
            ),
        ],
    ),
    FunctionSpec(
        name="npdens_test",
        category="nonparametric",
        description=(
            "Test of a parametric density family (normal, logistic, Laplace, "
            "lognormal, exponential, gamma, Weibull) with estimated parameters against"
            " an unrestricted kernel density (Fan 1994), parametric bootstrap."
        ),
        params=[
            _need("x", "str | array | DataFrame", "One continuous variable"),
            _opt("data", "DataFrame", None, "Frame 'x' refers to"),
            _opt(
                "dist",
                "str",
                "normal",
                (
                    "Family under the null, with parameters estimated: 'normal', "
                    "'logistic', 'laplace', 'lognormal', 'exponential', 'gamma' or "
                    "'weibull'"
                ),
                [
                    "normal",
                    "logistic",
                    "laplace",
                    "lognormal",
                    "exponential",
                    "gamma",
                    "weibull",
                ],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "rot",
                "'1.06 sd n^(-1/5)', the Sheather-Jones plug-in or a number",
            ),
            _opt(
                "n_boot",
                "int",
                399,
                (
                    "Samples from the fitted family; the parameters are estimated "
                    "again in each. 0 reports the normal p-value"
                ),
            ),
            _opt("seed", "int", 0, "Seed of the resampling"),
        ],
        returns="KernelTestResult",
        example='sp.npdens_test("log_wage", data=df, dist="normal")',
        tags=[
            "goodness of fit",
            "normality test",
            "kernel density",
            "parametric bootstrap",
        ],
        reference="fan1994testing",
        assumptions=["Independent observations"],
        pre_conditions=[
            (
                "One continuous variable; positive for lognormal, exponential, gamma"
                " and weibull"
            )
        ],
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
                symptom="'x must be positive' for a family on the positive axis",
                exception="MethodIncompatibility",
                remedy="Use a family on the whole line or transform the variable.",
                alternative="",
            ),
        ],
        alternatives=["sp.jarque_bera", "sp.npdensity"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            (
                "Normal case in closed form, equal to the test of Henderson and "
                "Parmeter's replication code to 1e-15; other families by quadrature,"
                " within 2e-5 of adaptive integration"
            ),
            (
                "Monte Carlo rejection rates 0.045 (5%) and 0.110 (10%), n = 80, 400"
                " samples"
            ),
        ],
    ),
    FunctionSpec(
        name="npindep_test",
        category="nonparametric",
        description=(
            "Test that two variables (or two vectors) are independent, with power "
            "against dependence that correlation misses: integrated squared difference"
            " between the joint density and the product of the marginals (Ahmad and Li"
            " 1997) or metric entropy (R np npdeptest), permutation p-value."
        ),
        params=[
            _need(
                "x",
                "str | array | DataFrame",
                "The two variables, paired by row. Each may be a vector",
            ),
            _need(
                "y",
                "str | array | DataFrame",
                "The two variables, paired by row. Each may be a vector",
            ),
            _opt("data", "DataFrame", None, "Frame the names refer to"),
            _opt(
                "statistic",
                "str",
                "isd",
                "Integrated squared difference, or 'S_rho' (one variable each)",
                ["isd", "entropy"],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "rot",
                (
                    "One bandwidth per variable, 'x' first. 'rot' is '1.06 sd "
                    "n^(-1/5)' ('n^(-1/(4 + q))' for a vector)"
                ),
            ),
            _opt("kernel", "str", "gaussian", "Kernel of all the variables", KERNELS),
            _opt(
                "n_boot",
                "int",
                399,
                (
                    "Random permutations of 'y'. The permutation test has the exact "
                    "level for independent rows. 0 reports the normal p-value"
                ),
            ),
            _opt("seed", "int", 0, "Seed of the permutations"),
            _opt(
                "joint_bandwidth",
                "list[float]",
                None,
                (
                    "Only for statistic='entropy': bandwidths of 'x' and 'y' in the "
                    "joint density when they differ from the marginal ones (np "
                    "npdeptest chooses the two sets separately)"
                ),
            ),
        ],
        returns="KernelTestResult",
        example='sp.npindep_test("residual", "z", data=df)',
        tags=[
            "independence",
            "dependence",
            "kernel density",
            "entropy",
            "permutation test",
            "np",
        ],
        reference="ahmad1997testing",
        assumptions=["Independent and identically distributed pairs"],
        pre_conditions=["Paired continuous variables without many ties"],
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
        alternatives=["sp.npdeneq_test", "sp.npsig_test"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            "Statistic equal to its definition as a triple sum to 1e-12",
            (
                "Monte Carlo rejection rates 0.050 (5%) and 0.083 (10%), n = 80, 400"
                " samples"
            ),
        ],
    ),
    FunctionSpec(
        name="npsym_test",
        category="nonparametric",
        description=(
            "Test that a density is symmetric about its median, its mean or a given "
            "value (Ahmad and Li 1997; entropy version of R np npsymtest): compares "
            "the density with its mirror image, p-value by reflection or by resampling"
            " the symmetrised sample."
        ),
        params=[
            _need("x", "str | array | DataFrame", "One continuous variable"),
            _opt("data", "DataFrame", None, "Frame 'x' refers to"),
            _opt(
                "center",
                "str | float",
                "median",
                (
                    "Centre of symmetry: estimated, or known (0 for a differenced "
                    "series)"
                ),
            ),
            _opt(
                "statistic",
                "str",
                "isd",
                "Integrated squared difference, or 'S_rho'",
                ["isd", "entropy"],
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "rot",
                (
                    "'1.06 sd n^(-1/5)', the Sheather-Jones plug-in (the default of "
                    "'npsymtest') or a number"
                ),
            ),
            _opt(
                "n_boot",
                "int",
                399,
                (
                    "Resamples. With a known centre and the default statistic, "
                    "random signs of the deviations (an exact test); otherwise "
                    "samples from the data joined with their reflection, centred "
                    "again. 0 reports the normal p-value"
                ),
            ),
            _opt("seed", "int", 0, "Seed of the resampling"),
        ],
        returns="KernelTestResult",
        example='sp.npsym_test("growth", data=df)',
        tags=["symmetry", "kernel density", "entropy", "bootstrap", "np"],
        reference="ahmad1997symmetry",
        assumptions=["Independent observations"],
        pre_conditions=["One continuous variable"],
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
        ],
        alternatives=["sp.npdens_test"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            "Statistic equal to its double sum to 1e-12",
            (
                "Monte Carlo rejection rates 0.040 to 0.070 at 5%, n = 80, 400 "
                "samples"
            ),
        ],
    ),
    FunctionSpec(
        name="silverman_test",
        category="nonparametric",
        description=(
            "Silverman's test of the number of modes of a density: the smallest "
            "bandwidth at which the kernel density has at most k modes, with the "
            "smoothed bootstrap; optional Hall-York calibration for one mode on an "
            "interval. R multimode bw.crit / modetest."
        ),
        params=[
            _need("x", "str | Series | ndarray", "One continuous variable"),
            _opt("data", "DataFrame", None, "Frame 'x' refers to"),
            _opt(
                "modes",
                "int",
                1,
                (
                    "Number of modes under the null. Test 1, 2, ... in turn and stop"
                    " at the first that is not rejected"
                ),
            ),
            _opt(
                "calibration",
                "str",
                None,
                (
                    "'None' is the original test, which rejects too rarely: its "
                    "rejection rate under unimodality lies below the nominal level "
                    "at every sample size. 'hall-york' corrects the level for "
                    "'modes=1' (Hall and York 2001)"
                ),
                ["hall-york"],
            ),
            _opt(
                "support",
                "tuple[float, float]",
                None,
                (
                    "Interval in which modes are counted. Hall and York derive their"
                    " correction for an interval that holds the mode and leaves out "
                    "the tails, where outliers create modes"
                ),
            ),
            _opt("n_boot", "int", 499, "Bootstrap samples"),
            _opt("seed", "int", 0, "Seed of the bootstrap"),
        ],
        returns="KernelTestResult",
        example='sp.silverman_test("income", data=df, modes=1)',
        tags=[
            "multimodality",
            "modes",
            "bimodality",
            "critical bandwidth",
            "smoothed bootstrap",
            "multimode",
        ],
        reference="silverman1981using",
        assumptions=["Independent observations from a continuous density"],
        pre_conditions=["One continuous variable without heavy rounding"],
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
                symptom="The test almost never rejects for one mode in small samples",
                exception="",
                remedy=(
                    "The uncalibrated test is conservative (0.7% at a nominal 5%"
                    " with n = 80): use calibration='hall-york' with support=."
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
        ],
        alternatives=["sp.npdensity", "sp.fmm"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            (
                "Critical bandwidths within 1e-5 of multimode 1.5 bw.crit, whose "
                "bisection stops there"
            ),
            (
                "Monte Carlo rejection rates at 5%: 0.007 uncalibrated, 0.053 with "
                "calibration='hall-york'"
            ),
        ],
    ),
]
