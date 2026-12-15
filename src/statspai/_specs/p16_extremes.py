"""Specs: extreme values, L-moments and distribution comparison."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

SPECS = [
    FunctionSpec(
        name="decluster",
        category="inference",
        description=(
            "Declusters the exceedances of a threshold in a dependent "
            "series (runs or intervals method) and returns the cluster "
            "peaks for sp.gpd_fit. R extRemes decluster, evd clusters, evir"
            " decluster."
        ),
        params=[
            ParamSpec("x", "array | Series", True, None, "The series, in time order"),
            ParamSpec("threshold", "float", True, None, "Threshold on the scale of x"),
            ParamSpec(
                "run_length",
                "int",
                False,
                1,
                "Consecutive non-exceedances that end a cluster",
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "runs",
                "intervals chooses the run length from the data",
                ["runs", "intervals"],
            ),
            ParamSpec(
                "tail",
                "str",
                False,
                "upper",
                "lower groups the values below the threshold",
                ["upper", "lower"],
            ),
        ],
        returns="DeclusterResult",
        example="sp.decluster(losses, threshold=0.02, run_length=5).peaks",
        tags=["extreme-value", "clusters", "time series", "risk"],
        reference="ferro2003inference; coles2001introduction",
        assumptions=[
            "The series is stationary",
            "Clusters separated by run_length observations are independent",
        ],
        pre_conditions=[
            "Values in time order without gaps that matter",
            "At least two exceedances",
        ],
        failure_modes=[
            FailureMode(
                symptom="Fewer than two observations lie beyond the threshold",
                exception="statspai.DataInsufficient",
                remedy="Lower the threshold.",
                alternative="",
            ),
            FailureMode(
                symptom="run_length is below one",
                exception="statspai.MethodIncompatibility",
                remedy="Use a positive integer.",
                alternative="sp.extremal_index",
            ),
        ],
        alternatives=["extremal_index", "gpd_fit", "pp_fit"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_evt_laws_parity.py: cluster maxima"
                " of evd::clusters (two run lengths) and the number of clusters"
                " of the automatic extRemes::decluster"
            ),
            "tests/test_risk_evt_tools.py: a worked sequence",
        ],
    ),
    FunctionSpec(
        name="pp_fit",
        category="inference",
        description=(
            "Point-process (Poisson) model of threshold exceedances, "
            "parametrised by the GEV distribution of the largest value of a"
            " period, with return levels and profile-likelihood intervals. "
            "R ismev pp.fit, extRemes fevd(type='PP')."
        ),
        params=[
            ParamSpec(
                "x",
                "array | Series",
                True,
                None,
                "The full series, including the observations below the " "threshold",
            ),
            ParamSpec("threshold", "float", True, None, "Threshold on the scale of x"),
            ParamSpec(
                "npy",
                "float",
                False,
                365.0,
                "Observations per period (per year), e.g. 250 for trading days",
            ),
            ParamSpec(
                "tail",
                "str",
                False,
                "upper",
                "lower models the values below the threshold through -x",
                ["upper", "lower"],
            ),
        ],
        returns="PointProcessResult",
        example="sp.pp_fit(losses, threshold=0.02, npy=250).return_level(20)",
        tags=["extreme-value", "pot", "point process", "return level", "risk"],
        reference="smith1989extreme; coles2001introduction",
        assumptions=[
            ("Exceedances are independent (decluster them first when they " "cluster)"),
            "The threshold is high enough for the limit model",
            "No trend in the parameters",
        ],
        pre_conditions=[
            "At least about 10 exceedances, better 50",
            "The full series, not only the exceedances",
        ],
        failure_modes=[
            FailureMode(
                symptom="Too few exceedances of the threshold",
                exception="statspai.DataInsufficient",
                remedy="Lower the threshold.",
                alternative="",
            ),
            FailureMode(
                symptom="Only the exceedances were passed, so the rate is wrong",
                exception="",
                remedy="Pass the whole series.",
                alternative="sp.gpd_fit",
            ),
        ],
        alternatives=["gpd_fit", "gev_fit", "decluster"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_evt_laws_parity.py: estimates, "
                "standard errors and log likelihood of extRemes::fevd(type = "
                '"PP")'
            ),
            (
                "tests/test_risk_evt_tools.py: agreement with the GPD fit of "
                "the same exceedances, profile limits on the likelihood contour"
            ),
        ],
    ),
    FunctionSpec(
        name="lmoments",
        category="inference",
        description=(
            "Sample L-moments and L-moment ratios (L-location, L-scale, "
            "L-skewness, L-kurtosis and higher) with standard errors. R "
            "lmom samlmu, lmomco lmoms."
        ),
        params=[
            ParamSpec(
                "x", "array | Series", True, None, "The sample; missing values raise"
            ),
            ParamSpec(
                "n_moments",
                "int",
                False,
                4,
                "Number of L-moments, at most the sample size",
            ),
        ],
        returns="LMomentsResult",
        example="sp.lmoments(x).ratios",
        tags=["l-moments", "descriptive", "extreme-value", "robust"],
        reference="hosking1990lmoments",
        assumptions=[
            (
                "Independent and identically distributed observations for the "
                "standard errors"
            ),
            "A finite mean (a finite variance for the standard errors)",
        ],
        pre_conditions=["At least n_moments observations"],
        failure_modes=[
            FailureMode(
                symptom="Fewer observations than n_moments",
                exception="statspai.DataInsufficient",
                remedy="Ask for fewer moments.",
                alternative="",
            ),
            FailureMode(
                symptom="A constant sample has no ratios",
                exception="statspai.DataInsufficient",
                remedy="Check the data.",
                alternative="",
            ),
        ],
        alternatives=["fit_distribution", "gpd_fit"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_evt_laws_parity.py: five L-moments"
                " of lmom::samlmu"
            ),
            (
                "tests/test_risk_evt_tools.py: the definition, coverage of the "
                "standard errors"
            ),
        ],
    ),
    FunctionSpec(
        name="compare_distributions",
        category="inference",
        description=(
            "Fits several univariate distributions to one sample (normal, "
            "t, GED, skewed t, hyperbolic, NIG, variance gamma, generalised"
            " hyperbolic and the others of sp.fit_distribution) and ranks "
            "them by AIC or BIC, with likelihood-ratio tests of symmetry "
            "and VaR / expected shortfall. R ghyp stepAIC.ghyp."
        ),
        params=[
            ParamSpec(
                "x", "array | Series", True, None, "The sample, e.g. daily returns"
            ),
            ParamSpec(
                "dists",
                "list[str]",
                False,
                ("normal", "t", "ged", "sstd", "hyp", "nig", "vg", "ghyp"),
                "Names accepted by sp.fit_distribution",
            ),
            ParamSpec(
                "symmetric",
                "bool",
                False,
                False,
                "Add the symmetric version of each hyperbolic-family member and"
                " its likelihood-ratio test",
            ),
            ParamSpec(
                "criterion",
                "str",
                False,
                "aic",
                "Ranking criterion; smaller is better",
                ["aic", "bic"],
            ),
            ParamSpec(
                "alpha",
                "float | list",
                False,
                None,
                "Probabilities at which to add VaR and expected shortfall",
            ),
        ],
        returns="DistributionComparison",
        example=(
            'sp.compare_distributions(returns, ["normal", "t", "nig"], '
            "alpha=0.01).table"
        ),
        tags=["distribution", "model selection", "aic", "risk", "finance"],
        reference="akaike1974new; barndorffnielsen1977exponentially",
        assumptions=[
            (
                "Independent and identically distributed observations; filter "
                "volatility clustering first (sp.garch)"
            )
        ],
        pre_conditions=[
            "At least about 100 observations for the four- and " "five-parameter laws"
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "One candidate does not converge or is at the boundary of its "
                    "family"
                ),
                exception="UserWarning",
                remedy="Read that row as the limiting law; the others are unaffected.",
                alternative="",
            ),
            FailureMode(
                symptom="An unknown distribution name",
                exception="statspai.MethodIncompatibility",
                remedy="Use the names listed by sp.fit_distribution.",
                alternative="",
            ),
        ],
        alternatives=["fit_distribution", "value_at_risk"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_evt_laws_parity.py: log "
                "likelihoods, AIC and likelihood-ratio tests of the four "
                "hyperbolic laws against R ghyp"
            ),
            (
                "tests/test_risk_distribution_laws.py: the table holds the "
                "single fits"
            ),
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "decluster": [
        "tests/reference_parity/test_evt_laws_parity.py",
        "tests/test_risk_evt_tools.py",
    ],
    "pp_fit": [
        "tests/reference_parity/test_evt_laws_parity.py",
        "tests/test_risk_evt_tools.py",
    ],
    "lmoments": [
        "tests/reference_parity/test_evt_laws_parity.py",
        "tests/test_risk_evt_tools.py",
    ],
    "compare_distributions": ["tests/test_risk_distribution_laws.py"],
}
