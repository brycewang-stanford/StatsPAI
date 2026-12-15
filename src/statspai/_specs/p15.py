"""Specs: multivariate volatility models."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="mgarch",
        category="timeseries",
        description=(
            "Multivariate GARCH: conditional covariance matrices and "
            "correlations of K return series. CCC, DCC (Engle; joint maximum "
            "likelihood or two steps), VCC (Tse-Tsui), diagonal VECH, BEKK "
            "(full, diagonal, scalar), RiskMetrics EWMA with estimated decay, "
            "Cholesky volatility, GO-GARCH and copula GARCH. Forecasts of H_t, "
            "portfolio value at risk, volatility impulse responses. Stata "
            "mgarch ccc | dcc | vcc | dvech; R rmgarch dccfit, cgarchfit, "
            "gogarchfit; MTS EWMAvol, dccFit, MCholV, mtCopula."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame",
                True,
                description="T x K returns in time order (or an array)",
            ),
            ParamSpec(
                "y", "list", False, None, "Columns to model (default: all numeric)"
            ),
            ParamSpec(
                "model",
                "str",
                False,
                "dcc",
                "Structure of the covariance matrix",
                [
                    "dcc",
                    "ccc",
                    "vcc",
                    "dvech",
                    "bekk",
                    "ewma",
                    "cholesky",
                    "gogarch",
                    "copula",
                ],
            ),
            ParamSpec("p", "int", False, 1, "Lagged variances (garch terms)"),
            ParamSpec("q", "int", False, 1, "Lagged squared shocks (arch terms)"),
            ParamSpec("mean", "bool", False, True, "Constant in each mean equation"),
            ParamSpec(
                "exog",
                "list",
                False,
                None,
                "Regressors of the means: the same for every series, or a dict "
                "{series: columns}",
            ),
            ParamSpec(
                "variance_exog",
                "list",
                False,
                None,
                "Regressors of the variances, as Stata het(); ccc, dcc, vcc with "
                "estimation='ml'",
            ),
            ParamSpec(
                "dist",
                "str",
                False,
                "normal",
                "Normal or multivariate t; the margins when model='copula' "
                "('skewt' only there)",
                ["normal", "t", "skewt"],
            ),
            ParamSpec(
                "estimation",
                "str",
                False,
                None,
                "ccc, dcc, vcc: 'ml' joint maximum likelihood (default, Stata) or "
                "'two_step' (Engle; rmgarch), far cheaper for many series",
                ["ml", "two_step"],
            ),
            ParamSpec(
                "variance_model",
                "str",
                False,
                "garch",
                "Univariate variance equation in two-step and copula models",
                ["garch", "gjr", "egarch", "aparch", "tgarch", "ngarch"],
            ),
            ParamSpec(
                "structure",
                "str",
                False,
                "full",
                "Shape of A and B in model='bekk'",
                ["full", "diagonal", "scalar"],
            ),
            ParamSpec(
                "targeting",
                "bool",
                False,
                False,
                "bekk, dvech: long-run covariance fixed at the sample covariance",
            ),
            ParamSpec(
                "copula",
                "str",
                False,
                "t",
                "Copula of model='copula'; 'angles' is Tsay's",
                ["t", "normal", "angles"],
            ),
            ParamSpec(
                "rotation",
                "str",
                False,
                "ica",
                "gogarch: 'ica', 'ml', or a K x K orthogonal matrix",
            ),
            ParamSpec(
                "lam",
                "float",
                False,
                None,
                "Decay of ewma (estimated when None; RiskMetrics 0.94) and "
                "smoothing of cholesky (0.96)",
            ),
            ParamSpec(
                "window",
                "int",
                False,
                None,
                "Dates in the local correlation of vcc and the angles copula; "
                "start-up dates of cholesky",
            ),
            ParamSpec(
                "presample",
                "str",
                False,
                "stata",
                "Start of the recursions; 'rugarch' with two_step reproduces "
                "rmgarch",
                ["stata", "rugarch"],
            ),
            ParamSpec(
                "constraints",
                "str",
                False,
                "stationary",
                "'positive_variance' drops the sign and stationarity " "restrictions",
                ["stationary", "positive_variance"],
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                None,
                "Default 'oim' in one step, 'robust' (stacked over both steps) in "
                "two",
                ["oim", "opg", "robust"],
            ),
            ParamSpec(
                "ssc",
                "str",
                False,
                None,
                "T / (T - 1) on the robust covariance, as Stata",
                ["stata"],
            ),
            ParamSpec(
                "seed", "int", False, None, "Start of the ICA rotation (gogarch)"
            ),
        ],
        returns="MGARCHResult",
        example='sp.mgarch(df, y=["us", "uk"], model="dcc")',
        tags=[
            "multivariate garch",
            "dcc",
            "ccc",
            "bekk",
            "vech",
            "go-garch",
            "riskmetrics",
            "ewma",
            "conditional correlation",
            "volatility spillover",
            "value at risk",
            "finance",
            "mgarch",
            "rmgarch",
        ],
        reference=(
            "bollerslev1990modelling; engle2002dynamic; tse2002multivariate; "
            "bollerslev1988capital; engle1995multivariate; vanderweide2002go; "
            "hafner2006volatility; tsay2014multivariate"
        ),
        assumptions=[
            "The returns have constant means (or the given regressors) and no "
            "serial correlation left; fit a VAR first and pass its residuals "
            "with mean=False otherwise",
            "The conditional covariance follows the chosen recursion; normal "
            "quasi-likelihood estimates with vce='robust' do not need normality",
        ],
        pre_conditions=[
            "At least two numeric return series (not price levels) in time order",
            "No gap inside the sample; missing rows at the ends are dropped",
            "No series is a linear combination of the others",
        ],
        failure_modes=[
            FailureMode(
                symptom="Rows inside the sample have missing values",
                exception="statspai.MethodIncompatibility",
                remedy="Drop the dates on which some market is closed, or fill "
                "them before the call.",
                alternative="",
            ),
            FailureMode(
                symptom="The series are linearly dependent (an index together "
                "with all its components)",
                exception="statspai.IdentificationFailure",
                remedy="Leave one of the series out.",
                alternative="",
            ),
            FailureMode(
                symptom="Fewer complete dates than max(30, 5 K)",
                exception="statspai.DataInsufficient",
                remedy="Use a longer sample or fewer series.",
                alternative="sp.garch",
            ),
            FailureMode(
                symptom="An estimate is on the edge of the parameter space or "
                "the information matrix is singular",
                exception="RuntimeWarning",
                remedy="Use a simpler model: 'ccc' for 'dcc' when a = 0, "
                "structure='diagonal' for a full BEKK.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "There is one series: sp.garch has more variance models",
            "Ten or more series with a full BEKK (2 K^2 + K (K + 1) / 2 "
            "parameters): use model='dcc', estimation='two_step'",
        ],
        alternatives=["garch", "common_volatility", "var"],
        cost_profile=(
            "Two steps are linear in K (ten series, 2,000 dates: a few seconds). "
            "Joint likelihoods use numerical derivatives: seconds for two or "
            "three series, minutes for a full BEKK of four (42 parameters)."
        ),
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_mgarch_stata_parity.py: ten Stata 18 "
            "fits (ccc, dcc, vcc, dvech; t, regressors, het, robust)",
            "tests/reference_parity/test_mgarch_r_parity.py: rmgarch, MTS and "
            "mgarchBEKK; BEKK compares the recursion at given parameters, not "
            "estimates",
            "tests/test_mgarch.py: likelihoods recomputed, two-step standard "
            "errors by brute force, forecasts, impulse responses, recovery",
        ],
    ),
    FunctionSpec(
        name="mgarch_diag",
        category="timeseries",
        description=(
            "Tests of a fitted multivariate volatility model: four portmanteau "
            "statistics for conditional heteroskedasticity left in its "
            "standardised residuals. R MTS::MCHdiag. Stata has no counterpart."
        ),
        params=[
            ParamSpec(
                "resid",
                "DataFrame",
                True,
                description="An sp.mgarch result, or T x K residuals",
            ),
            ParamSpec(
                "covariances",
                "ndarray",
                False,
                None,
                "Conditional covariance matrices (T, K, K) of those residuals; "
                "not needed with a result",
            ),
            ParamSpec("lags", "int", False, 10, "Number of autocorrelations"),
        ],
        returns="DataFrame with statistic, df, p for Q(m), rank, Q_k(m), robust",
        example="sp.mgarch_diag(sp.mgarch(df, model='dcc'), lags=10)",
        tags=[
            "multivariate garch",
            "diagnostics",
            "arch test",
            "ljung-box",
            "mchdiag",
        ],
        reference="tsay2014multivariate",
        assumptions=[
            "The chi-squared distributions ignore that the model was estimated"
        ],
        pre_conditions=["One positive definite covariance matrix per date"],
        failure_modes=[
            FailureMode(
                symptom="Residuals without their covariance matrices",
                exception="statspai.MethodIncompatibility",
                remedy="Pass the sp.mgarch result, or the covariance path.",
                alternative="sp.march_test",
            ),
            FailureMode(
                symptom="A covariance matrix is not positive definite",
                exception="statspai.NumericalInstability",
                remedy="Check the date it names; use a model that is positive "
                "definite by construction (dcc, bekk).",
                alternative="",
            ),
        ],
        alternatives=["march_test", "mgarch"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_mgarch_r_parity.py: MTS::MCHdiag",
            "tests/test_mgarch.py: rejects raw series, not the fitted model",
        ],
    ),
    FunctionSpec(
        name="common_volatility",
        category="timeseries",
        description=(
            "Principal volatility components: linear combinations of K series "
            "ordered by their conditional heteroskedasticity, to find common "
            "volatility factors and combinations without ARCH effects. R "
            "MTS::comVol. Stata has no counterpart."
        ),
        params=[
            ParamSpec(
                "data", "DataFrame", True, description="T x K series in time order"
            ),
            ParamSpec(
                "y", "list", False, None, "Columns to use (default: all numeric)"
            ),
            ParamSpec("lags", "int", False, 10, "Lags of the kurtosis matrix"),
            ParamSpec(
                "var_lags",
                "int",
                False,
                0,
                "Order of a VAR fitted first (0: only the means are removed)",
            ),
            ParamSpec(
                "test_lags",
                "list",
                False,
                [10, 20, 30],
                "Lags of the ARCH F tests of each component",
            ),
        ],
        returns="CommonVolatilityResult",
        example='sp.common_volatility(df, y=["us", "uk", "jp"], lags=10)',
        tags=[
            "multivariate garch",
            "common volatility",
            "principal components",
            "factor volatility",
            "comvol",
        ],
        reference="hu2014principal; tsay2014multivariate",
        assumptions=["The series have finite fourth moments"],
        pre_conditions=["At least two numeric series without gaps"],
        failure_modes=[
            FailureMode(
                symptom="The covariance matrix of the series is singular",
                exception="statspai.NumericalInstability",
                remedy="Leave out the series that repeats the others.",
                alternative="",
            ),
            FailureMode(
                symptom="Too few dates for the lags asked for",
                exception="statspai.DataInsufficient",
                remedy="Lower lags or test_lags.",
                alternative="",
            ),
        ],
        alternatives=["mgarch", "march_test"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_mgarch_r_parity.py: MTS::comVol with "
            "and without a VAR",
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "mgarch": [
        "tests/reference_parity/test_mgarch_stata_parity.py",
        "tests/reference_parity/test_mgarch_r_parity.py",
        "tests/test_mgarch.py",
    ],
    "mgarch_diag": [
        "tests/reference_parity/test_mgarch_r_parity.py",
        "tests/test_mgarch.py",
    ],
    "common_volatility": ["tests/reference_parity/test_mgarch_r_parity.py"],
}
