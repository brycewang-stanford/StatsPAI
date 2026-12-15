"""Specs of the threshold, smooth-transition and neural-network time-series
models. The count and random-coefficient models are in ``p12_counts.py``."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

PARITY = "tests/reference_parity/test_nonlinear_ts_parity.py"
TRUTH = "tests/test_threshold_systems.py"


def opt(
    name: str, kind: str, default: Any, text: str, enum: Optional[List[str]] = None
) -> ParamSpec:
    """An optional parameter."""
    return ParamSpec(name, kind, False, default, text, enum)


Y = ParamSpec(
    "y",
    "array | Series | str",
    True,
    None,
    "The series in time order, or a column name together with data=",
)
DATA = opt("data", "DataFrame", None, "Frame that holds the column named by y")
FRAME = ParamSpec(
    "data", "DataFrame", True, None, "The series as columns, rows in time order"
)
VARIABLES = opt(
    "variables", "list[str]", None, "Columns to use; default every numeric column"
)


def bad_input(remedy: str, symptom: str = "Missing or misaligned values") -> Any:
    """The refusal common to the family."""
    return FailureMode(
        symptom=symptom, exception="MethodIncompatibility", remedy=remedy
    )


def too_short(remedy: str) -> Any:
    """Not enough observations."""
    return FailureMode(
        symptom="Too few observations for the coefficients of a regime",
        exception="DataInsufficient",
        remedy=remedy,
    )


ORDERED = "One series in time order without gaps"

SPECS = [
    FunctionSpec(
        name="tar",
        category="timeseries",
        description=(
            "Two-regime threshold autoregression (SETAR) with its own lag order "
            "and error variance in each regime (R TSA::tar, NTS::uTAR). The "
            "threshold is searched over the observed values by minimum AIC, "
            "which also picks both orders, or by conditional least squares; "
            "several delays may be tried. skeleton(), simulate() and forecast() "
            "with simulated intervals."
        ),
        params=[
            Y,
            opt("p1", "int", 1, "Largest lag order of the low regime"),
            opt("p2", "int", None, "Largest lag order of the high regime; default p1"),
            opt(
                "delay",
                "int | list[int]",
                1,
                "Delay d of the threshold variable; a list keeps the best one",
            ),
            DATA,
            opt(
                "method",
                "str",
                "maic",
                "Search by minimum AIC, or by conditional least squares at fixed "
                "orders",
                ["maic", "cls"],
            ),
            opt(
                "order_select",
                "bool",
                None,
                "Choose each regime's order by AIC; default True for maic",
            ),
            opt("threshold", "float", None, "Known threshold instead of a search"),
            opt(
                "threshold_var",
                "array | str",
                None,
                "Another series whose lag d defines the regime",
            ),
            opt(
                "constant",
                "bool | tuple[bool, bool]",
                True,
                "A constant in both regimes, or one flag for each",
            ),
            opt(
                "trim",
                "float | tuple[float, float]",
                0.1,
                "Quantile range of the search: a share cut at both ends, or the "
                "two quantiles",
            ),
        ],
        returns="TARResult",
        example="sp.tar(df['growth'], p1=4, p2=4, delay=[1, 2])",
        tags=["time_series", "nonlinear", "threshold", "setar", "tar", "forecast"],
        reference="cryer2008time, chan1993consistency, tong1980threshold",
        assumptions=[
            "Stationary and ergodic series",
            "Errors independent with a constant variance inside each regime",
            "Standard errors take the threshold as known (it converges faster)",
        ],
        pre_conditions=[ORDERED, "At least about 25 observations per regime"],
        failure_modes=[
            too_short("Lower p1 and p2 or trim."),
            bad_input("Interpolate the gaps or pass the longest complete stretch."),
        ],
        not_recommended_when=[
            "sp.tar_test does not reject the linear autoregression",
            "The change of regime is gradual: use sp.star",
        ],
        alternatives=["star", "threshold", "tvar", "mswitch"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Threshold, orders, coefficients and variances equal R TSA 1.3.1 tar "
            f"on 12 designs to 1e-8 ({PARITY}); brute-force search {TRUTH}.",
        ],
    ),
    FunctionSpec(
        name="tar_simulate",
        category="timeseries",
        description=(
            "Simulate a two-regime threshold autoregression (R TSA::tar.sim, "
            "NTS::uTAR.sim) from coefficients given as constant then lags."
        ),
        params=[
            ParamSpec(
                "low",
                "list[float]",
                True,
                None,
                "Constant and lag coefficients of the low regime",
            ),
            ParamSpec(
                "high",
                "list[float]",
                True,
                None,
                "Constant and lag coefficients of the high regime",
            ),
            ParamSpec("threshold", "float", True, None, "Threshold r"),
            opt("delay", "int", 1, "Low regime when y[t-delay] <= threshold"),
            opt(
                "sigma",
                "float | tuple[float, float]",
                1.0,
                "Standard deviation of the errors, one or one per regime",
            ),
            opt("n", "int", 500, "Length of the series returned"),
            opt("burnin", "int", 500, "Periods dropped at the start"),
            opt("seed", "int", None, "Seed of the normal errors"),
            opt("start", "list[float]", None, "Starting values, oldest first"),
            opt(
                "shocks",
                "list[float]",
                None,
                "burnin + n standardised errors to use instead of random ones",
            ),
        ],
        returns="numpy.ndarray",
        example="sp.tar_simulate([1.0, 0.5], [-1.0, 0.3], 0.0, n=300, seed=1)",
        tags=["time_series", "simulation", "threshold", "setar"],
        reference="cryer2008time",
        assumptions=["Normal errors unless shocks are given"],
        pre_conditions=["Coefficients that keep the series bounded"],
        failure_modes=[
            bad_input("Give one standard deviation or two.", "sigma is negative"),
            bad_input(
                "Give max(order, delay) starting values.", "start has the wrong length"
            ),
        ],
        alternatives=["tar"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[f"Equals the recursion written out by hand ({TRUTH})."],
    ),
    FunctionSpec(
        name="tar_test",
        category="timeseries",
        description=(
            "Test a linear autoregression against a threshold autoregression: "
            "likelihood ratio with Chan's (1991) large-sample p-value (R "
            "TSA::tlrt) or Tsay's (1989) F test on the arranged autoregression "
            "(NTS::thr.test), which needs no threshold."
        ),
        params=[
            Y,
            opt("order", "int", 1, "Autoregressive order, the same in both regimes"),
            opt("delay", "int", 1, "Delay of the threshold variable"),
            opt(
                "method",
                "str",
                "lr",
                "Likelihood ratio, or arranged autoregression",
                ["lr", "arranged"],
            ),
            DATA,
            opt(
                "trim",
                "float | tuple[float, float]",
                0.25,
                "lr: quantile range of the threshold search; the p-value depends "
                "on it",
            ),
            opt(
                "threshold_var",
                "array",
                None,
                "arranged: another series that orders the observations",
            ),
            opt(
                "initial", "int", 40, "arranged: observations that start the recursion"
            ),
            opt("constant", "bool", True, "arranged: constant in the recursion"),
            opt(
                "reps", "int", 0, "lr: also a bootstrap p-value from this many samples"
            ),
            opt("seed", "int", None, "Seed of the bootstrap"),
        ],
        returns="TARTestResult",
        example="sp.tar_test(df['growth'], order=2, delay=1)",
        tags=["time_series", "nonlinear", "threshold", "specification_test"],
        reference="chan1991percentage, tsay1989testing",
        assumptions=[
            "lr: normal errors with one variance under the null, delay <= order",
            "The order is large enough to leave no serial correlation",
        ],
        pre_conditions=[ORDERED],
        failure_modes=[
            too_short("Lower the order or initial."),
            bad_input("trim=0.25 is the usual choice.", "trim leaves no room"),
        ],
        alternatives=["star_test", "tsay_test", "keenan_test"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Statistics and p-values equal TSA 1.3.1 tlrt and NTS 1.1.3 thr.test "
            f"to 1e-8 ({PARITY}); size and power by simulation ({TRUTH}).",
        ],
    ),
    FunctionSpec(
        name="prnd_test",
        category="timeseries",
        description=(
            "Pena-Rodriguez portmanteau test on the log determinant of the "
            "autocorrelation matrix, for a series, its absolute values or ARMA "
            "residuals. More powerful than Ljung-Box when the dependence sits at "
            "low lags."
        ),
        params=[
            ParamSpec(
                "y", "array | Series", True, None, "Series or residuals in time order"
            ),
            opt("lags", "int", 10, "Largest lag"),
            opt("model_df", "int", 0, "p + q when y holds ARMA(p, q) residuals"),
            opt(
                "standardize",
                "bool",
                True,
                "Ljung-Box correction (n + 2) / (n - k) of the squared "
                "autocorrelations",
            ),
        ],
        returns="PortmanteauTestResult",
        example="sp.prnd_test(fit.resid, lags=10, model_df=2)",
        tags=["time_series", "portmanteau", "specification_test", "autocorrelation"],
        reference="pena2006log",
        assumptions=["Independent observations under the null"],
        pre_conditions=[ORDERED, "lags well below the number of observations"],
        failure_modes=[
            bad_input("Use more lags than fitted terms.", "lags <= model_df"),
            too_short("Use fewer lags."),
        ],
        alternatives=["tsay_test", "keenan_test"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "The determinant equals R portes 6.0 MahdiMcLeod to 1e-9 after its "
            f"scaling ({PARITY}); standard normal under independence ({TRUTH}).",
        ],
    ),
    FunctionSpec(
        name="star",
        category="timeseries",
        description=(
            "Smooth-transition autoregression, logistic (LSTAR) or exponential "
            "(ESTAR), by nonlinear least squares (R tsDyn::lstar, Stata nl): two "
            "autoregressions weighted by a smooth function of a lag of the "
            "series or of another variable."
        ),
        params=[
            Y,
            opt("order", "int | list[int]", 1, "Lags, as an order or a list"),
            opt("delay", "int", 1, "Lag of the transition variable"),
            opt(
                "model",
                "str",
                "lstar",
                "Logistic or exponential transition",
                ["lstar", "estar"],
            ),
            DATA,
            opt(
                "order_high",
                "int | list[int]",
                None,
                "Lags of the regime at G = 1 when they differ",
            ),
            opt(
                "threshold_var", "array | str", None, "Other series driving the change"
            ),
            opt("constant", "bool", True, "A constant in each regime"),
            opt(
                "trim",
                "float | tuple[float, float]",
                0.1,
                "Quantile range of the starting grid for c",
            ),
            opt(
                "start",
                "tuple[float, float]",
                None,
                "(gamma, c) to start from instead of the grid",
            ),
            opt(
                "vce",
                "str",
                "ols",
                "Standard errors from the Jacobian, or heteroskedasticity robust",
                ["ols", "robust"],
            ),
        ],
        returns="STARResult",
        example="sp.star(df['rate'], order=2, delay=1, model='lstar')",
        tags=["time_series", "nonlinear", "smooth_transition", "lstar", "estar"],
        reference="terasvirta1994specification",
        assumptions=[
            "Stationary series",
            "Linearity is rejected: under linearity gamma and c are not identified",
        ],
        pre_conditions=[ORDERED, "Enough observations on both sides of c"],
        failure_modes=[
            FailureMode(
                symptom="Warning that gamma ran to the top of its range",
                exception="ConvergenceWarning",
                remedy="The change is a jump: use the threshold model.",
                alternative="sp.tar",
            ),
            too_short("Lower the order."),
        ],
        alternatives=["tar", "stvar", "mswitch"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Coefficients 2e-6 and standard errors 1e-5 against Stata 18 nl for "
            f"LSTAR and ESTAR; same sum of squares as tsDyn 11.0.6 ({PARITY}).",
        ],
    ),
    FunctionSpec(
        name="star_test",
        category="timeseries",
        description=(
            "Linearity against a smooth-transition (vector) autoregression by the "
            "auxiliary regression of Luukkonen, Saikkonen and Terasvirta, for one "
            "or several delays, with the nested sequence that suggests LSTAR or "
            "ESTAR. F form (Rao's F for several equations) and LM form."
        ),
        params=[
            ParamSpec(
                "y",
                "array | Series | DataFrame | str",
                True,
                None,
                "One series, a frame of several (a VAR), or a column name with "
                "data=",
            ),
            opt("order", "int", 1, "Autoregressive order under the null"),
            opt(
                "delay",
                "int | list[int]",
                1,
                "Lag of the transition variable; a list gives one row for each",
            ),
            DATA,
            opt("threshold_var", "array | str", None, "Transition variable, if not y"),
            opt(
                "terms", "int", 3, "Powers of the transition variable in the expansion"
            ),
        ],
        returns="STARTestResult",
        example="sp.star_test(df['rate'], order=2, delay=[1, 2])",
        tags=["time_series", "nonlinear", "smooth_transition", "specification_test"],
        reference="terasvirta1994specification, luukkonen1988testing",
        assumptions=["The order leaves no serial correlation", "Constant variance"],
        pre_conditions=[ORDERED],
        failure_modes=[
            too_short("Lower the order or terms."),
            bad_input("terms is 1, 2 or 3.", "terms out of range"),
        ],
        alternatives=["tar_test", "tsay_test"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "F equals Stata 18 regress / test, and Rao's F for two equations "
            f"equals manovatest, to 1e-8 ({PARITY}); size by simulation ({TRUTH}).",
        ],
    ),
    FunctionSpec(
        name="stvar",
        category="timeseries",
        description=(
            "Two-regime smooth-transition vector autoregression by maximum "
            "likelihood with one error covariance (Stata nlsur, ifgnls) or one "
            "per regime as in Auerbach and Gorodnichenko (R sstvars::STVAR). "
            "Regime impulse responses, generalised responses that let the regime "
            "change, simulation and forecasts."
        ),
        params=[
            FRAME,
            VARIABLES,
            opt("lags", "int", 1, "Lags of every variable"),
            opt(
                "threshold_var",
                "str",
                None,
                "Column that drives the transition; default the first variable",
            ),
            opt("delay", "int", 1, "Its lag, at most lags"),
            opt(
                "model",
                "str",
                "logistic",
                "Form of the transition function",
                ["logistic", "exponential"],
            ),
            opt(
                "covariance",
                "str",
                "constant",
                "One error covariance, or one per regime mixed by the transition",
                ["constant", "regime"],
            ),
            opt("trend", "str", "c", "A constant in each regime, or none", ["c", "n"]),
            opt(
                "trim",
                "float | tuple[float, float]",
                0.1,
                "Quantile range of the starting grid for c",
            ),
            opt("start", "tuple[float, float]", None, "(gamma, c) to start from"),
            opt(
                "vce",
                "str",
                "oim",
                "Information matrix, or its sandwich",
                ["oim", "robust"],
            ),
        ],
        returns="STVARResult",
        example="sp.stvar(df, ['g', 'y'], lags=2, threshold_var='y')",
        tags=["time_series", "var", "nonlinear", "smooth_transition", "irf"],
        reference="camacho2004vector, auerbach2012measuring",
        assumptions=[
            "Stationary series",
            "Normal errors for covariance='regime'; the constant-covariance "
            "estimates are also nonlinear least squares",
            "Cholesky identification of the responses, in the column order",
        ],
        pre_conditions=["Columns in time order without gaps"],
        failure_modes=[
            FailureMode(
                symptom="gamma at the top of its range",
                exception="ConvergenceWarning",
                remedy="Use the threshold VAR.",
                alternative="sp.tvar",
            ),
            too_short("Use fewer lags or variables."),
        ],
        alternatives=["tvar", "var", "star"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Constant covariance: Stata 18 nlsur to 1e-5; regime covariance: "
            "log-likelihood of R sstvars 1.2.6 to 1e-9 and its standard errors to "
            f"2e-5 at the same estimates ({PARITY}).",
        ],
    ),
    FunctionSpec(
        name="tvecm",
        category="timeseries",
        description=(
            "Threshold vector error-correction model (threshold cointegration) "
            "with two or three regimes of the equilibrium error (R tsDyn::TVECM). "
            "The cointegrating coefficient is given or estimated jointly with the "
            "threshold; all coefficients or only the adjustment may change. With "
            "two thresholds the middle band can be one without adjustment."
        ),
        params=[
            FRAME,
            VARIABLES,
            opt("lags", "int", 1, "Number of lagged differences"),
            opt("n_thresholds", "int", 1, "1 for two regimes, 2 for three"),
            opt(
                "beta",
                "float | list[float]",
                None,
                "Known b in y1 - b y2 (1.0 is the spread); estimated when left out",
            ),
            opt(
                "threshold",
                "float | list[float]",
                None,
                "Known threshold(s) instead of a search",
            ),
            opt(
                "regime_terms",
                "str",
                "all",
                "Coefficients that differ between regimes: all, or the adjustment",
                ["all", "ect"],
            ),
            opt(
                "criterion",
                "str",
                "logdet",
                "Minimised by the search: log determinant (likelihood) or sum of "
                "squares",
                ["logdet", "ssr"],
            ),
            opt("trend", "str", "c", "A constant, or none", ["c", "n"]),
            opt("trim", "float", 0.1, "Smallest share of the sample in a regime"),
            opt("n_grid", "int", 300, "Thresholds tried in the first pass"),
            opt("n_grid_beta", "int", 100, "Values of b tried in each of two passes"),
            opt(
                "vce",
                "str",
                "robust",
                "Eicker-White, or homoskedastic",
                ["robust", "ols"],
            ),
        ],
        returns="TVECMResult",
        example="sp.tvecm(df, ['futures', 'spot'], beta=1.0, n_thresholds=2)",
        tags=["time_series", "cointegration", "threshold", "vecm", "arbitrage"],
        reference="hansen2002testing, balke1997threshold",
        assumptions=[
            "The series are cointegrated with rank one",
            "Standard errors take thresholds and cointegrating vector as known",
        ],
        pre_conditions=[
            "Levels in time order, integrated of order one",
            "First variable has coefficient one in the relation",
        ],
        failure_modes=[
            too_short("Use fewer lags, regime_terms='ect' or one threshold."),
            bad_input("One number for each series after the first.", "beta length"),
        ],
        not_recommended_when=["sp.tvecm_test does not reject linear adjustment"],
        alternatives=["vec", "tvar", "tar"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Sum of squares, coefficients and AIC equal R tsDyn 11.0.6 TVECM at "
            "its thresholds to 1e-8 and are never worse after the search; "
            f"standard errors equal Stata 18 regress ({PARITY}).",
        ],
    ),
    FunctionSpec(
        name="tvecm_test",
        category="timeseries",
        description=(
            "Bootstrap tests against threshold cointegration. Default: Hansen-Seo "
            "sup-LM test of linear adjustment, robust to heteroskedasticity (R "
            "tsDyn::TVECM.HStest). null='no_cointegration': Seo's sup-Wald test "
            "of no adjustment at all for a known vector "
            "(tsDyn::TVECM.SeoTest)."
        ),
        params=[
            FRAME,
            VARIABLES,
            opt("lags", "int", 1, "Number of lagged differences"),
            opt(
                "beta",
                "float | list[float]",
                None,
                "Known b; estimated when left out, required for no_cointegration",
            ),
            opt(
                "null",
                "str",
                "linear",
                "Null hypothesis: cointegration with linear adjustment, or no "
                "cointegration",
                ["linear", "no_cointegration"],
            ),
            opt("trend", "str", "c", "A constant, or none", ["c", "n"]),
            opt("trim", "float", 0.05, "Share of the sample kept on either side"),
            opt("n_grid", "int", 300, "Thresholds tried; None tries every one"),
            opt(
                "bootstrap",
                "str",
                None,
                "Fixed regressors (allows heteroskedasticity; default for the "
                "linear null) or resampled residuals (the only one for no "
                "cointegration)",
                ["fixed", "residual"],
            ),
            opt("reps", "int", 1000, "Bootstrap samples; 0 for the statistic only"),
            opt("seed", "int", 0, "Seed of the bootstrap"),
        ],
        returns="TVECMTestResult",
        example="sp.tvecm_test(df, ['r10', 'r1'], lags=1, reps=500)",
        tags=["time_series", "cointegration", "threshold", "specification_test"],
        reference="hansen2002testing, seo2006bootstrap",
        assumptions=[
            "Linear null: the series are cointegrated",
            "no_cointegration: homoskedastic errors, vector known in advance",
        ],
        pre_conditions=["Levels in time order, integrated of order one"],
        failure_modes=[
            too_short("Use fewer lags."),
            bad_input(
                "Give beta, e.g. 1.0 for a spread.", "no_cointegration without beta"
            ),
        ],
        alternatives=["tar_test", "johansen"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Statistics equal R tsDyn 11.0.6 TVECM.HStest to 1e-7 and "
            "TVECM.SeoTest to 1e-9 at its thresholds (after its scaling by the "
            "series length); Hansen-Seo bootstrap p-value inside the simulation error "
            f"({PARITY}).",
        ],
    ),
    FunctionSpec(
        name="nnar",
        category="timeseries",
        description=(
            "Neural-network autoregression: one hidden layer of logistic units on "
            "lags of the series, by (penalised) least squares from several seeded "
            "starts (R nnet, tsDyn::nnetTs; combine='mean' averages the networks "
            "as forecast::nnetar does). Forecasts with simulated intervals."
        ),
        params=[
            Y,
            opt("lags", "int | list[int]", 1, "Lags, as an order or a list"),
            opt("size", "int", 2, "Hidden units"),
            DATA,
            opt("decay", "float", 0.0, "Penalty on the sum of squared weights"),
            opt("skip", "bool", False, "Add a direct linear part"),
            opt("scale", "bool", True, "Fit to the standardised series"),
            opt(
                "combine",
                "str",
                "best",
                "Keep the best start, or average all of them",
                ["best", "mean"],
            ),
            opt("repeats", "int", 20, "Random starts"),
            opt("seed", "int", 0, "Seed of the starts"),
            opt("start", "list[float]", None, "One vector of starting weights"),
            opt("max_iter", "int", 2000, "Iterations of the optimiser per start"),
        ],
        returns="NNARResult",
        example="sp.nnar(df['y'], lags=3, size=2, decay=0.01, seed=1)",
        tags=["time_series", "nonlinear", "neural_network", "forecast", "nnetar"],
        assumptions=["Stationary series, errors with constant variance"],
        pre_conditions=[ORDERED, "Many more observations than weights"],
        failure_modes=[
            FailureMode(
                symptom="Warning that starts did not reach a minimum",
                exception="ConvergenceWarning",
                remedy="Set decay=0.01 or raise max_iter.",
            ),
            too_short("Use fewer hidden units or lags."),
        ],
        not_recommended_when=[
            "The coefficients are of interest: the weights are not identified",
        ],
        alternatives=["star", "tar", "arima"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Reaches the minimum of R nnet 7.3.20 to 1e-7 for three networks "
            f"({PARITY}); gradient by finite differences ({TRUTH}).",
        ],
    ),
]

EVIDENCE = {
    "tar": [PARITY, TRUTH],
    "tar_simulate": [TRUTH],
    "tar_test": [PARITY, TRUTH],
    "prnd_test": [PARITY, TRUTH],
    "star": [PARITY, TRUTH],
    "star_test": [PARITY, TRUTH],
    "stvar": [PARITY, TRUTH],
    "tvecm": [PARITY, TRUTH],
    "tvecm_test": [PARITY, TRUTH],
    "nnar": [PARITY, TRUTH],
}
