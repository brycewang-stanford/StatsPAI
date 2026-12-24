"""Specs: seasonal and trend-robust unit-root tests, lagged regression and
signal extraction, hidden Markov models and long memory."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FunctionSpec, ParamSpec
from .p13 import _DATA, _PARITY, _SHORT, _Y, _fail

_ALPHA = ParamSpec("alpha", "float", False, 0.05, "Significance level")

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="hegy_test",
        category="timeseries",
        description=(
            "HEGY test for seasonal unit roots (quarterly, monthly or any even "
            "period): separate statistics for the roots at frequency zero, at "
            "the half-year frequency and at each pair of seasonal frequencies, "
            "and joint F tests, with p-values simulated for the sample size, "
            "deterministic terms and lags at hand. R uroot::hegy.test, Stata "
            "hegy4 (SSC)."
        ),
        params=[
            _Y,
            ParamSpec(
                "period",
                "int",
                False,
                None,
                "Observations per year, even; read from a dated index when omitted",
            ),
            _DATA,
            ParamSpec(
                "trend",
                "str",
                False,
                "cs",
                "Deterministic terms: none, constant, constant and trend, "
                "constant and seasonal dummies, all three",
                ["n", "c", "ct", "cs", "cts"],
            ),
            ParamSpec(
                "lags",
                "int | str",
                False,
                "aic",
                "Lags of the seasonal difference, or the criterion that picks them",
                ["aic", "bic", "aicc"],
            ),
            ParamSpec("max_lags", "int", False, None, "Largest lag of the search"),
            _ALPHA,
            ParamSpec("n_sim", "int", False, 4000, "Simulated series under the null"),
            ParamSpec("seed", "int", False, 0, "Seed of the simulation"),
        ],
        returns="HEGYResult",
        example='sp.hegy_test(y, period=4, trend="cts")',
        tags=[
            "unit root",
            "seasonal unit root",
            "seasonality",
            "hegy",
            "seasonal difference",
            "quarterly",
            "monthly",
        ],
        reference="hylleberg1990seasonal; beaulieu1993seasonal",
        assumptions=[
            "Errors are white noise after the lags of the seasonal difference"
        ],
        pre_conditions=["Several complete years without gaps"],
        failure_modes=[
            _fail(
                "The period is odd, unknown or below 2",
                "Pass period=4 for quarters or period=12 for months.",
            ),
            _fail(
                "Too few observations for the regression",
                "Fewer lags, or a longer series.",
                _SHORT,
                "sp.unitroot",
            ),
        ],
        alternatives=["unitroot", "schmidt_phillips_test", "arima"],
        typical_n_min=40,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_hegy_parity.py: statistics and coefficients of "
            "uroot::hegy.test for every choice of deterministic terms",
            "tests/test_hegy.py: each filter keeps one frequency, invariance to "
            "the deterministic terms, planted roots are found",
        ],
    ),
    FunctionSpec(
        name="schmidt_phillips_test",
        category="timeseries",
        description=(
            "Schmidt-Phillips LM test for a unit root around a polynomial "
            "trend of degree 1 to 4, tau and rho statistics with a long-run "
            "variance correction and simulated p-values. The trend means the "
            "same under the null and the alternative. R urca::ur.sp."
        ),
        params=[
            _Y,
            ParamSpec("degree", "int", False, 1, "Degree of the trend, 1 to 4"),
            _DATA,
            ParamSpec(
                "lags",
                "int | str",
                False,
                "auto",
                "Autocovariances in the long-run variance (Bartlett); 'auto' is "
                "floor(4 (n / 100)^(1/4))",
            ),
            _ALPHA,
            ParamSpec("n_sim", "int", False, 20000, "Simulated series under the null"),
            ParamSpec("seed", "int", False, 0, "Seed of the simulation"),
        ],
        returns="SchmidtPhillipsResult",
        example="sp.schmidt_phillips_test(y, degree=1)",
        tags=["unit root", "trend", "schmidt-phillips", "lm test", "ur.sp"],
        reference="schmidt1992lm",
        assumptions=["The trend is a polynomial of known degree without breaks"],
        pre_conditions=["A single series without gaps"],
        failure_modes=[
            _fail(
                "degree outside 1 to 4, or a negative number of lags",
                "degree=1 is a linear trend.",
            ),
            _fail(
                "A series that is too short or an exact polynomial",
                "Check the column.",
                _SHORT,
            ),
        ],
        alternatives=["unitroot", "zivot_andrews", "hegy_test"],
        typical_n_min=25,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_schmidt_phillips_parity.py: statistics of "
            "urca::ur.sp and the tables of the article",
            "tests/test_schmidt_phillips.py: invariance to the trend, size, power",
        ],
    ),
    FunctionSpec(
        name="lagged_regression",
        category="timeseries",
        description=(
            "Lagged regression of one series on another from their smoothed "
            "cross-spectrum: impulse-response coefficients at lags and leads, "
            "the fitted equation and its mean squared error. R astsa::LagReg."
        ),
        params=[
            _Y,
            ParamSpec(
                "x",
                "array | Series | str",
                True,
                description="Input series, of the length of y",
            ),
            _DATA,
            ParamSpec(
                "spans", "int | list", False, (3, 3), "Widths of the Daniell smoothers"
            ),
            ParamSpec(
                "n_terms",
                "int",
                False,
                40,
                "Frequencies of the inverse transform, even",
            ),
            ParamSpec(
                "threshold",
                "float",
                False,
                0.0,
                "Coefficients not above it stay out of the fitted equation",
            ),
            ParamSpec(
                "lags",
                "str",
                False,
                "past",
                "Side that enters the fitted equation",
                ["past", "future", "both"],
            ),
            ParamSpec(
                "ends",
                "str",
                False,
                "interpolate",
                "Response at frequency zero: interpolated, or left out as astsa "
                "does",
                ["interpolate", "astsa"],
            ),
            ParamSpec(
                "detrend",
                "str",
                False,
                "linear",
                "Removed from both series first",
                ["linear", "mean", "none"],
            ),
            ParamSpec("taper", "float", False, 0.0, "Share of a split cosine taper"),
        ],
        returns="LaggedRegressionResult",
        example="sp.lagged_regression(recruits, soi, spans=15, n_terms=32)",
        tags=[
            "lagged regression",
            "impulse response",
            "cross-spectrum",
            "transfer function",
            "LagReg",
            "frequency domain",
        ],
        reference="shumway2017time",
        assumptions=["Both series are jointly stationary after detrending"],
        pre_conditions=["Equal length, same spacing, no gaps"],
        failure_modes=[
            _fail(
                "n_terms is odd or larger than the series allows",
                "Use an even n_terms, at most the length of the series.",
            ),
            _fail("The two series have different lengths", "Align them by date first."),
        ],
        alternatives=["arimax", "ardl", "cross_spectrum"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_spectral_filter_parity.py: coefficients of "
            "astsa::LagReg with ends='astsa'",
            "tests/test_spectral_filter.py: recovery of a known response",
        ],
    ),
    FunctionSpec(
        name="extract_signal",
        category="timeseries",
        description=(
            "Symmetric linear filter that keeps a band of frequencies of a "
            "series (seasonal extraction, business-cycle band, low pass), or "
            "any frequency response given as a function, with the attained "
            "gain. R astsa::SigExtract."
        ),
        params=[
            _Y,
            ParamSpec(
                "band",
                "tuple | callable",
                False,
                (0.0, 0.05),
                "Frequencies kept, in cycles per unit of frequency=, or a "
                "function from frequency to gain",
            ),
            _DATA,
            ParamSpec("n_terms", "int", False, 50, "Terms of the filter, even"),
            ParamSpec("taper", "bool", False, True, "Cosine taper of the coefficients"),
            ParamSpec(
                "keep_zero",
                "bool",
                False,
                True,
                "Count frequency zero in the design; astsa leaves it out",
            ),
            ParamSpec(
                "frequency", "float", False, 1.0, "Observations per unit of time"
            ),
        ],
        returns="SignalExtractionResult",
        example="sp.extract_signal(soi, band=(0, 0.05))",
        tags=["filter", "band pass", "low pass", "signal extraction", "SigExtract"],
        reference="shumway2017time",
        assumptions=["Signal and noise occupy different frequencies"],
        pre_conditions=["Longer than the filter, without gaps"],
        failure_modes=[
            _fail(
                "A band outside zero to half the sampling frequency",
                "Give cycles per observation between 0 and 0.5, or set frequency=.",
            ),
            _fail(
                "The filter is longer than the series",
                "Lower n_terms.",
                _SHORT,
                "sp.tsfilter",
            ),
        ],
        alternatives=["tsfilter", "periodogram"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_spectral_filter_parity.py: coefficients, series and "
            "gain of astsa::SigExtract with keep_zero=False",
            "tests/test_spectral_filter.py: gain of the filter inside and "
            "outside the band",
        ],
    ),
    FunctionSpec(
        name="hmm",
        category="timeseries",
        description=(
            "Hidden Markov model with normal or Poisson observations by "
            "maximum likelihood (EM and a Newton-type finish from several "
            "starts): state means, transition matrix with standard errors, "
            "filtered and smoothed state probabilities, Viterbi path, expected "
            "durations and forecasts. R depmixS4 and HiddenMarkov."
        ),
        params=[
            _Y,
            ParamSpec("n_states", "int", False, 2, "Number of states"),
            _DATA,
            ParamSpec(
                "family",
                "str",
                False,
                "gaussian",
                "Distribution within a state",
                ["gaussian", "poisson"],
            ),
            ParamSpec(
                "variance",
                "str",
                False,
                "state",
                "Normal model: a variance for each state or a common one",
                ["state", "common"],
            ),
            ParamSpec(
                "initial",
                "str",
                False,
                "free",
                "First state: estimated, or drawn from the stationary "
                "distribution of the chain",
                ["free", "stationary"],
            ),
            ParamSpec("n_starts", "int", False, 20, "Starting values of EM"),
            ParamSpec("seed", "int", False, 0, "Seed of the starting values"),
            ParamSpec("tol", "float", False, 1e-10, "Relative gain that ends EM"),
            ParamSpec("maxiter", "int", False, 2000, "EM iterations per start"),
        ],
        returns="HMMResult",
        example='sp.hmm(counts, 2, family="poisson")',
        tags=[
            "hidden markov",
            "hmm",
            "latent states",
            "viterbi",
            "baum-welch",
            "em",
            "regime",
            "count time series",
        ],
        reference="baum1970maximization; rabiner1989tutorial; viterbi1967error",
        assumptions=[
            "The state follows a first-order Markov chain with constant transitions",
            "Observations are independent given the states",
        ],
        pre_conditions=[
            "Regular spacing; missing values are allowed and carry no information",
            "Non-negative integers for family='poisson'",
        ],
        failure_modes=[
            _fail(
                "The variance of one state goes to zero on repeated values",
                "Use fewer states, variance='common', or family='poisson' for "
                "counts.",
                "statspai.ConvergenceFailure",
            ),
            _fail(
                "Too few distinct values or observations for the states",
                "Use fewer states.",
                _SHORT,
            ),
            _fail(
                "Counts that are negative or not whole numbers",
                "Use family='gaussian'.",
            ),
        ],
        not_recommended_when=[
            "Choosing the number of states by a chi-squared likelihood-ratio test: "
            "its usual distribution does not hold; compare AIC and BIC",
        ],
        alternatives=["mswitch", "fmm", "statespace"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_hmm_parity.py: log likelihood, estimates, standard "
            "errors and smoothed probabilities of depmixS4; likelihood and "
            "Viterbi path of HiddenMarkov",
            "tests/test_hmm.py: recursions against enumeration of all paths, "
            "equality with sp.mswitch, calibrated standard errors",
        ],
    ),
    FunctionSpec(
        name="rescaled_range_test",
        category="timeseries",
        description=(
            "Lo's modified rescaled-range (R/S) test of short against long "
            "memory, with exact asymptotic p-values and Andrews' automatic lag; "
            "lags=0 is the classical statistic of Hurst and Mandelbrot. Stata "
            "lomodrs (SSC)."
        ),
        params=[
            _Y,
            ParamSpec(
                "lags",
                "int | str",
                False,
                "auto",
                "Autocovariances in the long-run variance (Bartlett weights)",
            ),
            _DATA,
            _ALPHA,
            ParamSpec(
                "convention",
                "str",
                False,
                "article",
                "Sample of the statistic: all n observations, or the last "
                "n - q as Stata lomodrs",
                ["article", "stata"],
            ),
        ],
        returns="RescaledRangeResult",
        example="sp.rescaled_range_test(returns)",
        tags=[
            "long memory",
            "hurst",
            "rescaled range",
            "r/s",
            "lo test",
            "persistence",
            "fractional integration",
        ],
        reference=("lo1991long; andrews1991heteroskedasticity; teverovsky1999critical"),
        assumptions=["Stationary with finite variance, and no break in the mean"],
        pre_conditions=["Returns or differences, not an integrated series"],
        failure_modes=[
            _fail("lags is not below the sample size", "Use lags='auto'."),
            _fail("A short or constant series", "Check the column.", _SHORT),
        ],
        not_recommended_when=[
            "A single choice of lags: long windows absorb long memory, so report "
            "several"
        ],
        alternatives=["smoothed_gph", "gph", "arfima"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_long_memory_parity.py: long-run variance of "
            "urca::ur.kpss, statistic of Stata lomodrs after its sample "
            "convention",
            "tests/test_long_memory.py: the published table, size, power",
        ],
    ),
    FunctionSpec(
        name="smoothed_gph",
        category="timeseries",
        description=(
            "Reisen's estimate of the memory parameter d: the log-periodogram "
            "regression on a spectrum smoothed with a Parzen lag window. R "
            "fracdiff::fdSperio."
        ),
        params=[
            _Y,
            ParamSpec(
                "bandwidth", "float", False, 0.5, "floor(n^bandwidth) frequencies"
            ),
            ParamSpec("beta", "float", False, 0.9, "Lag window cut at floor(n^beta)"),
            _DATA,
            ParamSpec("m", "int", False, None, "Number of frequencies instead"),
            ParamSpec("lag", "int", False, None, "Truncation point instead"),
        ],
        returns="SmoothedGPHResult",
        example="sp.smoothed_gph(x, beta=0.9)",
        tags=["long memory", "fractional integration", "gph", "fdSperio", "reisen"],
        reference="reisen1994estimation; geweke1983estimation",
        assumptions=["Stationary with -0.5 < d < 0.5"],
        pre_conditions=["No gaps"],
        failure_modes=[
            _fail(
                "Too few or too many frequencies, or a lag beyond the series",
                "Leave bandwidth and beta at their defaults.",
            ),
            _fail("A short or constant series", "Check the column.", _SHORT),
        ],
        not_recommended_when=[
            "A test of d = 0: its standard errors ignore the correlation between "
            "smoothed frequencies"
        ],
        alternatives=["gph", "arfima", "rescaled_range_test"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_long_memory_parity.py: estimate and standard errors "
            "of fracdiff::fdSperio",
            "tests/test_long_memory.py: less variable than sp.gph, shrinks with "
            "a short window",
        ],
    ),
    FunctionSpec(
        name="arfima_simulate",
        category="timeseries",
        description=(
            "Exact simulation of stationary ARFIMA(p, d, q) series by "
            "circulant embedding, or from given shocks of any distribution. R "
            "fracdiff::fracdiff.sim."
        ),
        params=[
            ParamSpec("n", "int", True, description="Length of each series"),
            ParamSpec("d", "float", False, 0.0, "Memory parameter in (-0.5, 0.5)"),
            ParamSpec("ar", "float | list", False, (), "1 - ar1 B - ..."),
            ParamSpec("ma", "float | list", False, (), "1 + ma1 B + ..."),
            ParamSpec("mean", "float", False, 0.0, "Mean of the series"),
            ParamSpec("sigma", "float", False, 1.0, "S.d. of the innovations"),
            ParamSpec("n_series", "int", False, 1, "Number of series"),
            ParamSpec(
                "innovations",
                "array",
                False,
                None,
                "Standardised shocks in place of normal draws",
            ),
            ParamSpec("seed", "int", False, None, "Seed"),
        ],
        returns="numpy.ndarray",
        example="sp.arfima_simulate(1000, 0.3, ar=0.5, seed=1)",
        tags=["simulation", "long memory", "arfima", "fractional noise"],
        reference=("hosking1981fractional; davies1987tests; craigmile2003simulating"),
        assumptions=["Stationary and invertible process"],
        pre_conditions=["-0.5 < d < 0.5"],
        failure_modes=[
            _fail(
                "d outside (-0.5, 0.5)",
                "Simulate d - 1 and cumulate with np.cumsum.",
            ),
            _fail(
                "An autoregression with a root on or inside the unit circle",
                "Use coefficients of a stationary process.",
            ),
        ],
        alternatives=["arfima", "tar_simulate"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_long_memory_parity.py: the series of "
            "fracdiff::fracdiff.sim from the same shocks",
            "tests/test_long_memory.py: covariance of the circulant draw equals "
            "the theoretical one to 1e-12; Cholesky factor",
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "hegy_test": [_PARITY + "test_hegy_parity.py", "tests/test_hegy.py"],
    "schmidt_phillips_test": [
        _PARITY + "test_schmidt_phillips_parity.py",
        "tests/test_schmidt_phillips.py",
    ],
    "lagged_regression": [
        _PARITY + "test_spectral_filter_parity.py",
        "tests/test_spectral_filter.py",
    ],
    "extract_signal": [
        _PARITY + "test_spectral_filter_parity.py",
        "tests/test_spectral_filter.py",
    ],
    "hmm": [_PARITY + "test_hmm_parity.py", "tests/test_hmm.py"],
    "rescaled_range_test": [
        _PARITY + "test_long_memory_parity.py",
        "tests/test_long_memory.py",
    ],
    "smoothed_gph": [
        _PARITY + "test_long_memory_parity.py",
        "tests/test_long_memory.py",
    ],
    "arfima_simulate": [
        _PARITY + "test_long_memory_parity.py",
        "tests/test_long_memory.py",
    ],
}
