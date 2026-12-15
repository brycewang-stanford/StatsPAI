"""Specs: vector ARMA models and their identification, factor models for
panels of series, mixed-frequency and global VARs, structural VECM and the
cointegration test with a level shift."""

from __future__ import annotations

from typing import Any, Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_INCOMPATIBLE = "statspai.MethodIncompatibility"
_INSUFFICIENT = "statspai.DataInsufficient"
_UNIDENTIFIED = "statspai.IdentificationFailure"


def _fail(
    symptom: str, remedy: str, exception: str = _INCOMPATIBLE, alternative: str = ""
) -> FailureMode:
    return FailureMode(
        symptom=symptom, exception=exception, remedy=remedy, alternative=alternative
    )


def _opt(name: str, kind: str, default: Any, text: str, enum: Any = None) -> ParamSpec:
    return ParamSpec(name, kind, False, default, text, enum)


_ALPHA = _opt("alpha", "float", 0.05, "Significance level")
_SERIES = ParamSpec(
    "data", "DataFrame", True, None, "Series in time order, one column each, or array"
)
_COLUMNS = _opt("variables", "list", None, "Columns to use; default all numeric ones")

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="varma",
        category="timeseries",
        description=(
            "Vector ARMA model by conditional or exact Gaussian maximum "
            "likelihood: VARMA(p, q), VMA(q), multiplicative seasonal factors, "
            "the Kronecker echelon form and scalar component models, zero or "
            "linear constraints, missing values. Forecasts, psi and pi "
            "weights, impulse responses with delta-method errors, "
            "autocovariances, portmanteau test. R MTS VARMA / VMA / VMAe / "
            "sVARMA / Kronfit / SCMfit, Stata sspace for the exact likelihood. "
            "The moving average has a plus sign (MTS reports Theta = -M)."
        ),
        params=[
            _SERIES,
            _COLUMNS,
            _opt("p", "int", 0, "Autoregressive order"),
            _opt("q", "int", 0, "Moving-average order"),
            _opt("seasonal", "tuple", None, "(P, Q, s): seasonal orders and period"),
            _opt("trend", "str", "c", "Constant in every equation or none", ["c", "n"]),
            _opt(
                "method",
                "str",
                "conditional",
                "Likelihood given the first rows, or of all rows under "
                "stationarity; prefer 'exact' near a unit moving-average root",
                ["conditional", "exact"],
            ),
            _opt(
                "kronecker",
                "list",
                None,
                "Kronecker indices, one per series, e.g. from sp.kronecker_index",
            ),
            _opt(
                "scm",
                "list",
                None,
                "Orders (p_i, q_i) of the scalar components, from sp.scm_order",
            ),
            _opt(
                "scm_pivots",
                "list",
                None,
                "Series normalised to one in each scalar component",
            ),
            _opt(
                "constraints",
                "dict",
                None,
                "Linear restrictions by coefficient name, e.g. {'y:L1.x': 0}",
            ),
            _opt(
                "missing",
                "str",
                "raise",
                "Refuse missing values, or integrate them out of the likelihood",
                ["raise", "ml"],
            ),
            _opt(
                "startup",
                "str | array",
                "zero",
                "Innovations of the rows a conditional fit conditions on: "
                "'zero', 'recursive' (as MTS) or given values",
            ),
            _opt(
                "factor_order",
                "str",
                "regular",
                "Which factor of a seasonal model stands on the left",
                ["regular", "seasonal"],
            ),
            _opt(
                "vce",
                "str",
                "oim",
                "Observed information, or products of the innovation derivatives",
                ["oim", "eim"],
            ),
            _opt("start", "dict", None, "Starting values by coefficient name"),
            _ALPHA,
            _opt("maxiter", "int", 200, "Iteration limit"),
            _opt("tol", "float", 1e-14, "Bound on half the Newton decrement"),
        ],
        returns="VARMAResult",
        example="sp.varma(df, ['y1', 'y2'], p=1, q=1, method='exact')",
        tags=["varma", "vma", "multivariate", "moving average", "time series"],
        reference="tsay2014multivariate, lutkepohl2005new",
        assumptions=[
            "The series are stationary (difference them first) and the "
            "innovations are serially uncorrelated",
            "With p > 0 and q > 0 the orders leave no common factor",
        ],
        pre_conditions=["Regularly spaced rows in time order"],
        failure_modes=[
            _fail(
                "A warning says the information matrix is nearly singular: the "
                "autoregressive and moving-average parts cancel",
                "Lower p or q, or use kronecker= / scm=.",
                "AssumptionWarning",
                "sp.var",
            ),
            _fail(
                "Too few rows for the number of coefficients",
                "Lower the orders, or restrict coefficients with constraints=.",
                _INSUFFICIENT,
            ),
            _fail(
                "The data contain missing values",
                "Set missing='ml'.",
                _INCOMPATIBLE,
                "sp.varma_impute",
            ),
        ],
        alternatives=["var", "arima", "statespace", "eccm"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: likelihood equal to "
            "MTS 1.2.1 at its estimates (1e-9) for six models; exact "
            "likelihood, estimates, standard errors and forecasts equal to "
            "Stata 18 sspace",
            "tests/test_varma.py: Kalman filter and smoother of statsmodels, "
            "VAR when q = 0, Monte Carlo spread of the estimates",
        ],
    ),
    FunctionSpec(
        name="eccm",
        category="timeseries",
        description=(
            "Extended cross-correlation matrices of Tiao and Tsay: two-way "
            "table of p-values over (p, q) whose triangle of large values "
            "shows the orders of a vector ARMA model. R MTS::Eccm."
        ),
        params=[
            _SERIES,
            _COLUMNS,
            _opt("max_ar", "int", 5, "Largest autoregressive order"),
            _opt("max_ma", "int", 6, "Largest moving-average order"),
            _opt("demean", "bool", True, "Subtract the sample means first"),
            _opt(
                "test",
                "str",
                "tail",
                "All lags from q + 1 to max_ma + 1 jointly, or lag q + 1 alone",
                ["tail", "single"],
            ),
            _ALPHA,
        ],
        returns="ECCMResult",
        example="sp.eccm(df, ['y1', 'y2'], max_ar=3, max_ma=4)",
        tags=["varma", "order selection", "identification", "time series"],
        reference="tsay2014multivariate",
        assumptions=["The series are stationary"],
        pre_conditions=["Regularly spaced rows without missing values"],
        failure_modes=[
            _fail(
                "Too few rows for the iterated regressions",
                "Lower max_ar or max_ma.",
                _INSUFFICIENT,
            ),
            _fail(
                "order is None because every p-value is small",
                "Raise max_ar and max_ma, or difference the series.",
                "",
                "sp.varsoc",
            ),
        ],
        alternatives=["kronecker_index", "scm_order", "varsoc"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: p-values and "
            "correlation matrices equal to MTS::Eccm (1e-9)"
        ],
    ),
    FunctionSpec(
        name="kronecker_index",
        category="timeseries",
        description=(
            "Kronecker indices of a vector time series by canonical "
            "correlations between the future and the past. They determine the "
            "echelon form, a VARMA model without redundant coefficients: "
            "sp.varma(data, kronecker=index). R MTS::Kronid."
        ),
        params=[
            _SERIES,
            _opt(
                "variables",
                "list",
                None,
                "Columns to use; their order matters for the indices",
            ),
            _opt("lags", "int", None, "Lags in the past vector, default ln T + 1"),
            _ALPHA,
        ],
        returns="KroneckerResult",
        example="sp.kronecker_index(df, ['y1', 'y2'], lags=4)",
        tags=["varma", "kronecker index", "echelon form", "canonical correlation"],
        reference="tsay2014multivariate",
        assumptions=["The series are stationary"],
        pre_conditions=["Regularly spaced rows without missing values"],
        failure_modes=[
            _fail(
                "The search runs out of lags before every index is found",
                "Raise lags=, or difference a trending series.",
                _INSUFFICIENT,
            ),
            _fail(
                "The sequential tests keep one index too high by chance",
                "Lower alpha= and compare the fits of sp.varma by BIC.",
                "",
                "sp.scm_order",
            ),
        ],
        alternatives=["scm_order", "eccm", "varma"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: index, statistics "
            "and p-values equal to MTS::Kronid (1e-9)"
        ],
    ),
    FunctionSpec(
        name="scm_order",
        category="timeseries",
        description=(
            "Scalar component models of Tiao and Tsay: orders (p_i, q_i) of "
            "linear combinations of the series and the transformation that "
            "gives them, for a parsimonious VARMA fitted by sp.varma(data, "
            "scm=orders, scm_pivots=pivots). R MTS::SCMid and SCMid2."
        ),
        params=[
            _SERIES,
            _COLUMNS,
            _opt("max_ar", "int", 3, "Largest p searched"),
            _opt("max_ma", "int", 3, "Largest q searched"),
            _opt("h", "int", 0, "Extra lags in the past vector"),
            _ALPHA,
        ],
        returns="SCMResult",
        example="sp.scm_order(df, ['y1', 'y2'], max_ar=2, max_ma=2)",
        tags=["varma", "scalar component", "canonical correlation"],
        reference="tiao1989model, tsay2014multivariate",
        assumptions=["The series are stationary"],
        pre_conditions=["Regularly spaced rows without missing values"],
        failure_modes=[
            _fail(
                "Fewer components than series are found",
                "Raise max_ar, max_ma, or difference the series.",
                "",
                "sp.kronecker_index",
            ),
            _fail(
                "Too few rows for the canonical correlations",
                "Lower max_ar, max_ma or h.",
                _INSUFFICIENT,
            ),
        ],
        alternatives=["kronecker_index", "eccm", "varma"],
        typical_n_min=150,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: the tables of "
            "MTS::SCMid and the orders of MTS::SCMid2"
        ],
    ),
    FunctionSpec(
        name="varma_impute",
        category="timeseries",
        description=(
            "Missing values of a vector ARMA process with known coefficients: "
            "conditional mean given all observed values before and after, "
            "with standard errors and their joint covariance. Whole rows or "
            "single components. R MTS::Vmiss and MTS::Vpmiss."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, None, "Series with NaN where missing"),
            ParamSpec(
                "model",
                "object",
                True,
                None,
                "A fit of sp.varma or sp.var, or a dict with 'sigma' and any of "
                "'ar', 'ma', 'const'",
            ),
            _COLUMNS,
            _opt(
                "method",
                "str",
                "auto",
                "Stationary start, or given the first rows; 'auto' is exact for "
                "a stationary autoregression",
                ["auto", "exact", "conditional"],
            ),
        ],
        returns="VARMAImputeResult",
        example="sp.varma_impute(df_with_gaps, {'ar': [0.5], 'sigma': 1.0})",
        tags=["missing data", "varma", "interpolation", "smoothing"],
        reference="tsay2014multivariate",
        assumptions=[
            "The coefficients are known; their estimation error is not in the "
            "standard errors",
            "Whether a value is missing does not depend on the value",
        ],
        pre_conditions=["At least one missing value"],
        failure_modes=[
            _fail("There is no missing value", "Nothing to impute."),
            _fail(
                "method='exact' with a unit root",
                "Use method='conditional'.",
            ),
        ],
        alternatives=["varma", "statespace", "mice"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: equal to MTS::Vmiss "
            "and Vpmiss",
            "tests/test_varma.py: equal to the conditional mean and covariance "
            "of the joint normal distribution",
        ],
    ),
    FunctionSpec(
        name="reg_var_errors",
        category="timeseries",
        description=(
            "Multivariate regression whose errors follow a vector "
            "autoregression, by conditional maximum likelihood with standard "
            "errors from the observed information. R MTS::REGts."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, None, "Rows in time order"),
            ParamSpec("y", "list", True, None, "Dependent variables"),
            ParamSpec("x", "list", True, None, "Regressors, same in every equation"),
            _opt("lags", "int", 1, "Order of the error autoregression"),
            _opt("intercept", "bool", True, "Constant in every equation"),
            _ALPHA,
            _opt("maxiter", "int", 500, "Iteration limit"),
            _opt("tol", "float", 1e-10, "Bound on the Newton decrement"),
        ],
        returns="RegVARErrorsResult",
        example="sp.reg_var_errors(df, ['y1', 'y2'], ['x1', 'x2'], lags=2)",
        tags=["regression", "serial correlation", "multivariate", "time series"],
        reference="tsay2014multivariate",
        assumptions=[
            "The regressors are strictly exogenous",
            "The errors are a stationary VAR of the given order",
        ],
        pre_conditions=["Regularly spaced rows without missing values"],
        failure_modes=[
            _fail(
                "The errors have a unit root",
                "Difference the data, or model cointegration with sp.vec.",
                "",
                "sp.vec",
            ),
            _fail(
                "Too few rows for the coefficients",
                "Lower lags or drop regressors.",
                _INSUFFICIENT,
            ),
        ],
        alternatives=["var", "arimax", "prais", "sureg"],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: likelihood within "
            "1e-7 and coefficients within 1e-5 of MTS::REGts with wide bounds",
            "tests/test_varma.py: profile likelihood of a single equation",
        ],
    ),
    FunctionSpec(
        name="asymptotic_pca",
        category="timeseries",
        description=(
            "Asymptotic principal components for a panel with more series than "
            "periods (Connor and Korajczyk), from the T x T cross-product "
            "matrix, with the Bai-Ng criteria for the number of factors and an "
            "optional second pass weighted by the idiosyncratic variances. R "
            "MTS::apca."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, None, "T x N panel, rows are periods"),
            _opt("n_factors", "int", None, "Number of factors; default by criterion"),
            _COLUMNS,
            _opt(
                "demean",
                "str",
                "series",
                "Remove the mean of each series, of each period (MTS), or none",
                ["series", "period", "none"],
            ),
            _opt("max_factors", "int", 8, "Largest number in the table of criteria"),
            _opt(
                "criterion",
                "str",
                "ICp2",
                "Bai-Ng criterion that picks the number",
                ["ICp1", "ICp2", "ICp3"],
            ),
            _opt("refine", "bool", False, "Second pass weighted by residual variances"),
        ],
        returns="AsymptoticPCAResult",
        example="sp.asymptotic_pca(returns, n_factors=3)",
        tags=["factor model", "principal components", "asset pricing", "panel"],
        reference="connor1988risk, bai2002determining, tsay2014multivariate",
        assumptions=[
            "Factors are pervasive and idiosyncratic components are at most "
            "weakly correlated across series",
        ],
        pre_conditions=["Balanced panel without missing values"],
        failure_modes=[
            _fail(
                "The criterion picks max_factors",
                "Raise max_factors, or fix n_factors; strong correlation "
                "between idiosyncratic components makes the criteria pick too "
                "many.",
                "",
            ),
            _fail(
                "n_factors is not below min(T, N)",
                "Lower n_factors.",
            ),
        ],
        alternatives=["pca", "constrained_factor", "factor"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: factors and loadings "
            "equal to MTS::apca up to its scale (1e-12)",
            "tests/test_factor_mf_global_var.py: singular value decomposition "
            "and the Bai-Ng formulas",
        ],
    ),
    FunctionSpec(
        name="constrained_factor",
        category="timeseries",
        description=(
            "Factor model with loadings H omega for known columns H (sector "
            "dummies, level and slope of a curve), by least squares, with the "
            "variance explained against unconstrained principal components. "
            "R MTS::hfactor."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, None, "T x N panel, rows are periods"),
            ParamSpec(
                "constraints",
                "DataFrame",
                True,
                None,
                "H, N x m of full column rank, one row per series",
            ),
            _opt("n_factors", "int", 1, "Number of factors, at most m"),
            _COLUMNS,
            _opt("standardize", "bool", True, "Divide each series by its deviation"),
        ],
        returns="ConstrainedFactorResult",
        example="sp.constrained_factor(returns, sector_dummies, n_factors=2)",
        tags=["factor model", "constraints", "principal components"],
        reference="tsai2010constrained, tsay2014multivariate",
        assumptions=["The loadings of every factor are combinations of H"],
        pre_conditions=["Balanced panel without missing values"],
        failure_modes=[
            _fail(
                "H does not have full column rank or the wrong number of rows",
                "Drop redundant columns; give one row per series.",
            ),
            _fail(
                "n_factors exceeds the columns of H",
                "Lower n_factors or add columns to H.",
            ),
        ],
        alternatives=["asymptotic_pca", "pca", "factor"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_varma_parity.py: equal to MTS::hfactor "
            "up to its divisor (1e-12)",
            "tests/test_factor_mf_global_var.py: minimum of the residual sum "
            "of squares by grid search",
        ],
    ),
    FunctionSpec(
        name="mfvar",
        category="timeseries",
        description=(
            "Mixed-frequency VAR in stacked form (Ghysels): the high-frequency "
            "observations inside a low-frequency period are separate variables "
            "of one VAR estimated by least squares. Granger causality across "
            "frequencies and impulse responses in high-frequency time."
        ),
        params=[
            ParamSpec("high", "DataFrame", True, None, "High-frequency series"),
            ParamSpec("low", "DataFrame", True, None, "Low-frequency series"),
            _opt("lags", "int", 1, "Low-frequency lags"),
            _opt("ratio", "int", None, "High periods per low period; inferred"),
            _opt("high_vars", "list", None, "Columns of high to use"),
            _opt("low_vars", "list", None, "Columns of low to use"),
            _opt(
                "order",
                "str",
                "low_last",
                "Position of the low-frequency series, i.e. the Cholesky order",
                ["low_last", "low_first"],
            ),
            _opt(
                "trend",
                "str",
                "c",
                "Constant, constant and trend, or none",
                ["c", "ct", "n"],
            ),
            _ALPHA,
            _opt(
                "se_df",
                "str",
                "stata",
                "Divisor of the innovation covariance, as in sp.var",
                ["stata", "ml", "r", "unbiased"],
            ),
        ],
        returns="MFVARResult",
        example="sp.mfvar(monthly, quarterly, lags=1)",
        tags=["mixed frequency", "var", "midas", "granger causality"],
        reference="ghysels2016macroeconomics",
        assumptions=[
            "Coefficients may differ by sub-period but are constant over time",
            "The stacked vector is stationary, or the lag order covers its "
            "integration",
        ],
        pre_conditions=[
            "Every low-frequency period holds the same number of "
            "high-frequency observations",
        ],
        failure_modes=[
            _fail(
                "A low-frequency period inside the sample lacks observations",
                "Fill the gap, or cut the sample; only incomplete periods at "
                "the ends are dropped.",
            ),
            _fail(
                "Too many stacked variables for the sample",
                "Lower lags or use fewer series.",
                _INSUFFICIENT,
                "sp.midas",
            ),
        ],
        alternatives=["midas", "var", "statespace"],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            "tests/test_factor_mf_global_var.py: least squares on the stacked "
            "vector, Wald test from restricted and unrestricted regressions, "
            "alignment of monthly with calendar and fiscal quarters. Not "
            "compared with an outside implementation.",
        ],
    ),
    FunctionSpec(
        name="gvar",
        category="timeseries",
        description=(
            "Global VAR: a VARX* model per country or unit with weighted "
            "averages of the others as foreign variables, solved for the whole "
            "system. Weak-exogeneity tests, generalised impulse responses with "
            "bootstrap bands, generalised variance decomposition, persistence "
            "profiles, forecasts."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, None, "Long balanced panel"),
            ParamSpec("variables", "list", True, None, "Endogenous variables"),
            ParamSpec(
                "weights",
                "DataFrame",
                True,
                None,
                "Unit by unit; row i weights the partners of i, zero diagonal",
            ),
            ParamSpec("id", "str", True, None, "Column of the unit"),
            ParamSpec("time", "str", True, None, "Column of the period"),
            _opt("lags", "int | dict", 1, "Own lags, one number or {unit: p}"),
            _opt("foreign_lags", "int | dict", 1, "Lags of the foreign variables"),
            _opt(
                "foreign",
                "dict",
                None,
                "{unit: variables} for its foreign variables; [] makes a "
                "dominant unit",
            ),
            _opt(
                "trend",
                "str",
                "c",
                "Deterministic terms of every unit model",
                ["c", "ct", "n"],
            ),
            _ALPHA,
        ],
        returns="GVARResult",
        example=("sp.gvar(df, ['gdp', 'rate'], weights, id='country', time='quarter')"),
        tags=["global var", "gvar", "spillovers", "girf", "macro panel"],
        reference="pesaran2004modeling, dees2007exploring",
        assumptions=[
            "The foreign variables are weakly exogenous for each unit model",
            "The weights are fixed over the sample",
        ],
        pre_conditions=["Balanced panel; every unit has a row in weights"],
        failure_modes=[
            _fail(
                "The weights do not cover the units or have a non-zero diagonal",
                "Give one row and one column per unit with zeros on the diagonal.",
            ),
            _fail(
                "max_root is above one, so responses explode",
                "Lower the lags, drop a foreign variable, or difference the "
                "data; cointegration within units is not imposed.",
                "",
                "sp.vec",
            ),
            _fail(
                "A unit has too few periods for its regressors",
                "Lower lags or foreign_lags.",
                _INSUFFICIENT,
            ),
        ],
        alternatives=["var", "panel_var", "bvar"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            "tests/test_factor_mf_global_var.py: global matrices, responses, "
            "decomposition and persistence profile rebuilt by hand from the "
            "unit regressions. Not compared with an outside implementation.",
        ],
    ),
    FunctionSpec(
        name="svec",
        category="timeseries",
        description=(
            "Structural VECM: permanent and transitory shocks identified by "
            "zeros in the impact matrix and in the long-run matrix, by maximum "
            "likelihood, with asymptotic or bootstrap standard errors, a test "
            "of over-identifying restrictions, impulse responses and variance "
            "decomposition. R vars::SVEC."
        ),
        params=[
            ParamSpec("vec_result", "VECResult", True, None, "A fit of sp.vec"),
            _opt(
                "short_run",
                "array",
                None,
                "K x K: 0 restricts the impact, NaN leaves it free",
            ),
            _opt(
                "long_run",
                "array",
                None,
                "K x K: 0 restricts the permanent effect, NaN leaves it free; "
                "a column of zeros is a transitory shock",
            ),
            _opt("shock_names", "list", None, "Names of the shocks"),
            _opt("reps", "int", 0, "Bootstrap replications"),
            _opt("seed", "int", None, "Seed of the bootstrap"),
            _ALPHA,
            _opt("maxiter", "int", 500, "Scoring iterations per starting value"),
        ],
        returns="SVECResult",
        example=(
            "sp.svec(sp.vec(df, ['y', 'x'], lags=1, rank=1), "
            "long_run=[[np.nan, 0], [np.nan, 0]])"
        ),
        tags=["svec", "structural", "cointegration", "permanent shock", "long run"],
        reference="lutkepohl2005new",
        assumptions=[
            "The cointegration rank and the lag order are right",
            "The structural shocks are uncorrelated",
        ],
        pre_conditions=["A sp.vec fit with rank between 1 and K - 1"],
        failure_modes=[
            _fail(
                "Fewer than K (K - 1) / 2 independent restrictions, or a set "
                "that does not identify B",
                "Add zeros; a column of zeros in long_run counts as K - r.",
                _UNIDENTIFIED,
            ),
            _fail(
                "More transitory shocks than cointegrating relations",
                "At most r columns of long_run can be zero.",
                _INCOMPATIBLE,
            ),
        ],
        alternatives=["svar", "vec", "irf"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_var_extensions_parity.py: impact and "
            "long-run matrices and the overidentification test equal to "
            "vars::SVEC 1.6.1 (1e-8), three deterministic cases",
            "tests/test_vecm_extensions.py: standard errors against the spread "
            "over simulated covariance matrices",
        ],
    ),
    FunctionSpec(
        name="coint_level_shift",
        category="timeseries",
        description=(
            "Cointegration rank test for series with a level shift at an "
            "unknown or known date (Luetkepohl, Saikkonen and Trenkler): the "
            "date is estimated, the deterministic terms are removed by GLS "
            "under each null rank and the trace test is applied. The test that "
            "urca::cajolst is named after; the statistics differ from it (see "
            "the docstring)."
        ),
        params=[
            _SERIES,
            _COLUMNS,
            _opt("lags", "int", 1, "Lagged differences in the VECM"),
            _opt(
                "trend",
                "str",
                "c",
                "Constant, or constant and linear trend, besides the shift",
                ["c", "ct"],
            ),
            _opt(
                "break_date",
                "object",
                None,
                "Index label of the first shifted period; estimated by default",
            ),
            _ALPHA,
        ],
        returns="LevelShiftCointegrationResult",
        example="sp.coint_level_shift(df, ['y', 'x'], lags=1)",
        tags=["cointegration", "structural break", "trace test", "level shift"],
        reference="lutkepohl2004testing, trenkler2007determining",
        assumptions=[
            "One shift in the level at the same date in all series; the "
            "cointegrating relations themselves do not change",
        ],
        pre_conditions=["Two to eight I(1) series, regularly spaced"],
        failure_modes=[
            _fail(
                "break_date is not a label inside the sample",
                "Give the index label of the first period after the shift.",
            ),
            _fail(
                "The sample is too short for the lags",
                "Lower lags.",
                _INSUFFICIENT,
            ),
        ],
        not_recommended_when=[
            "The cointegrating vector itself changes at the break",
        ],
        alternatives=["johansen", "johansen_lrtest", "vec"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            "tests/test_vecm_extensions.py: exact invariance to the shift, "
            "rejection rate without cointegration",
            "tests/reference_parity/test_var_extensions_parity.py: break date "
            "and critical values of urca::cajolst; its statistics are not "
            "matched, by design",
        ],
    ),
]

_PARITY = "tests/reference_parity/"
_VARMA = [_PARITY + "test_varma_parity.py", "tests/test_varma.py"]
_PANELS = "tests/test_factor_mf_global_var.py"
_VECM = [
    _PARITY + "test_var_extensions_parity.py",
    "tests/test_vecm_extensions.py",
]

EVIDENCE: Dict[str, List[str]] = {
    "varma": _VARMA,
    "eccm": _VARMA,
    "kronecker_index": _VARMA,
    "scm_order": _VARMA,
    "varma_impute": _VARMA,
    "reg_var_errors": _VARMA,
    "asymptotic_pca": [_PARITY + "test_varma_parity.py", _PANELS],
    "constrained_factor": [_PARITY + "test_varma_parity.py", _PANELS],
    "mfvar": [_PANELS],
    "gvar": [_PANELS],
    "svec": _VECM,
    "coint_level_shift": _VECM,
}
