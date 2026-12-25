"""Specs of the kernel estimators for several and mixed variables, the
smoothing spline, loess and the orthogonal polynomials."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

_NP = "tests/reference_parity/test_np_kernel_parity.py"
_SMOOTH = "tests/reference_parity/test_smoothers_parity.py"
_BASIS = "tests/reference_parity/test_spline_basis_parity.py"

EVIDENCE = {
    "npregress": ["tests/test_npregress.py", _NP],
    "npdensity": ["tests/test_npdensity.py", _NP],
    "npcdensity": ["tests/test_npdensity.py", _NP],
    "smooth_spline": ["tests/test_smooth_spline_loess.py", _SMOOTH],
    "loess": ["tests/test_smooth_spline_loess.py", _SMOOTH],
    "orthpoly": ["tests/test_bspline_orthpoly.py", _BASIS],
    "orthog": ["tests/test_bspline_orthpoly.py", _BASIS],
}


def _need(name: str, type_: str, text: str) -> ParamSpec:
    return ParamSpec(name, type_, True, description=text)


def _opt(
    name: str, type_: str, default: Any, text: str, enum: Optional[List[Any]] = None
) -> ParamSpec:
    return ParamSpec(name, type_, False, default, text, enum)


_DATA = _need("data", "DataFrame", "One row per observation")
_UNORDERED = _opt(
    "unordered",
    "str | list[str]",
    None,
    "Variables to treat as unordered categories whatever their dtype (text, "
    "categorical and boolean columns are treated so without it)",
)
_ORDERED = _opt(
    "ordered",
    "str | list[str]",
    None,
    "Variables to treat as ordered categories; numeric values set the distance "
    "between categories",
)
_KERNEL = _opt(
    "kernel",
    "str",
    "gaussian",
    "Kernel of the continuous variables; 'epan' is the unit-variance "
    "Epanechnikov of Stata and R np, 'epanechnikov' the one on [-1, 1]",
    [
        "gaussian",
        "epan",
        "epanechnikov",
        "uniform",
        "triangular",
        "biweight",
        "triweight",
        "cosine",
        "parzen",
    ],
)
#: with Stata's cosine, which R np does not have
_KERNEL_NPREGRESS = _opt(
    "kernel",
    "str",
    "gaussian",
    _KERNEL.description + "; 'raised_cosine' is Stata's cosine",
    [*(_KERNEL.enum or []), "raised_cosine"],
)
_ORDER = _opt(
    "order",
    "int",
    2,
    "Order of the kernel; above 2 it takes negative values",
    [2, 4, 6, 8],
)
_UKERNEL = ["li-racine", "aitchison-aitken"]
_OKERNEL = ["li-racine", "wang-van-ryzin", "racine-li-yan"]
_ALPHA = _opt("alpha", "float", 0.05, "One minus the level of the intervals")
_NSTART = _opt(
    "nstart", "int", 4, "Starting points from which the bandwidth search is run"
)
_WEIGHTS = _opt(
    "weights", "str", None, "Column of weights, zero or positive; only ratios matter"
)
_SLOW = FailureMode(
    symptom="Cross-validation takes minutes with more than a few thousand rows",
    exception="",
    remedy="The criterion costs n^2 per evaluation. Use bandwidth='rot', or select "
    "on a subsample of size m and multiply continuous bandwidths by "
    "(m / n)^(1 / (4 + q)).",
    alternative="",
)
_UNSEEN = FailureMode(
    symptom="predict() at a category that is not in the estimation sample",
    exception="MethodIncompatibility",
    remedy="Predict at observed categories only; the kernel has no distance to an "
    "unseen one.",
    alternative="",
)

SPECS = [
    FunctionSpec(
        name="npregress",
        category="nonparametric",
        description=(
            "Kernel regression on several continuous and categorical regressors: "
            "local constant, linear, quadratic or cubic, bandwidths by "
            "cross-validation or AICc, average marginal effects and contrasts "
            "with standard errors, derivatives at every observation, margins at "
            "given values. R np npreg / npregbw, Stata npregress kernel."
        ),
        params=[
            _DATA,
            _need("y", "str", "Outcome"),
            _need("x", "str | list[str]", "Regressors, continuous or categorical"),
            _UNORDERED,
            _ORDERED,
            _opt(
                "degree",
                "int",
                1,
                "Local constant (0, Nadaraya-Watson), linear (1), quadratic or "
                "cubic fit in the continuous regressors",
                [0, 1, 2, 3],
            ),
            _KERNEL_NPREGRESS,
            _ORDER,
            _opt(
                "unordered_kernel",
                "str",
                "li-racine",
                "Kernel of unordered regressors",
                _UKERNEL,
            ),
            _opt(
                "ordered_kernel",
                "str",
                "li-racine",
                "Kernel of ordered regressors",
                _OKERNEL,
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv",
                "'cv' least-squares cross-validation, 'aicc' corrected AIC, 'rot' "
                "rule of thumb, or numbers: one per regressor, in the order of x or "
                "by name (a categorical one takes its smoothing parameter, 0 to 1)",
            ),
            _opt(
                "gradient_bandwidth",
                "str | float | list[float] | dict",
                None,
                "Bandwidths of the derivatives: None uses those of the fit (np), "
                "'cv' gradient-based cross-validation (Stata's default)",
            ),
            _opt(
                "discrete_terms",
                "str",
                "kernel",
                "'kernel': categories enter through their kernel only (np); "
                "'linear': their codes are regressors of the local fit too (Stata)",
                ["kernel", "linear"],
            ),
            _opt(
                "vce",
                "str",
                "robust",
                "Analytic heteroskedasticity-robust standard errors, a pairs "
                "bootstrap at fixed bandwidths, or none",
                ["robust", "bootstrap", "none"],
            ),
            _opt("cluster", "str", None, "Column of clusters for the standard errors"),
            _opt("reps", "int", 200, "Bootstrap replications"),
            _opt("seed", "int", None, "Seed of the bootstrap"),
            _ALPHA,
            _NSTART,
        ],
        returns="NPRegressResult",
        example=(
            'sp.npregress(df, y="lwage", x=["educ", "exper", "female"], '
            'unordered="female")'
        ),
        tags=[
            "kernel regression",
            "nadaraya-watson",
            "local linear",
            "mixed data",
            "cross-validation",
            "marginal effects",
            "gradient",
            "np",
            "stata",
        ],
        reference="li2007nonparametric",
        assumptions=[
            "The regression function is smooth in the continuous regressors",
            "Independent observations, or independent clusters with cluster=",
            "Standard errors take the bandwidths as given and leave out the "
            "smoothing bias",
        ],
        pre_conditions=[
            "Few continuous regressors: precision falls quickly beyond three",
            "Regressors vary; rows with missing values are dropped",
        ],
        failure_modes=[
            FailureMode(
                symptom="Warning that the local fit is not identified at some "
                "observations",
                exception="RuntimeWarning",
                remedy="Too few neighbours within a compact kernel: enlarge the "
                "bandwidth or use kernel='gaussian'.",
                alternative="",
            ),
            FailureMode(
                symptom="A selected bandwidth far beyond the range of its regressor",
                exception="",
                remedy="Not an error: the regressor enters linearly (degree=1) or "
                "is irrelevant (degree=0).",
                alternative="sp.regress",
            ),
            _SLOW,
            _UNSEEN,
        ],
        alternatives=["lpoly", "series", "gam", "lprobust", "regress"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Fits, derivatives, R-squared and the cv / aicc criteria equal R np "
            f"0.70-5 at the same bandwidths ({_NP}).",
            "Estimates, derivatives, margins and cross-validated bandwidths equal "
            "Stata 18 npregress kernel; analytic standard errors are within 8% of "
            f"its bootstrap ({_NP}).",
            "Standard errors against simulated spread in tests/test_npregress.py.",
        ],
    ),
    FunctionSpec(
        name="npdensity",
        category="nonparametric",
        description=(
            "Joint kernel density and distribution function of continuous and "
            "categorical variables, probabilities of cells of categorical "
            "variables, bandwidths by likelihood or least-squares "
            "cross-validation, standard errors. R np npudens / npudensbw / "
            "npudist."
        ),
        params=[
            _DATA,
            _need("x", "str | list[str]", "Variables, continuous or categorical"),
            _UNORDERED,
            _ORDERED,
            _KERNEL,
            _ORDER,
            _opt(
                "unordered_kernel",
                "str",
                "aitchison-aitken",
                "Kernel of unordered variables",
                _UKERNEL,
            ),
            _opt(
                "ordered_kernel",
                "str",
                "racine-li-yan",
                "Kernel of ordered variables; 'racine-li-yan' adds up to one over "
                "the observed categories, the others over all integers",
                _OKERNEL,
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv_ml",
                "'cv_ml' likelihood or 'cv_ls' least-squares cross-validation, "
                "'rot' normal reference, or numbers, one per variable in the order "
                "of x or by name",
            ),
            _ALPHA,
            _NSTART,
        ],
        returns="NPDensityResult",
        example='sp.npdensity(df, ["income", "region"], unordered="region")',
        tags=[
            "kernel density",
            "joint density",
            "mixed data",
            "categorical",
            "cross-validation",
            "np",
        ],
        reference="li2007nonparametric",
        assumptions=[
            "Independent draws",
            "A smooth density in the continuous variables",
            "Standard errors take the bandwidths as given and leave out the "
            "smoothing bias",
        ],
        pre_conditions=["Variables vary; rows with missing values are dropped"],
        failure_modes=[
            FailureMode(
                symptom="bandwidth='cv_ml' with order above 2",
                exception="MethodIncompatibility",
                remedy="Higher-order kernels give negative densities, which have no "
                "likelihood; use 'cv_ls' or order=2.",
                alternative="",
            ),
            FailureMode(
                symptom="Likelihood cross-validation gives a very large bandwidth "
                "with heavy tails or outliers",
                exception="",
                remedy="It is driven by isolated points; use bandwidth='cv_ls'.",
                alternative="",
            ),
            _SLOW,
            _UNSEEN,
        ],
        alternatives=["kdensity", "npcdensity", "histogram"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Densities, distribution function and both criteria equal R np 0.70-5 "
            "at the same bandwidths (the criteria with the Li-Racine ordered "
            f"kernel; {_NP}).",
            "Standard errors against simulated spread in tests/test_npdensity.py.",
        ],
    ),
    FunctionSpec(
        name="npcdensity",
        category="nonparametric",
        description=(
            "Conditional kernel density, distribution function, quantiles and "
            "choice probabilities of y given continuous and categorical "
            "regressors, bandwidths by likelihood, least-squares or "
            "distribution cross-validation, standard errors. R np npcdens / "
            "npcdist / npqreg / npconmode."
        ),
        params=[
            _DATA,
            _need("y", "str | list[str]", "Response(s), continuous or categorical"),
            _need("x", "str | list[str]", "Regressors, continuous or categorical"),
            _UNORDERED,
            _ORDERED,
            _KERNEL,
            _ORDER,
            _opt(
                "unordered_kernel",
                "str",
                "aitchison-aitken",
                "Kernel of unordered variables",
                _UKERNEL,
            ),
            _opt(
                "ordered_kernel",
                "str",
                "racine-li-yan",
                "Kernel of ordered variables",
                _OKERNEL,
            ),
            _opt(
                "bandwidth",
                "str | float | list[float] | dict",
                "cv_ml",
                "'cv_ml' likelihood, 'cv_ls' least-squares, 'cv_cdf' "
                "cross-validation of the distribution function (for cdf() and "
                "quantile()), 'rot' normal reference, or numbers in the order y "
                "then x or by name",
            ),
            _ALPHA,
            _NSTART,
        ],
        returns="NPConditionalDensityResult",
        example='sp.npcdensity(df, y="wage", x=["educ"], bandwidth="cv_cdf")',
        tags=[
            "conditional density",
            "conditional distribution",
            "conditional quantile",
            "kernel",
            "mixed data",
            "np",
        ],
        reference="hall2004cross",
        assumptions=[
            "Independent draws",
            "The conditional density is smooth in y and in the continuous "
            "regressors",
            "Standard errors take the bandwidths as given and leave out the "
            "smoothing bias",
        ],
        pre_conditions=["Variables vary; rows with missing values are dropped"],
        failure_modes=[
            FailureMode(
                symptom="quantile() with a categorical response or order above 2",
                exception="MethodIncompatibility",
                remedy="Quantiles invert a monotone distribution function: use one "
                "continuous response and order=2, or probabilities().",
                alternative="sp.qreg",
            ),
            FailureMode(
                symptom="bandwidth='cv_ml' with order above 2",
                exception="MethodIncompatibility",
                remedy="Use 'cv_ls' or order=2.",
                alternative="",
            ),
            FailureMode(
                symptom="'cv_ls' or 'cv_cdf' takes minutes beyond 1,000 rows",
                exception="",
                remedy="They cost n^3 per evaluation. Use 'cv_ml' (n^2), or select "
                "on a subsample of size m and multiply continuous bandwidths by "
                "(m / n)^(1 / (4 + q)).",
                alternative="",
            ),
            _UNSEEN,
        ],
        alternatives=["npdensity", "npregress", "qreg"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Densities, distribution function and the cv_ml / cv_cdf criteria equal "
            "R np 0.70-5 at the same bandwidths; np's cv.ls criterion differs from "
            "the published one and is reproduced only with its own convention "
            f"({_NP}).",
            "Standard errors of density, distribution function and quantile against "
            "simulated spread in tests/test_npdensity.py.",
        ],
    ),
    FunctionSpec(
        name="smooth_spline",
        category="nonparametric",
        description=(
            "Cubic smoothing spline with the smoothing parameter from generalised "
            "or leave-one-out cross-validation, or from given degrees of freedom, "
            "lambda or spar; predictions and derivatives at new points with "
            "Bayesian intervals. R smooth.spline."
        ),
        params=[
            _DATA,
            _need("y", "str", "Outcome"),
            _need("x", "str", "Numeric regressor"),
            _opt(
                "df",
                "float",
                None,
                "Effective degrees of freedom wanted, above 2 (a straight line)",
            ),
            _opt(
                "lam",
                "float",
                None,
                "Smoothing parameter for x rescaled to [0, 1] (R lambda)",
            ),
            _opt(
                "spar",
                "float",
                None,
                "Smoothing parameter on R's spar scale; give at most one of df, lam "
                "and spar",
            ),
            _opt(
                "criterion",
                "str",
                "gcv",
                "What selects the smoothing when none of them is given",
                ["gcv", "cv"],
            ),
            _WEIGHTS,
            _opt(
                "nknots",
                "int | str",
                None,
                "Number of knots: None for R's rule (all distinct values below 50, "
                "fewer beyond), 'all', or a number",
            ),
            _opt(
                "convention",
                "str",
                "exact",
                "'r' uses the constant 0.333 that R has in place of 1/3 in the "
                "penalty, to reproduce its numbers",
                ["exact", "r"],
            ),
            _ALPHA,
        ],
        returns="SmoothSplineResult",
        example='sp.smooth_spline(df, y="temp", x="year", df=8)',
        tags=[
            "smoothing spline",
            "penalized",
            "generalized cross-validation",
            "trend",
            "derivative",
            "smooth.spline",
        ],
        reference="craven1978smoothing",
        assumptions=[
            "The regression function has a square-integrable second derivative",
            "Uncorrelated errors when the criterion selects the smoothing",
            "Intervals cover the function at their level on average over x",
        ],
        pre_conditions=["At least four distinct values of x"],
        failure_modes=[
            FailureMode(
                symptom="The spline follows the noise of a time series",
                exception="",
                remedy="Cross-validation undersmooths under positive "
                "autocorrelation; fix df=.",
                alternative="sp.lowess",
            ),
            FailureMode(
                symptom="Warning that the criterion is smallest at the end of the "
                "range searched",
                exception="ConvergenceWarning",
                remedy="The data support a straight line or interpolation; compare "
                "with a fixed df= such as 4.",
                alternative="sp.regress",
            ),
            FailureMode(
                symptom="Fewer than four distinct values of x",
                exception="DataInsufficient",
                remedy="Fit group means or a polynomial.",
                alternative="sp.regress",
            ),
        ],
        alternatives=["gam", "lowess", "loess", "mkspline", "lpoly"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "lambda, df, both criteria, predictions and derivatives equal R "
            "smooth.spline with convention='r', and the default convention differs "
            f"by the constant in the penalty ({_SMOOTH}).",
            "The exact convention equals scipy's make_smoothing_spline; average "
            "coverage of the intervals by simulation "
            "(tests/test_smooth_spline_loess.py).",
        ],
    ),
    FunctionSpec(
        name="loess",
        category="nonparametric",
        description=(
            "Local polynomial regression on a share of nearest neighbours, one or "
            "more numeric regressors, optional robust iterations, predictions "
            "with exact standard errors. R loess (degree 0 to 2, family, "
            "normalize, surface)."
        ),
        params=[
            _DATA,
            _need("y", "str", "Outcome"),
            _need("x", "str | list[str]", "Numeric regressor(s)"),
            _opt(
                "span",
                "float",
                0.75,
                "Share of the observations in each local fit; may exceed 1",
            ),
            _opt(
                "degree",
                "int",
                2,
                "Degree of the local polynomial",
                [0, 1, 2],
            ),
            _opt(
                "family",
                "str",
                "gaussian",
                "'symmetric' reweights by bisquare residual weights (robust)",
                ["gaussian", "symmetric"],
            ),
            _WEIGHTS,
            _opt(
                "normalize",
                "bool",
                True,
                "With several regressors, divide each by its 10% trimmed standard "
                "deviation",
            ),
            _opt(
                "surface",
                "str",
                None,
                "'interpolate' blends local fits at k-d tree vertices (R's default; "
                "one regressor), 'direct' fits at every point (default with several)",
                ["interpolate", "direct"],
            ),
            _opt(
                "cell",
                "float",
                0.2,
                "Cells of the k-d tree hold at most n * span * cell observations",
            ),
            _opt("iterations", "int", 4, "Passes of the robust fit"),
            _ALPHA,
        ],
        returns="LoessResult",
        example='sp.loess(df, y="price", x="mileage", span=0.5, degree=2)',
        tags=[
            "loess",
            "local regression",
            "nearest neighbours",
            "robust",
            "smoothing",
            "scatterplot",
        ],
        reference="cleveland1988locally",
        assumptions=[
            "The regression function is smooth",
            "Homoskedastic uncorrelated errors for the standard errors",
            "Intervals leave out the smoothing bias",
        ],
        pre_conditions=[
            "At least (number of coefficients) observations in n * span",
            "Regressors on a comparable scale, or normalize=True",
        ],
        failure_modes=[
            FailureMode(
                symptom="Local fits of too few observations for their coefficients",
                exception="DataInsufficient",
                remedy="Increase span or lower degree.",
                alternative="",
            ),
            FailureMode(
                symptom="Standard errors asked for with family='symmetric'",
                exception="MethodIncompatibility",
                remedy="The robust fit is not linear in y; bootstrap it.",
                alternative="sp.bootstrap",
            ),
            FailureMode(
                symptom="Missing predictions outside the range of the data",
                exception="",
                remedy="The interpolated surface does not extrapolate; use "
                "surface='direct' if a fit there is wanted.",
                alternative="",
            ),
        ],
        alternatives=["lowess", "lpoly", "npregress", "smooth_spline"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "Fits, predictions, standard errors, sigma, enp and degrees of freedom "
            "equal R loess with statistics='exact' in 13 settings, two and three "
            f"regressors included (surface='direct' there; {_SMOOTH}).",
            "Standard errors against simulated spread in "
            "tests/test_smooth_spline_loess.py.",
        ],
    ),
    FunctionSpec(
        name="orthpoly",
        category="regression",
        description=(
            "Orthogonal polynomials of a variable, with the matrix that maps "
            "their coefficients to those of the powers. Stata orthpoly."
        ),
        params=[
            _DATA,
            _need("variable", "str", "The variable"),
            _opt(
                "degree",
                "int",
                1,
                "Highest degree, below the number of distinct values",
            ),
            _WEIGHTS,
            _opt("prefix", "str", None, "Column-name stub; default <variable>_op"),
        ],
        returns="pd.DataFrame",
        example='sp.orthpoly(df, "age", degree=3)',
        tags=["orthogonal polynomials", "polynomial regression", "basis", "stata"],
        reference="",
        assumptions=["Columns are orthogonal in the rows used, with the weights given"],
        pre_conditions=["More distinct values than the degree"],
        failure_modes=[
            FailureMode(
                symptom="Degree not below the number of distinct values",
                exception="DataInsufficient",
                remedy="Lower the degree, or use indicators of the values.",
                alternative="",
            ),
            FailureMode(
                symptom="Columns not orthogonal in the regression sample",
                exception="",
                remedy="Rows were dropped after the polynomials were built; build "
                "them on the estimation sample.",
                alternative="",
            ),
        ],
        alternatives=["orthog", "mkspline", "fracpoly"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            "Columns and coefficient matrix equal Stata 18 orthpoly, with and "
            f"without frequency weights ({_BASIS}).",
            "Gram matrix and mapping in tests/test_bspline_orthpoly.py.",
        ],
    ),
    FunctionSpec(
        name="orthog",
        category="regression",
        description=(
            "Orthogonalise variables in the order given (Gram-Schmidt), with the "
            "triangular matrix that maps them back. Stata orthog."
        ),
        params=[
            _DATA,
            _need("variables", "str | list[str]", "Variables in order"),
            _WEIGHTS,
            _opt("prefix", "str", "q", "Column-name stub"),
        ],
        returns="pd.DataFrame",
        example='sp.orthog(df, ["educ", "exper", "tenure"])',
        tags=["orthogonalization", "gram-schmidt", "collinearity", "stata"],
        reference="",
        assumptions=[
            "The order matters: each column is the part not explained by those before"
        ],
        pre_conditions=["No variable is a linear combination of earlier ones"],
        failure_modes=[
            FailureMode(
                symptom="A variable is a linear combination of those before it",
                exception="MethodIncompatibility",
                remedy="Drop the variable named in the message.",
                alternative="",
            ),
            FailureMode(
                symptom="Coefficients read as effects of the original variables",
                exception="",
                remedy="Map them back with .attrs['R'], or regress on the originals.",
                alternative="sp.regress",
            ),
        ],
        alternatives=["orthpoly", "pca"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            f"Columns and matrix equal Stata 18 orthog ({_BASIS}).",
            "Gram-Schmidt identities in tests/test_bspline_orthpoly.py.",
        ],
    ),
]
