"""Specs of P11: disease rates, spatial error models, rwtest, DEA and StoNED.

``params`` stays empty on purpose: names, defaults, choices and descriptions
are read from the signatures and the ``Parameters`` sections.
"""

from __future__ import annotations

from typing import Any, List, Tuple

from ..registry import FailureMode, FunctionSpec

_ESDA = "tests/reference_parity/test_spatial_rates_esda_R_parity.py"
_PANEL = "tests/reference_parity/test_spatial_panel_serial_R_parity.py"
_DEA = "tests/reference_parity/test_dea_R_parity.py"
_ESDA2 = "tests/test_spatial_rates_esda.py"
_PANEL2 = "tests/test_spatial_panel_serial.py"
_DEA2 = "tests/test_dea_stoned.py"


def _modes(*rows: Tuple[str, str, str, str]) -> List[FailureMode]:
    return [
        FailureMode(symptom=s, exception=e, remedy=r, alternative=a)
        for s, e, r, a in rows
    ]


def _spec(name: str, notes: str, **kw: Any) -> FunctionSpec:
    return FunctionSpec(
        name=name,
        params=[],
        validation_status="validated",
        validation_notes=[notes],
        **kw,
    )


SPECS = [
    _spec(
        "eb_rates",
        _ESDA + ": EBest, EBlocal and probmap of spdep equal to 1e-10, "
        "empbaysmooth and lognormalEB of DCluster to 1e-9 at their fixed point",
        category="spatial",
        description=(
            "Empirical Bayes smoothing of rates for small areas (R "
            "spdep::EBest, EBlocal, probmap; DCluster::empbaysmooth, "
            "lognormalEB): shrinks cases / population towards the overall or "
            "the neighbourhood rate, more where the population is small, and "
            "returns the Poisson tail probabilities of a probability map."
        ),
        returns="EBRatesResult",
        example='sp.eb_rates(df["cases"], df["population"]).table',
        tags=["spatial", "disease mapping", "rates", "empirical bayes", "smoothing"],
        reference="marshall1991mapping",
        assumptions=[
            "Counts are Poisson (or binomial) given the rate of the area",
            "The true rates of the areas come from one distribution, or from "
            "one distribution per neighbourhood with method='local'",
        ],
        pre_conditions=[
            "cases are counts of events, not rates",
            "population (or expected) is positive in every area",
        ],
        failure_modes=_modes(
            (
                "Every smoothed rate equals the overall rate",
                "",
                "The variance between areas is estimated as zero: the raw rates "
                "vary no more than Poisson noise does. Report the overall rate.",
                "sp.eb_moran",
            ),
            (
                "The gamma model has no solution",
                "ConvergenceFailure",
                "The relative risks vary less than the Poisson model implies; "
                "use method='global'.",
                "",
            ),
            (
                "population= and expected= both given",
                "MethodIncompatibility",
                "population= gives rates, expected= gives relative risks.",
                "",
            ),
        ),
        alternatives=["eb_moran", "moran_local"],
        typical_n_min=20,
    ),
    _spec(
        "eb_moran",
        _ESDA + ": standardised rates and statistic equal spdep EBImoran.mc to "
        "1e-12, p-values within Monte Carlo error",
        category="spatial",
        description=(
            "Moran's I for rates with unequal populations, the empirical Bayes "
            "index of Assuncao and Reis (R spdep::EBImoran.mc): rates are "
            "standardised by their own sampling variance before the "
            "permutation test."
        ),
        returns="SpatialStatistic",
        example='sp.eb_moran(df["cases"], df["population"], w, seed=0).p_sim',
        tags=["spatial", "autocorrelation", "moran", "rates", "disease mapping"],
        reference="assuncao1999new",
        assumptions=[
            "Counts are Poisson given the rate of the area",
            "Under the null the standardised rates are exchangeable",
        ],
        pre_conditions=[
            "cases and population in the order of the weights",
            "w.transform set to the scaling you want ('R' for averages)",
        ],
        failure_modes=_modes(
            (
                "Moran's I of raw rates is significant and this test is not",
                "",
                "Small populations make noisy rates that a plain test takes for "
                "a pattern; trust the standardised one.",
                "",
            ),
            (
                "Counts and weights of different length",
                "MethodIncompatibility",
                "Build the weights from the same rows as the counts.",
                "",
            ),
        ),
        alternatives=["moran", "eb_rates"],
        typical_n_min=30,
    ),
    _spec(
        "moran_local_residuals",
        _ESDA + ": statistic to 1e-10, exact and saddlepoint deviates to "
        "the tolerance of R's integration (3e-7)",
        category="spatial",
        description=(
            "Local Moran statistics of regression residuals with exact or "
            "saddlepoint p-values (R spdep::localmoran.exact, "
            "localmoran.sad), which account for the estimated coefficients "
            "and for the strong skewness of the local statistics."
        ),
        returns="pd.DataFrame",
        example="sp.moran_local_residuals(resid, w, X=design)",
        tags=["spatial", "lisa", "moran", "residuals", "exact test"],
        reference="tiefelsdorf2002saddlepoint",
        assumptions=[
            "Normal, homoskedastic errors that are independent under the null",
            "X is the design matrix of the regression, constant included",
        ],
        pre_conditions=[
            "Residuals from ordinary least squares, or sqrt(w) * e with "
            "sqrt(w) * X from weighted least squares",
            "At least four residual degrees of freedom",
        ],
        failure_modes=_modes(
            (
                "Many small p-values among many units",
                "",
                "One test per unit: adjust for multiplicity before naming " "clusters.",
                "sp.moran_residuals",
            ),
            (
                "X and residuals of different length",
                "MethodIncompatibility",
                "Rows dropped for missing values must be dropped from X and W " "too.",
                "",
            ),
        ),
        alternatives=["moran_local", "moran_residuals"],
        typical_n_min=20,
    ),
    _spec(
        "aple",
        _ESDA + ": equals spatialreg::aple to 1e-12",
        category="spatial",
        description=(
            "Approximate profile-likelihood estimate of the spatial "
            "autoregressive parameter from one variable (R spatialreg::aple): "
            "a closed-form measure of the strength of dependence, which "
            "Moran's I is not."
        ),
        returns="float",
        example="sp.aple(x - x.mean(), w)",
        tags=["spatial", "autocorrelation", "sar"],
        reference="li2007beyond",
        assumptions=[
            "The variable follows a simultaneous autoregression with mean zero",
        ],
        pre_conditions=["x is centred, or holds regression residuals"],
        failure_modes=_modes(
            (
                "The value is far from the maximum likelihood estimate",
                "",
                "The approximation is taken at zero dependence and loses "
                "accuracy as the parameter nears one; fit the model.",
                "sp.spautolm",
            ),
            (
                "x is not centred",
                "",
                "Subtract the mean first; the function uses x as given.",
                "",
            ),
        ),
        alternatives=["moran", "spautolm", "sem"],
        typical_n_min=30,
    ),
    _spec(
        "spautolm",
        _ESDA + ": log-likelihoods, coefficients and standard errors equal "
        "spatialreg::spautolm to 1e-6 for SAR, CAR and SMA with and without "
        "weights; weighted CAR needs the symmetric precision, see the docstring",
        category="spatial",
        description=(
            "Regression with simultaneous (SAR), conditional (CAR) or moving "
            "average (SMA) spatial errors by maximum likelihood, with "
            "precision weights (R spatialreg::spautolm). The usual model for "
            "area rates weighted by population."
        ),
        returns="EconometricResults",
        example=(
            "sp.spautolm(w, df, 'rate ~ exposure', family='CAR', " "weights='pop')"
        ),
        tags=["spatial", "car", "sar", "sma", "autoregression", "weights"],
        reference="waller2004applied",
        assumptions=[
            "Normal errors whose covariance is the one family= names",
            "weights are inverse relative variances, known up to a factor",
        ],
        pre_conditions=[
            "family='CAR' needs weights_i * w_ij = weights_j * w_ji: a symmetric "
            "W when there are no weights",
            "Rows of data in the order of W",
        ],
        failure_modes=_modes(
            (
                "CAR refuses a row-normalised W",
                "MethodIncompatibility",
                "The conditional model needs a symmetric covariance matrix; "
                "pass binary or distance weights.",
                "sp.sem",
            ),
            (
                "lambda at the edge of its interval",
                "UserWarning",
                "Check the trend first: a missing regressor with a spatial "
                "pattern shows up as dependence.",
                "sp.sar",
            ),
            (
                "Collinear regressors",
                "NumericalInstability",
                "Drop the redundant column.",
                "",
            ),
        ),
        alternatives=["sem", "sar", "lm_tests"],
        typical_n_min=40,
    ),
    _spec(
        "spatial_hettest",
        _ESDA + ": equals spatialreg::bptest.Sarlm to 3e-7 after lag, error, "
        "Durbin and SAC models",
        category="spatial",
        description=(
            "Breusch-Pagan test for heteroskedasticity after a spatial "
            "regression (R spatialreg::bptest.Sarlm), on the residuals from "
            "which the spatial dependence has been filtered."
        ),
        returns="SpatialHetTestResult",
        example="sp.spatial_hettest(sp.sem(w, data=df, formula='y ~ x'))",
        tags=["spatial", "heteroskedasticity", "breusch-pagan", "diagnostic"],
        reference="breusch1979simple",
        assumptions=[
            "The spatial model is right, so the filtered residuals are " "independent",
            "Normal errors with studentize=False; fourth moments otherwise",
        ],
        pre_conditions=["A fit of sp.sar, sem, sdm, sdem, sac, gns or slx"],
        failure_modes=_modes(
            (
                "Rejection after a maximum likelihood fit",
                "",
                "The estimates of rho and lambda are inconsistent under "
                "heteroskedasticity, not just their standard errors.",
                "sp.sarar_gmm",
            ),
            (
                "The frame the model was fitted on no longer exists",
                "MethodIncompatibility",
                "Pass data=, or keep the frame in a variable.",
                "",
            ),
        ),
        alternatives=["lm_tests", "sarar_gmm", "sar_gmm"],
        typical_n_min=50,
    ),
    _spec(
        "rwtest",
        _PANEL + ": p-values equal splm::rwtest within Monte Carlo error in 18 "
        "designs; " + _PANEL2 + ": enumeration of all "
        "draws for six units",
        category="spatial",
        description=(
            "Randomised-W test of spatial dependence in a panel (R "
            "splm::rwtest): compares the correlation of neighbours with that "
            "of random pairs, so a common factor or cross-sectional "
            "dependence of another kind does not count as spatial."
        ),
        returns="RWTestResult",
        example="sp.rwtest(df, 'resid', id='state', time='year', w=w, seed=0)",
        tags=["spatial", "panel", "cross-sectional dependence", "permutation"],
        reference="millo2017simple",
        assumptions=[
            "Under the null the correlation of two units does not depend on "
            "whether they are neighbours",
        ],
        pre_conditions=[
            "Residuals from a model for the same panel, or formula= for unit "
            "by unit regressions",
            "Neither all nor none of the pairs are neighbours",
        ],
        failure_modes=_modes(
            (
                "The local CD test rejects and this one does not",
                "",
                "Dependence is there but not along W: think of common factors.",
                "sp.pcdtest",
            ),
            (
                "Every pair is a neighbour within order=",
                "DataInsufficient",
                "Lower order= or use a sparser W.",
                "",
            ),
        ),
        alternatives=["moran_residuals", "spatial_panel"],
        typical_n_min=100,
    ),
    _spec(
        "dea",
        _DEA + ": scores, slacks, peers, multipliers, super-efficiency, "
        "directional, multi-directional and additive models equal Benchmarking "
        "to 1e-9 for eight technologies; graph orientation to R's 5e-7 "
        "bisection",
        category="frontier",
        description=(
            "Data envelopment analysis (R Benchmarking::dea, sdea, dea.direct, "
            "mea, dea.add; Stata dea): efficiency against a piecewise linear "
            "frontier with several inputs and outputs. CCR (rts='crs'), BCC "
            "('vrs'), decreasing, increasing, FDH and replication "
            "technologies; input, output, graph and directional measures; "
            "slacks, peers, super-efficiency and scale efficiency."
        ),
        returns="DEAResult",
        example="sp.dea(df, ['labour', 'capital'], 'output', rts='vrs').summary()",
        tags=[
            "dea",
            "efficiency",
            "frontier",
            "productivity",
            "benchmarking",
            "fdh",
            "bcc",
            "ccr",
        ],
        reference="charnes1978measuring",
        assumptions=[
            "All units share one technology; inputs and outputs can be disposed "
            "of freely",
            "No measurement error: the whole distance to the frontier is "
            "inefficiency",
        ],
        pre_conditions=[
            "Nonnegative quantities in levels, not logs",
            "More units than about three times the number of goods",
        ],
        failure_modes=_modes(
            (
                "Most units are fully efficient",
                "",
                "Too many goods for the number of units: aggregate them.",
                "sp.frontier",
            ),
            (
                "Infinite super-efficiency",
                "AssumptionWarning",
                "Without the unit nothing dominates it under rts='vrs'; use "
                "rts='crs' to rank.",
                "",
            ),
            (
                "One outlier shifts every score",
                "",
                "Drop the units with the highest super-efficiency via "
                "reference= and compare.",
                "sp.stoned",
            ),
            (
                "Logged or negative quantities",
                "MethodIncompatibility",
                "Pass levels.",
                "",
            ),
        ),
        not_recommended_when=[
            "The scores are to be regressed on covariates with the usual "
            "standard errors: they are dependent and biased upwards",
        ],
        alternatives=["dea_boot", "dea_optimal", "stoned", "frontier", "malmquist"],
        typical_n_min=20,
    ),
    _spec(
        "dea_optimal",
        _DEA + ": optimal quantities and cost, revenue and profit equal "
        "Benchmarking cost.opt, revenue.opt and profit.opt to 1e-9",
        category="frontier",
        description=(
            "Cost, revenue or profit maximum over a DEA technology and the "
            "split of overall efficiency into technical and allocative parts "
            "(R Benchmarking::cost.opt, revenue.opt, profit.opt)."
        ),
        returns="DEAOptimalResult",
        example=(
            "sp.dea_optimal(df, ['x1', 'x2'], 'y', input_prices=['w1', 'w2']).table"
        ),
        tags=["dea", "cost efficiency", "allocative efficiency", "profit"],
        reference="farrell1957measurement",
        assumptions=[
            "Units take the given prices",
            "The technology is the one rts= names, without measurement error",
        ],
        pre_conditions=[
            "Prices of inputs for cost, of outputs for revenue, of both for " "profit",
        ],
        failure_modes=_modes(
            (
                "Profit is infinite",
                "AssumptionWarning",
                "Under constant or increasing returns a profitable unit can "
                "grow without limit; use rts='vrs'.",
                "",
            ),
            (
                "Prices missing for the objective",
                "MethodIncompatibility",
                "Give input_prices= (cost), output_prices= (revenue) or both.",
                "",
            ),
        ),
        alternatives=["dea", "frontier"],
        typical_n_min=20,
    ),
    _spec(
        "dea_boot",
        _DEA + ": bias, corrected score, variance and interval computed from "
        "the replicates of R equal Benchmarking::dea.boot to 1e-9, and the "
        "distribution agrees at the same bandwidth; " + _DEA2 + ": bias falls by "
        "more than half in simulation",
        category="frontier",
        description=(
            "Smoothed bootstrap of DEA scores (R Benchmarking::dea.boot): bias "
            "corrected efficiency, its standard error and confidence "
            "intervals. DEA scores are too favourable in finite samples "
            "because the frontier is built from the sample itself."
        ),
        returns="DEABootResult",
        example="sp.dea_boot(df, ['x1', 'x2'], 'y', reps=2000, seed=0).table",
        tags=["dea", "bootstrap", "efficiency", "bias correction"],
        reference="simar1998sensitivity",
        assumptions=[
            "The distribution of inefficiency is the same at every input mix",
            "No measurement error",
        ],
        pre_conditions=[
            "Positive quantities in levels",
            "Some units below the estimated frontier",
        ],
        failure_modes=_modes(
            (
                "Intervals that cover less often than stated",
                "",
                "In simulations with 25 to 60 units nominal 95 % intervals held "
                "60 to 72 %; read them as a lower bound on the uncertainty.",
                "sp.stoned",
            ),
            (
                "All units are on the frontier",
                "DataInsufficient",
                "Use fewer goods or more units.",
                "",
            ),
        ),
        alternatives=["dea", "stoned", "frontier"],
        typical_n_min=25,
    ),
    _spec(
        "cnls",
        _DEA + ": fits equal the first stage of Benchmarking::stoned within "
        "R's solver tolerance (2e-5), and the optimality conditions hold; "
        + _DEA2
        + ": closed forms and dominance over the quadratic programme",
        category="frontier",
        description=(
            "Convex nonparametric least squares: the increasing concave (or "
            "convex) function with the smallest squared error, with no "
            "functional form and no bandwidth (first stage of R "
            "Benchmarking::stoned)."
        ),
        returns="CNLSResult",
        example="sp.cnls(df, 'output', ['labour', 'capital']).predict(new)",
        tags=["shape constraint", "concave regression", "nonparametric", "frontier"],
        reference="kuosmanen2012stochastic",
        assumptions=[
            "The conditional mean is increasing and concave (shape='concave') "
            "or convex",
            "Errors have mean zero given x",
        ],
        pre_conditions=[
            "Nonnegative regressors without missing values",
            "Up to a few hundred rows: the programme has n squared constraints",
        ],
        failure_modes=_modes(
            (
                "Slow or out of memory with many rows",
                "",
                "Time grows with the cube of rows times regressors; average "
                "within cells first or use a spline.",
                "sp.gam",
            ),
            (
                "Slopes explode at the smallest x",
                "",
                "The fit is not consistent at the boundary; do not read the "
                "first and last piece.",
                "",
            ),
            (
                "No convergence with multiplicative errors",
                "ConvergenceFailure",
                "Use criterion='relative' or additive errors.",
                "",
            ),
        ),
        alternatives=["stoned", "frontier"],
        typical_n_min=30,
    ),
    _spec(
        "stoned",
        _DEA + ": first stage, frontier and sigma_u equal "
        "Benchmarking::stoned within R's solver tolerance (2e-5) in 16 "
        "designs; unit efficiencies differ by definition and are checked by "
        "numerical integration in " + _DEA2,
        category="frontier",
        description=(
            "StoNED, stochastic nonparametric frontier (R "
            "Benchmarking::stoned): a shape-constrained production or cost "
            "function as in DEA with the noise of stochastic frontier "
            "analysis, separated by moments or pseudolikelihood."
        ),
        returns="StonedResult",
        example="sp.stoned(df, 'output', ['labour', 'capital']).summary()",
        tags=["stoned", "frontier", "efficiency", "cnls", "nonparametric"],
        reference="kuosmanen2012stochastic",
        assumptions=[
            "Half-normal inefficiency and normal noise, independent of x and "
            "of each other",
            "Increasing concave production or increasing convex cost function",
        ],
        pre_conditions=[
            "Residuals skewed to the left for production, to the right for cost",
            "Positive y with error='multiplicative'",
        ],
        failure_modes=_modes(
            (
                "Residuals skewed the wrong way: sigma_u is zero",
                "AssumptionWarning",
                "There is no sign of inefficiency, or the sample is small; do "
                "not rank the units.",
                "sp.cnls",
            ),
            (
                "sigma_v is set to zero",
                "AssumptionWarning",
                "Skewness asks for more variance than the residuals have: use "
                "method='psl'.",
                "sp.dea",
            ),
            (
                "Spread grows with size",
                "",
                "Use error='multiplicative'.",
                "",
            ),
        ),
        alternatives=["frontier", "dea", "cnls"],
        typical_n_min=80,
    ),
]

EVIDENCE = {
    "eb_rates": [_ESDA, _ESDA2],
    "eb_moran": [_ESDA, _ESDA2],
    "moran_local_residuals": [_ESDA, _ESDA2],
    "aple": [_ESDA, _ESDA2],
    "spautolm": [_ESDA, _ESDA2],
    "spatial_hettest": [_ESDA, _ESDA2],
    "rwtest": [_PANEL, _PANEL2],
    "dea": [_DEA, _DEA2],
    "dea_optimal": [_DEA, _DEA2],
    "dea_boot": [_DEA, _DEA2],
    "cnls": [_DEA, _DEA2],
    "stoned": [_DEA, _DEA2],
}
