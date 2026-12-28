"""Specs of the Bayesian time-series models and the Bayesian stochastic
frontier (batch P20)."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

EXACT = "tests/test_bayes_ts_exact.py"
SAMPLERS = "tests/test_bayes_ts_samplers.py"
PARITY = "tests/reference_parity/test_bayes_macro_parity.py"


def opt(
    name: str, kind: str, default: Any, text: str, enum: Optional[List[Any]] = None
) -> ParamSpec:
    """An optional parameter."""
    return ParamSpec(name, kind, False, default, text, enum)


Y = ParamSpec(
    "y", "array | Series | str", True, None,
    "The series in time order, or a column name together with data=",
)  # fmt: skip
DATA = opt("data", "DataFrame", None, "Frame that holds the column named by y")
FRAME = ParamSpec(
    "data", "DataFrame", True, None, "The series as columns, rows in time order"
)
VARIABLES = opt(
    "variables", "list[str]", None, "Columns to use; default every numeric column"
)


def chain(draws: int, burnin: int, inits: bool = False) -> List[ParamSpec]:
    """Chain controls shared with sp.bayes_regress."""
    out = [
        opt("draws", "int", draws, "Posterior draws kept per chain"),
        opt("burnin", "int", burnin, "Iterations discarded at the start of each chain"),
        opt("thin", "int", 1, "Keep every thin-th iteration"),
        opt("chains", "int", 1, "Number of chains"),
        opt("seed", "int", None, "Random seed; the same seed gives the same draws"),
        opt("level", "float", 0.95, "Level of the credible intervals"),
    ]
    if inits:
        out.append(opt("inits", "dict | list", None, "Starting values per chain"))
    out += [
        opt("continue_from", "result", None, "Extend the chains of an earlier fit"),
        opt("verbose", "bool", False, "Print a line when each chain starts and ends"),
        opt("keep_burnin", "bool", False, "Keep the burn-in draws for trace plots"),
    ]
    return out


def refuse(symptom: str, remedy: str, exc: str = "MethodIncompatibility") -> Any:
    return FailureMode(symptom=symptom, exception=exc, remedy=remedy)


SLOW = refuse(
    "Effective sample size below 100 or split R-hat above 1.05",
    "Raise draws and burnin, or run several chains; a ConvergenceWarning is "
    "issued and recorded in diagnostics_info.",
    "ConvergenceWarning",
)
ORDERED = "One series in time order without gaps"

SPECS = [
    FunctionSpec(
        name="bayes_garch",
        category="bayes",
        description=(
            "Bayesian ARCH / GARCH(p, q) regression with normal or Student-t "
            "errors (R bayesGARCH, Stata bayes: arch). Exact likelihood; the "
            "posterior is sampled by a Metropolis mixture fitted to it, or by "
            "griddy Gibbs. Optional stationarity restriction, fixed ARCH weights "
            "and bounds; volatility path and predictive forecasts."
        ),
        params=[
            Y,
            DATA,
            opt("p", "int", 1, "GARCH lags (lagged variances)"),
            opt("q", "int", 1, "ARCH lags (lagged squared errors)"),
            opt("covariates", "list[str] | array", None, "Regressors of the mean"),
            opt("mean", "bool", True, "Include a constant in the mean"),
            opt(
                "dist",
                "str",
                "normal",
                "Error distribution; t has unit variance",
                ["normal", "t", "t_scale"],
            ),
            opt(
                "arch_weights",
                "list[float]",
                None,
                "Tie the ARCH coefficients to one: alpha_i = arch * w_i",
            ),
            opt(
                "presample",
                "str",
                "stata",
                "Start of the variance recursion: sample mean (stata), the same "
                "leaving the first lags out (conditional), or zero (R bayesGARCH)",
                ["stata", "conditional", "zero"],
            ),
            opt(
                "stationary",
                "bool",
                None,
                "Restrict the persistence below one; default True except t_scale",
            ),
            opt(
                "mean_prior",
                "tuple",
                (0.0, 1e8),
                "(mean, variance) of the mean coefficients",
            ),
            opt(
                "omega_prior",
                "tuple",
                None,
                "(mean, variance) of a truncated normal "
                "prior of omega; default flat",
            ),
            opt(
                "arch_prior",
                "tuple",
                None,
                "(mean, variance) truncated normal prior "
                "of each ARCH and GARCH coefficient; default flat",
            ),
            opt("nu_prior", "float", 0.01, "Rate of the exponential prior of nu - 2"),
            opt("bounds", "dict", None, "{name: (lower, upper)} truncation"),
            opt("sampler", "str", "metropolis", "Sampler", ["metropolis", "griddy"]),
            opt("grid_points", "int", 33, "Points per griddy-Gibbs conditional"),
            opt("horizon", "int", 0, "Forecast periods"),
            *chain(10000, 2000, inits=True),
        ],  # fmt: skip
        returns="BayesTimeSeriesResult",
        example="sp.bayes_garch(returns, p=1, q=1, dist='t', seed=1)",
        tags=["bayes", "garch", "arch", "volatility", "mcmc", "time_series"],
        reference="bauwens1998bayesian, ardia2010bayesian",
        assumptions=[
            "Errors normal or Student-t given the past",
            "Variance parameters positive",
        ],  # fmt: skip
        pre_conditions=[ORDERED, "At least 20 observations"],
        failure_modes=[
            refuse("q = 0 or a bad order", "Use q >= 1."),
            refuse("Missing values in the series", "Fill or drop the gap first."),
            SLOW,
        ],
        alternatives=["garch", "stochvol", "bayes_custom"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Posterior of the GARCH(1,1)-t model within Monte Carlo error of R "
            f"bayesGARCH 2.2.0 on its DEM/GBP returns ({PARITY}); likelihood "
            f"equal to the recursion by hand ({SAMPLERS}).",
        ],
    ),
    FunctionSpec(
        name="bayes_frontier",
        category="bayes",
        description=(
            "Bayesian stochastic frontier (production or cost) with exponential, "
            "half-normal or truncated-normal inefficiency, cross-section or panel "
            "with time-invariant inefficiency (van den Broeck et al. 1994; Stata "
            "has no bayes: frontier). Inefficiency is integrated out, efficiencies "
            "drawn afterwards."
        ),
        params=[
            FRAME,
            ParamSpec("y", "str", True, None, "Output (or cost) in logs"),
            ParamSpec("x", "list[str]", True, None, "Inputs in logs"),
            opt(
                "dist",
                "str",
                "exponential",
                "Distribution of the inefficiency",
                ["exponential", "half-normal", "truncated-normal"],
            ),
            opt("id", "str", None, "Unit identifier: one inefficiency per unit"),
            opt("cost", "bool", False, "Cost frontier (inefficiency raises cost)"),
            opt("prior_mean", "float | array", 0.0, "Prior mean of the coefficients"),
            opt("prior_var", "float | array", 1e4, "Prior variance of coefficients"),
            opt("sigma2_prior", "tuple", (0.001, 0.001), "IG prior, noise variance"),
            opt(
                "median_efficiency",
                "float",
                0.875,
                "Prior median efficiency that sets the inefficiency prior",
            ),
            opt("inefficiency_prior", "tuple", None, "Explicit prior of its scale"),
            opt("mu_prior", "tuple", (0.0, 1.0), "Prior of mu (truncated-normal)"),
            *chain(10000, 2000, inits=True),
        ],  # fmt: skip
        returns="BayesFrontierResult",
        example="sp.bayes_frontier(df, 'lny', ['lnk', 'lnl'], dist='exponential')",
        tags=["bayes", "frontier", "efficiency", "production", "mcmc"],
        reference="vandenbroeck1994stochastic, koop1997bayesian",
        assumptions=["Composed error: symmetric noise and one-sided inefficiency"],
        pre_conditions=["Inputs and output in logs", "No missing values"],
        failure_modes=[
            refuse("Unknown dist or a column missing", "Check the names."),
            refuse("Collinear inputs", "Drop the repeated column."),
            SLOW,
        ],
        alternatives=["frontier", "xtfrontier"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            f"Likelihood equal to sp.frontier at its estimates ({SAMPLERS}); "
            "bridge and Gelfand-Dey marginal likelihoods agree.",
        ],
    ),
    FunctionSpec(
        name="bayes_vecm",
        category="bayes",
        description=(
            "Bayesian vector error correction model of reduced rank: a prior on "
            "the cointegrating space (Koop, Leon-Gonzalez and Strachan 2010; R "
            "bvartools bvec) or a linear normalisation with flat, normal or "
            "truncated priors integrated in closed form (Bauwens and Lubrano). "
            "Deterministic terms as sp.vec (Stata vec)."
        ),
        params=[
            FRAME,
            VARIABLES,
            opt("lags", "int", 1, "Lagged differences (Stata lags() minus one)"),
            opt("rank", "int", 1, "Number of cointegrating relations"),
            opt("trend", "str", "c", "Deterministic", ["c", "rc", "n", "rt", "ct"]),
            opt("prior", "str", "space", "Prior of beta", ["space", "linear"]),
            opt("exog", "list[str]", None, "Unrestricted exogenous columns"),
            opt("season", "int", None, "Number of seasons for centred dummies"),
            opt(
                "beta_pattern",
                "DataFrame | array",
                None,
                "Fixed (number) and free " "(NaN) elements of beta, prior='linear'",
            ),
            opt("beta_prior", "tuple | dict", None, "Normal prior of free elements"),
            opt("beta_bounds", "tuple | dict", None, "Truncation of free elements"),
            opt("space_center", "array", None, "Centre of the prior on the space"),
            opt("space_tau", "float", 1.0, "1 = uniform over the space"),
            opt("shrink", "float", 10.0, "Prior scale nu of alpha given beta"),
            opt("coef_prior_var", "float", None, "Variance of the short-run priors"),
            opt("sigma_df", "float", None, "Inverse-Wishart degrees of freedom"),
            opt("sigma_scale", "array", None, "Inverse-Wishart scale"),
            *chain(5000, 1000),
        ],  # fmt: skip
        returns="BayesVECMResult",
        example="sp.bayes_vecm(df, ['m', 'y', 'r'], lags=1, rank=1, seed=1)",
        tags=["bayes", "cointegration", "vecm", "reduced_rank", "mcmc", "time_series"],
        reference="koop2010efficient, bauwens1999bayesian",
        assumptions=[
            "Series I(1) with rank cointegrating relations",
            "Gaussian errors",
        ],  # fmt: skip
        pre_conditions=["Levels in time order", "rank below the number of series"],
        failure_modes=[
            refuse(
                "beta not identified by the pattern",
                "Fix rank elements per relation or give them priors / bounds.",
            ),
            refuse("Too few observations", "Use fewer lags.", "DataInsufficient"),
            SLOW,
        ],
        alternatives=["vec", "bvar", "johansen"],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            "Long-run matrix within Monte Carlo error of bvartools 0.3.0 "
            f"post_coint_kls ({PARITY}); free element of beta against quadrature "
            f"and the sweep against an invariance test ({SAMPLERS}).",
        ],
    ),
    FunctionSpec(
        name="bayes_tar",
        category="bayes",
        description=(
            "Bayesian threshold autoregression with unknown threshold(s) and delay "
            "(Geweke and Terui 1993): natural conjugate prior per regime, exact "
            "posterior over every admissible threshold, independent draws, exact "
            "marginal likelihood against the linear AR. Up to three regimes, an "
            "external trigger, common or regime variances. No R or Stata command."
        ),
        params=[
            Y,
            DATA,
            opt("ar_order", "int | list[int]", 1, "Lags, or one number per regime"),
            opt("regimes", "int", 2, "Number of regimes", [1, 2, 3]),
            opt("delay", "int | list[int]", 1, "Delay(s) of the trigger"),
            opt("threshold_var", "str | array", None, "Another trigger variable"),
            opt("threshold", "float | list", None, "Known threshold(s)"),
            opt("common_variance", "bool", False, "One error variance for all regimes"),
            opt("trim", "float", 0.15, "Smallest share of the sample per regime"),
            opt(
                "threshold_prior",
                "str",
                "observed",
                "Prior of the threshold",
                ["observed", "uniform"],
            ),
            opt("coef_prior", "tuple", (0.0, 10.0), "(mean, variance / sigma^2)"),
            opt("sigma2_prior", "tuple", None, "Inverse gamma (shape, scale)"),
            opt("horizon", "int", 0, "Forecast periods"),
            opt("draws", "int", 10000, "Independent posterior draws"),
            opt("seed", "int", None, "Random seed"),
            opt("level", "float", 0.95, "Level of the credible intervals"),
        ],  # fmt: skip
        returns="BayesTimeSeriesResult",
        example="sp.bayes_tar(df['growth'], ar_order=2, delay=[1, 2], seed=1)",
        tags=["bayes", "threshold", "tar", "nonlinear", "regime", "time_series"],
        reference="geweke1993bayesianthreshold",
        assumptions=["Normal errors within each regime", "Proper coefficient prior"],
        pre_conditions=[ORDERED],
        failure_modes=[
            refuse(
                "No threshold leaves enough observations per regime",
                "Lower trim or the lag order.",
                "DataInsufficient",
            ),
            refuse("Bad trim, delay or threshold", "See the message for the range."),
        ],
        alternatives=["tar", "threshold", "bayes_mswitch"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            "Marginal likelihood and delay probabilities equal to enumeration with "
            f"multivariate-t densities (common and regime variances, both "
            f"threshold priors) to 1e-8 ({EXACT}).",
        ],
    ),
    FunctionSpec(
        name="bayes_mswitch",
        category="bayes",
        description=(
            "Bayesian Markov-switching regression / autoregression (Stata mswitch "
            "dr, sp.mswitch): switching intercepts, optionally switching AR terms "
            "and variances, Dirichlet transition rows, ergodic or uniform initial "
            "state. Gibbs with the states as one block (Chib 1996) and "
            "relabelling by an ordering."
        ),
        params=[
            Y,
            DATA,
            opt("regimes", "int", 2, "Number of states"),
            opt("ar_order", "int", 0, "Lags of the series"),
            opt("covariates", "list[str] | array", None, "Non-switching regressors"),
            opt("switch_ar", "bool", False, "AR coefficients switch"),
            opt("switch_variance", "bool", False, "Error variance switches"),
            opt("intercept_prior", "tuple | list", None, "(mean, variance)"),
            opt("coef_prior", "tuple", (0.0, 100.0), "(mean, variance) of the others"),
            opt("sigma2_prior", "tuple | list", None, "Inverse gamma (shape, scale)"),
            opt("transition_prior", "array", None, "Dirichlet parameters by row"),
            opt("initial", "str", "ergodic", "First state", ["ergodic", "uniform"]),
            opt(
                "order_by",
                "str",
                "intercept",
                "Label regimes by this parameter",
                ["intercept", "sigma"],
            ),
            *chain(10000, 2000),
        ],  # fmt: skip
        returns="BayesTimeSeriesResult",
        example="sp.bayes_mswitch(df['growth'], regimes=2, ar_order=1, seed=1)",
        tags=["bayes", "markov_switching", "regime", "hamilton", "mcmc", "time_series"],
        reference="chib1996calculating, albert1993bayesian",
        assumptions=["First-order Markov chain of states", "Normal errors"],
        pre_conditions=[ORDERED],
        failure_modes=[
            refuse(
                "Priors differ by regime with order_by set",
                "Pass order_by=None or the same prior for all regimes.",
            ),
            refuse("Collinear regressors", "Drop the repeated column."),
            SLOW,
        ],
        alternatives=["mswitch", "bayes_tar"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Posterior means of intercepts and transition probabilities against "
            f"enumeration of all 1024 state paths with quadrature ({EXACT}).",
        ],
    ),
    FunctionSpec(
        name="bayes_ucm",
        category="bayes",
        description=(
            "Bayesian unobserved-components model: random-walk, drift, smooth "
            "(HP-type) or local linear trend, AR(1)/AR(2) cycle, irregular "
            "(Stata ucm, R KFAS). Constant variances: exact marginal posterior "
            "by Kalman filter plus simulation smoother. volatility='sv': UC-SV "
            "local level model of Stock and Watson (2007)."
        ),
        params=[
            Y,
            DATA,
            opt(
                "trend",
                "str",
                "rwalk",
                "Trend",
                ["rwalk", "rwdrift", "smooth", "lltrend"],
            ),
            opt("cycle", "str", None, "Cycle", ["ar1", "ar2"]),
            opt("irregular", "bool", None, "White noise; default only without a cycle"),
            opt("volatility", "str", "constant", "Variances", ["constant", "sv"]),
            opt("variance_prior", "dict", None, "Priors of the variances by component"),
            opt("phi_prior", "tuple", None, "Normal prior of the cycle coefficients"),
            opt("drift_prior", "tuple", None, "Normal prior of the drift"),
            opt("initial_prior", "tuple", None, "Normal prior of the initial trend"),
            opt(
                "cycle_initial",
                "str",
                "stationary",
                "Cycle before the sample",
                ["stationary", "zero"],
            ),
            opt("volatility_prior", "dict", None, "Priors of the UC-SV model"),
            opt("horizon", "int", 0, "Forecast periods"),
            *chain(10000, 2000, inits=True),
        ],  # fmt: skip
        returns="BayesTimeSeriesResult",
        example="sp.bayes_ucm(df['gdp'], trend='smooth', cycle='ar2', seed=1)",
        tags=["bayes", "unobserved_components", "trend_cycle", "state_space", "ucsv"],
        reference="stock2007why, grant2017bayesian",
        assumptions=["Gaussian linear state space", "Stationary cycle"],
        pre_conditions=[ORDERED, "At least 10 observations"],
        failure_modes=[
            refuse(
                "volatility='sv' with a cycle or another trend",
                "UC-SV is the local level model: trend='rwalk', no cycle.",
            ),
            refuse("A prior names a component not in the model", "Check the keys."),
            SLOW,
        ],
        alternatives=["ucm", "tsfilter", "stochvol"],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            "Likelihood equal to the dense normal for 24 specifications, "
            f"smoother draws match the exact conditional moments ({EXACT}); "
            "UC-SV sweep passes an invariance test.",
        ],
    ),
    FunctionSpec(
        name="bayes_dfm",
        category="bayes",
        description=(
            "Bayesian dynamic factor model with a VAR in the factors (R bvartools "
            "dfm): loadings unit lower triangular on the first series, diagonal "
            "errors, missing values allowed, factors drawn as one block from "
            "their banded precision (Chan and Jeliazkov 2009)."
        ),
        params=[
            FRAME,
            VARIABLES,
            opt("factors", "int", 1, "Number of factors"),
            opt("factor_lags", "int", 1, "Lags of the factor VAR"),
            opt("standardize", "bool", True, "Centre and scale the series"),
            opt("loading_prior", "tuple", (0.0, 10.0), "Normal prior of loadings"),
            opt("coef_prior", "tuple", (0.0, 1.0), "Normal prior of the VAR"),
            opt("idiosyncratic_prior", "tuple", (2.5, 0.75), "IG of error variances"),
            opt("factor_var_prior", "tuple", (2.5, 0.75), "IG of factor variances"),
            opt(
                "initial",
                "str",
                "diffuse",
                "Factors before the sample",
                ["diffuse", "zero"],
            ),
            opt("horizon", "int", 0, "Forecast periods"),
            *chain(5000, 2000),
        ],  # fmt: skip
        returns="BayesTimeSeriesResult",
        example="sp.bayes_dfm(panel_wide, factors=1, seed=1)",
        tags=["bayes", "factor_model", "dfm", "nowcasting", "mcmc", "time_series"],
        reference="chan2009efficient",
        assumptions=["The order of the first series identifies the factors"],
        pre_conditions=["At least 2 * factors + 1 series"],
        failure_modes=[
            refuse("Too few series for the factors", "Use fewer factors."),
            refuse("A series with fewer than 5 values", "Drop it.", "DataInsufficient"),
            SLOW,
        ],
        alternatives=["asymptotic_pca", "factor", "bvar"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            f"Within Monte Carlo error of bvartools 0.3.0 dfm ({PARITY}); sweep "
            f"with missing values passes an invariance test ({SAMPLERS}).",
        ],
    ),
]

EVIDENCE = {
    "bayes_garch": [PARITY, SAMPLERS],
    "bayes_frontier": [SAMPLERS],
    "bayes_vecm": [PARITY, SAMPLERS],
    "bayes_tar": [EXACT],
    "bayes_mswitch": [EXACT],
    "bayes_ucm": [EXACT],
    "bayes_dfm": [PARITY],
    "bvar": [PARITY, SAMPLERS],
    "stochvol": [SAMPLERS],
    "bayes_arima": [EXACT],
}
