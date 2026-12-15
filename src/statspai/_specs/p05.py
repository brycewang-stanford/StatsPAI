"""Specs: extended regression models, latent-variable models, nonlinear
systems, cost regressions and measurement error in generalized linear models."""

from __future__ import annotations

from typing import Dict, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

_FAMILIES = [
    "gaussian",
    "logit",
    "probit",
    "cloglog",
    "poisson",
    "nbreg",
    "gamma",
    "tobit",
    "ologit",
    "oprobit",
    "mlogit",
]
_GLMS = ["gaussian", "logit", "probit", "cloglog", "poisson", "nbreg", "gamma"]
_NOT_CONVERGED = "statspai.ConvergenceFailure"
_REFUSED = "statspai.MethodIncompatibility"


def _data(text: str) -> ParamSpec:
    return ParamSpec("data", "DataFrame", True, None, text)


def _shared(
    vce: str,
    choices: List[str],
    *,
    default: Optional[str] = None,
    weights: bool = True,
    maxiter: Optional[int] = None,
    tol: Optional[float] = None,
) -> List[ParamSpec]:
    """The closing parameters: covariance, weights, search, level."""
    out = [
        ParamSpec("vce", "str", False, default, vce, choices),
        ParamSpec("cluster", "str", False, None, "Cluster column; implies clustering"),
    ]
    if weights:
        out += [
            ParamSpec("weights", "str", False, None, "Column of non-negative weights"),
            ParamSpec(
                "weights_as",
                "str",
                False,
                None,
                "Read the weights as repeated rows or as inverse sampling "
                "probabilities; the latter select a robust covariance",
                ["frequency", "sampling"],
            ),
        ]
    if maxiter is not None:
        out.append(ParamSpec("maxiter", "int", False, maxiter, "Iteration limit"))
    if tol is not None:
        out.append(ParamSpec("tol", "float", False, tol, "Convergence criterion"))
    out.append(ParamSpec("alpha", "float", False, 0.05, "Level of the intervals"))
    return out


def _erm(
    name: str, outcome: str, formula: str, stata: str, example: str, variance: bool
) -> FunctionSpec:
    params = [
        ParamSpec("formula", "str", True, None, formula),
        _data("The outcome may be missing where the selection indicator is 0"),
        ParamSpec(
            "endogenous",
            "str",
            False,
            None,
            "One equation per endogenous covariate, 'w ~ x1 + z' (a list for "
            "several); w enters the outcome equation by itself",
        ),
        ParamSpec(
            "endogenous_kind",
            "str",
            False,
            "linear",
            "Model of each endogenous covariate: continuous, binary or ordinal",
            ["linear", "probit", "oprobit"],
        ),
        ParamSpec(
            "select", "str", False, None, "Selection equation 's ~ x1 + z', s is 0/1"
        ),
        ParamSpec(
            "entreat",
            "str",
            False,
            None,
            "Endogenous treatment 't ~ x1 + z'; probit, or ordered probit with "
            "more than two levels",
        ),
        ParamSpec("extreat", "str", False, None, "Exogenous treatment column"),
        ParamSpec(
            "interact",
            "bool",
            False,
            True,
            "Separate coefficients per treatment level; False adds only a shift",
        ),
    ]
    if variance:
        params.append(
            ParamSpec(
                "povariance",
                "bool",
                False,
                False,
                "Error variance by treatment level",
            )
        )
    params += [
        ParamSpec(
            "pocorrelation",
            "bool",
            False,
            False,
            "Error correlations by treatment level",
        ),
        ParamSpec(
            "nomain",
            "bool",
            False,
            False,
            "Do not add the endogenous covariates to the outcome equation",
        ),
    ]
    params += _shared(
        "Observed information, sandwich or cluster sandwich",
        ["oim", "robust", "cluster"],
        maxiter=100,
        tol=1e-8,
    )
    return FunctionSpec(
        name=name,
        category="regression",
        description=(
            f"{outcome} with any mix of endogenous covariates (continuous, "
            "binary or ordinal), endogenous sample selection and an exogenous "
            "or endogenous treatment, estimated jointly by maximum likelihood "
            f"with normal errors. Stata {stata}. teffects() gives ATE, ATET and "
            "potential-outcome means with delta-method standard errors, "
            "margins() average marginal effects on the structural mean."
        ),
        params=params,
        returns="ERMResult",
        example=example,
        tags=[
            "extended regression model",
            "erm",
            stata,
            "endogenous covariate",
            "sample selection",
            "endogenous treatment",
            "control function",
            "maximum likelihood",
        ],
        reference="roodman2011fitting",
        assumptions=[
            "All errors are jointly normal",
            "Each endogenous covariate, the selection rule and the treatment "
            "have an excluded covariate of their own",
            "The system is recursive",
        ],
        pre_conditions=[
            "At most four discrete equations, outcome included",
            "The selection indicator and a probit equation's variable are 0 / 1",
        ],
        failure_modes=[
            FailureMode(
                "The likelihood does not converge",
                _NOT_CONVERGED,
                "A correlation may be going to one: check the excluded "
                "covariates, drop pocorrelation or an equation",
                "sp.ivreg",
            ),
            FailureMode(
                "The formula names the endogenous covariate too, or a column "
                "is not of the kind its equation needs",
                _REFUSED,
                "Leave it out of formula=; set endogenous_kind=",
                "",
            ),
        ],
        not_recommended_when=[
            "A linear outcome with only continuous endogenous covariates: "
            "sp.ivreg needs no normality",
        ],
        alternatives=["ivreg", "heckman", "etregress", "gsem", "ivprobit"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Estimates, standard errors, treatment effects and predictions agree "
            f"with Stata 18 {stata} on a committed synthetic data set",
        ],
    )


_INTPOINTS = "Points per latent dimension of the adaptive Gauss-Hermite quadrature"

SPECS: List[FunctionSpec] = [
    _erm(
        "eregress",
        "Linear regression",
        "Outcome equation over the exogenous covariates, 'y ~ x1 + x2'",
        "eregress",
        'sp.eregress("y ~ x", df, entreat="t ~ x + z", select="s ~ x + q")',
        True,
    ),
    _erm(
        "eprobit",
        "Probit regression",
        "Outcome equation 'y ~ x1 + x2' with y coded 0 / 1",
        "eprobit",
        'sp.eprobit("y ~ x", df, endogenous="w ~ x + z")',
        False,
    ),
    _erm(
        "eoprobit",
        "Ordered probit regression",
        "Outcome equation 'y ~ x1 + x2' with y ordered",
        "eoprobit",
        'sp.eoprobit("rating ~ x", df, endogenous="w ~ x + z")',
        False,
    ),
    _erm(
        "eintreg",
        "Interval regression",
        "'lo + hi ~ x1': lower and upper end of each interval; a missing end "
        "is open, equal ends are an exact value",
        "eintreg",
        'sp.eintreg("lo + hi ~ x", df, endogenous="w ~ x + z")',
        True,
    ),
    FunctionSpec(
        name="xtheckman",
        category="panel",
        description=(
            "Random-effects panel regression with endogenous sample selection: "
            "the outcome and the selection equation have correlated unit "
            "effects and correlated idiosyncratic errors. Stata xtheckman. "
            "Maximum likelihood with adaptive quadrature over the two effects."
        ),
        params=[
            ParamSpec("formula", "str", True, None, "Outcome equation 'y ~ x'"),
            _data("Long panel; the outcome may be missing where not selected"),
            ParamSpec(
                "select", "str", True, None, "Selection equation 's ~ x + z', s is 0/1"
            ),
            ParamSpec("id", "str", True, None, "Panel unit column"),
            ParamSpec("intpoints", "int", False, 7, _INTPOINTS),
        ]
        + _shared(
            "Observed information, sandwich by unit or by cluster",
            ["oim", "robust", "cluster"],
            weights=False,
            maxiter=300,
            tol=1e-8,
        ),
        returns="LatentResult",
        example='sp.xtheckman("wage ~ age", df, select="works ~ age + kids", id="pid")',
        tags=[
            "panel",
            "sample selection",
            "heckman",
            "random effects",
            "attrition",
            "xtheckman",
        ],
        reference="",
        assumptions=[
            "Unit effects are independent of the covariates",
            "Unit effects and errors are jointly normal",
            "A covariate moves selection and not the outcome",
        ],
        pre_conditions=[
            "The selection indicator is 0 / 1 and varies",
            "Units are nested in clusters",
        ],
        failure_modes=[
            FailureMode(
                "The correlation of the two unit effects goes to one",
                _NOT_CONVERGED,
                "The equations share one unit effect: fit that model",
                "sp.gsem",
            ),
            FailureMode(
                "The selection indicator does not vary",
                "statspai.DataInsufficient",
                "Use a random-effects regression without selection",
                "sp.mixed",
            ),
        ],
        not_recommended_when=[
            "Selection depends on unit effects that are correlated with the "
            "covariates (a fixed-effects problem)",
        ],
        alternatives=["heckman", "gsem", "eregress", "mixed"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Likelihood, estimates, standard errors and predictions agree with "
            "Stata 18 xtheckman at the same number of points",
        ],
    ),
    FunctionSpec(
        name="gsem",
        category="structural",
        description=(
            "Generalized structural equation model: several responses, each "
            "with its own family and link (linear, logit, probit, cloglog, "
            "Poisson, negative binomial, gamma, tobit, ordered, multinomial), "
            "tied by Gaussian latent variables that are factors, shared "
            "unobserved heterogeneity or random intercepts of a group. Stata "
            "gsem. Maximum likelihood with adaptive quadrature; predictions and "
            "marginal effects with the latent variables integrated out."
        ),
        params=[
            ParamSpec(
                "model",
                "str",
                True,
                None,
                "Statements, one per line or list element: 'y ~ x + L' "
                "(response), 'L =~ y1 + y2' (measurement), 'L ~ x' (latent "
                "equation), 'L ~~ 1*L' (fixed variance), 'a*x' (label)",
            ),
            _data("Each response uses the rows where its variables are observed"),
            ParamSpec(
                "family",
                "str",
                False,
                "gaussian",
                "Family of all responses, or a dict by response",
                _FAMILIES,
            ),
            ParamSpec(
                "latent",
                "list",
                False,
                None,
                "Names of the latent variables not defined by =~",
            ),
            ParamSpec(
                "group",
                "str",
                False,
                None,
                "Rows with the same value share the latent variables (random "
                "intercepts)",
            ),
            ParamSpec(
                "dispersion",
                "str",
                False,
                "mean",
                "Negative binomial variance: NB2 or NB1",
                ["mean", "constant"],
            ),
            ParamSpec("ll", "float", False, None, "Lower limit of tobit responses"),
            ParamSpec("ul", "float", False, None, "Upper limit of tobit responses"),
            ParamSpec("intpoints", "int", False, 7, _INTPOINTS),
        ]
        + _shared(
            "Observed information, sandwich or cluster sandwich",
            ["oim", "robust", "cluster"],
            maxiter=300,
            tol=1e-8,
        ),
        returns="LatentResult",
        example=(
            'sp.gsem(["visits ~ insured + age + L", "insured ~ age + job + L"], '
            'df, family={"visits": "poisson", "insured": "probit"}, latent="L")'
        ),
        tags=[
            "gsem",
            "structural equation",
            "latent variable",
            "factor",
            "random intercept",
            "endogenous regressor",
            "unobserved heterogeneity",
            "generalized linear model",
        ],
        reference="rabehesketh2003maximum",
        assumptions=[
            "The latent variables are normal and independent of the covariates",
            "Responses are independent given the latent variables and covariates",
            "The diagram is the causal structure",
        ],
        pre_conditions=[
            "At least one latent variable",
            "Covariates of a group-level latent variable are constant in the group",
        ],
        failure_modes=[
            FailureMode(
                "A loading or variance is not identified",
                _NOT_CONVERGED,
                "Fix a variance ('L ~~ 1*L') or a path ('1*L'), drop a latent "
                "variable, or add indicators",
                "",
            ),
            FailureMode(
                "A name is neither a column nor a latent variable",
                _REFUSED,
                "List latent variables in latent=, or define them with =~",
                "",
            ),
        ],
        not_recommended_when=[
            "Every response is Gaussian: sp.path_analysis needs no quadrature",
            "More than four latent dimensions: the quadrature grid explodes",
        ],
        alternatives=["path_analysis", "fmm", "melogit", "eregress", "mtreatreg"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Agrees with Stata 18 gsem on factor, MIMIC, endogenous-regressor, "
            "shared random-intercept and two-effect models at the same number "
            "of points",
        ],
    ),
    FunctionSpec(
        name="mtreatreg",
        category="regression",
        description=(
            "Effect of an endogenous treatment with several unordered "
            "categories on a count, positive, continuous or binary outcome: a "
            "mixed multinomial logit for the choice and an outcome equation "
            "that contains its latent factors. SSC mtreatreg. Adaptive "
            "quadrature by default, or the simulated likelihood of the Stata "
            "program. Returns effects on the mean and potential-outcome means."
        ),
        params=[
            ParamSpec("formula", "str", True, None, "Outcome 'y ~ x', no treatment"),
            _data("Rows with a missing value are dropped"),
            ParamSpec("mtreat", "str", True, None, "Choice equation 'plan ~ x + z'"),
            ParamSpec(
                "family",
                "str",
                False,
                "nbreg",
                "Outcome density given the factors",
                ["nbreg", "poisson", "gamma", "gaussian", "logit"],
            ),
            ParamSpec(
                "dispersion",
                "str",
                False,
                "mean",
                "Negative binomial variance: NB2 or NB1",
                ["mean", "constant"],
            ),
            ParamSpec(
                "base_value",
                "str",
                False,
                None,
                "Base category; the first one when omitted (the SSC program takes "
                "the most frequent)",
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "quadrature",
                "Integral over the factors: adaptive quadrature, or Halton draws",
                ["quadrature", "simulated"],
            ),
            ParamSpec("intpoints", "int", False, 7, _INTPOINTS),
            ParamSpec("draws", "int", False, 200, "Halton draws when simulated"),
            ParamSpec("skip", "int", False, 20, "First element of the Halton sequence"),
        ]
        + _shared(
            "Observed information, sandwich or cluster sandwich",
            ["oim", "robust", "cluster"],
            maxiter=300,
            tol=1e-8,
        ),
        returns="LatentResult",
        example=(
            'sp.mtreatreg("visits ~ age", df, mtreat="plan ~ age + premium", '
            'base_value="none")'
        ),
        tags=[
            "multinomial treatment",
            "endogenous treatment",
            "mtreatreg",
            "simulated maximum likelihood",
            "selection on unobservables",
            "health economics",
        ],
        reference="deb2006specification; deb2006maximum",
        assumptions=[
            "The factors are independent standard normal, one per choice "
            "against the base",
            "The choice equation has a covariate left out of the outcome",
            "Given the factors, choice and outcome are independent",
        ],
        pre_conditions=["Three or more treatment categories"],
        failure_modes=[
            FailureMode(
                "The residual variance of a Gaussian outcome goes to zero",
                _NOT_CONVERGED,
                "Independent factors do not fit against this base: change base_value",
                "",
            ),
            FailureMode(
                "The treatment has two categories",
                "statspai.DataInsufficient",
                "Use a binary endogenous treatment model",
                "sp.eregress",
            ),
        ],
        not_recommended_when=[
            "The treatment is ordered: use an ordered probit in sp.eregress",
        ],
        alternatives=["eregress", "gsem", "etregress", "mlogit"],
        typical_n_min=1000,
        validation_status="validated",
        validation_notes=[
            "Quadrature fits agree with the same model in Stata 18 gsem; "
            "simulated fits with the SSC program at the same Halton draws",
        ],
    ),
    FunctionSpec(
        name="nlsur",
        category="regression",
        description=(
            "System of nonlinear regression equations with errors correlated "
            "across equations and parameters that may be shared between them, "
            "by feasible generalized nonlinear least squares. Stata nlsur; R "
            "systemfit::nlsystemfit. Demand systems, production functions with "
            "share equations, several exponential-mean outcomes."
        ),
        params=[
            ParamSpec(
                "formulas",
                "list",
                True,
                None,
                "One per equation: 'y1 ~ {a} + {b}*x**{c}'; '{v: x1 x2 _cons}' "
                "is a linear combination. The same name is the same parameter",
            ),
            _data("Rows with a missing value are dropped"),
            ParamSpec(
                "start",
                "dict",
                False,
                None,
                "Starting values; also '{b=0.5}' in a formula. Zero otherwise",
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "fgnls",
                "Two steps, iterated to the Gaussian maximum likelihood, or "
                "equation-by-equation weights",
                ["fgnls", "ifgnls", "nls"],
            ),
        ]
        + _shared(
            "Generalized least squares, sandwich or cluster sandwich",
            ["oim", "robust", "cluster"],
            weights=False,
            maxiter=200,
            tol=1e-10,
        ),
        returns="NLSURResult",
        example='sp.nlsur(["y1 ~ exp({a: x _cons})", "y2 ~ exp({b: x _cons})"], df)',
        tags=[
            "nonlinear",
            "seemingly unrelated",
            "system",
            "demand system",
            "translog",
            "nlsur",
            "cross-equation restriction",
        ],
        reference="gallant1975seemingly",
        assumptions=[
            "The mean functions are right",
            "Errors are uncorrelated with the regressors",
        ],
        pre_conditions=[
            "The error covariance is nonsingular: drop one share equation of a "
            "system whose outcomes add up",
        ],
        failure_modes=[
            FailureMode(
                "The error covariance across equations is singular",
                "statspai.NumericalInstability",
                "Drop one equation; its parameters follow from the others",
                "",
            ),
            FailureMode(
                "The search stops away from a minimum",
                _NOT_CONVERGED,
                "Pass start= values near the solution",
                "sp.nls",
            ),
        ],
        not_recommended_when=["Every equation is linear: use sp.sureg"],
        alternatives=["sureg", "nls", "gmm"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Agrees with Stata 18 nlsur for three methods and three covariances",
        ],
    ),
    FunctionSpec(
        name="gengam",
        category="regression",
        description=(
            "Generalized gamma regression of a positive skewed outcome such as "
            "a medical cost. Nests the lognormal, Weibull, gamma and "
            "exponential models and tests them, with covariates in the scale "
            "and shape if wanted; predicted means and marginal effects on the "
            "mean without a retransformation step. Stata streg, "
            "distribution(ggamma) time; R flexsurv::flexsurvreg(gengamma)."
        ),
        params=[
            ParamSpec("formula", "str", True, None, "'cost ~ x1 + C(g)', cost > 0"),
            _data("Rows with a missing value are dropped"),
            ParamSpec(
                "scale", "str", False, None, "Covariates of log(sigma), 'x1 + x2'"
            ),
            ParamSpec("shape", "str", False, None, "Covariates of kappa"),
        ]
        + _shared(
            "Observed information, sandwich or cluster sandwich",
            ["oim", "robust", "cluster"],
            maxiter=1000,
        ),
        returns="MeanModelResult",
        example='sp.gengam("cost ~ age + C(sex)", df, scale="age").margins("age")',
        tags=[
            "health cost",
            "skewed outcome",
            "generalized gamma",
            "lognormal",
            "weibull",
            "retransformation",
            "ggamma",
        ],
        reference="manning2005generalized",
        assumptions=[
            "The log outcome follows a generalized log-gamma distribution",
        ],
        pre_conditions=["Every outcome is positive", "No censoring"],
        failure_modes=[
            FailureMode(
                "The outcome has zeros",
                _REFUSED,
                "Model the zeros in a first part, or use an estimator that "
                "accepts them",
                "sp.pglm",
            ),
            FailureMode(
                "The covariates fit the log outcome exactly",
                "statspai.NumericalInstability",
                "Check whether a covariate is the outcome itself",
                "",
            ),
        ],
        not_recommended_when=[
            "Durations with censoring: use sp.survreg",
            "kappa * sigma <= -1 at the estimate: the mean is infinite, report "
            "the median",
        ],
        alternatives=["pglm", "glm", "survreg"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Agrees with Stata 18 streg, distribution(ggamma) time, including "
            "ancillary covariates and the margins of the mean",
        ],
    ),
    FunctionSpec(
        name="pglm",
        category="regression",
        description=(
            "Generalized linear model whose link (Box-Cox power of the mean) "
            "and variance function are estimated with the coefficients: "
            "extended estimating equations for costs and other skewed "
            "outcomes. Stata Journal pglm (st0092). Marginal and incremental "
            "effects on the mean carry the estimation of the link."
        ),
        params=[
            ParamSpec(
                "formula", "str", True, None, "'cost ~ x1 + C(g)'; zeros allowed"
            ),
            _data("Rows with a missing value are dropped"),
            ParamSpec(
                "variance",
                "str",
                False,
                "power",
                "theta1 * mu^theta2, or theta1 * mu + theta2 * mu^2",
                ["power", "quadratic"],
            ),
            ParamSpec(
                "power",
                "float",
                False,
                None,
                "Fix theta2: 0 Gaussian, 1 Poisson, 2 gamma, 3 inverse Gaussian",
            ),
            ParamSpec(
                "link_lambda",
                "float",
                False,
                None,
                "Fix the link: 0 log, 1 identity, 0.5 square root",
            ),
        ]
        + _shared(
            "Sandwich with the derivative at the data, or with the expected one "
            "(the standard errors of the Stata Journal program)",
            ["robust", "expected", "cluster"],
            maxiter=200,
        ),
        returns="MeanModelResult",
        example='sp.pglm("cost ~ age + C(sex)", df).margins("*")',
        tags=[
            "health cost",
            "skewed outcome",
            "box-cox link",
            "extended estimating equations",
            "link function",
            "variance function",
            "quasi-likelihood",
        ],
        reference="basu2005estimating; basu2005extended",
        assumptions=[
            "The mean is a Box-Cox power of a linear index",
            "The variance is the chosen function of the mean (for efficiency; "
            "the sandwich does not need it)",
        ],
        pre_conditions=["A non-negative outcome with a positive mean"],
        failure_modes=[
            FailureMode(
                "The estimating equations are not solved",
                _NOT_CONVERGED,
                "The link is weakly identified when the mean varies little: fix "
                "link_lambda=0",
                "sp.glm",
            ),
            FailureMode(
                "power= given with the quadratic variance",
                _REFUSED,
                "Drop power=, or use variance='power'",
                "",
            ),
        ],
        not_recommended_when=[
            "Coefficients are to be read by themselves: they depend on lambda",
        ],
        alternatives=["glm", "gengam", "poisson"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Estimates agree with the Stata Journal program and, with the "
            "default covariance, with the same equations in Stata 18 gmm",
        ],
    ),
    FunctionSpec(
        name="rcal",
        category="regression",
        description=(
            "Regression calibration: a generalized linear model whose "
            "regressors are measured with classical error, corrected with "
            "replicate measurements or a known error variance. Stata Journal "
            "rcal; simex is the simulation-based alternative. The standard "
            "errors carry the calibration step."
        ),
        params=[
            ParamSpec(
                "formula",
                "str",
                True,
                None,
                "Outcome in the true regressors, 'y ~ x + z'; x is defined in "
                "measurements",
            ),
            _data("Needs the outcome, the covariates and one measurement"),
            ParamSpec(
                "measurements",
                "dict",
                True,
                None,
                "{'x': ['x_first', 'x_second']}: columns that measure each regressor",
            ),
            ParamSpec("family", "str", False, "gaussian", "Outcome family", _GLMS),
            ParamSpec(
                "error_cov",
                "float",
                False,
                None,
                "Known error variance of one measurement; estimated from the "
                "replicates when omitted",
            ),
            ParamSpec("nb_alpha", "float", False, 1.0, "Fixed NB2 overdispersion"),
            ParamSpec(
                "vce",
                "str",
                False,
                "robust",
                "Sandwich of both steps, bootstrap, or a GLM that takes the "
                "prediction as data",
                ["robust", "bootstrap", "naive"],
            ),
            ParamSpec("cluster", "str", False, None, "Cluster column"),
            ParamSpec("reps", "int", False, 200, "Bootstrap resamples"),
            ParamSpec("seed", "int", False, 0, "Bootstrap seed"),
            ParamSpec("alpha", "float", False, 0.05, "Level of the intervals"),
        ],
        returns="EconometricResults",
        example=(
            'sp.rcal("chd ~ bp + age", df, measurements={"bp": ["bp1", "bp2"]}, '
            'family="logit")'
        ),
        tags=[
            "measurement error",
            "errors in variables",
            "regression calibration",
            "replicates",
            "attenuation",
            "glm",
        ],
        reference="hardin2003regression; carroll2006measurement",
        assumptions=[
            "Classical error: mean zero, independent of the truth, the "
            "covariates and the outcome",
            "The true regressor is linear in the accurate covariates",
        ],
        pre_conditions=["Some rows with two measurements, or error_cov="],
        failure_modes=[
            FailureMode(
                "No row has two measurements",
                "statspai.IdentificationFailure",
                "Pass error_cov=, or use an instrument",
                "sp.qvf",
            ),
            FailureMode(
                "The error variance is as large as the variance of the measurements",
                "statspai.IdentificationFailure",
                "Check error_cov= and the replicate columns",
                "",
            ),
        ],
        not_recommended_when=[
            "A logit with a large error and a strong effect: the approximation "
            "is biased, use sp.cme",
        ],
        alternatives=["cme", "simex", "qvf", "eivreg"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Estimates and standard errors agree with the stacked estimating "
            "equations in Stata 18 gmm; the plug-in of the Stata Journal "
            "program does not load in that version",
        ],
    ),
    FunctionSpec(
        name="qvf",
        category="regression",
        description=(
            "Generalized linear model with instrumental variables for "
            "regressors measured with error: the regressors are replaced by "
            "their projection on the instruments and covariates, and the "
            "standard errors carry that step. Stata Journal qvf. For a linear "
            "model it is two-stage least squares."
        ),
        params=[
            ParamSpec("formula", "str", True, None, "'y ~ w + z' with w as measured"),
            _data("Rows with a missing value are dropped"),
            ParamSpec("endog", "list", True, None, "Error-prone regressors"),
            ParamSpec(
                "instruments",
                "list",
                True,
                None,
                "Instruments, for instance a second measurement; not in formula",
            ),
            ParamSpec("family", "str", False, "gaussian", "Outcome family", _GLMS),
            ParamSpec("nb_alpha", "float", False, 1.0, "Fixed NB2 overdispersion"),
            ParamSpec(
                "vce",
                "str",
                False,
                "robust",
                "Sandwich of both steps, bootstrap, or a GLM that takes the "
                "projection as data",
                ["robust", "bootstrap", "naive"],
            ),
            ParamSpec("cluster", "str", False, None, "Cluster column"),
            ParamSpec("reps", "int", False, 200, "Bootstrap resamples"),
            ParamSpec("seed", "int", False, 0, "Bootstrap seed"),
            ParamSpec("alpha", "float", False, 0.05, "Level of the intervals"),
        ],
        returns="EconometricResults",
        example=(
            'sp.qvf("visits ~ bp1 + age", df, endog="bp1", instruments="bp2", '
            'family="poisson")'
        ),
        tags=[
            "measurement error",
            "instrumental variables",
            "glm",
            "errors in variables",
            "second measurement",
        ],
        reference="hardin2003instrumental; hardin2003variance; carroll2006measurement",
        assumptions=[
            "Instruments are correlated with the true regressor and not with "
            "its measurement error or the outcome given the regressors",
            "A small error or coefficient when the link is not linear or log",
        ],
        pre_conditions=["At least as many instruments as error-prone regressors"],
        failure_modes=[
            FailureMode(
                "Fewer instruments than error-prone regressors",
                "statspai.IdentificationFailure",
                "Add instruments, or use replicate measurements",
                "sp.rcal",
            ),
            FailureMode(
                "A column is an instrument and a regressor",
                _REFUSED,
                "Accurate covariates are their own instruments: leave them out "
                "of instruments=",
                "",
            ),
        ],
        not_recommended_when=[
            "A regressor endogenous for another reason in a nonlinear model: "
            "substituting a projection is not consistent there",
        ],
        alternatives=["rcal", "cme", "ivreg", "ivprobit"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Estimates and standard errors agree with the stacked estimating "
            "equations in Stata 18 gmm; the plug-in of the Stata Journal "
            "program does not load in that version",
        ],
    ),
    FunctionSpec(
        name="cme",
        category="regression",
        description=(
            "Maximum likelihood for a generalized linear model with one "
            "covariate measured with error: outcome, measurement and true "
            "covariate models fitted jointly, from replicates or a known error "
            "variance. Stata Journal cme (a gllamm model); Stata gsem writes "
            "the same likelihood."
        ),
        params=[
            ParamSpec(
                "formula", "str", True, None, "'y ~ x + z', x defined in measurements"
            ),
            _data("A missing replicate is allowed"),
            ParamSpec(
                "measurements",
                "dict",
                True,
                None,
                "{'x': ['x_first', 'x_second']}: one true covariate, its columns",
            ),
            ParamSpec(
                "family",
                "str",
                False,
                "gaussian",
                "Outcome family",
                _GLMS + ["ologit", "oprobit"],
            ),
            ParamSpec(
                "covariates",
                "str",
                False,
                None,
                "Covariates of the true covariate, 'z1 + z2'; those of the "
                "outcome when omitted",
            ),
            ParamSpec("error_var", "float", False, None, "Known error variance"),
            ParamSpec(
                "dispersion",
                "str",
                False,
                "mean",
                "Negative binomial variance: NB2 or NB1",
                ["mean", "constant"],
            ),
            ParamSpec("intpoints", "int", False, 8, _INTPOINTS),
        ]
        + _shared(
            "Observed information, sandwich or cluster sandwich",
            ["oim", "robust", "cluster"],
            maxiter=300,
            tol=1e-8,
        ),
        returns="LatentResult",
        example=(
            'sp.cme("chd ~ bp + age", df, measurements={"bp": ["bp1", "bp2"]}, '
            'family="logit")'
        ),
        tags=[
            "measurement error",
            "maximum likelihood",
            "latent variable",
            "replicates",
            "glm",
            "gllamm",
        ],
        reference="rabehesketh2003maximum; carroll2006measurement",
        assumptions=[
            "The true covariate is normal given the covariates, the error "
            "normal and independent of everything else",
        ],
        pre_conditions=["Some rows with two measurements, or error_var="],
        failure_modes=[
            FailureMode(
                "No row has two measurements",
                "statspai.IdentificationFailure",
                "Pass error_var=",
                "sp.qvf",
            ),
            FailureMode(
                "The true covariate enters an interaction or a transformation",
                _REFUSED,
                "Enter it once as a plain term, or simulate the correction",
                "sp.simex",
            ),
        ],
        not_recommended_when=["Several error-prone covariates: use sp.rcal or sp.gsem"],
        alternatives=["rcal", "simex", "gsem", "qvf"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Agrees with the same model in Stata 18 gsem at the same number of "
            "points",
        ],
    ),
]

_ERM = [
    "tests/reference_parity/test_erm_stata_parity.py",
    "tests/test_erm.py",
]
_LATENT = "tests/reference_parity/test_latent_models_stata_parity.py"
_COSTS = [
    "tests/reference_parity/test_cost_regressions_parity.py",
    "tests/test_cost_regressions.py",
]
_ERROR = [
    "tests/reference_parity/test_mismeasured_stata_parity.py",
    "tests/test_measurement_error_glm.py",
]

#: Test files that back each claim, read by the evidence index.
EVIDENCE: Dict[str, List[str]] = {
    "eregress": _ERM,
    "eprobit": _ERM,
    "eoprobit": _ERM,
    "eintreg": _ERM,
    "xtheckman": [_LATENT, "tests/test_xtheckman.py"],
    "gsem": [_LATENT, "tests/test_gsem.py"],
    "mtreatreg": [_LATENT, "tests/test_mtreatreg.py"],
    "nlsur": [
        "tests/reference_parity/test_nlsur_stata_parity.py",
        "tests/test_nlsur.py",
    ],
    "gengam": _COSTS,
    "pglm": _COSTS,
    "rcal": _ERROR,
    "qvf": _ERROR,
    "cme": _ERROR,
}
