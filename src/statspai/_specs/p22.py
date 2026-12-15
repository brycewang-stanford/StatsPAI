"""Specs of the Bayesian models of package P22 with a latent Gaussian field
or a special likelihood: nested Laplace, GAM, age-period-cohort, recurrent
events, repeated measures, sample selection and IV quantile regression. The
causal and moment-based ones are in ``p22_models.py``."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

_SPECIAL = "tests/reference_parity/test_bayes_special_parity.py"
_INLA = "tests/reference_parity/test_inla_parity.py"
_GAM = "tests/reference_parity/test_bayes_gam_parity.py"


def p(
    name: str,
    kind: str,
    default: Any,
    text: str,
    enum: Optional[List[Any]] = None,
    required: bool = False,
) -> ParamSpec:
    return ParamSpec(name, kind, required, default, text, enum)


def chain(draws: int, burnin: int, result: str, tuned: bool = False) -> List[ParamSpec]:
    """The arguments of every sampler of the package."""
    return [
        p("draws", "int", draws, "Draws kept per chain"),
        p(
            "burnin",
            "int",
            burnin,
            "Iterations discarded"
            + ("; the proposal is tuned in them" if tuned else ""),
        ),
        p("thin", "int", 1, "Keep every thin-th iteration"),
        p("chains", "int", 1, "Independent chains"),
        p("seed", "int", None, "Seed of the random generator"),
        p("level", "float", 0.95, "Mass of the credible intervals"),
        p(
            "continue_from",
            result,
            None,
            "Extend the chains of an earlier fit of the same model without a new "
            "burn-in",
        ),
        p("verbose", "bool", False, "Print a line as chains start and end"),
        p("keep_burnin", "bool", False, "Keep the burn-in rows in burnin_draws"),
    ]


SLOW = FailureMode(
    symptom="ConvergenceWarning: low effective sample size or a split R-hat above "
    "1.05",
    exception="ConvergenceWarning",
    remedy="Raise draws= and burnin=, or extend the run with continue_from=.",
    alternative="",
)
FAMILIES = ["gaussian", "binomial", "poisson", "nbinomial"]
SMOOTH_PRIOR = (
    "Prior of a standard deviation: ('pc', u, a) for P(sd > u) = a, "
    "('half_cauchy', s), ('half_normal', s), ('exponential', rate) or "
    "('gamma', shape, rate) on the precision"
)


SPECS = [
    FunctionSpec(
        name="inla",
        category="bayes",
        description=(
            "Integrated nested Laplace approximation for latent Gaussian models "
            "(R-INLA inla()): fixed effects plus iid, rw1, rw2, ar1, besag, leroux "
            "or generic Gaussian effects with gaussian, binomial, poisson or "
            "negative binomial outcomes. Posterior marginals, hyperparameters and "
            "the marginal likelihood without a chain."
        ),
        params=[
            p("formula", "str", None, "'y ~ x1 + x2': the fixed effects", None, True),
            p(
                "data",
                "DataFrame",
                None,
                "Rows; a missing outcome is predicted",
                None,
                True,
            ),
            p(
                "effects",
                "dict",
                None,
                "{column: model} or {label: {'model', 'column', 'prior', 'weight', "
                "'graph', 'scale', 'constraint', 'precision'}}; models iid, rw1, "
                "rw2, ar1, besag, leroux, generic",
            ),
            p("family", "str", "gaussian", "Outcome distribution", FAMILIES),
            p("trials", "str", None, "Column of binomial trials"),
            p("exposure", "str", None, "Column multiplying a count rate (R-INLA E=)"),
            p("offset", "str", None, "Column added to the linear predictor"),
            p("weights", "str", None, "Column scaling a gaussian precision"),
            p("prior_mean", "float", 0.0, "Prior mean of the fixed effects"),
            p("prior_var", "float", 1000.0, "Prior variance of the fixed effects"),
            p("intercept_prior_var", "float", None, "Prior variance of the constant"),
            p("family_prior", "tuple", None, "Prior of the residual or size parameter"),
            p(
                "strategy",
                "str",
                "simplified",
                "Approximation of the marginals given the hyperparameters",
                ["simplified", "gaussian", "laplace"],
            ),
            p(
                "integration",
                "str",
                "auto",
                "Points for the hyperparameters",
                ["auto", "grid", "ccd", "eb"],
            ),
            p("step", "float", None, "Grid spacing in posterior sds"),
            p("laplace_effects", "bool", False, "Laplace marginals for latent effects"),
            p("alpha", "float", 0.05, "One minus the mass of the intervals"),
        ],
        returns="INLAResult",
        example=(
            "sp.inla('y ~ x', df, effects={'region': 'iid', 'year': 'rw2'}, "
            "family='poisson', exposure='pop')"
        ),
        tags=["bayes", "inla", "laplace", "latent gaussian", "random effects", "gmrf"],
        reference="rue2009approximate; knorrheld2002block; simpson2017penalising; "
        "sorbye2014scaling",
        assumptions=[
            "Latent field Gaussian given at most a few hyperparameters",
            "Outcomes independent given the linear predictor",
        ],
        pre_conditions=["Equally spaced values for random walks", "A graph for besag"],
        failure_modes=[
            FailureMode(
                symptom="MethodIncompatibility: a graph with isolated areas or "
                "labels not in the data",
                exception="MethodIncompatibility",
                remedy="Pass a graph over the levels of the column; islands need "
                "their own constraint or a proper model such as leroux.",
                alternative="sp.bayes_gam",
            ),
            FailureMode(
                symptom="Interval of a hyperparameter far from an MCMC run with "
                "binary data and few observations per level",
                exception="",
                remedy="Use strategy='laplace' with laplace_effects=True, or "
                "check with sp.bayes_gam / sp.bayes_mixed.",
                alternative="sp.bayes_mixed",
            ),
        ],
        alternatives=["bayes_gam", "bayes_mixed", "bayes_apc"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            f"{_INLA}: R-INLA 25.10.19 means, sds, hyperparameters and marginal "
            "likelihoods; brute-force quadrature over the hyperparameters for "
            "gaussian ar1 and poisson iid models.",
            "tests/test_inla.py: gaussian groups against exact integration and "
            "interval coverage.",
        ],
    ),
    FunctionSpec(
        name="bayes_gam",
        category="bayes",
        description=(
            "Bayesian generalized additive model: penalized splines (P-splines, "
            "thin plate, by-factor curves, tensor products) and random effects "
            "as Gaussian fields with a prior on each smoothing standard "
            "deviation, sampled by MCMC (R brms / mgcv::jagam, Stata has none)."
        ),
        params=[
            p("formula", "str", None, "'y ~ z + s(x) + s(g, bs=\"re\")'", None, True),
            p(
                "data",
                "DataFrame",
                None,
                "Rows with missing values are dropped",
                None,
                True,
            ),
            p("family", "str", "gaussian", "Outcome distribution", FAMILIES),
            p("trials", "str", None, "Column of binomial trials"),
            p("exposure", "str", None, "Column multiplying a count rate"),
            p("offset", "str", None, "Column added to the linear predictor"),
            p("k", "int", 10, "Basis size of smooths without their own"),
            p("prior_scale", "float", 2.5, "Scale of the normal priors of slopes"),
            p("smooth_prior", "tuple", ("exponential", 1.0), SMOOTH_PRIOR),
            p("family_prior", "tuple", None, "Prior of the residual sd or the size"),
            *chain(4000, 1000, "BayesGAMResult"),
        ],
        returns="BayesGAMResult",
        example=(
            "sp.bayes_gam('y ~ s(age) + s(region, bs=\"re\")', df, " "family='poisson')"
        ),
        tags=["bayes", "gam", "splines", "smoothing", "additive model", "mcmc"],
        reference="lang2004bayesian; simpson2017penalising",
        assumptions=["Smooth effects add on the link scale"],
        pre_conditions=["Enough distinct values of x for the basis size k"],
        failure_modes=[
            SLOW,
            FailureMode(
                symptom="MethodIncompatibility: fewer distinct values than k",
                exception="MethodIncompatibility",
                remedy="Lower k= in s(x, k=...).",
                alternative="",
            ),
        ],
        alternatives=["gam", "inla", "bayes_mixed"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            f"{_GAM}: rstan posterior of the same model for poisson and binomial "
            "outcomes within Monte Carlo error.",
            "tests/test_bayes_gam.py: gaussian smooth against integration over the "
            "smoothing parameter; random intercepts by quadrature.",
        ],
    ),
    FunctionSpec(
        name="bayes_apc",
        category="bayes",
        description=(
            "Bayesian age-period-cohort model for rates: random-walk smooths of "
            "age, period and cohort with the identification of the linear trends "
            "explicit (R BAMP / INLA APC models, Stata apc via apcfit has no "
            "Bayesian version)."
        ),
        params=[
            p("data", "DataFrame", None, "One row per age-period cell", None, True),
            p("y", "str", None, "Number of cases", None, True),
            p("age", "str", None, "Age group", None, True),
            p("period", "str", None, "Period", None, True),
            p("cohort", "str", None, "Cohort index; default period - age"),
            p("exposure", "str", None, "Person-time"),
            p("covariates", "list[str]", None, "Log-linear covariates"),
            p("order", "int", 2, "Order of the random walks", [1, 2]),
            p(
                "drift",
                "str",
                "cohort",
                "Effect carrying the linear trend",
                ["cohort", "period"],
            ),
            p("overdispersion", "bool", False, "Independent effect per row"),
            p("trials", "str", None, "Population at risk: binomial counts"),
            p("smooth_prior", "tuple | dict", ("pc", 1.0, 0.01), SMOOTH_PRIOR),
            p("prior_var", "float", 1000.0, "Prior variance of covariate coefficients"),
            *chain(4000, 1000, "BayesAPCResult"),
        ],
        returns="BayesAPCResult",
        example="sp.bayes_apc(df, 'deaths', 'age', 'year', exposure='pop')",
        tags=[
            "bayes",
            "age-period-cohort",
            "apc",
            "epidemiology",
            "rates",
            "demography",
        ],
        reference="berzuini1994bayesian; knorrheld2001projections; knorrheld2002block",
        assumptions=[
            "Poisson (or binomial) counts given the three effects",
            "Smooth effects; one linear trend is not identified and is assigned "
            "by drift=",
        ],
        pre_conditions=["Equally spaced age and period groups of the same width"],
        failure_modes=[
            SLOW,
            FailureMode(
                symptom="Slopes change with drift=",
                exception="",
                remedy="By design: report rates and curvatures, which do not depend "
                "on it.",
                alternative="",
            ),
        ],
        alternatives=["inla", "bayes_gam"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            f"{_SPECIAL}: R-INLA 25.10.19 means within 0.04 sd and sds within 1.4% "
            "of a long chain.",
            "tests/test_bayes_recurrent.py: agreement with sp.inla and the "
            "invariance of rates to drift=.",
        ],
    ),
    FunctionSpec(
        name="bayes_recurrent",
        category="bayes",
        description=(
            "Bayesian frailty model for recurrent events on the gap or calendar "
            "timescale with a Weibull, exponential or piecewise constant baseline "
            "(Stata bayes: mestreg, R frailtypack / brms)."
        ),
        params=[
            p("formula", "str", None, "'time + event ~ x'", None, True),
            p("data", "DataFrame", None, "One row per interval at risk", None, True),
            p("id", "str", None, "Subject identifier", None, True),
            p("entry", "str", None, "Start of each interval"),
            p("timescale", "str", "gap", "Clock of the baseline", ["gap", "calendar"]),
            p(
                "baseline",
                "str",
                "weibull",
                "Baseline hazard",
                ["weibull", "exponential", "piecewise"],
            ),
            p(
                "cuts",
                "int | list[float]",
                5,
                "Piecewise baseline: cut points or count",
            ),
            p("frailty", "bool", True, "Subject frailty"),
            p("frailty_prior", "tuple", ("half_normal", 1.0), SMOOTH_PRIOR),
            p("shape_prior", "tuple", (1.0, 1.0), "Gamma prior of the Weibull shape"),
            p("prior_mean", "float | list", 0.0, "Prior means of coefficients"),
            p("prior_var", "float | list", 100.0, "Prior variances of coefficients"),
            *chain(4000, 1000, "BayesRecurrentResult"),
        ],
        returns="BayesRecurrentResult",
        example=(
            "sp.bayes_recurrent('stop + event ~ treat', df, id='id', " "entry='start')"
        ),
        tags=["bayes", "survival", "recurrent events", "frailty", "weibull"],
        reference="duchateau2003evolution",
        assumptions=["Events independent given the frailty and covariates"],
        pre_conditions=["Rows in time order within subject when entry= is omitted"],
        failure_modes=[
            SLOW,
            FailureMode(
                symptom="MethodIncompatibility: intervals overlap or run backwards",
                exception="MethodIncompatibility",
                remedy="Pass entry= or sort rows by time within subject.",
                alternative="",
            ),
        ],
        alternatives=["cox", "bayes_cox", "mestreg"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            f"{_SPECIAL}: Stata 18 bayes: mestreg posterior means within Monte "
            "Carlo error (gap time, Weibull, gamma frailty prior).",
            "tests/test_bayes_recurrent.py: posteriors by quadrature; piecewise "
            "hazard in closed form.",
        ],
    ),
    FunctionSpec(
        name="bayes_mvn",
        category="bayes",
        description=(
            "Bayesian multivariate normal model for repeated measures with an "
            "unstructured covariance between occasions and missing occasions "
            "(Stata bayesmh with likelihood(mvnormal), WinBUGS dmnorm)."
        ),
        params=[
            p("formula", "str", None, "'y ~ age'", None, True),
            p("data", "DataFrame", None, "Long form", None, True),
            p("id", "str", None, "Subject", None, True),
            p("time", "str", None, "Occasion", None, True),
            p("prior_mean", "float | array", 0.0, "Prior mean of coefficients"),
            p("prior_var", "float | array", 1000.0, "Prior variance of coefficients"),
            p("sigma_prior", "tuple", None, "(df, scale) inverse Wishart prior"),
            *chain(10000, 1000, "BayesMVNResult"),
        ],
        returns="BayesMVNResult",
        example="sp.bayes_mvn('y ~ t + x', df, id='id', time='t')",
        tags=["bayes", "repeated measures", "longitudinal", "covariance", "mvn"],
        reference="gelfand1990illustration",
        assumptions=["Missing occasions missing at random"],
        pre_conditions=["Each id and time pair at most once"],
        failure_modes=[
            SLOW,
            FailureMode(
                symptom="MethodIncompatibility: repeated id-time pairs",
                exception="MethodIncompatibility",
                remedy="Aggregate or relabel the occasions.",
                alternative="sp.bayes_mixed",
            ),
        ],
        alternatives=["bayes_mixed", "mixed"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            f"{_SPECIAL}: Stata 18 bayesmh with likelihood(mvnormal) under the "
            "same priors.",
            "tests/test_bayes_repeated_measures.py: posterior by integration, with "
            "and without missing occasions.",
        ],
    ),
    FunctionSpec(
        name="bayes_heckman",
        category="bayes",
        description=(
            "Bayesian sample selection (Heckman) model with a probit selection "
            "equation and correlated errors (Stata bayes: heckman)."
        ),
        params=[
            p("formula", "str", None, "Outcome equation", None, True),
            p("data", "DataFrame", None, "All rows, selected or not", None, True),
            p("select", "str", None, "Selection equation 's ~ z'", None, True),
            p("prior_mean", "float | array", 0.0, "Prior mean, outcome"),
            p("prior_var", "float | array", 1000.0, "Prior variance, outcome"),
            p("select_prior_mean", "float | array", 0.0, "Prior mean, selection"),
            p("select_prior_var", "float | array", 1000.0, "Prior variance, selection"),
            p("sigma_prior", "tuple", (0.001, 0.001), "Inverse gamma prior"),
            p("rho_prior_var", "float", 1.0, "Prior of rho / sqrt(1 - rho^2)"),
            *chain(10000, 2000, "BayesHeckmanResult"),
        ],
        returns="BayesHeckmanResult",
        example="sp.bayes_heckman('wage ~ educ', df, select='work ~ educ + kids')",
        tags=["bayes", "selection", "heckman", "probit", "missing not at random"],
        reference="vanhasselt2011bayesian; heckman1979sample",
        assumptions=["Bivariate normal errors"],
        pre_conditions=[
            "A variable in the selection equation excluded from the outcome"
        ],
        failure_modes=[
            SLOW,
            FailureMode(
                symptom="AssumptionWarning: no exclusion restriction",
                exception="AssumptionWarning",
                remedy="Add an instrument to the selection equation; otherwise rho "
                "rests on the normality of the errors.",
                alternative="sp.heckman",
            ),
        ],
        alternatives=["heckman"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            f"{_SPECIAL}: Stata 18 bayes: heckman under the same priors.",
            "tests/test_bayes_heckman.py: posterior by importance sampling.",
        ],
    ),
    FunctionSpec(
        name="bayes_ivqr",
        category="bayes",
        description=(
            "Quasi-Bayesian instrumental variable quantile regression: MCMC on "
            "the GMM criterion of the IV quantile conditions, the Laplace-type "
            "estimator (no R / Stata Bayesian version; frequentist R ivqr, Stata "
            "ivqreg2)."
        ),
        params=[
            p("formula", "str", None, "'y ~ x + (d ~ z)'", None, True),
            p(
                "data",
                "DataFrame",
                None,
                "Rows with missing values dropped",
                None,
                True,
            ),
            p("tau", "float", 0.5, "Quantile in (0, 1)"),
            p("prior_mean", "float | list", 0.0, "Prior means"),
            p("prior_var", "float | list", 1000.0, "Prior variances"),
            *chain(10000, 3000, "BayesIVQRResult", tuned=True),
        ],
        returns="BayesIVQRResult",
        example="sp.bayes_ivqr('y ~ x + (d ~ z)', df, tau=0.25)",
        tags=["bayes", "quantile regression", "instrumental variables", "laplace type"],
        reference="chernozhukov2003mcmc; chernozhukov2005model",
        assumptions=["Rank similarity / invariance across potential outcomes"],
        pre_conditions=["At least as many instruments as endogenous regressors"],
        failure_modes=[
            SLOW,
            FailureMode(
                symptom="Several modes and a wide interval",
                exception="",
                remedy="The criterion is not convex: run chains=4 and report "
                "the interval.",
                alternative="sp.ivqreg",
            ),
        ],
        alternatives=["qreg", "ivqreg"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "tests/test_bayes_moment_models.py: quasi-posterior by integration on a "
            "grid; 95% intervals covered 93 and 96 of 100 simulated samples."
        ],
    ),
]

EVIDENCE = {
    "inla": [_INLA, "tests/test_inla.py"],
    "bayes_gam": [_GAM, "tests/test_bayes_gam.py"],
    "bayes_apc": [_SPECIAL, "tests/test_bayes_recurrent.py"],
    "bayes_recurrent": [_SPECIAL, "tests/test_bayes_recurrent.py"],
    "bayes_mvn": [_SPECIAL, "tests/test_bayes_repeated_measures.py"],
    "bayes_heckman": [_SPECIAL, "tests/test_bayes_heckman.py"],
    "bayes_ivqr": ["tests/test_bayes_moment_models.py"],
}
