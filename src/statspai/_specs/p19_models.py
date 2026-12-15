"""Specs of the Bayesian models added with package P19: particle filter,
nonlinear and Cox regression, ordered treatment."""

from __future__ import annotations

from typing import List

from ..registry import FailureMode, ParamSpec
from .p19 import _INT, _UNIT, _p, _spec, _support

_NEW = "tests/reference_parity/test_bayes_new_models_exact_posterior.py"
_STATA = "tests/reference_parity/test_bayes_extensions_parity.py"

EVIDENCE = {
    "smc_filter": [_INT, _UNIT],
    "bayes_nl": [_NEW, _UNIT],
    "bayes_cox": [_NEW, _UNIT],
    "bayes_ordered_treatment": [_NEW, _STATA, _UNIT],
}


def _chain(draws: int, burnin: int, tune: bool = True) -> List[ParamSpec]:
    out = [
        _p("draws", "int", draws, "Draws kept per chain"),
        _p("burnin", "int", burnin, "Iterations discarded at the start of a chain"),
        _p("thin", "int", 1, "Keep one draw in thin"),
        _p("chains", "int", 1, "Number of independent chains"),
        _p("seed", "int", None, "Seed of the random numbers"),
        _p("level", "float", 0.95, "Mass of the credible intervals"),
    ]
    if tune:
        out += [
            _p("tune", "float", None, "Scale of the random-walk proposal"),
            _p("inits", "dict", None, "Starting values by parameter name"),
        ]
    return out + [
        _p("continue_from", "result", None, "Earlier result whose chains go on"),
        _p("verbose", "bool", False, "Print a line when a chain starts and ends"),
        _p("keep_burnin", "bool", False, "Keep the burn-in in result.burnin_draws"),
    ]


_MIXING = FailureMode(
    "Small effective sample size or a split R-hat above 1.05",
    "statspai.exceptions.ConvergenceWarning",
    "Raise draws= and burnin=, or run several chains",
    "sp.mcmc_summary",
)


_SMC_FILTER = [
    _p(
        "y",
        "array, dataframe or series",
        None,
        (
            "Observations in time order, one row per period (several columns "
            "for a multivariate series). A period with a missing value is "
            "predicted and not updated"
        ),
        required=True,
    ),
    _p(
        "init",
        "callable",
        None,
        (
            "init(rng, n) draws n states of the first observed period from "
            "its prior: an array (n,) or (n, d)"
        ),
        required=True,
    ),
    _p(
        "transition",
        "callable",
        None,
        (
            "transition(rng, x, t) draws the states of period t (1, 2, ...) "
            "given the (n, d) matrix x of the period before"
        ),
        required=True,
    ),
    _p(
        "log_obs",
        "callable",
        None,
        (
            "log_obs(y_t, x, t) returns the log density of y_t (a number, or "
            "a vector for a multivariate series) at each row of x. Include "
            "the constants if the likelihood is to be compared across models"
        ),
        required=True,
    ),
    _p(
        "method",
        "str",
        "bootstrap",
        (
            "'auxiliary' selects the ancestors by how well their predicted "
            "position explains the next observation before moving them, "
            "which helps when the observations are informative"
        ),
        ["bootstrap", "auxiliary"],
    ),
    _p(
        "look_ahead",
        "callable",
        None,
        (
            "look_ahead(x, t) returns the point at which the auxiliary "
            "filter evaluates y_t, usually the mean of the transition from "
            "x. Needed for method='auxiliary'"
        ),
    ),
    _p("n_particles", "int", 2000, ("Number of particles")),
    _p(
        "resampling",
        "str",
        "systematic",
        (
            "Resampling scheme; all are unbiased, the first three with less "
            "variance than multinomial"
        ),
        ["systematic", "stratified", "residual", "multinomial"],
    ),
    _p(
        "ess_threshold",
        "float",
        0.5,
        (
            "Resample when the effective sample size is below this share of "
            "the particles (bootstrap filter). 1 resamples every period"
        ),
    ),
    _p(
        "state_names",
        "sequence of str",
        None,
        ("Default x for a scalar state, x1, x2, ... otherwise"),
    ),
    _p(
        "keep_paths",
        "bool",
        False,
        ("Keep every period's particles for trajectories()"),
    ),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
    _p("seed", "int", None, ("Seed of the random numbers")),
]

_BAYES_NL = [
    _p(
        "formula",
        "str",
        None,
        (
            '"y ~ {a} - {b} * {g}^x". Operators + - * / ^, comparisons and '
            "the functions ln, exp, sqrt, normal, cond ... of sp.nls"
        ),
        required=True,
    ),
    _p(
        "data",
        "DataFrame",
        None,
        (
            "Rows with a missing value in the outcome or the regression "
            "function are dropped"
        ),
        required=True,
    ),
    _p(
        "priors",
        "dict",
        None,
        (
            'One prior per parameter of the formula, as text: {"a": '
            '"normal(0, var=1e6)", "g": "uniform(0.5, 1)"} (the '
            "families of sp.bayes_custom). There is no default: a nonlinear "
            "parameter under a flat prior can have an improper posterior"
        ),
        required=True,
    ),
    _p("errors", "str", "normal", ("Distribution of the errors"), ["normal", "t"]),
    _p("dof", "float", 5.0, ("Degrees of freedom for errors='t'")),
    _p(
        "start",
        "dict",
        None,
        (
            "Starting values by parameter. Default: the least-squares fit "
            "inside the support of the priors"
        ),
    ),
    _p(
        "sampler",
        "str",
        "rwm",
        (
            "As in sp.bayes_custom. The random walk is shaped by the "
            "curvature at the posterior mode; 'nuts' is slower per draw and "
            "mixes better when the posterior is strongly curved"
        ),
        ["rwm", "nuts", "hmc", "griddy"],
    ),
    *_chain(10000, 2000, tune=False),
]

_BAYES_COX = [
    _p(
        "formula",
        "str",
        None,
        (
            '"time + event ~ x1 + x2", "Surv(time, event) ~ x1 + x2" or '
            '"Surv(entry, time, event) ~ x1 + x2", as in sp.cox'
        ),
        required=True,
    ),
    _p(
        "data",
        "DataFrame",
        None,
        ("Rows with a missing value are dropped"),
        required=True,
    ),
    _p(
        "event",
        "str",
        None,
        (
            "Event indicator (1 = event, 0 = censored) when the formula does "
            "not name it"
        ),
    ),
    _p("entry", "str", None, ("Time at which the subject came under observation")),
    _p(
        "strata",
        "str",
        None,
        ("Separate baseline hazards by the values of this column"),
    ),
    _p(
        "baseline",
        "str",
        "partial",
        (
            "'partial': the partial likelihood, the limit of a gamma process "
            "prior on the baseline that carries no information"
        ),
        ["partial", "piecewise"],
    ),
    _p(
        "ties",
        "str",
        "efron",
        ("Tied event times in the partial likelihood"),
        ["efron", "breslow"],
    ),
    _p(
        "cuts",
        "int or sequence of float",
        None,
        (
            "Piecewise: the number of intervals, or the interior cutpoints. "
            "Default one interval per ten events, at most ten, placed at "
            "quantiles of the event times"
        ),
    ),
    _p(
        "baseline_prior",
        "tuple",
        None,
        (
            "Piecewise: gamma prior of every level at the mean of the "
            "regressors. Default shape 0.01 with the rate that centres it at "
            "the overall event rate"
        ),
    ),
    _p(
        "prior_mean",
        "float or array",
        0.0,
        (
            "Normal prior of the log hazard ratios, as in sp.bayes_regress; "
            "mean 0 and variance 100 by default"
        ),
    ),
    _p(
        "prior_var",
        "float or array",
        None,
        (
            "Normal prior of the log hazard ratios, as in sp.bayes_regress; "
            "mean 0 and variance 100 by default"
        ),
    ),
    _p(
        "coef_prior",
        "dict or str",
        None,
        (
            'Other priors by coefficient: {"x": "cauchy(0, 2.5)"}; '
            "normal, Student-t, Cauchy, Laplace or flat"
        ),
    ),
    _p(
        "constraints",
        "str, list or dict",
        None,
        ('Linear inequalities such as "x > 0"'),
    ),
    *_chain(10000, 2000),
]

_BAYES_ORDERED_TREATMENT = [
    _p(
        "formula",
        "str",
        None,
        (
            'Outcome equation, "y ~ x1 + x2", without the treatment: an '
            'indicator for every level above the lowest is added. "y ~ 1" '
            "has no regressor"
        ),
        required=True,
    ),
    _p(
        "treat_formula",
        "str",
        None,
        (
            'Treatment equation, "d ~ x1 + z". At least one regressor '
            "should be excluded from the outcome equation; without one, rho "
            "is identified by functional form only and a warning says so"
        ),
        required=True,
    ),
    _p(
        "data",
        "DataFrame",
        None,
        ("Rows with a missing value in either equation are dropped"),
        required=True,
    ),
    _p(
        "outcome_model",
        "str",
        "ordered",
        (
            "'ordered': ordered probit, a probit for two categories. "
            "'normal': a continuous outcome with error variance sigma2"
        ),
        ["ordered", "normal"],
    ),
    _p(
        "prior_var",
        "float or array",
        None,
        (
            "Variance of the independent N(0, prior_var) priors of the "
            "slopes and treatment effects. Default 100"
        ),
    ),
    _p(
        "cut_prior_var",
        "float",
        100.0,
        (
            "The cutpoints are independent N(0, cut_prior_var) restricted to "
            "increasing order; also the prior variance of the intercept of a "
            "continuous outcome"
        ),
    ),
    _p(
        "sigma2_prior",
        "tuple",
        (0.01, 0.01),
        ("sigma2 ~ InvGamma(alpha0 / 2, delta0 / 2) (continuous outcome)"),
    ),
    *_chain(5000, 1000),
]

SPECS = [
    _spec(
        "smc_filter",
        _SMC_FILTER,
        description=(
            "Particle filter for a state-space model given by functions: "
            "filtered states, an unbiased likelihood estimate, effective "
            "sample sizes and smoothed trajectories. Bootstrap and auxiliary "
            "filters. R pomp::pfilter."
        ),
        returns="SMCFilterResult",
        example=(
            "sp.smc_filter(y, init, transition, log_obs, n_particles=2000, " "seed=1)"
        ),
        tags=["particle filter", "state space", "sequential monte carlo"],
        reference="gordon1993novel, pitt1999filtering",
        assumptions=["A Markov state; observations independent given the states"],
        pre_conditions=[
            "transition= draws the next state, log_obs= returns log densities",
            "Fixed parameters: the filter does not estimate them",
        ],
        failure_modes=[
            FailureMode(
                "Effective sample size falls to a few particles",
                "statspai.exceptions.ConvergenceWarning",
                "Raise n_particles= or use method='auxiliary'",
                "sp.statespace",
            ),
            FailureMode(
                "Every particle has zero density at some period",
                "statspai.exceptions.NumericalInstability",
                "Widen the transition or initial distribution, check log_obs",
                "",
            ),
        ],
        alternatives=["statespace", "stochvol"],
        typical_n_min=10,
        validation_notes=[
            f"Kalman filter of a linear Gaussian model, states and "
            f"likelihood, and unbiasedness of the likelihood: {_INT}."
        ],
    ),
    _spec(
        "bayes_nl",
        _BAYES_NL,
        description=(
            "Bayesian nonlinear regression with the formula syntax of sp.nls "
            "and a prior for every parameter; normal or Student-t errors, "
            "predictions and the marginal likelihood. Stata bayesmh with a "
            "substitutable expression, WinBUGS / Stan programs."
        ),
        returns="BayesNLResult",
        example=(
            'sp.bayes_nl("y ~ {a} - {b} * {g}^x", df, {"a": "normal(0, '
            'sd=10)", "b": "normal(0, sd=10)", "g": "uniform(0.5, 1)", '
            '"tau": "gamma(0.001, rate=0.001)"}, seed=1)'
        ),
        tags=["nonlinear regression", "growth curve", "dose response"],
        reference="metropolis1953equation, hastings1970monte",
        assumptions=[
            "The regression function is right",
            "Independent errors with one variance",
        ],
        pre_conditions=["A prior for every parameter, the error scale included"],
        failure_modes=[
            _MIXING,
            _support(
                "A parameter of the formula has no prior",
                'Name it in priors=, \'{"b": "normal(0, sd=10)"}\'',
            ),
        ],
        alternatives=["nls", "bayes_custom", "bayes_quadrature"],
        typical_n_min=10,
        validation_notes=[
            "Posterior of a growth curve with two parameters integrated out "
            f"by algebra and two on a grid: {_NEW}."
        ],
    ),
    _spec(
        "bayes_cox",
        _BAYES_COX,
        description=(
            "Bayesian proportional hazards: the partial likelihood (Efron or "
            "Breslow ties) or a piecewise constant baseline with gamma levels "
            "integrated out; strata, delayed entry, survival curves. R "
            "brms(family=cox), spBayesSurv; Stata bayes: streg for "
            "parametric baselines."
        ),
        returns="BayesCoxResult",
        example='sp.bayes_cox("Surv(time, event) ~ x + z", df, seed=1)',
        tags=["survival", "cox", "hazard ratio", "piecewise exponential"],
        reference="kalbfleisch1978nonparametric, cox1972regression",
        assumptions=[
            "Proportional hazards within a stratum",
            "Censoring independent of the event time given the regressors",
        ],
        pre_conditions=["Some events; entry= earlier than the exit time"],
        failure_modes=[
            _MIXING,
            FailureMode(
                "No event in the sample, or a regressor that does not vary",
                "statspai.exceptions.DataInsufficient",
                "Check the event indicator (1 = event)",
                "sp.cox",
            ),
        ],
        alternatives=["cox", "bayes_custom"],
        typical_n_min=30,
        validation_notes=[
            f"Two-dimensional grid with independent likelihoods: {_NEW}."
        ],
    ),
    _spec(
        "bayes_ordered_treatment",
        _BAYES_ORDERED_TREATMENT,
        description=(
            "Effect of an ordered treatment that is chosen on unobservables, "
            "on an ordered, binary or continuous outcome: two equations with "
            "correlated normal errors. Stata eoprobit / eregress with "
            "entreat(, nointeract) has the same likelihood."
        ),
        returns="BayesOrderedTreatmentResult",
        example='sp.bayes_ordered_treatment("y ~ x", "dose ~ x + z", df, seed=1)',
        tags=["selection on unobservables", "ordered probit", "endogenous"],
        reference="chib2000bayesian",
        assumptions=[
            "Errors of the two equations are bivariate normal",
            "An instrument shifts the treatment and not the outcome",
            "Treatment effects are shifts of the latent index, the same for all",
        ],
        pre_conditions=["Treatment and outcome vary; categories in order"],
        failure_modes=[
            _MIXING,
            FailureMode(
                "No regressor of the treatment is excluded from the outcome",
                "statspai.exceptions.AssumptionWarning",
                "Add an instrument; rho is otherwise identified by normality",
                "sp.biprobit",
            ),
        ],
        alternatives=["biprobit", "ivreg", "heckman"],
        typical_n_min=200,
        validation_notes=[
            f"Likelihood at the Stata 18 estimates to 2e-8: {_STATA}.",
            f"Posterior by importance sampling from an independent density: {_NEW}.",
        ],
    ),
]
