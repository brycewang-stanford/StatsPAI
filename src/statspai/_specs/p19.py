"""Specs of the Bayesian tools added with package P19: Bayes factors of the
classical tests, exact change-points, closed forms and integration
without a chain. The models with a sampler are in ``p19_models.py``."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

_BF = "tests/reference_parity/test_bayes_factor_tests_parity.py"
_CP = "tests/reference_parity/test_bayes_changepoint_parity.py"
_INT = "tests/reference_parity/test_bayes_integration_exact.py"
_UNIT = "tests/test_bayes_p19_surface.py"

EVIDENCE = {
    "bf_ttest": [_BF, "tests/test_bayes_factor_tests.py"],
    "bf_correlation": [_BF, "tests/test_bayes_factor_tests.py"],
    "bf_contingency": [_BF, "tests/test_bayes_factor_tests.py"],
    "bf_anova": [_BF, "tests/test_bayes_factor_tests.py"],
    "bf_regression": [_BF, "tests/test_bayes_factor_tests.py"],
    "bayes_changepoint": [_CP, _UNIT],
    "bayes_conjugate": [_INT, _UNIT],
    "bayes_quadrature": [_INT, _UNIT],
    "importance_sampling": [_INT, _UNIT],
}


def _p(
    name: str,
    kind: str,
    default: Any,
    text: str,
    enum: Optional[List[Any]] = None,
    required: bool = False,
) -> ParamSpec:
    return ParamSpec(name, kind, required, default, text, enum)


_PRIOR = FailureMode(
    "The Bayes factor changes a lot with the scale of the prior",
    "(none, informational)",
    "Report it for scale='medium' and 'wide'; state the scale with the number",
    "sp.savage_dickey",
)
_CONSTANT = FailureMode(
    "A sample is constant or has fewer observations than the test needs",
    "statspai.exceptions.DataInsufficient",
    "Check the column and its missing values",
    "",
)


def _support(what: str, fix: str) -> FailureMode:
    return FailureMode(what, "statspai.exceptions.MethodIncompatibility", fix, "")


_BF_TTEST = [
    _p(
        "x",
        "array or column name",
        None,
        ("The sample, or the outcome when group is given"),
        required=True,
    ),
    _p("y", "array or column name", None, ("Second sample")),
    _p("data", "DataFrame", None, ("Table with the columns named in the call")),
    _p(
        "group",
        "str",
        None,
        ("Column of data with two values; the first in sorted order is " "sample one"),
    ),
    _p("paired", "bool", False, ("Test the mean of x - y")),
    _p("mu", "float", 0.0, ("Mean under the null (one-sample and paired tests)")),
    _p(
        "scale",
        "str or float",
        "medium",
        ("Scale of the Cauchy prior on the effect size: sqrt(2)/2, 1, " "sqrt(2)"),
        ["medium", "wide", "ultrawide"],
    ),
    _p(
        "alternative",
        "str",
        "two-sided",
        (
            "One-sided alternatives cut the prior at zero. The result then "
            "also holds the opposite side"
        ),
        ["two-sided", "greater", "less"],
    ),
    _p(
        "interval",
        "tuple",
        None,
        (
            "Cut the prior of the effect size to this interval instead; the "
            "second row is its complement"
        ),
    ),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
]

_BF_CORRELATION = [
    _p("x", "array or column name", None, ("First variable or sample"), required=True),
    _p("y", "array or column name", None, ("Second variable or sample"), required=True),
    _p("data", "DataFrame", None, ("Table with the columns named in the call")),
    _p(
        "scale",
        "str or float",
        "medium",
        ("1/3, 1/sqrt(3), 1"),
        ["medium", "wide", "ultrawide"],
    ),
    _p(
        "alternative",
        "str",
        "two-sided",
        ("Two-sided, or the prior cut at zero to one side"),
        ["two-sided", "greater", "less"],
    ),
    _p(
        "interval",
        "tuple",
        None,
        ("Cut the prior to this interval; the second row is its complement"),
    ),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
]

_BF_CONTINGENCY = [
    _p(
        "x",
        "table of counts, or array / column name",
        None,
        ("A matrix or DataFrame of counts, or the row variable"),
        required=True,
    ),
    _p("y", "array or column name", None, ("The column variable")),
    _p("data", "DataFrame", None, ("Table with the columns named in the call")),
    _p(
        "sampling",
        "str",
        "joint",
        (
            "What the design fixed: nothing, the grand total, the row totals "
            "(a comparison of groups), the column totals, or both margins (2 "
            "x 2 tables only). R calls them poisson, jointMulti, indepMulti "
            "and hypergeom"
        ),
        ["poisson", "joint", "rows", "columns", "hypergeometric"],
    ),
    _p(
        "prior_concentration",
        "float",
        1.0,
        ("Parameter of the Dirichlet (or gamma) prior of every cell"),
    ),
]

_BF_ANOVA = [
    _p(
        "formula",
        "str",
        None,
        ('"y ~ a * b"; every variable is a factor unless named in ' "covariates"),
        required=True,
    ),
    _p(
        "data",
        "DataFrame",
        None,
        ("Table with the columns named in the call"),
        required=True,
    ),
    _p(
        "random",
        "str or list",
        None,
        (
            "Factors with random levels, such as the subject of a repeated "
            "measures design. Named in the formula or not, they are in every "
            "model, including the one all others are compared with"
        ),
    ),
    _p(
        "covariates",
        "str or list",
        None,
        (
            "Numeric variables of the formula, entered linearly (main "
            "effects only). They share one g as in lmBF"
        ),
    ),
    _p(
        "models",
        "str",
        "hierarchical",
        (
            "'hierarchical' compares every model in which an interaction "
            "comes with its lower-order terms; 'full' only the model as "
            "written"
        ),
        ["hierarchical", "full"],
    ),
    _p(
        "scale_fixed",
        "str or float",
        "medium",
        ("1/2, sqrt(2)/2, 1"),
        ["medium", "wide", "ultrawide"],
    ),
    _p(
        "scale_random",
        "float",
        1.0,
        ("Scale of random factors and of interactions with one"),
    ),
    _p(
        "scale_covariate",
        "str or float",
        "medium",
        ("sqrt(2)/4, 1/2, sqrt(2)/2"),
        ["medium", "wide", "ultrawide"],
    ),
    _p("seed", "int", 0, ("Seed of the random numbers")),
]

_BF_REGRESSION = [
    _p(
        "formula",
        "str",
        None,
        ('"y ~ x1 + x2 + x3" with numeric regressors'),
        required=True,
    ),
    _p(
        "data",
        "DataFrame",
        None,
        ("Table with the columns named in the call"),
        required=True,
    ),
    _p(
        "models",
        "str",
        "all",
        ("'all' compares every subset of the regressors (at most 15)"),
        ["all", "full"],
    ),
    _p(
        "scale",
        "str or float",
        "medium",
        ("sqrt(2)/4, 1/2, sqrt(2)/2"),
        ["medium", "wide", "ultrawide"],
    ),
]

_BAYES_CHANGEPOINT = [
    _p(
        "y",
        "str or array",
        None,
        ("The series in time order: a column of data or the values"),
        required=True,
    ),
    _p("data", "DataFrame", None, ("Table with the columns named in the call")),
    _p(
        "model",
        "str",
        "poisson",
        (
            "Counts with a piecewise constant rate, successes with a "
            "piecewise constant probability, or normal values whose mean and "
            "variance both change"
        ),
        ["poisson", "binomial", "normal"],
    ),
    _p(
        "n_changes",
        "int or sequence of int",
        1,
        (
            "Number of changes. With several values, e.g. range(5), the "
            "result compares them under equal prior probabilities and "
            "reports the most probable one"
        ),
    ),
    _p(
        "prior",
        "tuple or str",
        None,
        (
            "Prior of every regime's parameter. 'poisson': (shape, rate) of "
            "a gamma. 'binomial': (a, b) of a beta. 'normal': (mean, n0, "
            "shape, scale), variance ~ InvGamma(shape, scale) and mean | "
            "variance ~ N(mean, variance / n0)"
        ),
    ),
    _p(
        "change_prior",
        "str or tuple",
        "uniform",
        (
            "'uniform': every set of change-points has the same probability. "
            "(a, b): the Markov prior of Chib (1998), in which a regime "
            "continues with probability p ~ Beta(a, b) and the last one "
            "until the end, as in R MCMCpack::MCMCpoissonChange"
        ),
    ),
    _p("exposure", "str or array", None, ("Exposure of each count")),
    _p(
        "trials",
        "str or array",
        None,
        ("Trials of each binomial observation; default 1"),
    ),
    _p(
        "time",
        "str",
        None,
        ("Labels of the periods. Rows are sorted by it. Default 0, 1, "),
    ),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
]

_BAYES_CONJUGATE = [
    _p(
        "y",
        "str, number or array",
        None,
        (
            "The outcome: a column of data, or the numbers themselves. For "
            "'binomial' 0/1 values, or successes out of trials"
        ),
        required=True,
    ),
    _p(
        "data",
        "DataFrame",
        None,
        ("Rows with a missing value in the columns used are dropped"),
    ),
    _p(
        "model",
        "str",
        "binomial",
        (
            "'binomial': p ~ Beta(a, b). 'poisson': counts with mean rate * "
            "exposure, rate ~ Gamma(shape, rate). 'exponential': durations "
            "with hazard rate ~ Gamma(shape, rate)"
        ),
        ["binomial", "poisson", "exponential", "normal"],
    ),
    _p(
        "prior",
        "tuple or str",
        None,
        (
            "The prior's parameters in the order above: (a, b); (shape, "
            "rate), the gamma with mean shape / rate; (mean, sd); or (mean, "
            "n0, shape, scale). Default: the Jeffreys prior, Beta(1/2, 1/2), "
            "rate^(-1/2), 1 / rate, a flat mean, and 1 / variance"
        ),
    ),
    _p(
        "trials",
        "str, number or array",
        None,
        ("Number of trials of each binomial observation; default 1"),
    ),
    _p(
        "exposure",
        "str, number or array",
        None,
        ("Exposure (person-years, area, expected count) of each count"),
    ),
    _p(
        "sigma",
        "str, number or array",
        None,
        (
            "Known standard deviation of a normal observation. One value per "
            "observation combines estimates by their standard errors (the "
            "fixed-effect normal-normal model)"
        ),
    ),
    _p(
        "by",
        "str",
        None,
        ("Column of groups; each gets its own posterior under the same " "prior"),
    ),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
]

_BAYES_QUADRATURE = [
    _p(
        "logpost",
        "callable",
        None,
        (
            "Log posterior up to a constant, or the log likelihood when "
            "priors is given. Called as in sp.bayes_custom: logpost(theta) "
            "or logpost(theta, data), with theta a dict by name when priors "
            "or bounds is given"
        ),
        required=True,
    ),
    _p(
        "init",
        "sequence of float or dict",
        None,
        ("Starting values for the search of the mode"),
        required=True,
    ),
    _p("data", "DataFrame", None, ("Passed to logpost as its second argument")),
    _p("priors", "dict", None, ("Priors by parameter name, as in sp.bayes_custom")),
    _p(
        "bounds",
        "dict",
        None,
        (
            '{"sigma": (0, None)}; the integration runs on the log or '
            "logit scale of a bounded parameter"
        ),
    ),
    _p("param_names", "sequence of str", None, ("Names when init is a sequence")),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
    _p(
        "tol",
        "float",
        0.0001,
        (
            "Stop when halving the step changes every mean and standard "
            "deviation by less than tol posterior standard deviations and "
            "the log integral by less than tol"
        ),
    ),
    _p(
        "max_eval", "int", 500000, ("Limit on the evaluations of logpost per parameter")
    ),
]

_IMPORTANCE_SAMPLING = [
    _p(
        "logpost",
        "callable",
        None,
        (
            "Log posterior up to a constant, or the log likelihood when "
            "priors is given; called as in sp.bayes_custom"
        ),
        required=True,
    ),
    _p(
        "init",
        "sequence of float or dict",
        None,
        ("Starting values for the search of the mode"),
        required=True,
    ),
    _p("data", "DataFrame", None, ("Passed to logpost as its second argument")),
    _p(
        "priors",
        "dict",
        None,
        (
            "As in sp.bayes_custom. Sampling is on the log or logit scale of "
            "a bounded parameter"
        ),
    ),
    _p(
        "bounds",
        "dict",
        None,
        (
            "As in sp.bayes_custom. Sampling is on the log or logit scale of "
            "a bounded parameter"
        ),
    ),
    _p("param_names", "sequence of str", None, ("Names when init is a sequence")),
    _p(
        "proposal",
        "dict",
        None,
        (
            '{"mean": ..., "cov": ...} on the natural scale, in place of '
            "the Laplace approximation"
        ),
    ),
    _p(
        "dof",
        "float",
        5.0,
        (
            "Degrees of freedom of the proposal; np.inf for a normal one. "
            "The weights have finite variance only if the proposal has "
            "heavier tails than the posterior"
        ),
    ),
    _p("inflate", "float", 1.2, ("Factor on the proposal's standard deviations")),
    _p(
        "adapt",
        "int",
        2,
        (
            "Number of rounds in which mean and covariance are re-estimated "
            "from the weighted draws; 0 keeps the first proposal"
        ),
    ),
    _p("draws", "int", 10000, ("Number of draws from the proposal")),
    _p(
        "smooth",
        "bool",
        False,
        (
            "Use Pareto-smoothed weights (sp.psis) in the estimates. Less "
            "variance when the largest weights dominate, at the price of a "
            "small bias"
        ),
    ),
    _p("level", "float", 0.95, ("Mass of the credible intervals")),
    _p("seed", "int", None, ("Seed of the random numbers")),
]


def _spec(name: str, params: List[ParamSpec], **kw: Any) -> FunctionSpec:
    kw.setdefault("validation_status", "validated")
    return FunctionSpec(name=name, category="bayes", params=params, **kw)


_JZS = [
    "Normal errors with one variance",
    "The prior scale describes the effects that were expected before the data",
]

SPECS = [
    _spec(
        "bf_ttest",
        _BF_TTEST,
        description=(
            "JZS Bayes factor of the one-sample, paired or two-sample t test: "
            "a Cauchy prior on the standardised effect against no effect, "
            "with the posterior of the effect size. R BayesFactor::ttestBF."
        ),
        returns="BayesFactorTestResult",
        example='sp.bf_ttest("score", data=df, group="treated")',
        tags=["bayes factor", "t test", "JZS", "effect size"],
        reference="rouder2009bayesian, morey2011bayes",
        assumptions=_JZS,
        pre_conditions=["At least two observations per sample"],
        failure_modes=[_PRIOR, _CONSTANT],
        alternatives=["ttest", "bf_anova", "bayes_regress"],
        typical_n_min=5,
        validation_notes=[f"R BayesFactor 0.9.12-4.8 to 1e-8: {_BF}."],
    ),
    _spec(
        "bf_correlation",
        _BF_CORRELATION,
        description=(
            "Bayes factor for a correlation under a stretched beta prior, by "
            "exact integration, with the posterior of rho. R "
            "BayesFactor::correlationBF, JASP."
        ),
        returns="BayesFactorTestResult",
        example='sp.bf_correlation("x", "y", data=df)',
        tags=["bayes factor", "correlation"],
        reference="ly2016harold",
        assumptions=["Bivariate normal observations"],
        pre_conditions=["Three pairs or more, neither variable constant"],
        failure_modes=[_PRIOR, _CONSTANT],
        alternatives=["pwcorr", "bf_regression"],
        typical_n_min=10,
        validation_notes=[f"Two-sided value against R BayesFactor: {_BF}."],
        limitations=[
            "one-sided values: the convention can differ from R's, whose "
            "one-sided values do not average to its own two-sided value "
            "(ours do)"
        ],
    ),
    _spec(
        "bf_contingency",
        _BF_CONTINGENCY,
        description=(
            "Bayes factor of dependence in a contingency table under the "
            "sampling plans of Gunel and Dickey. R "
            "BayesFactor::contingencyTableBF."
        ),
        returns="BayesFactorTestResult",
        example='sp.bf_contingency("smoker", "ill", data=df, sampling="rows")',
        tags=["bayes factor", "contingency table", "independence"],
        reference="gunel1974bayes, jamil2017default",
        assumptions=["Independent observations, classified once each"],
        pre_conditions=["sampling= names the totals that the design fixed"],
        failure_modes=[
            _PRIOR,
            _support(
                "Both margins fixed in a table larger than 2 x 2",
                "Use sampling='joint', 'rows' or 'columns'",
            ),
        ],
        alternatives=["tab", "fisher_exact"],
        typical_n_min=10,
        validation_notes=[f"All five plans against R BayesFactor to 1e-8: {_BF}."],
    ),
    _spec(
        "bf_anova",
        _BF_ANOVA,
        description=(
            "Bayes factors of ANOVA designs with fixed and random factors and "
            "covariates (multivariate Cauchy priors), for every hierarchical "
            "model, with inclusion probabilities. R BayesFactor::anovaBF and "
            "lmBF."
        ),
        returns="BayesFactorTestResult",
        example='sp.bf_anova("rt ~ cond * group", df, random="subject")',
        tags=["bayes factor", "anova", "repeated measures"],
        reference="rouder2012default",
        assumptions=_JZS,
        pre_conditions=["Every fixed factor has at least two levels"],
        failure_modes=[_PRIOR, _CONSTANT],
        alternatives=["anova", "bf_regression", "bma"],
        typical_n_min=20,
        validation_notes=[
            f"R BayesFactor within its Monte Carlo error: {_BF}.",
            "R's default importance sampler was off by 0.6 percent on one "
            "design where two-dimensional quadrature agrees with ours; the "
            "fixture therefore uses its simple Monte Carlo method.",
        ],
    ),
    _spec(
        "bf_regression",
        _BF_REGRESSION,
        description=(
            "JZS Bayes factors of all subsets of numeric regressors, or of "
            "one model, against the intercept alone. R "
            "BayesFactor::regressionBF."
        ),
        returns="BayesFactorTestResult",
        example='sp.bf_regression("y ~ x1 + x2 + x3", df)',
        tags=["bayes factor", "variable selection", "JZS"],
        reference="rouder2012regression, liang2008mixtures",
        assumptions=_JZS,
        pre_conditions=["Numeric regressors, at most 15 with models='all'"],
        failure_modes=[_PRIOR, _CONSTANT],
        alternatives=["bma", "bayes_shrink"],
        typical_n_min=20,
        validation_notes=[f"R BayesFactor to 1e-8: {_BF}."],
    ),
    _spec(
        "bayes_changepoint",
        _BAYES_CHANGEPOINT,
        description=(
            "Change-points of a Poisson, binomial or normal series integrated "
            "exactly: posterior of the dates, of every regime's parameter and "
            "of the number of changes. R MCMCpack::MCMCpoissonChange samples "
            "the same Poisson model."
        ),
        returns="BayesChangepointResult",
        example='sp.bayes_changepoint("count", df, time="year", prior=(2, 1))',
        tags=["change point", "structural break", "poisson"],
        reference="chib1998estimation, fearnhead2006exact, barry1992product",
        assumptions=[
            "Observations are independent within a regime",
            "Regimes have independent conjugate priors",
        ],
        pre_conditions=["One series without gaps, at most 5000 periods"],
        failure_modes=[
            FailureMode(
                "The number of changes depends on the prior of the regimes",
                "(none, informational)",
                "State prior= and compare two choices",
                "",
            ),
            FailureMode(
                "Missing values or fewer periods than regimes",
                "statspai.exceptions.DataInsufficient",
                "Fill or drop the periods, or ask for fewer changes",
                "sp.structural_break",
            ),
        ],
        alternatives=["mswitch", "bayes_regress"],
        typical_n_min=20,
        validation_notes=[
            "R MCMCpack 1.7-2 within its Monte Carlo error, and enumeration "
            f"of all configurations to 1e-9: {_CP}."
        ],
    ),
    _spec(
        "bayes_conjugate",
        _BAYES_CONJUGATE,
        description=(
            "Closed-form posterior of a proportion, a rate, a hazard or a "
            "normal mean, by group if asked, with tail probabilities and the "
            "predictive distribution. Stata bayesmh with conjugate priors."
        ),
        returns="BayesConjugateResult",
        example='sp.bayes_conjugate("deaths", df, model="poisson", prior=(2, 1))',
        tags=["conjugate", "beta binomial", "gamma poisson", "closed form"],
        reference="",
        assumptions=["Exchangeable observations of the stated distribution"],
        pre_conditions=["Outcome in the support of the model"],
        failure_modes=[
            _support(
                "The outcome is outside the support, such as negative counts",
                "Check model= and the column",
            ),
            _support(
                "prior= has the wrong number of parameters",
                "Follow the order in the docstring, or prior='jeffreys'",
            ),
        ],
        alternatives=["bayes_regress", "bayes_custom", "ci"],
        typical_n_min=1,
        validation_notes=[f"Numerical integration to 1e-7: {_INT}."],
    ),
    _spec(
        "bayes_quadrature",
        _BAYES_QUADRATURE,
        description=(
            "Posterior of up to three parameters by integration on a lattice, "
            "refined until it stops moving: moments, quantiles, marginal "
            "densities and the marginal likelihood without Monte Carlo error."
        ),
        returns="BayesQuadratureResult",
        example=(
            'sp.bayes_quadrature(loglik, {"a": 0.0, "s": 1.0}, df, '
            'priors={"a": "flat", "s": "half_cauchy(0, 2.5)"})'
        ),
        tags=["quadrature", "marginal likelihood", "exact"],
        reference="trefethen2014exponentially",
        assumptions=["A smooth posterior with one mode and tails that vanish"],
        pre_conditions=["At most three parameters"],
        failure_modes=[
            FailureMode(
                "The lattice does not settle within max_eval",
                "statspai.exceptions.ConvergenceFailure",
                "Raise max_eval= or tol=, or transform a ridge away",
                "sp.bayes_custom",
            ),
            _support(
                "More parameters than the lattice can hold",
                "Use a sampler",
            ),
        ],
        alternatives=["importance_sampling", "bayes_custom"],
        typical_n_min=1,
        validation_notes=[f"Conjugate regression to 1e-4 and better: {_INT}."],
    ),
    _spec(
        "importance_sampling",
        _IMPORTANCE_SAMPLING,
        description=(
            "Independent weighted draws from a user-written posterior with a "
            "Student-t proposal at the mode: estimates with standard errors, "
            "the marginal likelihood, effective sample size and the Pareto k "
            "of the weights."
        ),
        returns="ImportanceSamplingResult",
        example=(
            'sp.importance_sampling(loglik, {"a": 0.0, "s": 1.0}, df, '
            'priors={"a": "flat", "s": "half_cauchy(0, 2.5)"}, seed=1)'
        ),
        tags=["importance sampling", "marginal likelihood", "pareto k"],
        reference="geweke1989bayesian, vehtari2017practical",
        assumptions=["The proposal has heavier tails than the posterior"],
        pre_conditions=["One mode; parameters on an open set after bounds="],
        failure_modes=[
            FailureMode(
                "Pareto k above 0.7: a few draws carry the estimate",
                "statspai.exceptions.ConvergenceWarning",
                "Lower dof=, raise inflate= or adapt=, or use a sampler",
                "sp.bayes_custom",
            ),
            _support("init= has zero posterior density", "Start inside the support"),
        ],
        alternatives=["bayes_quadrature", "bayes_custom", "psis"],
        typical_n_min=1,
        validation_notes=[f"Conjugate regression within its own error: {_INT}."],
    ),
]
