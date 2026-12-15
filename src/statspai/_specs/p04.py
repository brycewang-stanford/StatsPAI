"""Specs of the count-regression family (``count_reg`` and its Stata-named
entries), ``qcount``, the bivariate counts and the user-defined GLM parts."""

from __future__ import annotations

from typing import Any, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_PARITY = "tests/reference_parity/test_count_models_b7_parity.py"
_GLM = "tests/reference_parity/test_glm_gee_b7_parity.py"

EVIDENCE = {
    "count_reg": ["tests/test_count_reg.py", _PARITY],
    "gnbreg": ["tests/test_count_reg.py", _PARITY],
    "gpoisson": ["tests/test_count_reg.py", _PARITY],
    "cpoisson": ["tests/test_count_reg.py", _PARITY],
    "qcount": ["tests/test_qcount.py", _PARITY],
    "bivariate_count": ["tests/test_bicount.py", _PARITY],
    "bipoisson": ["tests/test_bicount.py", _PARITY],
    "custom_family": ["tests/test_glm_extras.py", _GLM],
    "custom_link": ["tests/test_glm_extras.py", _GLM],
}

_DISTS = ["nb2", "poisson", "nb1", "nbp", "gpoisson", "famoye", "waring", "pig"]
_LINKS = ["logit", "probit", "cloglog", "loglog"]
_VCE = ["oim", "robust", "cluster", "opg", "hc0", "hc1"]


def _p(name: str, kind: str, default: Any, text: str, enum: Any = None) -> ParamSpec:
    return ParamSpec(name, kind, False, default, text, enum)


_FORMULA = [
    _p("formula", "str", None, "Log-mean equation, 'y ~ x1 + x2'"),
    ParamSpec("data", "DataFrame", True, description="One row per observation"),
    _p("y", "str", None, "Count outcome, with x=, in place of a formula"),
    _p("x", "list[str]", None, "Regressors of the log mean; a constant is added"),
]
_EXPOSURE = [
    _p("exposure", "str", None, "Column whose log enters the mean with coefficient 1"),
    _p("offset", "str", None, "Column that enters the log mean with coefficient 1"),
]
_FIT = [
    _p(
        "vce",
        "str",
        None,
        "Covariance: 'oim' (default), 'robust' (Stata, N/(N-1)), 'cluster' "
        "(with cluster=), 'opg', 'hc0', 'hc1'",
        _VCE,
    ),
    _p("cluster", "str", None, "Column with the clusters"),
    _p("weights", "str", None, "Column of weights of the log-likelihood"),
    _p(
        "weights_as",
        "str",
        None,
        "'frequency': w copies of the row; 'sampling': survey weights, robust "
        "standard errors",
        ["frequency", "sampling"],
    ),
    _p("maxiter", "int", 200, "Most Newton steps per start"),
    _p("alpha", "float", 0.05, "One minus the coverage of the intervals"),
]
_LNALPHA = _p("lnalpha", "list[str]", None, "Regressors of the log dispersion")
_INFLATE = [
    _p(
        "inflate",
        "list[str]",
        None,
        "Regressors of the probability of a structural zero; ['1'] for a " "constant",
    ),
    _p("inflate_link", "str", "logit", "Link of that probability", _LINKS),
]

_NOT_COUNT = FailureMode(
    symptom="The outcome has negative or fractional values",
    exception="MethodIncompatibility",
    remedy="These are models of integer counts; use sp.poisson with robust "
    "standard errors or sp.glm for other non-negative outcomes.",
    alternative="sp.poisson",
)
_NO_OPTIMUM = FailureMode(
    symptom="Warning that the fit did not converge, or an ancillary parameter "
    "runs off",
    exception="ConvergenceWarning",
    remedy="The data do not need that extra parameter: compare with "
    "dist='nb2' or the Poisson and use the simpler model.",
    alternative="sp.nbreg",
)
_BOUNDARY = FailureMode(
    symptom="The dispersion is at zero and has no standard error",
    exception="",
    remedy="The counts are not overdispersed. Report the Poisson model, or "
    "sp.gpoisson, which allows underdispersion.",
    alternative="sp.poisson",
)
_MEAN = "The log mean is linear in the regressors"
_INDEP = "Observations are independent, or vce='cluster' names the groups"


def _tags(*extra: str) -> List[str]:
    return ["count", "regression", "overdispersion", "stata", *extra]


SPECS = [
    FunctionSpec(
        name="count_reg",
        category="regression",
        description=(
            "Count regression with a choice of distribution (NB2, NB1, NB-P, "
            "generalized Poisson, Famoye, generalized Waring, Poisson-inverse "
            "Gaussian, Poisson) and of how the count is observed: truncated, "
            "censored, zero-inflated or heaped. One mean for all, so the "
            "coefficients are log incidence-rate ratios whatever the "
            "distribution. Stata gnbreg, nbregp, gpoisson, nbregf, nbregw, "
            "pigreg, cpoisson, zigp, zinbregp, heapr, heapcr; R VGAM, "
            "gamlss."
        ),
        params=[
            *_FORMULA,
            _p(
                "dist",
                "str",
                "nb2",
                "Distribution; they differ in the variance: nb2 mu(1+a mu), "
                "nb1 mu(1+d), nbp mu(1+t mu^(P-1)), gpoisson mu/(1-d)^2 "
                "(may be underdispersed)",
                _DISTS,
            ),
            _LNALPHA,
            *_INFLATE,
            _p(
                "truncate",
                "tuple",
                None,
                "(ll, ul): only counts ll < y < ul are in the sample; (0, None) "
                "is zero truncation",
            ),
            _p(
                "censor",
                "tuple",
                None,
                "(ll, ul), numbers or columns: y <= ll and y >= ul only say "
                "that the count is in that tail",
            ),
            _p("heap", "list[int]", None, "Multiples reports pile up on, [5, 10]"),
            _p("heap_x", "list[str]", None, "Regressors of the heaping probability"),
            _p(
                "heap_method",
                "str",
                "rescaled",
                "Mixture of exact and rescaled reports, or a report that "
                "stands for an interval with triangular or equal weights",
                ["rescaled", "interval", "interval_uniform"],
            ),
            _p(
                "heap_width",
                "list[int]",
                None,
                "Half-width per heap of the interval methods",
            ),
            *_EXPOSURE,
            *_FIT,
        ],
        returns="CountRegResults",
        example='sp.count_reg("visits ~ age + income", data=df, dist="nbp")',
        tags=_tags("negative binomial", "generalized poisson", "censored", "heaping"),
        reference="cameron2013regression, hardin2014regression",
        assumptions=[
            _MEAN,
            "The distribution named by dist= is right; with a wrong one only "
            "the Poisson mean is consistent",
            _INDEP,
        ],
        pre_conditions=[
            "A non-negative integer outcome",
            "At least one zero when inflate= is used, none when the sample is "
            "zero-truncated",
        ],
        failure_modes=[_NOT_COUNT, _NO_OPTIMUM, _BOUNDARY],
        alternatives=["nbreg", "poisson", "zinb", "hurdle", "countfit"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Coefficients, standard errors and log-likelihoods against Stata "
            "18 and the user-written commands for every distribution and "
            f"mechanism: {_PARITY}.",
            "Intentional differences from nbregw, nbregf, heapcr and the "
            "two-limit cpoisson are listed in the docstring.",
        ],
    ),
    FunctionSpec(
        name="gnbreg",
        category="regression",
        description=(
            "Generalized negative binomial regression: the log of the "
            "dispersion has its own regressors, ln(alpha_i) = z_i'g. Stata "
            "gnbreg, R gamlss NBI with sigma.formula."
        ),
        params=[*_FORMULA, _LNALPHA, *_EXPOSURE, *_FIT],
        returns="CountRegResults",
        example='sp.gnbreg("visits ~ age", data=df, lnalpha=["female"])',
        tags=_tags("negative binomial", "heterogeneity"),
        reference="cameron2013regression",
        assumptions=[
            _MEAN,
            "Var(y|x,z) = mu (1 + alpha(z) mu)",
            _INDEP,
        ],
        pre_conditions=["A non-negative integer outcome"],
        failure_modes=[_NOT_COUNT, _BOUNDARY],
        alternatives=["nbreg", "count_reg"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Against Stata 18 gnbreg with oim, robust, cluster, frequency and "
            f"sampling weights and exposure: {_PARITY}.",
        ],
    ),
    FunctionSpec(
        name="gpoisson",
        category="regression",
        description=(
            "Generalized Poisson regression (Consul): one extra parameter "
            "that allows over- and underdispersed counts, optionally with "
            "zero inflation. Stata gpoisson and zigp, R VGAM genpoisson2."
        ),
        params=[*_FORMULA, *_INFLATE, *_EXPOSURE, *_FIT],
        returns="CountRegResults",
        example='sp.gpoisson("children ~ age + educ", data=df)',
        tags=_tags("underdispersion", "generalized poisson"),
        reference="harris2012modeling",
        assumptions=[_MEAN, "Var(y|x) = mu / (1 - delta)^2", _INDEP],
        pre_conditions=["A non-negative integer outcome"],
        failure_modes=[
            _NOT_COUNT,
            FailureMode(
                symptom="delta clearly negative and large counts in the data",
                exception="",
                remedy="With underdispersion the distribution has a largest "
                "possible count and its probabilities sum to slightly less "
                "than one; check the fit with predict(what='pr(k)').",
                alternative="sp.poisson",
            ),
        ],
        alternatives=["count_reg", "nbreg", "poisson"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[f"Against Stata gpoisson and zigp: {_PARITY}."],
    ),
    FunctionSpec(
        name="cpoisson",
        category="regression",
        description=(
            "Censored Poisson (or negative binomial ...) regression for "
            "counts recorded as 'ul or more' or 'll or fewer'. Stata "
            "cpoisson; R VGAM cens.poisson."
        ),
        params=[
            *_FORMULA,
            _p("ll", "int | str", None, "Lower limit or a column of limits; y <= ll"),
            _p("ul", "int | str", None, "Upper limit or a column of limits; y >= ul"),
            _p("dist", "str", "poisson", "Distribution, as in sp.count_reg", _DISTS),
            *_EXPOSURE,
            *_FIT,
        ],
        returns="CountRegResults",
        example='sp.cpoisson("trips ~ income", data=df, ul=10)',
        tags=_tags("censored", "topcoding"),
        reference="cameron2013regression",
        assumptions=[
            _MEAN,
            "The censoring point does not depend on the count given x",
            "The distribution is right: unlike sp.poisson, a censored Poisson "
            "is not consistent under overdispersion",
        ],
        pre_conditions=["A non-negative integer outcome", "One limit at least"],
        failure_modes=[
            _NOT_COUNT,
            FailureMode(
                symptom="No limit given",
                exception="MethodIncompatibility",
                remedy="Pass ul= or ll=; without censoring use sp.poisson.",
                alternative="sp.poisson",
            ),
        ],
        alternatives=["poisson", "count_reg", "tpoisson"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "One limit against Stata 18 cpoisson, two limits against the "
            f"likelihood written out in Stata mlexp: {_PARITY}.",
        ],
    ),
    FunctionSpec(
        name="qcount",
        category="regression",
        description=(
            "Quantile regression for a count outcome: the count is made "
            "continuous with uniform noise, the linear quantile regression of "
            "its transformed value is averaged over many draws, and the "
            "quantile of the count is read back. SSC qcount, R lqmm "
            "lqm.counts."
        ),
        params=[
            *_FORMULA,
            _p("quantile", "float", 0.5, "Quantile, strictly between 0 and 1"),
            _p("reps", "int", 1000, "Jittered samples to average over"),
            _p("seed", "int", 0, "Seed of the jitter"),
            *_EXPOSURE,
            _p("alpha", "float", 0.05, "One minus the coverage of the intervals"),
        ],
        returns="QCountResults",
        example='sp.qcount("visits ~ age", data=df, quantile=0.75)',
        tags=["count", "quantile", "regression", "stata"],
        reference="machado2005quantiles",
        assumptions=[
            "The quantile of the jittered count is tau + exp(x'b)",
            "At least one continuous regressor",
            "Independent observations",
        ],
        pre_conditions=["A non-negative integer outcome"],
        failure_modes=[
            _NOT_COUNT,
            FailureMode(
                symptom="Huge standard errors at a low quantile",
                exception="",
                remedy="The quantile is below the share of zeros, so it is 0 "
                "whatever x. Use a higher quantile.",
                alternative="sp.logit",
            ),
        ],
        alternatives=["qreg", "poisson", "nbreg"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Against SSC qcount with 3000 draws within the simulation error "
            f"of the two random streams: {_PARITY}.",
            "Coverage of the interval in a simulation: tests/test_qcount.py.",
        ],
    ),
    FunctionSpec(
        name="bivariate_count",
        category="regression",
        description=(
            "Joint regression of two correlated counts: common Poisson "
            "shock, shared gamma frailty, Famoye's multiplicative factor or a "
            "normal / Frank / Clayton copula with any margins of "
            "sp.count_reg. Stata bivcnto; R bivpois, GJRM."
        ),
        params=[
            ParamSpec("formula1", "str", True, description="First count, 'y1 ~ x1'"),
            ParamSpec("formula2", "str", True, description="Second count, 'y2 ~ x2'"),
            ParamSpec("data", "DataFrame", True, description="One row per pair"),
            _p(
                "model",
                "str",
                "common_shock",
                "Source of the dependence; common_shock and shared_frailty "
                "allow only a positive one",
                ["common_shock", "shared_frailty", "famoye", "copula"],
            ),
            _p("dist1", "str", "poisson", "Margin of y1 (famoye, copula)", _DISTS),
            _p("dist2", "str", None, "Margin of y2; None repeats dist1", _DISTS),
            _p(
                "copula",
                "str",
                "normal",
                "Copula of model='copula'; clayton is bivcnto's kimeldorf",
                ["normal", "frank", "clayton"],
            ),
            _p("lnshock", "list[str]", None, "Regressors of the log mean of the shock"),
            _p("exposure1", "str", None, "Exposure of the first count"),
            _p("exposure2", "str", None, "Exposure of the second count"),
            _p("offset1", "str", None, "Offset of the first count"),
            _p("offset2", "str", None, "Offset of the second count"),
            *_FIT,
        ],
        returns="BivariateCountResults",
        example='sp.bivariate_count("a ~ x", "b ~ x", data=df, model="copula")',
        tags=_tags("bivariate", "copula", "correlated outcomes"),
        reference="xu2016regression, marshall1985family",
        assumptions=[
            "Each margin is right: a log-linear mean and the named distribution",
            "The dependence has the form of model=",
            _INDEP,
        ],
        pre_conditions=["Two non-negative integer outcomes on the same rows"],
        failure_modes=[
            _NOT_COUNT,
            FailureMode(
                symptom="Warning that the common shock or the frailty is at zero",
                exception="StatsPAIWarning",
                remedy="The counts are not positively related given x. Fit "
                "them separately, or use model='copula' for a negative "
                "association.",
                alternative="sp.bivariate_count(model='copula')",
            ),
            FailureMode(
                symptom="Warning that Famoye's lambda is outside its range",
                exception="StatsPAIWarning",
                remedy="Some joint probabilities are negative there; use a " "copula.",
                alternative="sp.bivariate_count(model='copula')",
            ),
        ],
        alternatives=["bipoisson", "poisson", "nbreg", "suest"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            f"Every model against bivcnto (st0433) in Stata 18: {_PARITY}.",
        ],
    ),
    FunctionSpec(
        name="bipoisson",
        category="regression",
        description=(
            "Bivariate Poisson regression with a common shock: y1 = u1 + v, "
            "y2 = u2 + v. The mean of the shock is the covariance of the two "
            "counts. Stata mybipoisson (Gould, Pitblado and Poi), R bivpois "
            "lm.bp."
        ),
        params=[
            ParamSpec("formula1", "str", True, description="First count, 'y1 ~ x1'"),
            ParamSpec("formula2", "str", True, description="Second count, 'y2 ~ x2'"),
            ParamSpec("data", "DataFrame", True, description="One row per pair"),
            _p("lnshock", "list[str]", None, "Regressors of the log mean of the shock"),
            _p("exposure1", "str", None, "Exposure of the first count's own part"),
            _p("exposure2", "str", None, "Exposure of the second count's own part"),
            _p("offset1", "str", None, "Offset of the first count's own part"),
            _p("offset2", "str", None, "Offset of the second count's own part"),
            *_FIT,
        ],
        returns="BivariateCountResults",
        example='sp.bipoisson("home ~ strength", "away ~ strength", data=df)',
        tags=["count", "bivariate", "poisson", "common shock", "stata"],
        reference="cameron2013regression",
        assumptions=[
            "Three independent Poisson variables, one of them common",
            "The shock adds to both counts, so their association is positive",
        ],
        pre_conditions=["Two non-negative integer outcomes on the same rows"],
        failure_modes=[
            FailureMode(
                symptom="The shock runs to zero and has no standard error",
                exception="StatsPAIWarning",
                remedy="No positive association given x; the fit is two " "Poissons.",
                alternative="sp.poisson",
            ),
            FailureMode(
                symptom="Each count is overdispersed",
                exception="",
                remedy="The margins here are Poisson. Use negative binomial "
                "margins with a copula.",
                alternative="sp.bivariate_count(model='copula', dist1='nb2')",
            ),
        ],
        alternatives=["bivariate_count", "poisson"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[f"Against mybipoisson in Stata 18: {_PARITY}."],
    ),
    FunctionSpec(
        name="custom_family",
        category="regression",
        description=(
            "A GLM family given by its variance function, for sp.glm(family=): "
            "a quasi-likelihood fit. Stata glm, family(program); R quasi() "
            "with a user variance."
        ),
        params=[
            ParamSpec(
                "variance",
                "callable",
                True,
                description="V(mu), vectorised: lambda mu: mu**2 * (1 - mu)**2",
            ),
            _p("deviance", "callable", None, "d(y, mu); default the quasi-deviance"),
            _p("bounds", "tuple", (None, None), "Open interval of the mean, (0, 1)"),
            _p(
                "dispersion",
                "str | float",
                "pearson",
                "'pearson' estimates the scale of the covariance; a number " "fixes it",
            ),
            _p("default_link", "str", "identity", "Link when sp.glm is given none"),
            _p("name", "str", "custom", "Label in the output"),
        ],
        returns="Family",
        example=(
            'sp.glm("share ~ x", data=df, link="logit", family=sp.custom_family('
            "lambda mu: (mu * (1 - mu)) ** 2, bounds=(0, 1)))"
        ),
        tags=["glm", "quasi-likelihood", "variance function", "regression"],
        reference="wedderburn1974quasi",
        assumptions=[
            "The mean is right",
            "The variance is proportional to variance(mu), or robust standard "
            "errors are used",
        ],
        pre_conditions=["A vectorised function that is positive inside bounds"],
        failure_modes=[
            FailureMode(
                symptom="variance returns an array of another shape",
                exception="MethodIncompatibility",
                remedy="Write it with numpy operations on arrays.",
                alternative="",
            ),
            FailureMode(
                symptom="Log-likelihood, AIC and BIC are NaN",
                exception="",
                remedy="A variance function has no likelihood. Compare models "
                "with Wald tests, or name a family that has one.",
                alternative="sp.glm",
            ),
        ],
        alternatives=["glm", "custom_link", "fracreg"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            f"Wedderburn's variance and V(mu) = mu against R quasi(): {_GLM}.",
        ],
    ),
    FunctionSpec(
        name="custom_link",
        category="regression",
        description=(
            "A GLM link given by the user's functions, for sp.glm(link=). "
            "Stata glm, link(program); R objects of class link-glm."
        ),
        params=[
            ParamSpec(
                "link", "callable", True, description="eta = g(mu), strictly monotone"
            ),
            ParamSpec(
                "inverse", "callable", True, description="mu = g^{-1}(eta), its inverse"
            ),
            _p("deriv", "callable", None, "g'(mu); default a numerical derivative"),
            _p("name", "str", "custom", "Label in the output"),
        ],
        returns="LinkFunction",
        example=(
            'sp.glm("y ~ x", data=df, family="poisson", link=sp.custom_link('
            "lambda mu: 3 * np.sqrt(mu), lambda eta: (eta / 3) ** 2))"
        ),
        tags=["glm", "link function", "regression"],
        reference="mccullagh1989generalized",
        assumptions=["g is smooth and strictly monotone on the range of the mean"],
        pre_conditions=["inverse(link(mu)) returns mu"],
        failure_modes=[
            FailureMode(
                symptom="inverse does not undo link",
                exception="MethodIncompatibility",
                remedy="Pass the two functions in the order link, inverse.",
                alternative="",
            ),
            FailureMode(
                symptom="deriv is d mu / d eta",
                exception="MethodIncompatibility",
                remedy="deriv is d eta / d mu; or leave it out.",
                alternative="",
            ),
        ],
        alternatives=["glm", "custom_family"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "A scaled square-root link for a Poisson against R's link-glm: " f"{_GLM}.",
        ],
    ),
]
