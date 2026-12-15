"""Specs of the Bayesian choice, mixture and scale-usage models."""

from __future__ import annotations

from typing import Any, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_TEST = "tests/reference_parity/test_bayes_choice_parity.py"
_GEWEKE = "tests/reference_parity/test_bayes_choice_joint_distribution.py"


def _chain(draws: int, burnin: int, adapts: str = "") -> List[ParamSpec]:
    return [
        ParamSpec("draws", "int", False, draws, "Draws kept per chain"),
        ParamSpec("burnin", "int", False, burnin, "Iterations discarded" + adapts),
        ParamSpec("thin", "int", False, 1, "Keep every thin-th iteration"),
        ParamSpec("chains", "int", False, 1, "Independent chains"),
        ParamSpec("seed", "int", False, None, "Seed of the random generator"),
        ParamSpec("level", "float", False, 0.95, "Mass of the credible intervals"),
    ]


def _tail(what: str) -> List[ParamSpec]:
    return [
        ParamSpec(
            "continue_from",
            what,
            False,
            None,
            "Extend the chains of an earlier fit of the same data and prior "
            "without a new burn-in",
        ),
        ParamSpec(
            "verbose", "bool", False, False, "Print a line as chains start and end"
        ),
        ParamSpec(
            "keep_burnin",
            "bool",
            False,
            False,
            "Keep the burn-in iterations in result.burnin_draws",
        ),
    ]


def _long(y: str = "1 for the chosen alternative, 0 otherwise") -> List[ParamSpec]:
    return [
        ParamSpec(
            "data", "DataFrame", True, None, "Long form: a row per case and alternative"
        ),
        ParamSpec("y", "str", True, None, y),
    ]


def _components(default: Any) -> List[ParamSpec]:
    return [
        ParamSpec(
            "components",
            "int | str",
            False,
            default,
            "Number of normal components, or 'dp' for a Dirichlet process mixture",
        ),
    ]


_ALPHA_PRIOR = ParamSpec(
    "alpha_prior",
    "tuple",
    False,
    None,
    "Process only: Gamma (shape, rate) prior of the concentration, then sampled",
)
_LEARN = ParamSpec(
    "learn_base",
    "bool",
    False,
    False,
    "Process only: uniform hyperpriors for the base measure",
)
_CAP = ParamSpec(
    "max_components", "int", False, None, "Process only: cap on occupied clusters"
)
_SLOW = FailureMode(
    symptom="ConvergenceWarning: low effective sample size or a split R-hat above "
    "1.05",
    exception="ConvergenceWarning",
    remedy="Raise draws= and burnin=, or extend the run with continue_from=.",
    alternative="",
)


def _bad_choice(alternative: str) -> FailureMode:
    return FailureMode(
        symptom="Cases with no choice or several choices, or a variable that does "
        "not vary within cases",
        exception="MethodIncompatibility",
        remedy="One row per case and alternative with exactly one y = 1; variables "
        "of the decision maker do not belong among the alternative-specific ones.",
        alternative=alternative,
    )


SPECS = [
    FunctionSpec(
        name="bayes_clogit",
        category="bayes",
        description=(
            "Bayesian conditional (McFadden) logit: choice among alternatives with "
            "alternative-specific attributes, case variables and alternative "
            "constants under a normal prior (R bayesm::rmnlIndepMetrop, Stata "
            "bayes: clogit). Gives choice probabilities with credible intervals, "
            "pointwise log likelihood for sp.loo and the marginal likelihood."
        ),
        params=[
            *_long(),
            ParamSpec(
                "x",
                "str | list[str]",
                False,
                None,
                "Variables that vary over the alternatives, one coefficient each",
            ),
            ParamSpec(
                "case_vars",
                "str | list[str]",
                False,
                None,
                "Variables of the case, one coefficient per alternative but the base",
            ),
            ParamSpec("chid", "str", True, None, "Case identifier"),
            ParamSpec("alt", "str", True, None, "Column naming the alternatives"),
            ParamSpec(
                "base", "str | int", False, None, "Base alternative (default: first)"
            ),
            ParamSpec("constants", "bool", False, True, "Alternative constants"),
            ParamSpec(
                "prior_mean", "float | array", False, 0.0, "Prior mean of coefficients"
            ),
            ParamSpec(
                "prior_var",
                "float | array",
                False,
                100.0,
                "Prior variance: scalar, vector or matrix",
            ),
            *_chain(10000, 1000),
            ParamSpec(
                "inits",
                "dict | list | array",
                False,
                None,
                "Starting values, one set or one per chain",
            ),
            *_tail("BayesChoiceResult"),
        ],
        returns="BayesChoiceResult",
        example=(
            'sp.bayes_clogit(df, "choice", ["price", "feat"], chid="case", '
            'alt="brand", seed=1)'
        ),
        tags=["bayes", "mcmc", "choice", "conditional-logit", "mcfadden", "marketing"],
        reference="rossi2005bayesian",
        assumptions=[
            "Independence of irrelevant alternatives: the odds of two alternatives "
            "do not depend on the others",
            "One set of coefficients for every decision maker",
        ],
        pre_conditions=[
            "Long data with exactly one chosen alternative per case",
            "Attributes vary within cases",
        ],
        failure_modes=[_bad_choice("sp.bayes_regress(model='mlogit')"), _SLOW],
        alternatives=["clogit", "bayes_mixlogit", "bayes_mnprobit", "bayes_nhlogit"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            f"{_TEST}: posterior moments within Monte Carlo error of "
            "bayesm::rmnlIndepMetrop and Stata bayes: clogit; exact quadrature with "
            "one coefficient in tests/test_bayes_choice.py.",
        ],
    ),
    FunctionSpec(
        name="bayes_mixlogit",
        category="bayes",
        description=(
            "Hierarchical Bayes mixed logit: every decision maker has his own "
            "coefficients, drawn from a normal, a mixture of normals or a Dirichlet "
            "process mixture whose mean may depend on his characteristics (R "
            "bayesm::rhierMnlRwMixture and rhierMnlDP, Train's HB mixed logit). "
            "Returns unit-level coefficients, the heterogeneity density and "
            "choice probabilities for a person or the population."
        ),
        params=[
            *_long(),
            ParamSpec("chid", "str", True, None, "Case identifier, unique overall"),
            ParamSpec(
                "x_fixed",
                "list[str]",
                False,
                None,
                "Variables with one coefficient for everybody",
            ),
            ParamSpec(
                "x_random",
                "list[str]",
                False,
                None,
                "Variables whose coefficient differs between decision makers",
            ),
            ParamSpec(
                "random_dist",
                "dict",
                False,
                None,
                "Per random coefficient: 'normal' (default), 'lognormal', "
                "'censored_normal' or 'johnson_sb', as in sp.mixlogit",
            ),
            ParamSpec(
                "panel_id",
                "str",
                False,
                None,
                "Decision maker; every case is its own when omitted",
            ),
            ParamSpec("alt", "str", True, None, "Column naming the alternatives"),
            ParamSpec(
                "constants",
                "str",
                False,
                "none",
                "Alternative constants: none, common to all, or random",
                ["none", "fixed", "random"],
            ),
            ParamSpec(
                "base", "str | int", False, None, "Base alternative (default: first)"
            ),
            ParamSpec(
                "unit_regressors",
                "list[str]",
                False,
                None,
                "Variables of the decision maker that shift the mean of the random "
                "coefficients (Z in bayesm), demeaned internally",
            ),
            *_components(1),
            ParamSpec(
                "alpha",
                "float",
                False,
                None,
                "Dirichlet weight per component (default 5) or concentration of the "
                "process (default 1)",
            ),
            _ALPHA_PRIOR,
            ParamSpec("prior_mean", "float | array", False, 0.0, "Prior mean of mu_k"),
            ParamSpec(
                "mean_precision",
                "float",
                False,
                0.01,
                "a in mu_k | Sigma_k ~ N(prior_mean, Sigma_k / a)",
            ),
            ParamSpec(
                "scale_prior",
                "tuple",
                False,
                None,
                "(df, scale) of Sigma_k ~ IW(df, scale); default (K + 3, (K + 3) I), "
                "on the scale of the coefficients",
            ),
            _LEARN,
            ParamSpec(
                "delta_prior",
                "tuple",
                False,
                (0.0, 0.01),
                "(mean, precision) of the coefficients of unit_regressors",
            ),
            ParamSpec(
                "fixed_prior",
                "tuple",
                False,
                (0.0, 100.0),
                "(mean, variance) of the fixed coefficients",
            ),
            _CAP,
            *_chain(10000, 5000, "; the proposals adapt in them"),
            ParamSpec(
                "keep_units",
                "bool",
                False,
                None,
                "Keep the draws of every unit's coefficients (default: up to 10 "
                "million numbers)",
            ),
            *_tail("BayesMixlogitResult"),
        ],
        returns="BayesMixlogitResult",
        example=(
            'sp.bayes_mixlogit(df, "choice", "case", x_random=["price", "feat"], '
            'alt="brand", panel_id="person", seed=1)'
        ),
        tags=[
            "bayes",
            "mcmc",
            "choice",
            "mixed-logit",
            "random-coefficients",
            "hierarchical",
            "heterogeneity",
            "marketing",
        ],
        reference="rossi2005bayesian",
        assumptions=[
            "Choices of a decision maker are independent given his coefficients",
            "Coefficients are independent of the attributes offered (no targeting of "
            "prices at sensitive buyers)",
        ],
        pre_conditions=[
            "Several cases per decision maker to learn the heterogeneity",
            "Variables measured so that coefficients are of order one, or an "
            "explicit scale_prior=",
        ],
        failure_modes=[
            FailureMode(
                symptom="AssumptionWarning: the inverse-Wishart prior supplies more "
                "than a quarter of a variance",
                exception="AssumptionWarning",
                remedy="Rescale the variable or set scale_prior=, and report how the "
                "spread moves with it.",
                alternative="sp.mixlogit",
            ),
            FailureMode(
                symptom="The case identifier appears under several panel_id values",
                exception="MethodIncompatibility",
                remedy="Number the cases over the whole panel, for example with "
                "groupby([panel, case]).ngroup().",
                alternative="",
            ),
            _SLOW,
        ],
        alternatives=["mixlogit", "bayes_clogit", "bayes_mixed"],
        not_recommended_when=[
            "One choice per person and little variation in the attributes: the "
            "spread of the coefficients then comes from the prior",
        ],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            f"{_TEST}: population moments, Delta and unit coefficients within Monte "
            "Carlo error of bayesm::rhierMnlRwMixture (one and two components) and "
            "rhierMnlDP.",
            f"{_GEWEKE}: joint-distribution test of the sampler.",
        ],
    ),
    FunctionSpec(
        name="bayes_mvn_mixture",
        category="bayes",
        description=(
            "Bayesian mixture of multivariate normals with a fixed number of "
            "components or a Dirichlet process (R bayesm::rnmixGibbs and "
            "rDPGibbs): joint density of several variables and model-based "
            "clustering. Returns the mixture's mean and covariance, the number of "
            "clusters, a partition, the density with bands and predictive samples."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, None, "One row per observation"),
            ParamSpec(
                "columns",
                "list[str]",
                False,
                None,
                "Variables; every numeric column by default",
            ),
            *_components(2),
            ParamSpec(
                "alpha",
                "float",
                False,
                1.0,
                "Dirichlet weight per component, or concentration of the process",
            ),
            _ALPHA_PRIOR,
            ParamSpec(
                "prior_mean",
                "float | array",
                False,
                None,
                "Prior mean of the component means; the sample means by default",
            ),
            ParamSpec(
                "mean_precision",
                "float",
                False,
                0.01,
                "a in mu_k | Sigma_k ~ N(prior_mean, Sigma_k / a)",
            ),
            ParamSpec(
                "scale_prior",
                "tuple",
                False,
                None,
                "(df, scale) of Sigma_k ~ IW(df, scale); by default a prior mean of a "
                "quarter of the sample variances",
            ),
            _LEARN,
            _CAP,
            *_chain(5000, 1000),
            *_tail("BayesMVNMixtureResult"),
        ],
        returns="BayesMVNMixtureResult",
        example=(
            'sp.bayes_mvn_mixture(df, ["income", "age"], components="dp", seed=1)'
        ),
        tags=[
            "bayes",
            "mcmc",
            "mixture",
            "dirichlet-process",
            "clustering",
            "density",
            "multivariate",
        ],
        reference="neal2000markov",
        assumptions=["Normal distribution within each component"],
        pre_conditions=["Continuous variables that vary in the sample"],
        failure_modes=[
            FailureMode(
                symptom="AssumptionWarning: the process reached max_components=",
                exception="AssumptionWarning",
                remedy="Raise max_components=, or lower alpha=.",
                alternative="",
            ),
            FailureMode(
                symptom="Predicting from the fit",
                exception="MethodIncompatibility",
                remedy="A mixture has no regression function; use density(), "
                "sample() or model_info['cluster'].",
                alternative="sp.bayes_mixture('y ~ x', ...)",
            ),
        ],
        alternatives=["bayes_mixture", "kdensity"],
        not_recommended_when=[
            "Reading the parameters of single components when components overlap: "
            "labels are not identified",
            "Treating the number of occupied clusters as an estimate of the number "
            "of subpopulations: it is not consistent for it",
        ],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "tests/test_bayes_choice.py: sampled partitions against the exact "
            "posterior over all partitions of a small sample.",
            f"{_TEST}: density within Monte Carlo error of bayesm::rnmixGibbs and "
            "rDPGibbs.",
        ],
    ),
    FunctionSpec(
        name="bayes_scale_usage",
        category="bayes",
        description=(
            "Ratings on a 1 to k scale from respondents who use the scale "
            "differently: ordinal multivariate normal model with a location and a "
            "spread per respondent (R bayesm::rscaleUsage). Separates scale usage "
            "from the items' means and correlations and returns adjusted ratings."
        ),
        params=[
            ParamSpec(
                "data", "DataFrame", True, None, "One row per respondent, whole ratings"
            ),
            ParamSpec(
                "items",
                "list[str]",
                False,
                None,
                "Questions on the same scale; every numeric column by default",
            ),
            ParamSpec(
                "k", "int", False, None, "Scale points; the largest rating by default"
            ),
            ParamSpec(
                "prior_mean",
                "float | array",
                False,
                None,
                "Prior mean of the item means; k / 2 by default",
            ),
            ParamSpec(
                "prior_var", "float | array", False, 100.0, "Their prior variance"
            ),
            ParamSpec(
                "sigma_prior",
                "tuple",
                False,
                None,
                "(df, scale) of the items' covariance; default (p + 3, (p + 3) I)",
            ),
            ParamSpec(
                "usage_prior",
                "tuple",
                False,
                None,
                "(df, scale) of the covariance of (tau, ln sigma); default (20, 17 "
                "diag(4, 0.5))",
            ),
            ParamSpec(
                "curvature",
                "float",
                False,
                0.1,
                "Bound of the curvature e of the cut points; 0 for equal spacing",
            ),
            *_chain(5000, 2000, "; the proposals adapt in them"),
            *_tail("BayesScaleUsageResult"),
        ],
        returns="BayesScaleUsageResult",
        example='sp.bayes_scale_usage(df, ["q1", "q2", "q3", "q4"], k=7, seed=1)',
        tags=["bayes", "mcmc", "ordinal", "survey", "scale-usage", "marketing"],
        reference="rossi2005bayesian",
        assumptions=[
            "A respondent shifts and stretches all items alike",
            "Latent ratings are jointly normal",
        ],
        pre_conditions=[
            "All items on the same 1..k scale, and a good number of them",
        ],
        failure_modes=[
            FailureMode(
                symptom="Ratings are not whole numbers from 1 to k",
                exception="MethodIncompatibility",
                remedy="Recode the scale to 1, ..., k and pass k=.",
                alternative="",
            ),
            _SLOW,
        ],
        alternatives=["bayes_mvprobit", "bayes_regress"],
        not_recommended_when=[
            "Only two or three questions: tau and sigma then reflect the prior",
        ],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            f"{_TEST}: posterior means within Monte Carlo error of "
            "bayesm::rscaleUsage (short chains that did not reach a singular "
            "point of its grid).",
            f"{_GEWEKE}: joint-distribution test of the sampler.",
        ],
    ),
    FunctionSpec(
        name="bayes_nhlogit",
        category="bayes",
        description=(
            "Non-homothetic logit for brand choice: as expenditure grows buyers "
            "trade up, so shares move between brands (likelihood of R "
            "bayesm::llnhlogit). Posterior by Hamiltonian Monte Carlo, the maximum "
            "likelihood estimates alongside."
        ),
        params=[
            *_long("1 for the brand bought, 0 otherwise"),
            ParamSpec("price", "str", True, None, "Price, positive and not in logs"),
            ParamSpec(
                "expenditure",
                "str | list[str]",
                True,
                None,
                "Variables of the case that predict log expenditure",
            ),
            ParamSpec("chid", "str", True, None, "Case identifier"),
            ParamSpec("alt", "str", True, None, "Column naming the brands"),
            ParamSpec(
                "base",
                "str | int",
                False,
                None,
                "Brand with alpha = 0 (default: first)",
            ),
            ParamSpec(
                "prior_mean", "float", False, 0.0, "Prior mean of alpha and gamma"
            ),
            ParamSpec(
                "prior_var", "float", False, 100.0, "Prior variance of alpha and gamma"
            ),
            ParamSpec(
                "kappa_prior",
                "tuple",
                False,
                (0.0, 10.0),
                "(mean, variance) of every kappa; it bounds the flat direction "
                "towards the ordinary logit",
            ),
            ParamSpec(
                "log_tau_prior",
                "tuple",
                False,
                (0.0, 10.0),
                "(mean, variance) of ln tau",
            ),
            *_chain(4000, 1000, "; step size and mass matrix adapt in them"),
            *_tail("BayesChoiceResult"),
        ],
        returns="BayesChoiceResult",
        example=(
            'sp.bayes_nhlogit(df, "buy", "price", ["income"], chid="trip", '
            'alt="brand", seed=1)'
        ),
        tags=["bayes", "mcmc", "choice", "demand", "non-homothetic", "marketing"],
        reference="rossi2005bayesian",
        assumptions=[
            "One brand is bought per occasion and the whole budget goes to it",
            "Extreme value errors, independent over brands",
        ],
        pre_conditions=[
            "Variation in expenditure shifters across cases",
            "Positive prices",
        ],
        failure_modes=[
            FailureMode(
                symptom="A kappa with a long left tail and a wide interval",
                exception="",
                remedy="The brand's rotation is not identified by the data: report the "
                "interval and its dependence on kappa_prior=.",
                alternative="sp.bayes_clogit on the log price",
            ),
            _bad_choice("sp.bayes_clogit"),
        ],
        alternatives=["bayes_clogit", "bayes_mixlogit", "clogit"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            f"{_TEST}: log likelihood equal to bayesm::llnhlogit to 1e-8.",
            "tests/test_bayes_choice.py: gradient against finite differences and "
            "posterior moments against importance sampling.",
        ],
    ),
]

EVIDENCE = {
    "bayes_clogit": [_TEST, "tests/test_bayes_choice.py"],
    "bayes_mixlogit": [_TEST, "tests/test_bayes_choice.py"],
    "bayes_mvn_mixture": [_TEST, "tests/test_bayes_choice.py"],
    "bayes_scale_usage": [_TEST, "tests/test_bayes_choice.py"],
    "bayes_nhlogit": ["tests/test_bayes_choice.py"],
}
