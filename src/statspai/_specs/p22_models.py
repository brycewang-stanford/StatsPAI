"""Specs of the P22 models for moment conditions, measurement error and
causal effects: BETEL, errors in covariates, method comparison, Bayesian
synthetic difference in differences, imputation of potential outcomes and
principal stratification. Shared helpers live in ``p22.py``."""

from __future__ import annotations

from ..registry import FailureMode, FunctionSpec
from .p22 import SLOW as _SLOW
from .p22 import chain as _chain
from .p22 import p as _p

_ME = "tests/test_bayes_measurement.py"
_PS = "tests/test_bayes_principal_strat.py"


_PO_PARAMS = [
    _p("data", "DataFrame", None, "One row per unit", None, True),
    _p("y", "str", None, "Observed outcome", None, True),
]


SPECS = [
    FunctionSpec(
        name="betel",
        category="bayes",
        description=(
            "Bayesian exponentially tilted empirical likelihood for moment "
            "condition models (IV, least squares or any g(theta, data)), with "
            "slack parameters for conditions not imposed and the marginal "
            "likelihood to compare sets of conditions (R momentfit / gmm give the "
            "frequentist ETEL; no Stata command)."
        ),
        params=[
            _p(
                "moments",
                "str | callable",
                None,
                "'y ~ x + (d ~ z)' or g(theta, data)",
                None,
                True,
            ),
            _p("data", "DataFrame", None, "Observations", None, True),
            _p("start", "dict", None, "Parameter names and starting values (callable)"),
            _p("moment_names", "list[str]", None, "Names of the conditions"),
            _p("slack", "list[str]", None, "Conditions not imposed"),
            _p("prior_mean", "float | list", 0.0, "Prior locations"),
            _p("prior_var", "float | list", 1000.0, "Prior squared scales"),
            _p(
                "prior_df",
                "float",
                None,
                "Student-t degrees of freedom; normal if None",
            ),
            _p("slack_prior_var", "float", 1.0, "Prior squared scale of slack"),
            *_chain(10000, 2000, "BETELResult", tuned=True),
        ],
        returns="BETELResult",
        example="sp.betel('y ~ x + (d ~ z1 + z2)', df, slack=['z2'])",
        tags=["bayes", "empirical likelihood", "gmm", "moment conditions", "iv"],
        reference="schennach2005bayesian; chib2018betel",
        assumptions=["The imposed moment conditions hold at the true parameter"],
        pre_conditions=["Zero in the convex hull of the moment vectors near the mode"],
        failure_modes=[
            _SLOW,
            FailureMode(
                symptom="MethodIncompatibility: the log likelihood is minus "
                "infinity at the start",
                exception="MethodIncompatibility",
                remedy="Give start= values at which the moments change sign over "
                "observations, e.g. a GMM estimate.",
                alternative="sp.gmm",
            ),
        ],
        alternatives=["gmm", "ivreg", "bayes_iv"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_betel_parity.py: ETEL mode, log "
            "likelihood, tilting vector and implied probabilities against R "
            "momentfit 1.0 and gmm 1.9.1 (1e-6 or better).",
            "tests/test_bayes_moment_models.py: posteriors by integration and the "
            "efficient GMM sd in large samples.",
        ],
    ),
    FunctionSpec(
        name="bayes_measurement_error",
        category="bayes",
        description=(
            "Bayesian regression with covariates measured with error (classical "
            "error, replicates or a known error sd), gaussian, probit or logit "
            "outcome, by data augmentation of the true covariates (Stata has "
            "none in bayes; R brms me() / mi())."
        ),
        params=[
            _p("formula", "str", None, "'y ~ x + z'", None, True),
            _p("data", "DataFrame", None, "Observations", None, True),
            _p(
                "error",
                "dict",
                None,
                "{x: [replicate columns] | error sd | sd column}",
                None,
                True,
            ),
            _p(
                "family",
                "str",
                "gaussian",
                "Outcome model",
                ["gaussian", "probit", "logit"],
            ),
            _p("prior_mean", "float | array", 0.0, "Prior mean, outcome coefficients"),
            _p("prior_var", "float | array", 1000.0, "Prior variance, outcome"),
            _p(
                "sigma_prior",
                "tuple",
                (0.001, 0.001),
                "Inverse gamma, outcome variance",
            ),
            _p(
                "error_prior", "tuple", (0.001, 0.001), "Inverse gamma, error variances"
            ),
            _p("exposure_prior_var", "float", 1000.0, "Prior variance, exposure model"),
            _p("exposure_sigma_prior", "tuple", None, "(df, scale) inverse Wishart"),
            *_chain(10000, 2000, "BayesMeasurementErrorResult"),
        ],
        returns="BayesMeasurementErrorResult",
        example=(
            "sp.bayes_measurement_error('y ~ x + z', df, " "error={'x': ['x1', 'x2']})"
        ),
        tags=["bayes", "measurement error", "errors in variables", "replicates"],
        reference="richardson1993bayesian; carroll2006measurement",
        assumptions=[
            "Classical additive error independent of the outcome",
            "True covariates normal given the error-free ones",
        ],
        pre_conditions=[
            "Replicates or a known error sd for every mismeasured covariate"
        ],
        failure_modes=[
            _SLOW,
            FailureMode(
                symptom="MethodIncompatibility: a mismeasured covariate with one "
                "measurement and no known error",
                exception="MethodIncompatibility",
                remedy="Give two replicate columns or the error sd.",
                alternative="sp.eivreg",
            ),
        ],
        alternatives=["eivreg", "simex", "bayes_regress"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            f"{_ME}: posteriors by importance sampling from the likelihood with "
            "the true covariates integrated out, gaussian, probit and logit."
        ],
    ),
    FunctionSpec(
        name="bayes_method_comparison",
        category="bayes",
        description=(
            "Bayesian comparison of two measurement methods with replicates: "
            "linear bias between methods, subject-by-method effects and error "
            "variances (R MethComp / Bland-Altman with replicates; no Stata "
            "Bayesian version)."
        ),
        params=[
            _p(
                "data",
                "DataFrame",
                None,
                "One row per pair of measurements",
                None,
                True,
            ),
            _p("reference", "str", None, "Reference method", None, True),
            _p("method", "str", None, "Compared method", None, True),
            _p("id", "str", None, "Subject", None, True),
            _p("subject_bias", "bool", True, "Subject-by-method effects"),
            _p("prior_mean", "tuple", (0.0, 0.0), "Intercept and slope prior means"),
            _p("prior_var", "tuple", (10000.0, 100.0), "Intercept and slope variances"),
            _p("true_prior", "tuple", (0.0, 10000.0), "Prior of the mean true value"),
            _p("variance_prior", "tuple", (0.001, 0.001), "Inverse gamma priors"),
            _p("sigma_prior", "tuple", None, "(df, scale) inverse Wishart of errors"),
            *_chain(10000, 2000, "BayesMethodComparisonResult"),
        ],
        returns="BayesMethodComparisonResult",
        example="sp.bayes_method_comparison(df, 'old', 'new', id='patient')",
        tags=["bayes", "method comparison", "agreement", "bland-altman", "measurement"],
        reference="carstensen2004comparing",
        assumptions=["Methods linearly related; normal errors"],
        pre_conditions=["Replicate pairs for at least some subjects"],
        failure_modes=[
            _SLOW,
            FailureMode(
                symptom="DataInsufficient: no subject with replicates",
                exception="DataInsufficient",
                remedy="Error variances are not identified without replicates; "
                "use subject_bias=False and an informative sigma_prior.",
                alternative="",
            ),
        ],
        alternatives=["bayes_measurement_error"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[f"{_ME}: posterior by importance sampling."],
    ),
    FunctionSpec(
        name="bayes_sdid",
        category="causal",
        description=(
            "Bayesian synthetic difference in differences: posterior of the unit "
            "and time weights on the simplex and of the effect on the treated, "
            "block adoption (posterior mode at the weights of R synthdid / Stata "
            "sdid)."
        ),
        params=[
            _p("data", "DataFrame", None, "Balanced long panel", None, True),
            _p("y", "str", None, "Outcome", None, True),
            _p("id", "str", None, "Unit", None, True),
            _p("time", "str", None, "Period", None, True),
            _p("treat", "str", None, "0/1 treated unit-periods", None, True),
            _p(
                "noise_prior", "float", 1.0, "Weight in observations of the noise prior"
            ),
            *_chain(5000, 1000, "BayesSDIDResult"),
        ],
        returns="BayesSDIDResult",
        example="sp.bayes_sdid(df, 'packs', 'state', 'year', 'treated')",
        tags=["bayes", "synthetic control", "sdid", "panel", "did", "causal"],
        reference="arkhangelsky2021synthetic",
        assumptions=[
            "Treated units' untreated path a weighted combination of controls up "
            "to a constant",
            "Noise independent across units with a common variance",
        ],
        pre_conditions=["Balanced panel, all treated units start together"],
        failure_modes=[
            FailureMode(
                symptom="MethodIncompatibility: staggered adoption",
                exception="MethodIncompatibility",
                remedy="Fit each adoption cohort separately.",
                alternative="sp.sdid",
            ),
            FailureMode(
                symptom="Intervals too short when treated units lie outside the "
                "controls",
                exception="",
                remedy="Check pre-treatment fit; in simulations 95% intervals "
                "covered 90% (placebo sp.sdid 85%) in that case.",
                alternative="sp.sdid",
            ),
        ],
        alternatives=["sdid", "synth", "bayes_did"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            "tests/test_bayes_sdid.py: posterior means and sds of the effect and "
            "the weights against exact integration on a grid of the simplex."
        ],
    ),
    FunctionSpec(
        name="bayes_impute_po",
        category="causal",
        description=(
            "Bayesian model-based imputation of missing potential outcomes in a "
            "randomised experiment: finite-sample and super-population ATE, ATT "
            "and quantile effects, normal or two-part model, covariates, blocks "
            "or pairs, correlation of potential outcomes (Imbens-Rubin ch. 8-10; "
            "no Stata / R command)."
        ),
        params=[
            *_PO_PARAMS,
            _p("treat", "str", None, "0/1 treatment", None, True),
            _p("covariates", "list[str]", None, "Pre-treatment covariates"),
            _p("model", "str", "normal", "Outcome model", ["normal", "two_part"]),
            _p("slopes", "str", "separate", "Covariate slopes", ["separate", "common"]),
            _p("equal_variance", "bool", False, "One residual variance"),
            _p("rho", "float", 0.0, "Correlation of the two potential outcomes"),
            _p("strata", "str", None, "Block or pair identifier"),
            _p(
                "strata_effects",
                "str",
                "separate",
                "Block effects",
                ["separate", "common"],
            ),
            _p("quantiles", "list[float]", (), "Quantile effects to report"),
            _p("prior_var", "float", 10000.0, "Prior variance of coefficients"),
            _p("sigma_prior", "tuple | str", (1.0, 0.01), "Inverse gamma or 'uniform'"),
            _p("strata_prior", "tuple | str", None, "(df, scale) or 'uniform'"),
            *_chain(10000, 1000, "BayesPOResult"),
        ],
        returns="BayesPOResult",
        example="sp.bayes_impute_po(df, 'earnings', 'treat', covariates=['age'])",
        tags=[
            "bayes",
            "potential outcomes",
            "experiment",
            "ate",
            "imputation",
            "causal",
        ],
        reference="rubin1978bayesian; imbens2015causal",
        assumptions=["Randomised (ignorable) treatment", "SUTVA"],
        pre_conditions=["Both arms with more units than covariates plus two"],
        failure_modes=[
            _SLOW,
            FailureMode(
                symptom="ConvergenceWarning with pairs and the default inverse "
                "gamma priors",
                exception="ConvergenceWarning",
                remedy="Use sigma_prior='uniform' and strata_prior='uniform'.",
                alternative="",
            ),
        ],
        alternatives=["ttest", "regress", "bayes_regress"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            "tests/test_bayes_impute_po.py: closed forms without covariates and "
            "with flat priors; integration over the variances for pairs and blocks; "
            "two-part model on a grid."
        ],
    ),
    FunctionSpec(
        name="bayes_principal_strat",
        category="causal",
        description=(
            "Bayesian principal stratification for randomised experiments with "
            "one- or two-sided non-compliance: complier, never-taker and "
            "always-taker strata with covariates, normal or binary outcomes, "
            "exclusion restrictions imposed or relaxed by stratum, CACE in the "
            "sample and the population (Imbens-Rubin 1997, Hirano et al. 2000; "
            "no Stata / R command, Stan code in Imbens-Rubin ch. 25)."
        ),
        params=[
            *_PO_PARAMS,
            _p("treat", "str", None, "0/1 treatment received", None, True),
            _p("instrument", "str", None, "0/1 random assignment", None, True),
            _p("covariates", "list[str]", None, "Pre-assignment covariates"),
            _p("outcome", "str", "normal", "Outcome model", ["normal", "binary"]),
            _p(
                "exclusion",
                "str",
                "both",
                "Strata without an effect of assignment",
                ["both", "never", "always", "none"],
            ),
            _p("slopes", "str", "separate", "Outcome slopes", ["separate", "common"]),
            _p("prior_sd", "float", 2.5, "Normal prior sd, standardised data"),
            _p("prior_obs", "float", 0.0, "Weight of the artificial-data prior"),
            _p(
                "sigma_prior",
                "tuple",
                (3.0, 1.0),
                "Inverse gamma, standardised outcome",
            ),
            *_chain(5000, 1000, "BayesStrataResult", tuned=True),
        ],
        returns="BayesStrataResult",
        example=(
            "sp.bayes_principal_strat(df, 'flu', 'vaccinated', 'reminder', "
            "covariates=['age'], outcome='binary', prior_obs=30)"
        ),
        tags=[
            "bayes",
            "principal stratification",
            "noncompliance",
            "cace",
            "late",
            "iv",
        ],
        reference="imbens1997bayesian; hirano2000assessing; frangakis2002principal",
        assumptions=[
            "Random assignment",
            "Monotonicity: no defiers",
            "Exclusion restriction for the strata named in exclusion=",
        ],
        pre_conditions=["Assignment raises the share treated"],
        failure_modes=[
            FailureMode(
                symptom="AssumptionWarning: draws with no complier in the sample",
                exception="AssumptionWarning",
                remedy="Compliance is weak; report cace_super and its prior "
                "sensitivity.",
                alternative="sp.principal_strat",
            ),
            FailureMode(
                symptom="Wide or two-humped posterior with exclusion='none'",
                exception="",
                remedy="Without exclusion restrictions strata are told apart by "
                "the mixture only: run chains=4, vary prior_sd, add covariates.",
                alternative="sp.principal_strat",
            ),
            _SLOW,
        ],
        alternatives=["principal_strat", "iv", "bayes_iv"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            f"{_PS}: posterior means and sds against importance sampling from the "
            "likelihood with the strata summed out (binary two-sided with "
            "artificial-data prior; normal one-sided without exclusion)."
        ],
    ),
]

EVIDENCE = {
    "betel": [
        "tests/reference_parity/test_betel_parity.py",
        "tests/test_bayes_moment_models.py",
    ],
    "bayes_measurement_error": [_ME],
    "bayes_method_comparison": [_ME],
    "bayes_sdid": ["tests/test_bayes_sdid.py"],
    "bayes_impute_po": ["tests/test_bayes_impute_po.py"],
    "bayes_principal_strat": [_PS],
}
