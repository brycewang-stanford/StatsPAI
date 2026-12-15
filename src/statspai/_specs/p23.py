"""Specs of ``twostep_weakiv`` and ``local_iv``."""

from __future__ import annotations

from ..registry import FailureMode, FunctionSpec, ParamSpec

EVIDENCE = {
    "twostep_weakiv": [
        "tests/test_twostep_weakiv.py",
        "tests/reference_parity/test_twostep_weakiv_parity.py",
    ],
    "local_iv": [
        "tests/test_local_iv.py",
        "tests/reference_parity/test_local_iv_parity.py",
    ],
}

_DATA = ParamSpec("data", "DataFrame", True, description="One row per observation")
_Y = ParamSpec("y", "str", True, description="Outcome column")
_ALPHA = ParamSpec("alpha", "float", False, 0.05, "One minus the confidence level")

SPECS = [
    FunctionSpec(
        name="twostep_weakiv",
        category="causal",
        description=(
            "Weak-instrument-robust confidence set and test for IV with one "
            "or several endogenous regressors: the linear combination (LC) "
            "test of Andrews (2018), the Wald interval, and the distortion "
            "cutoff gamma_hat that says which of the two to report with a "
            "bound on the coverage loss. Valid with heteroskedastic or "
            "clustered errors, where a first-stage F has no such guarantee. "
            "Stata twostepweakiv."
        ),
        params=[
            _DATA,
            _Y,
            ParamSpec(
                "endog",
                "str | list[str]",
                True,
                description="Endogenous "
                "regressor(s); each gets its own set by refined projection",
            ),
            ParamSpec(
                "instruments",
                "str | list[str]",
                True,
                description="Excluded instruments, at least one per "
                "endogenous regressor",
            ),
            ParamSpec(
                "covariates",
                "str | list[str]",
                False,
                None,
                "Included exogenous regressors; a constant is added",
            ),
            ParamSpec(
                "estimator",
                "str",
                False,
                "2sls",
                "Estimate behind the Wald interval and the weight of the K "
                "statistic: 2SLS or two-step efficient minimum distance",
                ["2sls", "md2s"],
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                "robust",
                "Variance of the reduced form; cluster= selects 'cluster'",
                ["robust", "iid", "cluster"],
            ),
            ParamSpec("cluster", "str", False, None, "Cluster column"),
            ParamSpec(
                "h0",
                "float | list[float]",
                False,
                None,
                "Values at which to report the joint AR, K and LC tests",
            ),
            _ALPHA,
            ParamSpec(
                "gamma_min",
                "float",
                False,
                0.05,
                "Smallest distortion considered; sets how much weight the "
                "LC test gives AR. Larger values favour AR",
            ),
            ParamSpec(
                "distortion",
                "float",
                False,
                0.10,
                "Coverage loss tolerated before the robust set is "
                "recommended instead of the Wald interval",
            ),
            ParamSpec(
                "small",
                "bool",
                False,
                False,
                "Small-sample factors in the reduced-form variance",
            ),
            ParamSpec(
                "grid",
                "list[float]",
                False,
                None,
                "Evaluate the sets only at these values (Stata's grid "
                "search). Default: scan the line and solve for the ends",
            ),
        ],
        returns="TwoStepWeakIVResult",
        example="sp.twostep_weakiv(df, 'y', 'x', ['z1', 'z2', 'z3'])",
        tags=[
            "instrumental variables",
            "weak instruments",
            "confidence set",
            "anderson-rubin",
            "linear combination test",
            "twostepweakiv",
        ],
        reference="andrews2018valid",
        assumptions=[
            "Instruments are excluded from the outcome equation and exogenous",
            "The effect is linear and the same for everyone",
            "Reduced-form coefficients are approximately normal",
        ],
        pre_conditions=[
            "At least as many instruments as endogenous regressors",
            "Instruments not collinear with each other or the covariates",
        ],
        failure_modes=[
            FailureMode(
                symptom="The LC set has infinite ends or covers the whole line",
                exception="",
                remedy="The instruments are too weak to bound the effect; report "
                "the unbounded set, not the Wald interval.",
                alternative="sp.anderson_rubin_ci",
            ),
            FailureMode(
                symptom="Fewer instruments than endogenous regressors, or "
                "collinear instruments",
                exception="IdentificationFailure",
                remedy="Add instruments, or drop the redundant ones.",
                alternative="",
            ),
            FailureMode(
                symptom="distortion below gamma_min",
                exception="MethodIncompatibility",
                remedy="The coverage bound holds only for cutoffs of at least "
                "gamma_min; lower gamma_min.",
                alternative="",
            ),
        ],
        alternatives=["anderson_rubin_ci", "effective_f_test", "ivreg"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            (
                "AR, K, weight and 2SLS Wald statistics equal Stata twostepweakiv "
                "1.0.02 to 1e-6 (one and two endogenous regressors, three "
                "variances); sets and gamma_hat compared on the same grid. LC "
                "rejection rate .05-.06 at all instrument strengths in a "
                "4,000-draw simulation."
            )
        ],
    ),
    FunctionSpec(
        name="local_iv",
        category="causal",
        description=(
            "Marginal treatment effects by local instrumental variables: how "
            "the effect of a binary treatment varies with unobserved "
            "resistance to it, and the ATE, ATT, ATU, LATE, policy-relevant "
            "and marginal policy effects that follow. Normal selection model, "
            "polynomial, or semiparametric (Robinson double residual and "
            "local polynomial) with common support. Stata mtefe, R localIV."
        ),
        params=[
            _DATA,
            _Y,
            ParamSpec("treat", "str", True, description="Binary 0/1 treatment"),
            ParamSpec(
                "instruments",
                "str | list[str]",
                True,
                description="Instruments, excluded from the outcome",
            ),
            ParamSpec(
                "covariates",
                "str | list[str]",
                False,
                None,
                "Covariates of the first stage and both outcome equations; "
                "C(g) and I(x**2) are expanded",
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "normal",
                "Form of the MTE in the unobserved resistance",
                ["normal", "polynomial", "semiparametric"],
            ),
            ParamSpec(
                "degree", "int", False, 2, "Degree of the MTE for method='polynomial'"
            ),
            ParamSpec(
                "propensity",
                "str",
                False,
                "probit",
                "First-stage model",
                ["probit", "logit", "linear"],
            ),
            ParamSpec(
                "policy",
                "str",
                False,
                None,
                "Column with the propensity score under another policy; "
                "adds the policy-relevant effect PRTE",
            ),
            ParamSpec(
                "x",
                "dict",
                False,
                None,
                "Covariate values for the curve and the ATE; default means",
            ),
            ParamSpec(
                "u_grid",
                "list[float]",
                False,
                None,
                "Points of the curve in (0, 1); default .01, ..., .99",
            ),
            ParamSpec(
                "bandwidth",
                "float",
                False,
                0.2,
                "Semiparametric: bandwidth of the outcome on the "
                "propensity score, in kernel standard deviations",
            ),
            ParamSpec(
                "x_bandwidth",
                "float",
                False,
                None,
                "Semiparametric: bandwidth of the covariates on the "
                "propensity score; default rule of thumb",
            ),
            ParamSpec(
                "kernel",
                "str",
                False,
                "epanechnikov",
                "Kernel of the local polynomials",
                ["epanechnikov", "gaussian"],
            ),
            ParamSpec(
                "local_degree",
                "int",
                False,
                2,
                "Degree of the local polynomial whose slope is the MTE",
            ),
            ParamSpec(
                "x_points",
                "int",
                False,
                None,
                "Evaluate the covariate regressions at this many points "
                "and interpolate (large samples)",
            ),
            ParamSpec(
                "rescale",
                "bool",
                False,
                True,
                "Semiparametric: scale effect weights to sum to one on "
                "the common support",
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                None,
                "Variance for the parametric models; default 'robust'. "
                "'iid' only with parity='stata'",
                ["robust", "iid", "cluster"],
            ),
            ParamSpec(
                "cluster",
                "str",
                False,
                None,
                "Cluster column for the variance or the bootstrap",
            ),
            ParamSpec(
                "bootstrap",
                "int",
                False,
                0,
                "Bootstrap draws; the only standard errors of the "
                "semiparametric model",
            ),
            _ALPHA,
            ParamSpec("seed", "int", False, None, "Seed of the bootstrap"),
            ParamSpec(
                "parity",
                "str",
                False,
                None,
                "'stata' follows mtefe's numerical conventions (sums over "
                ".01-.99, propensity score taken as known)",
                ["stata"],
            ),
        ],
        returns="LocalIVResult",
        example="sp.local_iv(df, y='wage', treat='college', "
        "instruments=['distance'], covariates=['ability'])",
        tags=[
            "marginal treatment effects",
            "mte",
            "local instrumental variables",
            "essential heterogeneity",
            "selection on gains",
            "policy relevant treatment effect",
            "mtefe",
        ],
        reference="heckman1999local",
        assumptions=[
            "Instruments shift treatment and are independent of the "
            "unobservables given the covariates",
            "Monotone (additively separable) selection into treatment",
            "Covariate effects do not depend on the unobserved resistance "
            "(additive separability of the MTE)",
            "normal: joint normality of outcome and selection errors",
        ],
        pre_conditions=[
            "0/1 treatment with both values present",
            "Instruments strong and varied enough for propensity scores of "
            "treated and untreated to overlap",
        ],
        failure_modes=[
            FailureMode(
                symptom="Treated and untreated propensity scores do not overlap, "
                "or the first stage separates them",
                exception="IdentificationFailure",
                remedy="Use fewer first-stage terms, or an instrument with "
                "more variation.",
                alternative="sp.ivmte_bounds",
            ),
            FailureMode(
                symptom="ATE, ATT or ATU rest on propensity scores outside the "
                "common support",
                exception="",
                remedy="Compare with method='semiparametric', which reports the "
                "curve only on the support.",
                alternative="sp.ivmte_bounds",
            ),
            FailureMode(
                symptom="Standard errors missing for method='semiparametric'",
                exception="",
                remedy="Pass bootstrap=200 or more.",
                alternative="",
            ),
        ],
        alternatives=["mte", "ivmte_bounds", "ivreg"],
        typical_n_min=1000,
        validation_status="validated",
        validation_notes=[
            (
                "parity='stata' equals mtefe 20190513 to 1e-6 in nine "
                "specifications (coefficients, effects, curve, analytic SE), "
                "except the MPRTE listed in the docstring. Default standard errors "
                "are .96-1.06 of the spread over 600 simulated samples."
            )
        ],
    ),
]
