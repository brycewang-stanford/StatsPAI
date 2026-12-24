"""Specs of the choice and ordinal models added after ``sp.mlogit``,
``sp.ologit`` and ``sp.clogit``, with their tests, and of two power and
goodness-of-fit helpers."""

from __future__ import annotations

from typing import Any, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_DISCRETE = "tests/reference_parity/test_discrete_choice_parity.py"
_CHOICE = "tests/reference_parity/test_choice_models_parity.py"
_PROBIT = "tests/reference_parity/test_probit_systems_parity.py"
_GOF = "tests/reference_parity/test_ordinal_gof_parity.py"
_POWER = "tests/reference_parity/test_power_logistic_parity.py"
_TRUTH = "tests/test_choice_family.py"
_TRUTH_ORD = "tests/test_ordinal_family.py"

EVIDENCE = {
    "mlogtest": [_TRUTH, _DISCRETE],
    "slogit": [_TRUTH_ORD, _DISCRETE],
    "rologit": [_TRUTH, _DISCRETE],
    "ordinal_model": [_TRUTH_ORD, _DISCRETE],
    "hevlogit": [_TRUTH, _CHOICE],
    "score_test": [_TRUTH, _CHOICE],
    "mvprobit": ["tests/test_mvprobit.py", _PROBIT],
    "ordinal_gof": [_TRUTH_ORD, _GOF],
    "power_logistic": ["tests/test_power_logistic.py", _POWER],
}


def _p(name: str, kind: str, default: Any, text: str, enum: Any = None) -> ParamSpec:
    return ParamSpec(name, kind, False, default, text, enum)


def _req(name: str, kind: str, text: str, enum: Any = None) -> ParamSpec:
    return ParamSpec(name, kind, True, description=text, enum=enum)


def _fit(vce_unit: str, opg: bool = False) -> List[ParamSpec]:
    return [
        _p(
            "vce",
            "str",
            None,
            f"Standard errors: observed information (default), or the sandwich "
            f"over the {vce_unit} or the clusters"
            + (", or 'opg', the outer product of the scores (R mlogit)" * opg),
            ["nonrobust", "robust", "cluster"] + ["opg"] * opg,
        ),
        _p("cluster", "str", None, "Column with the clusters"),
        _p("maxiter", "int", 200, "Maximum number of Newton iterations"),
        _p("tol", "float", 1e-8, "Newton stops when g'H^-1 g is below this"),
        _p("alpha", "float", 0.05, "One minus the coverage of the intervals"),
    ]


def _formula(what: str, data: str) -> List[ParamSpec]:
    return [
        _p("formula", "str", None, what),
        _req("data", "DataFrame", data),
        _p("y", "str", None, "Outcome column, with x=, in place of a formula"),
        _p("x", "list[str]", None, "Regressors, with y=, in place of a formula"),
    ]


_FLAT = FailureMode(
    symptom="A slope is enormous and its standard error larger still",
    exception="ConvergenceWarning",
    remedy="The outcome is separated by a regressor: merge categories or drop "
    "the regressor",
)
_NOT_CONVERGED = FailureMode(
    symptom="'did not converge' warning",
    exception="ConvergenceWarning",
    remedy="Rescale the regressors to similar magnitudes and raise maxiter; a "
    "likelihood that stays flat means the model is not identified",
)
_ONE_CHOICE = FailureMode(
    symptom="A case has no chosen alternative or several",
    exception="MethodIncompatibility",
    remedy="Keep cases with exactly one y = 1, or use sp.rologit for rankings",
)

SPECS = [
    FunctionSpec(
        name="mlogtest",
        category="diagnostics",
        description=(
            "Tests after a multinomial logit, as SPost mlogtest (Long and "
            "Freese): Wald and likelihood-ratio tests that all coefficients of "
            "a regressor are zero, tests that two outcomes can be combined, and "
            "the Hausman, suest-based Hausman and Small-Hsiao tests of the "
            "independence of irrelevant alternatives, each outcome left out in "
            "turn."
        ),
        params=[
            _req("result", "EconometricResults", "An sp.mlogit fit"),
            _p(
                "test",
                "str | list[str]",
                "all",
                "Which tests: regressors (wald, lr), merging two outcomes "
                "(combine, lrcombine), IIA (hausman, suest, smhsiao; iia for the "
                "three) or all",
                [
                    "all",
                    "wald",
                    "lr",
                    "combine",
                    "lrcombine",
                    "iia",
                    "hausman",
                    "suest",
                    "smhsiao",
                ],
            ),
            _p("variables", "str | list[str]", None, "Regressors for wald and lr"),
            _p("sets", "dict", None, "Joint tests: {'educ': ['educ2', 'educ3']}"),
            _p("split", "Series", None, "0/1 values that fix the Small-Hsiao halves"),
            _p("seed", "int", 0, "Seed of the random halves of smhsiao"),
        ],
        returns="MlogTestResult",
        example='sp.mlogtest(sp.mlogit("y ~ x1 + x2", data=df), test="lr")',
        tags=["multinomial logit", "IIA", "Hausman", "Small-Hsiao", "specification"],
        reference="hausman1984specification; small1985multinomial",
        assumptions=["The multinomial logit is correct under the null of the test"],
        pre_conditions=["result is an unconstrained sp.mlogit fit"],
        failure_modes=[
            FailureMode(
                symptom="Negative Hausman statistic",
                exception="",
                remedy="The variance difference is not positive definite in this "
                "sample; read the suest version, which is never negative",
            ),
            FailureMode(
                symptom="The Small-Hsiao result changes with the seed",
                exception="",
                remedy="It is computed on random half-samples; report several "
                "splits or prefer another test",
            ),
        ],
        alternatives=["mlogit", "hausman_test", "nlogit", "mprobit"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Every test against Stata hausman, suest, SPost mlogtest and "
            "smhsiao on the same half-samples: " + _DISCRETE,
            "Refitted models and quadratic forms: " + _TRUTH,
        ],
    ),
    FunctionSpec(
        name="slogit",
        category="regression",
        description=(
            "Stereotype logistic regression (Stata slogit): a multinomial logit "
            "whose slopes are phi_j times a common vector, in one or more "
            "dimensions. Sits between the ordered and the multinomial logit and "
            "does not assume that the categories are ordered."
        ),
        params=_formula("'y ~ x1 + x2'", "One row per observation")
        + [
            _p("dimension", "int", 1, "Number of dimensions of the slopes"),
            _p("base", "int | str", None, "Base outcome by position; default the last"),
            _p("base_value", "any", None, "Base outcome by its value"),
        ]
        + _fit("observations"),
        returns="EconometricResults",
        example='sp.slogit("y ~ x1 + x2", data=df)',
        tags=["ordinal", "multinomial", "stereotype", "reduced rank"],
        reference="anderson1984regression",
        assumptions=[
            "Log odds between outcomes are linear in the regressors",
            "One direction of the regressors separates the outcomes (per dimension)",
        ],
        pre_conditions=["Three or more outcome categories"],
        failure_modes=[
            FailureMode(
                symptom="Huge phi and standard errors, slopes near zero",
                exception="ConvergenceWarning",
                remedy="phi is not identified when the slopes are zero: test the "
                "regressors with sp.mlogit first, or change the base outcome",
            ),
            _NOT_CONVERGED,
        ],
        alternatives=["ologit", "mlogit", "ordinal_model", "gologit"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "One and two dimensions, oim, robust and cluster against Stata "
            "slogit, 1e-9: " + _DISCRETE,
            "Equals the multinomial logit at full dimension: " + _TRUTH_ORD,
        ],
    ),
    FunctionSpec(
        name="rologit",
        category="regression",
        description=(
            "Rank-ordered (exploded) logit for rankings of alternatives, Stata "
            "rologit / cmrologit: ties by the exact marginal likelihood, Efron "
            "or Breslow, incomplete rankings, case-specific variables."
        ),
        params=_formula("'rank ~ price + quality'", "One row per case and alternative")
        + [
            _req("group", "str", "Case identifier"),
            _p(
                "ties",
                "str",
                "exact",
                "Likelihood of tied ranks; 'none' refuses ties",
                ["exact", "efron", "breslow", "none"],
            ),
            _p("reverse", "bool", False, "True when 1 is the best rank"),
            _p("incomplete", "float", 0, "Value of y for alternatives not ranked"),
            _p("alt", "str", None, "Alternative identifier; adds constants"),
            _p("case_vars", "list[str]", None, "Variables constant within a case"),
            _p("base", "any", None, "Base alternative; default the first"),
            _p(
                "alt_constants", "bool", True, "Alternative constants when alt is given"
            ),
            _p("n_points", "int", None, "Points of the rule for exact ties"),
        ]
        + _fit("cases"),
        returns="EconometricResults",
        example='sp.rologit("rank ~ price + quality", data=df, group="id")',
        tags=["rank ordered logit", "ranking", "exploded logit", "conjoint"],
        reference="beggs1981assessing; allison1994logit",
        assumptions=[
            "Independence of irrelevant alternatives at every stage of the ranking",
            "The same preferences drive the first and the last ranks",
        ],
        pre_conditions=["Higher y means more preferred, unless reverse=True"],
        failure_modes=[
            FailureMode(
                symptom="Every sign is the opposite of what is expected",
                exception="",
                remedy="The data have 1 for the best rank: pass reverse=True",
            ),
            FailureMode(
                symptom="ties='none' and a case with tied ranks",
                exception="MethodIncompatibility",
                remedy="Use ties='exact'",
            ),
        ],
        alternatives=["clogit", "mixlogit", "cox"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Complete, tied and incomplete rankings against Stata rologit, 1e-9: "
            + _DISCRETE,
            "Equals the conditional logit on exploded data: " + _TRUTH,
        ],
    ),
    FunctionSpec(
        name="ordinal_model",
        category="regression",
        description=(
            "Ordinal regression with other links and formulations than sp.ologit "
            "and sp.oprobit: cumulative, continuation-ratio, stopping-ratio and "
            "adjacent-category models; logit, probit, cloglog, loglog and cauchit "
            "links; a scale equation; slopes that vary over the cuts. R "
            "ordinal::clm and VGAM (cumulative, cratio, sratio, acat), Stata "
            "oglm and ocratio."
        ),
        params=_formula("'y ~ x1 + x2'", "One row per observation")
        + [
            _p(
                "model",
                "str",
                "cumulative",
                "Which probabilities are modelled: Pr(y <= j), Pr(y > j | y >= j), "
                "Pr(y = j | y >= j) or the odds of neighbouring categories",
                ["cumulative", "continuation", "stopping", "adjacent"],
            ),
            _p(
                "link",
                "str",
                "logit",
                "Link function; the adjacent model has the logit only",
                ["logit", "probit", "cloglog", "loglog", "cauchit"],
            ),
            _p(
                "parallel",
                "bool | list[str]",
                True,
                "True: one slope per regressor; False or a list of the parallel "
                "ones: a slope per cut (not for the cumulative model)",
            ),
            _p("scale", "list[str]", None, "Variables of ln sigma (cumulative model)"),
        ]
        + _fit("observations"),
        returns="EconometricResults",
        example='sp.ordinal_model("y ~ x1 + x2", data=df, link="cloglog")',
        tags=["ordinal", "continuation ratio", "adjacent category", "cloglog"],
        reference="agresti2010analysis; mccullagh1980regression",
        assumptions=[
            "The outcome is ordered",
            "Parallel slopes across the cuts unless parallel= says otherwise",
        ],
        pre_conditions=["Three or more ordered outcome categories"],
        failure_modes=[
            FailureMode(
                symptom="parallel=False with model='cumulative'",
                exception="MethodIncompatibility",
                remedy="Use sp.gologit, which keeps the probabilities in order",
            ),
            _FLAT,
        ],
        alternatives=["ologit", "oprobit", "gologit", "slogit"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Against ordinal::clm, VGAM, Stata oglm and stacked binary regressions: "
            + _DISCRETE,
            "Equals ologit, pooled binary and constrained multinomial logits: "
            + _TRUTH_ORD,
        ],
    ),
    FunctionSpec(
        name="hevlogit",
        category="regression",
        description=(
            "Heteroskedastic logit (heteroskedastic extreme-value model): a "
            "conditional logit in which every alternative has its own error "
            "scale, R mlogit(heterosc = TRUE). Relaxes the independence of "
            "irrelevant alternatives; integrated by quadrature, no simulation."
        ),
        params=_formula("'choice ~ price + time'", "One row per case and alternative")
        + [
            _req("group", "str", "Case identifier"),
            _req("alt", "str", "Alternative identifier"),
            _p("case_vars", "list[str]", None, "Variables constant within a case"),
            _p("base", "any", None, "Base alternative: no constant, scale one"),
            _p("alt_constants", "bool", True, "Alternative-specific constants"),
            _p("n_points", "int", None, "Gauss-Laguerre points; 40 is R mlogit's rule"),
        ]
        + _fit("cases", opg=True),
        returns="EconometricResults",
        example='sp.hevlogit("choice ~ price", data=df, group="id", alt="mode")',
        tags=["discrete choice", "heteroskedastic", "IIA", "extreme value"],
        reference="bhat1995heteroscedastic; train2009discrete",
        assumptions=[
            "Independent Gumbel errors with a scale per alternative",
            "The scale does not vary over cases",
        ],
        pre_conditions=[
            "Three or more alternatives",
            "One chosen alternative per case",
        ],
        failure_modes=[
            FailureMode(
                symptom="A scale runs to zero or to a very large value",
                exception="ConvergenceWarning",
                remedy="The scales are weakly identified: choose a base that is "
                "chosen often, or test them first with sp.score_test",
            ),
            _ONE_CHOICE,
        ],
        alternatives=["clogit", "nlogit", "mixlogit", "mprobit"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Against R mlogit(heterosc = TRUE) on its 40-point rule with vce='opg', 1e-6: "
            + _CHOICE,
            "The default rule against direct integration, 1e-9: " + _TRUTH,
        ],
    ),
    FunctionSpec(
        name="score_test",
        category="diagnostics",
        description=(
            "Score (Lagrange multiplier) test of a conditional or mixed logit "
            "against a larger model without estimating it: omitted regressors, "
            "alternative-specific scales, nests, random coefficients and their "
            "correlation. R mlogit scoretest; the test of random coefficients is "
            "McFadden and Train's."
        ),
        params=[
            _req("result", "EconometricResults", "An sp.clogit or sp.mixlogit fit"),
            _p("data", "DataFrame", None, "The frame of the fit"),
            _p("add", "list[str]", None, "Columns omitted from the model"),
            _p("random", "list[str]", None, "Coefficients that may be random"),
            _p("correlated", "bool", False, "Test the covariances as well"),
            _p("heteroskedastic", "bool", False, "One error scale per alternative"),
            _p("nests", "dict", None, "Nest name to its alternatives"),
            _p("common_nest", "bool", False, "One dissimilarity for all nests"),
            _p("alt", "str", None, "Alternative identifier in data"),
            _p("id", "str", None, "Person identifier when people choose repeatedly"),
            _p(
                "information",
                "str",
                "opg",
                "Information matrix: outer product of the scores or the Hessian",
                ["opg", "hessian"],
            ),
            _p("n_points", "int", None, "Quadrature points with heteroskedastic"),
            _p(
                "at_sd",
                "float",
                None,
                "Evaluate the simulated score at this standard deviation, as R "
                "does with 0.1, instead of the exact score at zero",
            ),
            _p("n_draws", "int", 100, "Halton draws with at_sd"),
            _p("halton_burn", "int", 15, "Halton points dropped with at_sd"),
            _p(
                "opg_by",
                "str",
                "person",
                "Unit of the outer product with at_sd",
                ["person", "situation"],
            ),
        ],
        returns="ScoreTestResult",
        example="sp.score_test(fit, df, heteroskedastic=True, alt='mode')",
        tags=["Lagrange multiplier", "discrete choice", "specification", "IIA"],
        reference="mcfadden2000mixed; train2009discrete",
        assumptions=["The smaller model is correct under the null"],
        pre_conditions=["result was fitted on data"],
        failure_modes=[
            FailureMode(
                symptom="Zero or several alternatives to test against",
                exception="MethodIncompatibility",
                remedy="Give one of add, random, heteroskedastic, nests, correlated",
            ),
            FailureMode(
                symptom="Rejection of a correct model in a small sample",
                exception="",
                remedy="The outer-product form over-rejects; use "
                "information='hessian' or a likelihood-ratio test",
            ),
        ],
        alternatives=["hevlogit", "nlogit", "mixlogit", "hausman_test"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Every alternative against R mlogit scoretest: " + _CHOICE,
            "The default score of the variance has no reference program: " + _TRUTH,
        ],
    ),
    FunctionSpec(
        name="mvprobit",
        category="regression",
        description=(
            "Multivariate probit: any number of 0/1 outcomes with jointly normal "
            "errors and free correlations, as Stata mvprobit (SSC) and biprobit. "
            "Two and three equations are integrated by a Gauss rule, more by the "
            "GHK simulator with Halton draws; closed-form scores."
        ),
        params=[
            _req("equations", "list[str] | dict", "One formula per 0/1 outcome"),
            _req("data", "DataFrame", "One row per observation"),
            _p(
                "n_draws",
                "int",
                None,
                "Halton draws; default a Gauss rule up to 3 equations, 200 draws above",
            ),
            _p("draws", "ndarray", None, "Uniform draws (n, equations - 1, R) to use"),
            _p("start", "list[float]", None, "Starting values in the order of params"),
        ]
        + _fit("observations"),
        returns="EconometricResults",
        example='sp.mvprobit(["y1 ~ x", "y2 ~ x + z", "y3 ~ z"], data=df)',
        tags=["multivariate probit", "probit", "GHK", "binary outcomes"],
        reference="cappellari2003multivariate; train2009discrete",
        assumptions=[
            "Jointly normal errors",
            "Regressors exogenous in every equation, unless the system is recursive "
            "with an exclusion restriction",
        ],
        pre_conditions=["Two or more 0/1 outcomes"],
        failure_modes=[
            FailureMode(
                symptom="A correlation runs to plus or minus one",
                exception="ConvergenceWarning",
                remedy="One outcome almost determines another: drop or combine them",
            ),
            FailureMode(
                symptom="Estimates move when n_draws changes",
                exception="",
                remedy="Simulation error: raise n_draws until they settle",
            ),
        ],
        alternatives=["biprobit", "probit", "mprobit", "sureg"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Against Stata biprobit and, on the same draws, ml with egen mvnp: "
            + _PROBIT,
            "Known truths: tests/test_mvprobit.py",
        ],
    ),
    FunctionSpec(
        name="ordinal_gof",
        category="diagnostics",
        description=(
            "Goodness of fit of an ordinal regression: ordinal Hosmer-Lemeshow, "
            "Lipsitz and the two Pulkstenis-Robinson tests, as R generalhoslem "
            "(logitgof, lipsitz.test, pulkrob.chisq, pulkrob.deviance) and Stata "
            "ologitgof."
        ),
        params=[
            _req("result", "EconometricResults", "sp.ologit, oprobit, ordinal_model"),
            _p(
                "test",
                "str | list[str]",
                "all",
                "Which tests",
                [
                    "all",
                    "hosmer",
                    "lipsitz",
                    "pulkstenis_chi2",
                    "pulkstenis_deviance",
                ],
            ),
            _p(
                "categorical",
                "str | list[str]",
                None,
                "Categorical covariates that define the patterns of the "
                "Pulkstenis-Robinson tests",
            ),
            _p("data", "DataFrame", None, "Estimation data, for factor variables"),
            _p("groups", "int", 10, "Quantile groups of the fitted score"),
            _p(
                "n_terms",
                "int",
                None,
                "Categorical terms taken off the degrees of freedom; default "
                "the number of variables in categorical, as R and Stata",
            ),
        ],
        returns="OrdinalGofResult",
        example='sp.ordinal_gof(sp.ologit("y ~ x + b", data=df), categorical="b")',
        tags=["goodness of fit", "ordinal", "Hosmer-Lemeshow", "Lipsitz"],
        reference="fagerland2013goodness; lipsitz1996goodness; pulkstenis2004goodness",
        assumptions=["Enough observations per group for the chi-squared limit"],
        pre_conditions=[
            "An ordinal fit with three or more categories",
            "A continuous regressor, for the groups to exist",
        ],
        failure_modes=[
            FailureMode(
                symptom="'expected counts below 5' warning",
                exception="UserWarning",
                remedy="Use fewer groups or merge rare categories",
            ),
            FailureMode(
                symptom="The fitted score takes too few values",
                exception="DataInsufficient",
                remedy="Only categorical regressors: use the Pulkstenis-Robinson "
                "tests or compare observed and fitted shares by pattern",
            ),
        ],
        alternatives=["logit_gof", "ologit", "gologit", "fitstat"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Against R generalhoslem, 1e-8: " + _GOF,
            "The Lipsitz test as a likelihood ratio of refitted models: " + _TRUTH_ORD,
        ],
    ),
    FunctionSpec(
        name="power_logistic",
        category="power",
        description=(
            "Power, sample size or detectable effect of the Wald test of one "
            "slope in a logistic regression, with the variance from the expected "
            "information for a Bernoulli, normal, lognormal, exponential, Poisson "
            "or uniform predictor. R WebPower wp.logistic; also "
            "sp.power('logistic', ...)."
        ),
        params=[
            _p("n", "int | list[int]", None, "Total sample size; None to solve for it"),
            _p("effect_size", "float", None, "Slope: the log odds ratio per unit of x"),
            _p("power", "float", None, "Target power"),
            _req("p0", "float", "Pr(y = 1) at x = 0"),
            _p("p1", "float", None, "Pr(y = 1) at x = 1, in place of effect_size"),
            _p("odds_ratio", "float", None, "exp(slope), in place of effect_size"),
            _p(
                "family",
                "str",
                "bernoulli",
                "Distribution of the predictor",
                [
                    "bernoulli",
                    "normal",
                    "lognormal",
                    "exponential",
                    "poisson",
                    "uniform",
                ],
            ),
            _p(
                "parameter",
                "float | list[float]",
                None,
                "Its parameters: Pr(x=1); (mean, sd); (mean, sd) of log x; rate; "
                "mean; (lower, upper)",
            ),
            _p("alpha", "float", 0.05, "Significance level"),
            _p(
                "alternative",
                "str",
                "two-sided",
                "Direction of the test",
                ["two-sided", "greater", "less"],
            ),
        ],
        returns="PowerResult",
        example="sp.power_logistic(p0=0.2, p1=0.35, power=0.8)",
        tags=["power", "sample size", "logistic regression", "odds ratio"],
        reference="demidenko2007sample",
        assumptions=[
            "Large-sample normality of the estimated slope",
            "No other regressor correlated with x",
        ],
        pre_conditions=["Two of n, effect and power are given"],
        failure_modes=[
            FailureMode(
                symptom="p0 is missing",
                exception="MethodIncompatibility",
                remedy="Give the outcome probability at x = 0; power depends on it",
            ),
            FailureMode(
                symptom="No effect reaches the target power",
                exception="ConvergenceFailure",
                remedy="Increase n: with rare outcomes a stronger effect also "
                "raises the variance",
            ),
        ],
        alternatives=["power", "power_two_proportions", "power_case_control"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            "Six predictor distributions against R WebPower: " + _POWER,
            "Closed form, numerical information and simulation: "
            "tests/test_power_logistic.py",
        ],
    ),
]
