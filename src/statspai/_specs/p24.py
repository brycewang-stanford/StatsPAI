"""Specs of balance after weighting and matching, the Hirano-Imbens score,
sensitivity analyses for matched sets, fine balance and design declaration."""

from __future__ import annotations

from typing import Any, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec


def _need(name: str, kind: str, text: str) -> ParamSpec:
    return ParamSpec(name, kind, True, None, text)


def _opt(
    name: str, kind: str, default: Any, text: str, enum: Optional[List[str]] = None
) -> ParamSpec:
    return ParamSpec(name, kind, False, default, text, enum)


def _fail(symptom: str, exception: str, remedy: str, other: str = "") -> FailureMode:
    return FailureMode(
        symptom=symptom, exception=exception, remedy=remedy, alternative=other
    )


_PARITY = "tests/reference_parity/"
_DATA = _need("data", "DataFrame", "One row per individual")
_TREAT = _need("treat", "str", "0/1 treatment column")
_SETS = _need("strata", "str", "Matched-set column")
_GAMMA = _opt(
    "gamma",
    "float | list[float]",
    1.0,
    "Sensitivity parameter(s), at least 1: two individuals in a set differ in "
    "their odds of treatment by at most this factor",
)
_INNER = _opt("inner", "float", 0.0, "Score function is 0 up to this scaled difference")
_TRIM = _opt(
    "trim",
    "float",
    3.0,
    "Score function is flat from this scaled difference on; inf with inner=0 uses "
    "the outcomes themselves",
)
_SCALE = _opt(
    "scale_quantile",
    "float",
    0.5,
    "Quantile of the absolute within-set differences that scales them",
)
_SENS_ASSUMPTIONS = [
    "Within a matched set two individuals differ in their odds of treatment by at "
    "most Gamma",
    "Matched sets are independent of one another",
]
_NO_SET = _fail(
    "No matched set holds both a treated individual and a control",
    "DataInsufficient",
    "Check that treat is 0/1 and that strata numbers the sets, not the rows.",
)
_BAD_GAMMA = _fail(
    "gamma is below 1",
    "MethodIncompatibility",
    "Pass gamma >= 1; gamma = 1 means no hidden bias.",
)

SPECS = [
    FunctionSpec(
        name="tebalance",
        category="diagnostics",
        description=(
            "Covariate balance after inverse-probability weighting by Stata's "
            "conventions: standardized differences, variance ratios raw and "
            "weighted (tebalance summarize) and the overidentification test of "
            "balance (tebalance overid), for a binary or a multi-valued treatment."
        ),
        params=[
            _DATA,
            _need("treat", "str", "Treatment column with two or more levels"),
            _need("covariates", "list[str]", "Covariates of the propensity model"),
            _opt("estimand", "str", "ATE", "Target of the weights", ["ATE", "ATT"]),
            _opt(
                "ps_model",
                "str",
                "logit",
                "Propensity model of a binary treatment; several levels use the "
                "multinomial logit",
                ["logit", "probit"],
            ),
            _opt(
                "reference",
                "scalar",
                None,
                "Level the others are compared with; default the smallest",
            ),
            _opt(
                "balance",
                "list[str]",
                None,
                "Covariates whose balance is tested; default all (tebalance overid, "
                "bconly names the base covariates)",
            ),
            _opt("overid", "bool", True, "Compute the overidentification test"),
        ],
        returns="TebalanceResult",
        example='sp.tebalance(df, "smoker", ["age", "educ"])',
        tags=["balance", "ipw", "propensity", "multivalued", "stata"],
        reference="imai2014covariate",
        assumptions=[
            "The covariates are measured before treatment",
            "Every unit can receive every level (overlap)",
        ],
        pre_conditions=["Every treatment level has at least two complete rows"],
        failure_modes=[
            _fail(
                "Fitted probabilities of 0 or 1",
                "NumericalInstability",
                "Drop the covariate that separates the groups, or trim to the "
                "region of overlap first.",
                "overlap_weights",
            ),
            _fail(
                "estimand='ATT' or a probit with more than two levels",
                "MethodIncompatibility",
                "Use estimand='ATE' and ps_model='logit', or compare two levels at "
                "a time.",
            ),
        ],
        alternatives=["ps_balance", "bal_tab", "matched_set_balance"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "Balance table and overidentification statistic equal Stata 18 "
            "tebalance summarize / overid after teffects ipw, binary logit and "
            "probit, ATE and ATET, and three levels "
            "(tests/reference_parity/test_te_balance_parity.py).",
            "The test statistic is recomputed by brute-force minimisation "
            "(tests/test_te_balance.py).",
        ],
    ),
    FunctionSpec(
        name="matched_set_balance",
        category="diagnostics",
        description=(
            "Standardized covariate differences before and after matching, with "
            "the after-matching difference taken within matched sets and averaged "
            "over them (Haviland, Nagin and Rosenbaum; Stata SSC imbalance). For "
            "variable-ratio and full matching."
        ),
        params=[
            _need("data", "DataFrame", "The whole sample before matching"),
            _TREAT,
            _need("covariates", "list[str]", "Covariates to check"),
            _need("strata", "str", "Matched-set column; missing for unmatched units"),
            _opt(
                "set_weights",
                "str",
                "equal",
                "Weight of a set: one, its treated units, its controls, or "
                "n_t n_c / (n_t + n_c)",
                ["equal", "treated", "control", "precision"],
            ),
        ],
        returns="MatchedSetBalanceResult",
        example='sp.matched_set_balance(df, "z", ["age", "income"], "set")',
        tags=["balance", "matching", "full matching", "stata"],
        reference="haviland2007combining",
        assumptions=["The covariates are measured before treatment"],
        pre_conditions=[
            "data still holds the unmatched units: they set the standard deviation",
        ],
        failure_modes=[
            _fail(
                "No set holds both a treated and a control unit",
                "DataInsufficient",
                "Pass the matched-set column, for example _subclass of "
                "result.matched_data.",
            ),
            _fail(
                "The treatment is not 0/1",
                "MethodIncompatibility",
                "Recode it, or compare two levels at a time.",
            ),
        ],
        alternatives=["ps_balance", "tebalance", "bal_tab"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "Differences before and after matching equal SSC imbalance in Stata 18 "
            "to its single-precision storage "
            "(tests/reference_parity/test_te_balance_parity.py).",
        ],
    ),
    FunctionSpec(
        name="gpscore",
        category="causal",
        description=(
            "Generalized propensity score of a continuous treatment under the "
            "normal model of Hirano and Imbens, with the normality test of the "
            "residuals and the balance tests by treatment interval and score block "
            "(Stata gpscore). sp.dose_response(method='hirano_imbens') uses the "
            "same score for the curve."
        ),
        params=[
            _DATA,
            _need("treat", "str", "Continuous treatment column"),
            _need("covariates", "list[str]", "Covariates of the treatment model"),
            _opt(
                "transform",
                "str",
                "identity",
                "Function of the treatment that is modelled as normal",
                ["identity", "log", "lnskew0", "bcskew0", "boxcox"],
            ),
            _opt(
                "cutpoints",
                "list[float]",
                None,
                "Doses that divide the treatment into intervals; default terciles",
            ),
            _opt("gps_blocks", "int", 5, "Score blocks per interval, at least 2"),
            _opt(
                "index",
                "str | float",
                "median",
                "Dose of an interval at which the score is evaluated: median, mean "
                "or a percentile",
            ),
            _opt(
                "balance_covariates",
                "list[str]",
                None,
                "Columns to test instead of the covariates of the model",
            ),
            _opt(
                "normal_test",
                "str",
                "ksmirnov",
                "Normality test of the residuals",
                ["ksmirnov", "swilk", "sktest"],
            ),
        ],
        returns="GPScoreResult",
        example='sp.gpscore(df, "dose", ["age", "income"], transform="log")',
        tags=["gps", "continuous treatment", "dose-response", "balance", "stata"],
        reference="hirano2004propensity; bia2008stata",
        assumptions=[
            "Given the covariates the dose is unrelated to the potential outcomes",
            "The (transformed) dose is normal given the covariates, with constant "
            "variance",
        ],
        pre_conditions=["The treatment takes many distinct values"],
        failure_modes=[
            _fail(
                "A log or Box-Cox transform meets doses of zero or below",
                "MethodIncompatibility",
                "Use transform='identity' or 'lnskew0', or analyse the positive "
                "doses only.",
            ),
            _fail(
                "A treatment interval holds almost no units",
                "DataInsufficient",
                "Choose cutpoints= with units on both sides.",
            ),
        ],
        alternatives=["dose_response", "ps_balance"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Scores, transformation parameters, normality tests and balance t "
            "statistics equal Stata gpscore (Bia and Mattei) "
            "(tests/reference_parity/test_gps_hirano_imbens_parity.py).",
        ],
    ),
    FunctionSpec(
        name="rosenbaum_mstat",
        category="diagnostics",
        description=(
            "Sensitivity analysis with Huber's M-statistic in matched sets of any "
            "size: bound on the p-value under hidden bias Gamma, range of point "
            "estimates and confidence interval of an additive effect (R senm, "
            "senmCI, senmv, senmw, senfm)."
        ),
        params=[
            _DATA,
            _need("y", "str", "Outcome column"),
            _TREAT,
            _SETS,
            _GAMMA,
            _INNER,
            _TRIM,
            _SCALE,
            _opt("tau", "float", 0.0, "Additive effect under the null hypothesis"),
            _opt(
                "average",
                "str",
                "sets",
                "Divide a set's score by its size, or by its controls so that the "
                "untrimmed statistic is the average effect on the treated",
                ["sets", "treated"],
            ),
            _opt(
                "phi",
                "str | list[int]",
                None,
                "Weights that grow with the spread of a set's scores, such as "
                "[20, 14, 20]; None weights all sets alike",
            ),
            _opt(
                "alternative",
                "str",
                "greater",
                "Direction of the effect",
                ["greater", "less", "two-sided"],
            ),
            _opt("alpha", "float", 0.05, "Level of gamma_critical and the interval"),
            _opt(
                "ci",
                "bool",
                False,
                "Invert the test for the point-estimate range and the interval",
            ),
            _opt(
                "bound",
                "str",
                "separable",
                "How the worst case is found over sets",
                ["separable", "taylor"],
            ),
        ],
        returns="MStatSensitivityResult",
        example='sp.rosenbaum_mstat(df, "y", "z", "set", gamma=[1, 1.5, 2], ci=True)',
        tags=["sensitivity", "rosenbaum", "matching", "robust", "hidden bias"],
        reference=(
            "rosenbaum2007sensitivity; rosenbaum2013impact; rosenbaum2014weighted"
        ),
        assumptions=_SENS_ASSUMPTIONS
        + ["For the interval: the effect is the same constant for everyone"],
        pre_conditions=["Every useful set holds a treated individual and a control"],
        failure_modes=[
            _NO_SET,
            _fail(
                "Most within-set differences are zero, so the scores have no scale",
                "MethodIncompatibility",
                "Raise scale_quantile= to 0.9, or use trim=inf with inner=0.",
                "rosenbaum_stratified",
            ),
        ],
        alternatives=["rosenbaum_bounds", "weighted_rank", "informed_sensitivity"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            "P-values, deviates, estimates and intervals equal R sensitivitymult, "
            "sensitivitymw, sensitivitymv and sensitivityfull "
            "(tests/reference_parity/test_rosenbaum_mstat_parity.py).",
        ],
    ),
    FunctionSpec(
        name="crosscut_test",
        category="diagnostics",
        description=(
            "Cross-cut test of a dose-response relation: uses only the individuals "
            "in the outer tails of both dose and response, with its exact p-value "
            "and its bound under hidden bias Gamma (R DOS2::crosscut)."
        ),
        params=[
            _need("x", "array | str", "Doses, or their column name"),
            _need("y", "array | str", "Responses, or their column name"),
            _opt("data", "DataFrame", None, "Data set that holds the columns"),
            _opt("cut", "float", 0.25, "Tail share of each variable, below 0.5"),
            _GAMMA,
            _opt(
                "alternative",
                "str",
                "greater",
                "greater is a positive relation",
                ["greater", "less", "two-sided"],
            ),
            _opt(
                "exact",
                "bool",
                True,
                "Noncentral hypergeometric distribution instead of the normal "
                "approximation",
            ),
            _opt("alpha", "float", 0.05, "Level of gamma_critical"),
        ],
        returns="CrosscutResult",
        example='sp.crosscut_test("dose", "y", data=df, gamma=[1, 2])',
        tags=["sensitivity", "rosenbaum", "dose-response", "hidden bias"],
        reference="rosenbaum2016crosscut",
        assumptions=[
            "Individuals (or pairs) are independent",
            "Two individuals differ in their odds of the higher dose by at most Gamma",
        ],
        pre_conditions=["Dose and response take values in both tails"],
        failure_modes=[
            _fail(
                "cut is not between 0 and 0.5",
                "MethodIncompatibility",
                "Use 0.25, or 0.2 for a sharper contrast.",
            ),
            _BAD_GAMMA,
        ],
        alternatives=["rosenbaum_mstat", "weighted_rank"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "Counts, p-values and bounds equal DOS2 0.5.2 crosscut "
            "(tests/reference_parity/test_coherent_crosscut_parity.py).",
        ],
    ),
    FunctionSpec(
        name="coherent_signed_rank",
        category="diagnostics",
        description=(
            "Signed-rank test that several outcomes of matched pairs move as "
            "predicted, with its bound under hidden bias Gamma and, when the "
            "weights were chosen from the data, the Scheffe correction (R "
            "DOS2::cohere)."
        ),
        params=[
            _DATA,
            _need("y", "list[str]", "Outcome columns, coded so that effects are > 0"),
            _TREAT,
            _need("strata", "str", "Matched-pair column"),
            _opt(
                "outcome_weights",
                "list[float] | dict",
                None,
                "Weight of each outcome, may be negative; default 1",
            ),
            _GAMMA,
            _opt(
                "phi",
                "str | list[int]",
                None,
                "U-statistic scores such as [8, 7, 8]; None uses Wilcoxon's ranks",
            ),
            _opt("exact", "bool", False, "With phi: exact scores"),
            _opt(
                "correction",
                "str",
                "none",
                "scheffe allows for weights chosen after looking at the data",
                ["none", "scheffe"],
            ),
            _opt("alpha", "float", 0.05, "Level of gamma_critical"),
        ],
        returns="CoherentTestResult",
        example=(
            'sp.coherent_signed_rank(df, ["y1", "y2"], "z", "pair", gamma=[1, 2])'
        ),
        tags=["sensitivity", "rosenbaum", "pairs", "multiple outcomes"],
        reference="rosenbaum1997signed; rosenbaum2016scheffe; rosenbaum2011new",
        assumptions=_SENS_ASSUMPTIONS
        + ["The direction of every effect was predicted before looking"],
        pre_conditions=["Every pair holds one treated individual and one control"],
        failure_modes=[
            _fail(
                "A matched set is not a pair",
                "MethodIncompatibility",
                "Keep one control per treated individual, or analyse each outcome "
                "with rosenbaum_mstat.",
                "rosenbaum_mstat",
            ),
            _BAD_GAMMA,
        ],
        alternatives=["weighted_rank", "rosenbaum_mstat", "planned_scheffe"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "Deviates and p-values equal DOS2 0.5.2 cohere "
            "(tests/reference_parity/test_coherent_crosscut_parity.py).",
        ],
    ),
    FunctionSpec(
        name="planned_scheffe",
        category="diagnostics",
        description=(
            "Critical values for one planned combination of several outcomes "
            "together with all other combinations at one joint level (R "
            "sensitivitymult::planScheffe)."
        ),
        params=[
            _need("n_outcomes", "int", "Number of outcomes combined"),
            _opt("alpha", "float", 0.05, "Joint level"),
        ],
        returns="dict",
        example="sp.planned_scheffe(3, alpha=0.05)",
        tags=["sensitivity", "rosenbaum", "multiple testing"],
        reference="rosenbaum2016scheffe",
        assumptions=["The deviates of the outcomes are jointly normal"],
        pre_conditions=["One combination was fixed before looking at the data"],
        failure_modes=[
            _fail(
                "n_outcomes is not a whole number of at least 2",
                "MethodIncompatibility",
                "With one outcome there is nothing to combine: use its own test.",
                "weighted_rank",
            ),
            _fail(
                "alpha is not between 0 and 1",
                "MethodIncompatibility",
                "Pass alpha=0.05.",
            ),
        ],
        alternatives=["coherent_signed_rank"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            "Critical values solve the joint-level equation and equal "
            "sensitivitymult planScheffe to its root tolerance "
            "(tests/reference_parity/test_coherent_crosscut_parity.py).",
        ],
    ),
    FunctionSpec(
        name="informed_sensitivity",
        category="diagnostics",
        description=(
            "Sensitivity analysis limited to the hidden biases that a test on "
            "outcomes known to be unaffected does not reject (Rosenbaum 2023; R "
            "informedSen, which needs Gurobi). Gives the largest p-value over "
            "those biases, the smallest bias the placebo outcomes allow and the "
            "largest one at which the effect stands."
        ),
        params=[
            _DATA,
            _need("y", "str", "Primary outcome column"),
            _need(
                "unaffected",
                "str | list[str]",
                "Outcomes known to be unaffected by the treatment (placebo outcomes)",
            ),
            _TREAT,
            _SETS,
            _GAMMA,
            _opt("alpha", "float", 0.05, "Level of the two-sided test on y"),
            _opt(
                "alpha_bias",
                "float | list[float]",
                None,
                "Level of each test for bias; default alpha. The joint level is "
                "the sum, so alpha=0.04 with alpha_bias=0.01 keeps 0.05",
            ),
            _INNER,
            _TRIM,
            _SCALE,
        ],
        returns="InformedSensitivityResult",
        example=(
            'sp.informed_sensitivity(df, "y", "placebo", "z", "set", gamma=[2, 3], '
            "alpha=0.04, alpha_bias=0.01)"
        ),
        tags=["sensitivity", "rosenbaum", "placebo", "negative control", "matching"],
        reference="rosenbaum2023sensitivity; rosenbaum2007sensitivity",
        assumptions=_SENS_ASSUMPTIONS
        + ["The treatment has no effect on the unaffected outcomes"],
        pre_conditions=["Every matched set holds exactly one treated individual"],
        failure_modes=[
            _NO_SET,
            _fail(
                "A set holds several treated individuals",
                "MethodIncompatibility",
                "Split or drop those sets, or run the analysis without the "
                "unaffected outcomes.",
                "rosenbaum_mstat",
            ),
            _fail(
                "pvalue is missing and feasible is False",
                "",
                "The placebo outcomes reject every bias of that size; raise gamma "
                "above result.gamma_bias.",
            ),
        ],
        alternatives=["rosenbaum_mstat", "evalue", "sensemakr"],
        typical_n_min=50,
        cost_profile="About a second for 200 sets and one unaffected outcome.",
        validation_status="validated",
        validation_notes=[
            "Decisions and deviates equal informedSen 1.0.7, run with an open "
            "convex solver in the place of Gurobi "
            "(tests/reference_parity/test_informed_sensitivity_parity.py).",
            "The constrained minimum equals a grid search over all biases for a "
            "few pairs (tests/test_informed_sensitivity.py).",
        ],
    ),
    FunctionSpec(
        name="fine_balance_distance",
        category="causal",
        description=(
            "Expand a treated-by-control distance matrix so that an optimal pair "
            "match gives a nominal covariate the same distribution among treated "
            "and matched controls (R DOS2::fine). sp.optimal_match(fine=) runs the "
            "whole match."
        ),
        params=[
            _need("distance", "DataFrame | array", "Treated-by-control distances"),
            _DATA,
            _TREAT,
            _need("on", "str | list[str]", "Nominal covariate(s) to balance"),
            _opt(
                "mult",
                "float",
                100.0,
                "Penalty as a multiple of the largest finite distance",
            ),
            _opt(
                "near",
                "bool",
                False,
                "Come as close to fine balance as the data allow when exact balance "
                "is impossible",
            ),
        ],
        returns="DataFrame",
        example='sp.fine_balance_distance(dist, df, treat="z", on="region")',
        tags=["matching", "fine balance", "optimal matching", "rosenbaum"],
        reference="rosenbaum2007minimum",
        assumptions=["The covariates are measured before treatment"],
        pre_conditions=["There are more controls than treated units"],
        failure_modes=[
            _fail(
                "A level has fewer controls than treated units",
                "MethodIncompatibility",
                "Pass near=True, or merge rare levels.",
            ),
            _fail(
                "The balancing covariate has missing values",
                "MethodIncompatibility",
                "Give missing values a level of their own.",
            ),
        ],
        alternatives=["optimal_match", "two_criteria_match"],
        typical_n_min=10,
        validation_status="validated",
        validation_notes=[
            "The matrix equals DOS2 0.5.2 fine, and the optimal match on it has the "
            "total distance of optmatch::pairmatch "
            "(tests/reference_parity/test_fine_balance_parity.py).",
        ],
    ),
    FunctionSpec(
        name="declare_design",
        category="experimental",
        description=(
            "Declare a research design as model, inquiry, data strategy (sampling, "
            "assignment, measurement) and estimator, so that it can be simulated "
            "with sp.diagnose_design (R DeclareDesign). Takes Python functions: "
            "call it from Python, not over a JSON interface."
        ),
        params=[
            _need(
                "model",
                "callable",
                "Function of rng and the parameters that returns the population as a "
                "DataFrame, usually with potential outcomes",
            ),
            _need(
                "inquiry",
                "str | float | callable | dict",
                "Quantity of interest: an expression such as 'Y1 - Y0' (its mean), a "
                "number, a function, or several by name",
            ),
            _need(
                "estimator",
                "str | callable | dict",
                "A formula (OLS with HC2 errors), a function of the data that "
                "returns a result, number or dict, or several by name",
            ),
            _opt(
                "sampling",
                "callable | dict",
                None,
                "Function of (data, rng), or options of sp.random_sample",
            ),
            _opt(
                "assignment",
                "callable | dict",
                None,
                "Function of (data, rng), or options of sp.randomize",
            ),
            _opt(
                "measurement",
                "callable | dict",
                None,
                "Function of (data, rng), or {'Y': ('Y0', 'Y1')} to reveal the "
                "outcome of the assigned arm",
            ),
            _opt(
                "inquiry_stage",
                "str",
                "population",
                "Data on which the inquiry is computed",
                ["population", "sample", "assigned", "measured"],
            ),
            _opt(
                "targets",
                "dict",
                None,
                "Inquiry of each estimator; default all pairs",
            ),
            _opt(
                "term",
                "str | dict",
                None,
                "Coefficient to read; default the first that is not the intercept",
            ),
            _opt("label", "str", "design", "Name of the design"),
        ],
        returns="ResearchDesign",
        example=(
            'sp.declare_design(model, "Y1 - Y0", "Y ~ Z", '
            'assignment={"prob": [0.5, 0.5]}, measurement={"Y": ("Y0", "Y1")}, '
            "n=100, tau=0.5)"
        ),
        tags=["design", "simulation", "power", "experiment", "declaredesign"],
        reference="blair2019declaring",
        assumptions=["The model describes the population the study will meet"],
        pre_conditions=["Every step is a function of data, rng and the parameters"],
        failure_modes=[
            _fail(
                "A step asks for an argument the design does not have",
                "MethodIncompatibility",
                "Declare it as a keyword of sp.declare_design, or give it a default.",
            ),
            _fail(
                "The estimator returns something without an estimate",
                "MethodIncompatibility",
                "Return a number, a dict with 'estimate', or a StatsPAI result.",
            ),
        ],
        alternatives=["power", "optimal_design"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            "Simulated designs reproduce exact noncentral-t power "
            "(tests/test_declare_design.py).",
            "The same design agrees with DeclareDesign 2.0.0 "
            "(tests/reference_parity/test_design_diagnosis_parity.py).",
        ],
    ),
    FunctionSpec(
        name="redesign",
        category="experimental",
        description=(
            "Versions of a declared design with other parameter values, crossed or "
            "paired, for sp.diagnose_design (R DeclareDesign::redesign)."
        ),
        params=[
            _need("design", "ResearchDesign", "Result of sp.declare_design"),
            _opt("expand", "bool", True, "Cross the values; False pairs them up"),
        ],
        returns="list[ResearchDesign]",
        example="sp.redesign(design, n=[50, 100, 200], tau=[0.2, 0.5])",
        tags=["design", "simulation", "power", "declaredesign"],
        reference="blair2019declaring",
        assumptions=["Only the named parameters change between the versions"],
        pre_conditions=["The parameters were declared in sp.declare_design"],
        failure_modes=[
            _fail(
                "The design has no such parameter",
                "MethodIncompatibility",
                "Declare it as a keyword of sp.declare_design.",
            ),
            _fail(
                "expand=False with lists of different lengths",
                "MethodIncompatibility",
                "Give equally many values, or cross them with expand=True.",
            ),
        ],
        alternatives=["declare_design", "diagnose_design"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            "Grids, pairing and common random numbers are checked against their "
            "definition (tests/test_declare_design.py).",
        ],
    ),
    FunctionSpec(
        name="diagnose_design",
        category="experimental",
        description=(
            "Simulate a declared design and report bias, RMSE, power, coverage, "
            "mean standard error and the rate of wrong signs, each with its Monte "
            "Carlo standard error (R DeclareDesign::diagnose_design). Also takes a "
            "frame of simulations made elsewhere."
        ),
        params=[
            _need(
                "design",
                "ResearchDesign | list | DataFrame",
                "One design, several, or simulations with the columns estimate and "
                "estimand",
            ),
            _opt("sims", "int", 500, "Simulations per design"),
            _opt("alpha", "float", 0.05, "Significance level of power"),
            _opt(
                "diagnosands",
                "dict",
                None,
                "Further diagnosands: functions of the simulations, by name",
            ),
            _opt(
                "on_error",
                "str",
                "raise",
                "What to do when an estimator fails in a simulation",
                ["raise", "skip"],
            ),
            _opt("seed", "int", None, "Random seed"),
        ],
        returns="DesignDiagnosis",
        example="sp.diagnose_design(sp.redesign(design, n=[50, 100]), sims=500)",
        tags=["design", "simulation", "power", "coverage", "declaredesign"],
        reference="blair2019declaring",
        assumptions=["The declared model describes the population"],
        pre_conditions=["design.run(seed=1) works"],
        failure_modes=[
            _fail(
                "The design fails in every simulation",
                "DataInsufficient",
                "Run design.run(seed=1) and fix the step that fails.",
            ),
            _fail(
                "power or coverage is missing",
                "",
                "The estimator returned no p-value or interval; return them in its "
                "dict.",
            ),
        ],
        alternatives=["power", "optimal_design"],
        typical_n_min=1,
        cost_profile=(
            "sims times one fit: 500 simulations of a formula estimator take about "
            "5 seconds."
        ),
        validation_status="validated",
        validation_notes=[
            "Diagnosands of the same simulations equal DeclareDesign 2.0.0 "
            "(tests/reference_parity/test_design_diagnosis_parity.py).",
            "Power, coverage and spread of a t test equal their exact values, and "
            "the Monte Carlo errors are calibrated (tests/test_declare_design.py).",
        ],
    ),
]

EVIDENCE = {
    "tebalance": [_PARITY + "test_te_balance_parity.py", "tests/test_te_balance.py"],
    "matched_set_balance": [_PARITY + "test_te_balance_parity.py"],
    "gpscore": [
        _PARITY + "test_gps_hirano_imbens_parity.py",
        "tests/test_gps_hirano_imbens.py",
    ],
    "rosenbaum_mstat": [
        _PARITY + "test_rosenbaum_mstat_parity.py",
        "tests/test_rosenbaum_mstat.py",
    ],
    "crosscut_test": [
        _PARITY + "test_coherent_crosscut_parity.py",
        "tests/test_coherent_crosscut.py",
    ],
    "coherent_signed_rank": [
        _PARITY + "test_coherent_crosscut_parity.py",
        "tests/test_coherent_crosscut.py",
    ],
    "planned_scheffe": [
        _PARITY + "test_coherent_crosscut_parity.py",
        "tests/test_coherent_crosscut.py",
    ],
    "informed_sensitivity": [
        _PARITY + "test_informed_sensitivity_parity.py",
        "tests/test_informed_sensitivity.py",
    ],
    "fine_balance_distance": [
        _PARITY + "test_fine_balance_parity.py",
        "tests/test_fine_balance.py",
    ],
    "declare_design": [
        _PARITY + "test_design_diagnosis_parity.py",
        "tests/test_declare_design.py",
    ],
    "redesign": ["tests/test_declare_design.py"],
    "diagnose_design": [
        _PARITY + "test_design_diagnosis_parity.py",
        "tests/test_declare_design.py",
    ],
}
