"""Specs: parametric survival models for interval-censored, clustered and
grouped durations."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_FORMULA = (
    "Factor terms C(g), interactions a:b and transforms I(x**2) become columns; "
    "the data may also come first"
)

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="stintreg",
        category="survival",
        description=(
            "Parametric survival regression for interval-censored durations: "
            "the event is only known to lie between two examinations. "
            "Interval-, left- and right-censored and exact times; exponential, "
            "Weibull, Gompertz, lognormal, log-logistic and generalized gamma, "
            "in the accelerated-failure-time or proportional-hazards metric, "
            "with covariates in the ancillary parameters. Stata stintreg; R "
            "survreg(Surv(type = 'interval2')), icenReg::ic_par."
        ),
        params=[
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'lower + upper ~ x1 + x2' or 'Surv(lower, upper) ~ x1'. " + _FORMULA,
            ),
            ParamSpec("data", "DataFrame", True, description="One row per subject"),
            ParamSpec(
                "lower",
                "str",
                False,
                None,
                "Last time the event had not occurred; missing or 0 means "
                "left-censored at upper",
            ),
            ParamSpec(
                "upper",
                "str",
                False,
                None,
                "First time the event had occurred; missing or infinite means "
                "right-censored at lower; equal to lower means an exact time",
            ),
            ParamSpec("x", "list", False, None, "Covariates, instead of formula"),
            ParamSpec(
                "dist",
                "str",
                False,
                "weibull",
                "Distribution of the duration",
                [
                    "weibull",
                    "exponential",
                    "gompertz",
                    "lognormal",
                    "loglogistic",
                    "ggamma",
                ],
            ),
            ParamSpec(
                "metric",
                "str",
                False,
                None,
                "'aft' (default): coefficients of log time; 'ph': log hazard "
                "ratios, for the Weibull, the exponential and the Gompertz. "
                "Stata prints 'ph' by default for these",
                ["aft", "ph"],
            ),
            ParamSpec(
                "ancillary",
                "list",
                False,
                None,
                "Covariates of log(sigma), ln_p or gamma (Stata ancillary())",
            ),
            ParamSpec(
                "ancillary2",
                "list",
                False,
                None,
                "Covariates of kappa of the generalized gamma (Stata anc2())",
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                "nonrobust",
                "Observed information, sandwich, cluster sandwich (with "
                "cluster=) or outer product of the scores",
                ["nonrobust", "robust", "cluster", "opg"],
            ),
            ParamSpec("cluster", "str", False, None, "Cluster column"),
            ParamSpec(
                "epsilon",
                "float",
                False,
                1e-6,
                "Intervals narrower than this are exact times",
            ),
            ParamSpec("alpha", "float", False, 0.05, "Significance level"),
        ],
        returns="StintregResult",
        example='sp.stintreg("last_ok + first_event ~ treat", data=df)',
        tags=[
            "survival",
            "duration",
            "interval censoring",
            "censoring",
            "weibull",
            "stintreg",
            "icenreg",
            "inspection times",
        ],
        reference="odell1992maximum; lindsey1998methods",
        assumptions=[
            "The examination times carry no information on the event time beyond "
            "the interval",
            "The duration follows the chosen distribution given the covariates",
        ],
        pre_conditions=[
            "Two numeric columns bounding the event time, lower <= upper",
            "Not every row censored on the same side",
        ],
        failure_modes=[
            FailureMode(
                symptom="Some rows have the lower bound above the upper bound",
                exception="statspai.MethodIncompatibility",
                remedy="Swap or fix the bounds of those rows.",
                alternative="",
            ),
            FailureMode(
                symptom="Every row is right-censored (or left-censored)",
                exception="statspai.DataInsufficient",
                remedy="Check which column is the lower and which the upper bound.",
                alternative="",
            ),
            FailureMode(
                symptom="kappa of the generalized gamma is not identified by "
                "wide intervals",
                exception="statspai.ConvergenceWarning",
                remedy="Use dist='weibull' or 'lognormal'.",
                alternative="sp.survreg",
            ),
        ],
        not_recommended_when=[
            "Event times are exact or right-censored only: sp.survreg is the "
            "same model",
        ],
        alternatives=["survreg", "cox", "kaplan_meier"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_stintreg_parity.py: 29 Stata 18 "
            "stintreg fits (six distributions, both metrics, robust, cluster, "
            "opg, ancillary covariates) and R survreg / flexsurv / icenReg",
            "tests/test_stintreg.py: likelihood by hand, special cases, coverage",
        ],
    ),
    FunctionSpec(
        name="mestreg",
        category="survival",
        description=(
            "Parametric survival regression with normal random effects: "
            "shared lognormal frailty, random slopes and two nested levels, by "
            "adaptive Gauss-Hermite quadrature. Exponential, Weibull, "
            "lognormal, log-logistic, gamma and Gompertz durations, delayed "
            "entry with the survivors' selection taken into account. Stata "
            "mestreg; R parfm (lognormal frailty)."
        ),
        params=[
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "'time ~ x1', 'time + event ~ x1' or 'Surv(start, time, event) "
                "~ x1'. " + _FORMULA,
            ),
            ParamSpec("data", "DataFrame", True, description="One row per spell"),
            ParamSpec("duration", "str", False, None, "Follow-up time column"),
            ParamSpec(
                "event",
                "str",
                False,
                None,
                "0/1 event indicator; every row is an event when absent",
            ),
            ParamSpec("x", "list", False, None, "Covariates, instead of formula"),
            ParamSpec(
                "group",
                "str | list",
                False,
                None,
                "Group column of the random effects, or two nested levels with "
                "the outer one first: ['region', 'hospital']",
            ),
            ParamSpec(
                "x_random",
                "list",
                False,
                None,
                "Covariates with a random slope in the (inner) group; a random "
                "intercept is always included",
            ),
            ParamSpec(
                "dist",
                "str",
                False,
                "weibull",
                "Distribution of the duration given the random effects",
                [
                    "weibull",
                    "exponential",
                    "lognormal",
                    "loglogistic",
                    "gamma",
                    "gompertz",
                ],
            ),
            ParamSpec(
                "metric",
                "str",
                False,
                None,
                "'ph' (default for the Weibull, exponential and Gompertz, as in "
                "Stata) or 'aft'",
                ["ph", "aft"],
            ),
            ParamSpec(
                "cov_type",
                "str",
                False,
                "unstructured",
                "Covariance matrix of the random effects; Stata's default is "
                "'diagonal'",
                ["unstructured", "diagonal", "identity"],
            ),
            ParamSpec("start", "str", False, None, "Entry times (delayed entry)"),
            ParamSpec(
                "truncation",
                "str",
                False,
                "marginal",
                "With start=: 'marginal' conditions each group on the survival "
                "of its late entrants; 'conditional' is for one subject split "
                "into several records",
                ["marginal", "conditional"],
            ),
            ParamSpec(
                "intmethod",
                "str",
                False,
                "mvaghermite",
                "Mean-variance or mode-curvature adaptive quadrature, or Laplace",
                ["mvaghermite", "mcaghermite", "laplace"],
            ),
            ParamSpec(
                "intpoints",
                "int",
                False,
                7,
                "Quadrature points per random effect; raise until the estimates "
                "stop moving",
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                "nonrobust",
                "Observed information, or a sandwich over the top-level groups / "
                "clusters",
                ["nonrobust", "robust", "cluster"],
            ),
            ParamSpec(
                "cluster",
                "str",
                False,
                None,
                "Cluster column; the groups must be nested in it",
            ),
            ParamSpec("maxiter", "int", False, 100, "Newton iterations"),
            ParamSpec("alpha", "float", False, 0.05, "Significance level"),
        ],
        returns="MEStregResult",
        example='sp.mestreg("time ~ age", data=df, event="died", group="hospital")',
        tags=[
            "survival",
            "duration",
            "frailty",
            "shared frailty",
            "lognormal frailty",
            "random effects",
            "random slope",
            "multilevel",
            "mestreg",
            "clustered durations",
        ],
        reference="crowther2014multilevel; liu1994note",
        assumptions=[
            "Random effects are normal and independent of the covariates",
            "Durations in a group are independent given its random effects",
        ],
        pre_conditions=[
            "Several groups, some with more than one row",
            "Positive durations and a 0/1 event indicator",
        ],
        failure_modes=[
            FailureMode(
                symptom="The variance of the random effects is estimated at zero",
                exception="statspai.ConvergenceWarning",
                remedy="Drop the random effect; the fit is the model without it.",
                alternative="sp.survreg",
            ),
            FailureMode(
                symptom="One row per group, so the variance is not identified",
                exception="statspai.DataInsufficient",
                remedy="Use an unshared frailty.",
                alternative="sp.survreg",
            ),
            FailureMode(
                symptom="Split records of one subject under the default treatment "
                "of delayed entry",
                exception="statspai.AssumptionWarning",
                remedy="Pass truncation='conditional'.",
                alternative="",
            ),
        ],
        alternatives=["survreg", "cox_frailty", "cox"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_mestreg_parity.py: 22 Stata 18 mestreg "
            "fits (five distributions, both quadratures, robust, cluster, random "
            "slopes, three levels) and R parfm with left truncation",
            "tests/test_mestreg.py: likelihood against scipy integration, "
            "recovery of a random-slope model",
        ],
    ),
    FunctionSpec(
        name="discrete_hazard",
        category="survival",
        description=(
            "Discrete-time proportional-hazards (complementary log-log) model of "
            "durations recorded in whole periods, with unobserved heterogeneity: "
            "gamma frailty (Prentice-Gloeckler-Meyer, Stata pgmhaz8) or "
            "Heckman-Singer mass points (Stata hshaz). Takes person-period rows "
            "or one row per spell; conditional and marginal hazards."
        ),
        params=[
            ParamSpec(
                "formula",
                "str",
                False,
                None,
                "Person-period rows: 'exit ~ x1 + log_t'. One row per spell: "
                "'weeks + exit ~ x1'. " + _FORMULA,
            ),
            ParamSpec(
                "data",
                "DataFrame",
                True,
                description="One row per subject and period at risk (with id= and "
                "time=), or one row per spell",
            ),
            ParamSpec(
                "event",
                "str",
                False,
                None,
                "Event indicator: 1 in the last row of a completed spell",
            ),
            ParamSpec("id", "str", False, None, "Subject column (person-period rows)"),
            ParamSpec("time", "str", False, None, "Period column (person-period rows)"),
            ParamSpec(
                "x",
                "list",
                False,
                None,
                "Covariates, instead of formula; they may vary by period",
            ),
            ParamSpec(
                "duration",
                "str",
                False,
                None,
                "Duration in whole periods (one row per spell)",
            ),
            ParamSpec(
                "frailty",
                "str",
                False,
                "gamma",
                "Distribution of the unobserved heterogeneity; for a normal one "
                "use sp.mecloglog",
                ["gamma", "mass_points", "none"],
            ),
            ParamSpec(
                "n_points",
                "int",
                False,
                2,
                "Number of mass points, 2 to 5 (hshaz nmp())",
            ),
            ParamSpec(
                "baseline",
                "str",
                False,
                None,
                "Duration dependence to add: log of the period, or one dummy per "
                "period; None leaves it to the covariates",
                ["log", "dummies"],
            ),
            ParamSpec("constant", "bool", False, True, "Include an intercept"),
            ParamSpec(
                "vce",
                "str",
                False,
                "nonrobust",
                "Observed information, or a sandwich over subjects / clusters",
                ["nonrobust", "robust", "cluster"],
            ),
            ParamSpec("cluster", "str", False, None, "Cluster column"),
            ParamSpec("alpha", "float", False, 0.05, "Significance level"),
        ],
        returns="DiscreteHazardResult",
        example='sp.discrete_hazard("weeks + exit ~ age", data=df, baseline="log")',
        tags=[
            "survival",
            "duration",
            "discrete time",
            "grouped duration",
            "cloglog",
            "frailty",
            "unobserved heterogeneity",
            "heckman-singer",
            "mass points",
            "unemployment",
            "pgmhaz8",
            "hshaz",
        ],
        reference=(
            "meyer1990unemployment; prentice1978regression; heckman1984method; "
            "jenkins1995easy"
        ),
        assumptions=[
            "The heterogeneity is constant over the spell and independent of the "
            "covariates",
            "Every subject is observed from its first period at risk",
        ],
        pre_conditions=[
            "Durations in whole periods, or one row per subject and period with "
            "the event in the last row",
        ],
        failure_modes=[
            FailureMode(
                symptom="The gamma variance is estimated at zero",
                exception="statspai.ConvergenceWarning",
                remedy="Report the model without heterogeneity (frailty='none').",
                alternative="sp.cloglog",
            ),
            FailureMode(
                symptom="Rows of a subject after its event",
                exception="statspai.MethodIncompatibility",
                remedy="Keep one spell per subject, ending at the event.",
                alternative="",
            ),
            FailureMode(
                symptom="A mass point runs to infinity: a share of the subjects "
                "never at risk",
                exception="statspai.ConvergenceWarning",
                remedy="Use fewer mass points or the gamma frailty.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "Durations are measured finely: sp.survreg or sp.cox use them as they "
            "are",
        ],
        alternatives=["cloglog", "mecloglog", "cox", "survreg"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_discrete_hazard_parity.py: SSC pgmhaz8 "
            "and hshaz on Stata's cancer data and on simulated spells",
            "tests/test_discrete_hazard.py: likelihoods by hand, recovery, "
            "marginal hazards",
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "stintreg": [
        "tests/reference_parity/test_stintreg_parity.py",
        "tests/test_stintreg.py",
    ],
    "mestreg": [
        "tests/reference_parity/test_mestreg_parity.py",
        "tests/test_mestreg.py",
    ],
    "discrete_hazard": [
        "tests/reference_parity/test_discrete_hazard_parity.py",
        "tests/test_discrete_hazard.py",
    ],
}
