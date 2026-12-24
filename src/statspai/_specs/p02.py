"""Specs of the model-interpretation tools ``listcoef``, ``mchange`` and
``countfit`` (Long and Freese's SPost for Stata)."""

from __future__ import annotations

from ..registry import FailureMode, FunctionSpec, ParamSpec

_PARITY = "tests/reference_parity/test_spost_parity.py"

EVIDENCE = {
    "listcoef": ["tests/test_listcoef.py", _PARITY],
    "mchange": ["tests/test_mchange.py", _PARITY],
    "countfit": ["tests/test_countfit.py", _PARITY],
}

_RESULT = ParamSpec("result", "fitted result", True, description="A StatsPAI fit")
_DATA = ParamSpec(
    "data",
    "DataFrame",
    False,
    None,
    "Estimation data; needed only when the DataFrame the model was fitted on "
    "is no longer in memory",
)

SPECS = [
    FunctionSpec(
        name="listcoef",
        category="postestimation",
        description=(
            "Coefficients of a regression in the forms used to interpret "
            "them: odds ratios / factor changes exp(b) and exp(b*sd), percent "
            "changes, and coefficients standardized by x, y or the latent y*. "
            "After linear, binary, ordinal, multinomial (every pair of "
            "outcomes), conditional logit, tobit and count regressions, "
            "two-part ones included. Stata SPost listcoef."
        ),
        params=[
            _RESULT,
            ParamSpec(
                "kind",
                "str",
                False,
                None,
                "Form of the coefficients: 'factor' exp(b), 'percent' "
                "100*(exp(b)-1), 'std' standardized. Default: 'factor' where "
                "exp(b) is a multiplicative effect, else 'std'",
                ["factor", "percent", "std"],
            ),
            ParamSpec(
                "pairs",
                "str",
                False,
                "all",
                "After mlogit, comparisons of outcomes to list: all ordered "
                "pairs, the first category later ('gt') or earlier ('lt'), or "
                "neighbours ('adjacent')",
                ["all", "gt", "lt", "adjacent"],
            ),
            ParamSpec(
                "reverse",
                "bool",
                False,
                False,
                "Factor / percent change of the opposite comparison, exp(-b)",
            ),
            _DATA,
        ],
        returns="ListCoefResult",
        example='sp.listcoef(sp.logit("y ~ x + w", data=df), kind="percent")',
        tags=[
            "odds ratio",
            "factor change",
            "percent change",
            "standardized coefficients",
            "incidence rate ratio",
            "interpretation",
            "postestimation",
            "spost",
        ],
        reference="long2014regression",
        assumptions=[
            "The fitted model is right: these are transformations of its "
            "coefficients",
            "exp(b) is a change in odds (logit family), hazard (cloglog) or "
            "expected count, not in a probability",
        ],
        pre_conditions=[
            "A fit whose data are in memory or passed as data=",
        ],
        failure_modes=[
            FailureMode(
                symptom="kind='factor' after a linear, probit or tobit model",
                exception="MethodIncompatibility",
                remedy="exp(b) has no meaning there; use kind='std', or "
                "sp.mchange for changes in the prediction.",
                alternative="sp.mchange",
            ),
            FailureMode(
                symptom="kind='std' after a count, multinomial or conditional "
                "logit model",
                exception="MethodIncompatibility",
                remedy="There is no single outcome scale to divide by; "
                "exp_b_sd_x of kind='factor' is the effect of one standard "
                "deviation of x.",
                alternative="",
            ),
            FailureMode(
                symptom="Odds ratios read as ratios of probabilities",
                exception="",
                remedy="They differ unless the outcome is rare; report "
                "probability changes.",
                alternative="sp.mchange",
            ),
        ],
        alternatives=["mchange", "margins", "modelsummary"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Matches SPost13 listcoef 5.0.0 in Stata 18 after logit (also "
            "weighted), probit, ologit, mlogit, nbreg, zinb and regress.",
            "Latent standard deviation after tobit and the standard "
            "deviations in the inflation equation differ from SPost on "
            "purpose; see the module docstring.",
        ],
    ),
    FunctionSpec(
        name="mchange",
        category="postestimation",
        description=(
            "Table of marginal and discrete changes in a model's prediction "
            "for every regressor: +1, +1 standard deviation, derivative, 0 to "
            "1, range or any amount, averaged over the sample or at the "
            "means, with delta-method standard errors. After binary, ordinal, "
            "multinomial, tobit, survival, linear and count regressions, "
            "two-part ones included. Stata SPost mchange."
        ),
        params=[
            _RESULT,
            ParamSpec(
                "variables",
                "str | list",
                False,
                None,
                "Regressors to report (default: all)",
            ),
            ParamSpec(
                "amount",
                "str | float | list",
                False,
                None,
                "Changes of a numeric regressor: 'one' (+1), 'sd', "
                "'marginal' (derivative), 'binary' (0 to 1), 'range', a "
                "number, a list of these, or 'all'. Default one, sd and "
                "marginal. Factors are compared level by level",
            ),
            ParamSpec(
                "at",
                "dict",
                False,
                None,
                "Regressors held at one value each, {'female': 1}",
            ),
            ParamSpec(
                "atmeans",
                "bool",
                False,
                False,
                "Evaluate at the means instead of averaging over the sample",
            ),
            ParamSpec(
                "predict",
                "str | list",
                False,
                None,
                "Prediction whose change is reported, as in sp.margins: "
                "'pr(0)' after a count model, 'mean time' after sp.survreg. A "
                "list reports several",
            ),
            ParamSpec(
                "centered",
                "bool",
                False,
                False,
                "Centre the change on the observed value instead of starting "
                "from it",
            ),
            ParamSpec(
                "trim",
                "float",
                False,
                0.0,
                "Percent trimmed from each end for amount='range'; 5 compares "
                "the 5th and 95th percentiles",
            ),
            ParamSpec("alpha", "float", False, 0.05, "1 - confidence level"),
            _DATA,
            ParamSpec(
                "df",
                "float",
                False,
                None,
                "Degrees of freedom of a t reference distribution (default: "
                "the fit's own; N minus the number of regressors gives "
                "Stata's tobit)",
            ),
        ],
        returns="MChangeResult",
        example='sp.mchange(sp.logit("y ~ x + w", data=df), amount=["one", "sd"])',
        tags=[
            "discrete change",
            "marginal effect",
            "first difference",
            "interpretation",
            "postestimation",
            "spost",
        ],
        reference="long2014regression",
        assumptions=[
            "The fitted model is right",
            "A change of one regressor with the others held fixed is "
            "meaningful; two regressors that are functions of each other "
            "belong in one formula term, I(x**2)",
        ],
        pre_conditions=[
            "A fit whose data are in memory or passed as data=",
            "at= takes one value per regressor",
        ],
        failure_modes=[
            FailureMode(
                symptom="Called after clogit, nlogit or mprobit",
                exception="MethodIncompatibility",
                remedy="The effect depends on the alternative the regressor "
                "belongs to; use sp.margins or sp.margins_at with contrast=.",
                alternative="sp.margins",
            ),
            FailureMode(
                symptom="Predictions far outside the data with '+SD' or a "
                "large amount, e.g. ages above the maximum",
                exception="",
                remedy="Every row is moved from its own value; use a smaller "
                "amount, centered=True or amount='range' with trim=.",
                alternative="",
            ),
            FailureMode(
                symptom="amount= is not one of the known words or numbers",
                exception="MethodIncompatibility",
                remedy="Use 'one', 'sd', 'marginal', 'binary', 'range', 'all' "
                "or a non-zero number.",
                alternative="",
            ),
        ],
        alternatives=["margins", "avg_comparisons", "listcoef"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Matches SPost13 mchange 4.0.0 in Stata 18 after logit, ologit, "
            "poisson and zinb: estimates, standard errors, intervals and end "
            "points, averaged, at the means and over a trimmed range.",
        ],
    ),
    FunctionSpec(
        name="countfit",
        category="postestimation",
        description=(
            "Which count regression fits best: runs sp.poisson, sp.nbreg, "
            "sp.zip_model and sp.zinb on one sample and compares them: "
            "coefficients, observed shares against average predicted "
            "probabilities of each count, AIC, BIC, tests of overdispersion, "
            "optional Vuong statistics. Stata SPost countfit."
        ),
        params=[
            ParamSpec(
                "formula", "str", False, None, "'y ~ x1 + x2'; or give y= and x="
            ),
            ParamSpec("data", "DataFrame", True, description="The data"),
            ParamSpec("y", "str", False, None, "Count outcome, without a formula"),
            ParamSpec(
                "x", "list", False, None, "Count-equation regressors, without a formula"
            ),
            ParamSpec(
                "inflate",
                "list",
                False,
                None,
                "Regressors of the zero-inflation equation (default: those of "
                "the count equation)",
            ),
            ParamSpec(
                "models",
                "list",
                False,
                None,
                "Models to fit, a list of 'poisson', 'nbreg', 'zip', 'zinb' "
                "(default: all four)",
            ),
            ParamSpec(
                "max_count",
                "int",
                False,
                9,
                "Compare observed and predicted shares of the counts 0..max_count",
            ),
            ParamSpec(
                "vuong",
                "bool",
                False,
                False,
                "Add Vuong statistics; they are not a valid test of zero " "inflation",
            ),
        ],
        returns="CountFitResult",
        example='sp.countfit("art ~ fem + phd", data=df, inflate=["phd"])',
        tags=[
            "count data",
            "poisson",
            "negative binomial",
            "overdispersion",
            "model comparison",
            "spost",
        ],
        reference="long2014regression",
        assumptions=[
            "Independent observations",
            "A common set of regressors suits all four models",
        ],
        pre_conditions=[
            "A non-negative integer outcome with some zeros",
            "Rows complete on the regressors of both equations",
        ],
        failure_modes=[
            FailureMode(
                symptom="ln_alpha of the zinb has no standard error",
                exception="ConvergenceWarning",
                remedy="The zero-inflation part absorbs all overdispersion; "
                "read the ZIP column.",
                alternative="sp.zip_model",
            ),
            FailureMode(
                symptom="Unknown or repeated name in models=",
                exception="MethodIncompatibility",
                remedy="Use distinct names among 'poisson', 'nbreg', 'zip', " "'zinb'.",
                alternative="",
            ),
            FailureMode(
                symptom="No row is complete on the outcome and the regressors",
                exception="DataInsufficient",
                remedy="Check the columns for missing values.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "Zeros come from a separate decision: fit sp.hurdle",
        ],
        alternatives=["nbreg", "zinb", "hurdle", "fitstat"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Predicted probabilities, AIC, BIC, LR and Vuong statistics match "
            "SPost13 countfit 3.2.2 in Stata 18.",
        ],
    ),
]
