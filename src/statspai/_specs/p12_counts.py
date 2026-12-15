"""Specs of the count, random-coefficient and price-change models."""

from __future__ import annotations

from ..registry import FailureMode, FunctionSpec, ParamSpec
from .p12 import DATA, ORDERED, PARITY, Y, bad_input, opt, too_short

TRUTH = "tests/test_count_and_random_coefficient_ts.py"

COUNTS = ParamSpec(
    "y",
    "array | Series | str",
    True,
    None,
    "Counts in time order, or a column name together with data=",
)
EXOG = opt(
    "exog",
    "list[str] | array | DataFrame",
    None,
    "Regressors without the constant: columns of data or a matrix",
)
VCE = opt(
    "vce",
    "str",
    "oim",
    "Observed information, outer product of the scores, or the sandwich",
    ["oim", "opg", "robust"],
)
RANDOM_COV = opt(
    "covariance",
    "str",
    "full",
    "Covariance of the random coefficients: free, or uncorrelated",
    ["full", "diagonal"],
)
NOT_COUNTS = FailureMode(
    symptom="y must hold counts",
    exception="MethodIncompatibility",
    remedy="Pass the raw counts; put exposure in offset= or trials=.",
)

SPECS = [
    FunctionSpec(
        name="rcar",
        category="timeseries",
        description=(
            "Random-coefficient autoregression by conditional normal likelihood: "
            "the lag coefficients vary around their mean independently from "
            "period to period, so the variance is a quadratic form in the lagged "
            "values. LR test of constant coefficients and filtered coefficients."
        ),
        params=[
            Y,
            opt("lags", "int | list[int]", 1, "Lags, as an order or a list"),
            DATA,
            opt(
                "random_lags",
                "int | list[int]",
                None,
                "Lags whose coefficient is random; default all",
            ),
            opt("constant", "bool", True, "Include a constant"),
            RANDOM_COV,
            VCE,
        ],
        returns="RandomCoefficientResult",
        example="sp.rcar(df['y'], lags=1)",
        tags=["time_series", "nonlinear", "random_coefficient", "volatility"],
        reference="nicholls1982random",
        assumptions=[
            "Coefficients independent over time and of the errors, both normal",
            "Finite second moments: second_moment_root below one",
        ],
        pre_conditions=[ORDERED],
        failure_modes=[
            FailureMode(
                symptom="Warning that the covariance is singular",
                exception="ConvergenceWarning",
                remedy="Use fewer random lags or covariance='diagonal'.",
            ),
            too_short("Use fewer lags."),
        ],
        not_recommended_when=["The coefficients drift: use sp.tvp_var"],
        alternatives=["tvp_var", "garch", "charma"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Estimates 1e-5 and standard errors 2e-4 against Stata 18 mlexp with "
            f"the likelihood written out ({PARITY}); recovery {TRUTH}.",
        ],
    ),
    FunctionSpec(
        name="charma",
        category="timeseries",
        description=(
            "Tsay's conditional heteroscedastic ARMA volatility model: the error "
            "depends on its own lags with random coefficients, so the variance is "
            "a quadratic form in the lagged errors, cross products included."
        ),
        params=[
            Y,
            opt("ar", "int | list[int]", 0, "Autoregressive lags of the mean"),
            opt("order", "int | list[int]", 1, "Lagged errors in the variance"),
            DATA,
            opt("constant", "bool", True, "Include a constant in the mean"),
            RANDOM_COV,
            VCE,
        ],
        returns="RandomCoefficientResult",
        example="sp.charma(df['ret'], ar=0, order=2)",
        tags=["time_series", "volatility", "random_coefficient", "arch"],
        reference="tsay1987conditional",
        assumptions=["Normal errors", "Finite second moments of the errors"],
        pre_conditions=[ORDERED],
        failure_modes=[
            FailureMode(
                symptom="Warning that the covariance is singular",
                exception="ConvergenceWarning",
                remedy="Lower order or use covariance='diagonal'.",
            ),
            too_short("Lower ar and order."),
        ],
        alternatives=["garch", "rcar"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "Estimates 1e-5 and standard errors 1e-4 against Stata 18 mlexp "
            f"({PARITY}); likelihood re-implemented in {TRUTH}.",
        ],
    ),
    FunctionSpec(
        name="price_change_model",
        category="timeseries",
        description=(
            "Activity-direction-size (ADS) decomposition of transaction price "
            "changes in ticks: logits for whether and where the price moves, "
            "geometric sizes for rises and falls, all with lagged or outside "
            "regressors. Distribution of the next change and forecasts."
        ),
        params=[
            ParamSpec(
                "y",
                "array | Series | str",
                True,
                None,
                "Price changes (not prices) in time order, or a column of data",
            ),
            DATA,
            opt(
                "activity",
                "list[str]",
                ["L1.A"],
                "Regressors of P(move): L<j>.A moved, L<j>.D sign, L<j>.S size, "
                "L<j>.change, or columns of data",
            ),
            opt("direction", "list[str]", ["L1.D"], "Regressors of P(rise | move)"),
            opt("size", "list[str]", ["L1.S"], "Regressors of the size"),
            opt("size_down", "list[str]", None, "The same for falls; default size"),
            opt("tick", "float", 1.0, "Tick size in the units of y"),
            opt("vce", "str", "oim", "Information, or its sandwich", ["oim", "robust"]),
        ],
        returns="PriceChangeResult",
        example="sp.price_change_model(df['dprice'], tick=0.01)",
        tags=["time_series", "high_frequency", "discrete", "finance", "ads"],
        reference="rydberg2003dynamics",
        assumptions=[
            "Size geometric given the regressors",
            "The regressors carry all the dependence",
        ],
        pre_conditions=["Changes are whole multiples of the tick"],
        failure_modes=[
            FailureMode(
                symptom="A part has no finite maximum (perfect prediction)",
                exception="IdentificationFailure",
                remedy="Drop the regressor; with one-tick moves only, size cannot "
                "be modelled.",
            ),
            bad_input("Pass changes and the tick size.", "Not whole ticks"),
        ],
        alternatives=["multinomial_acm", "oprobit", "acd"],
        typical_n_min=500,
        validation_status="validated",
        validation_notes=[
            "Every part equals Stata 18 (logit; geometric likelihood in mlexp) "
            f"to 1e-8 and 1e-5 ({PARITY}); closed forms in {TRUTH}.",
        ],
    ),
    FunctionSpec(
        name="glarma",
        category="timeseries",
        description=(
            "Generalised linear ARMA regression for a series of counts (R "
            "glarma): Poisson, negative binomial or binomial with ARMA terms in "
            "past Pearson, score or identity residuals inside the linear "
            "predictor. LR test of serial dependence, PIT and forecasts."
        ),
        params=[
            COUNTS,
            EXOG,
            DATA,
            opt(
                "family",
                "str",
                "poisson",
                "Distribution; log link, logit for the binomial",
                ["poisson", "negbin", "binomial"],
            ),
            opt("ar", "int | list[int]", [], "Lags of phi"),
            opt("ma", "int | list[int]", [], "Lags of theta"),
            opt(
                "residuals",
                "str",
                "pearson",
                "Scaling of the errors that enter the recursion",
                ["pearson", "score", "identity"],
            ),
            opt("trials", "int | array | str", None, "Number of binomial trials"),
            opt("offset", "array | str", None, "Known part, e.g. log exposure"),
            opt("constant", "bool", True, "Include a constant"),
            VCE,
        ],
        returns="GLARMAResult",
        example="sp.glarma('cases', ['trend'], data=df, family='negbin', ma=[1, 7])",
        tags=["time_series", "count", "poisson", "negative_binomial", "observation"],
        reference="davis2003observation, dunsmuir2015glarma",
        assumptions=["The conditional distribution is right (check pit())"],
        pre_conditions=[ORDERED, "Whole-number counts"],
        failure_modes=[
            NOT_COUNTS,
            FailureMode(
                symptom="Negative binomial without overdispersion",
                exception="ConvergenceWarning",
                remedy="Use family='poisson'.",
            ),
        ],
        alternatives=["acm", "poisson", "nbreg"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Estimates and standard errors equal R glarma 1.7.1 to 1e-6 for "
            "Poisson and binomial models; for mixed negative binomial models the "
            "likelihoods are equal and the maximum here is higher "
            f"({PARITY}). Information checked by finite differences ({TRUTH}).",
        ],
    ),
    FunctionSpec(
        name="acm",
        category="timeseries",
        description=(
            "Autoregressive conditional mean model for counts (ACP, INGARCH; R "
            "NTS::ACMx): the mean follows a GARCH-like recursion in lagged counts "
            "and lagged means, with Poisson, negative binomial or double Poisson "
            "counts and regressors that multiply the mean."
        ),
        params=[
            COUNTS,
            opt("order", "tuple[int, int]", (1, 1), "Lagged counts, lagged means"),
            EXOG,
            DATA,
            opt(
                "family",
                "str",
                "poisson",
                "Conditional distribution",
                ["poisson", "negbin", "double_poisson"],
            ),
            VCE,
        ],
        returns="ACMResult",
        example="sp.acm(df['trades'], order=(1, 1), family='negbin')",
        tags=["time_series", "count", "ingarch", "autoregressive_conditional_mean"],
        reference="heinen2003modelling",
        assumptions=[
            "Non-negative coefficients, persistence below one for a finite mean",
            "The conditional distribution is right (check pit())",
        ],
        pre_conditions=[ORDERED, "Whole-number counts"],
        failure_modes=[
            NOT_COUNTS,
            FailureMode(
                symptom="A coefficient ends at zero",
                exception="ConvergenceWarning",
                remedy="Lower the order.",
            ),
        ],
        alternatives=["glarma", "poisson", "acd"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Likelihood equals R NTS 1.1.3 ACMx to 1e-9 for the three families "
            f"({PARITY}); recovery and information in {TRUTH}.",
        ],
    ),
    FunctionSpec(
        name="multinomial_acm",
        category="timeseries",
        description=(
            "Russell-Engle autoregressive conditional multinomial model for a "
            "series of states, such as the sign of price changes: the log odds "
            "depend on past surprises, their own lags and regressors."
        ),
        params=[
            ParamSpec(
                "y",
                "array | Series | str",
                True,
                None,
                "State in each period (numbers or labels), or a column of data",
            ),
            opt("order", "tuple[int, int]", (1, 1), "Lagged errors, lagged log odds"),
            EXOG,
            DATA,
            opt("base", "any", None, "Base state; default the most frequent"),
            opt(
                "memory",
                "str",
                "full",
                "Whether the log odds of one state feed into the others",
                ["full", "diagonal"],
            ),
            VCE,
        ],
        returns="MultinomialACMResult",
        example="sp.multinomial_acm(df['sign'], order=(1, 1), base=0)",
        tags=["time_series", "discrete", "multinomial", "high_frequency"],
        reference="russell2005discrete",
        assumptions=["The recursion is stable: root below one"],
        pre_conditions=["Between 2 and 12 states, no missing periods"],
        failure_modes=[
            bad_input("Group rare states first.", "Too many states"),
            too_short("Lower the order or use memory='diagonal'."),
        ],
        alternatives=["mlogit", "glarma", "price_change_model"],
        typical_n_min=300,
        validation_status="validated",
        validation_notes=[
            "With two states it is the binomial GLARMA with identity residuals, "
            f"whose likelihood equals R glarma 1.7.1 to 1e-10 ({PARITY}); without "
            f"dynamics it is the multinomial logit ({TRUTH}).",
        ],
    ),
]

EVIDENCE = {
    "rcar": [PARITY, TRUTH],
    "charma": [PARITY, TRUTH],
    "price_change_model": [PARITY, TRUTH],
    "glarma": [PARITY, TRUTH],
    "acm": [PARITY, TRUTH],
    "multinomial_acm": [PARITY, TRUTH],
}
