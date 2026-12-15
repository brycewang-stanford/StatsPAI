"""Specs: ARIMA with transfer functions, outliers, subset search and
bootstrap. The seasonal and long-memory tools are in ``p13_seasonal.py``."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_INCOMPATIBLE = "statspai.MethodIncompatibility"
_SHORT = "statspai.DataInsufficient"
_PARITY = "tests/reference_parity/"


def _fail(
    symptom: str, remedy: str, exception: str = _INCOMPATIBLE, alternative: str = ""
) -> FailureMode:
    return FailureMode(
        symptom=symptom, exception=exception, remedy=remedy, alternative=alternative
    )


_Y = ParamSpec(
    "y", "array | Series | str", True, description="Series in time order, or a column"
)
_DATA = ParamSpec("data", "DataFrame", False, None, "Frame holding the columns")

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="arimax",
        category="timeseries",
        description=(
            "Transfer-function and intervention models: inputs with rational "
            "distributed lags w(B) B^b / d(B), pulse, step and ramp "
            "interventions, innovation outliers and plain regressors, with "
            "seasonal ARIMA noise, by exact maximum likelihood. Dynamic "
            "multiplier analysis and event effects that build up or die out. "
            "R TSA::arimax(xtransf=, transfer=, io=); Stata's arima has only "
            "immediate effects of its regressors."
        ),
        params=[
            _Y,
            ParamSpec(
                "order", "tuple", False, (1, 0, 0), "Orders (p, d, q) of the noise"
            ),
            ParamSpec("seasonal_order", "tuple", False, None, "Orders (P, D, Q, s)"),
            _DATA,
            ParamSpec(
                "exog",
                "str | list | DataFrame | Series",
                False,
                None,
                "Regressors with an immediate effect only",
            ),
            ParamSpec(
                "transfer",
                "dict | list",
                False,
                None,
                "{input: (den, num)} or (den, num, delay): orders of the "
                "denominator and numerator polynomials and the dead time; "
                "(1, 0) is w0 / (1 - d1 B)",
            ),
            ParamSpec(
                "interventions",
                "dict",
                False,
                None,
                "{name: (kind, when)} with kind 'pulse', 'step' or 'ramp'; "
                "when is an index label or a 0-based position",
            ),
            ParamSpec(
                "innovation_outliers",
                "list",
                False,
                None,
                "Periods whose innovation is shifted (TSA io=)",
            ),
            ParamSpec(
                "trend",
                "str",
                False,
                None,
                "Constant: as in sp.arima by default",
                ["c", "n"],
            ),
        ],
        returns="ARIMAXResult",
        example=(
            'sp.arimax("sales", (1, 0, 0), data=df, transfer={"ads": (1, 0)}, '
            'interventions={"law": ("step", "2001-09")})'
        ),
        tags=[
            "transfer function",
            "intervention analysis",
            "dynamic regression",
            "distributed lag",
            "arimax",
            "box-tiao",
            "event",
            "interrupted time series",
        ],
        reference="box1975intervention; cryer2008time; brockwell1991time",
        assumptions=[
            "Inputs are exogenous: no feedback from the series to them",
            "The noise is a Gaussian ARIMA process independent of the inputs",
        ],
        pre_conditions=[
            "Regular spacing and no missing value inside the sample",
            "Inputs observed over the whole sample",
        ],
        failure_modes=[
            _fail(
                "An intervention date outside the sample, an unknown input, or "
                "a malformed transfer specification",
                "Use a label of the index and (den, num) or (den, num, delay).",
            ),
            _fail(
                "Fewer observations than parameters",
                "Lower the orders or use a longer series.",
                _SHORT,
            ),
            _fail(
                "The likelihood is flat: a denominator of order 1 on an input "
                "without a lasting effect",
                "Use (0, 0) for that input; its denominator is not identified.",
                "statspai.ConvergenceWarning",
                "sp.arima",
            ),
        ],
        alternatives=["arima", "ardl", "its", "causal_impact"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_arimax_parity.py: coefficients, standard errors, "
            "innovation variance and log-likelihood of TSA::arimax 1.3.1",
            "tests/test_arimax.py: equality with sp.arima without transfers, "
            "recovery of known responses, equality with explicit filters",
        ],
    ),
    FunctionSpec(
        name="arima_outliers",
        category="timeseries",
        description=(
            "Additive and innovation outliers of a fitted ARIMA model: for "
            "each period the estimated size and the largest standardised "
            "effect of either kind, at a Bonferroni level. R TSA::detectAO and "
            "detectIO; feed the findings back through sp.arimax."
        ),
        params=[
            ParamSpec(
                "result",
                "ARIMAResult | ARIMAXResult",
                True,
                description="A fit of sp.arima or sp.arimax",
            ),
            ParamSpec("alpha", "float", False, 0.05, "Familywise level"),
            ParamSpec(
                "scale",
                "str",
                False,
                "robust",
                "Innovation s.d.: mean absolute innovation times sqrt(pi / 2), "
                "or the maximum-likelihood estimate",
                ["robust", "ml"],
            ),
            ParamSpec(
                "kind",
                "str",
                False,
                "both",
                "Additive outliers, innovation outliers or both",
                ["both", "ao", "io"],
            ),
        ],
        returns="ARIMAOutlierResult",
        example="sp.arima_outliers(sp.arima(y, order=(1, 0, 0)))",
        tags=["outlier", "detectAO", "detectIO", "additive outlier", "diagnostics"],
        reference="chang1988estimation; cryer2008time",
        assumptions=["The ARIMA orders are right apart from the outliers"],
        pre_conditions=["A converged ARIMA or ARIMAX fit"],
        failure_modes=[
            _fail(
                "The object is not an ARIMA fit",
                "Fit the series with sp.arima or sp.arimax first.",
            ),
            _fail(
                "Outliers mask each other: a large one inflates the scale",
                "Keep scale='robust', include the largest one in sp.arimax and "
                "run the search again on the new fit.",
                "",
                "sp.arimax",
            ),
        ],
        alternatives=["arimax", "arima"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_arimax_parity.py: statistics and periods of "
            "TSA::detectAO and TSA::detectIO",
            "tests/test_arimax.py: planted outliers of both kinds are found "
            "and classified",
        ],
    ),
    FunctionSpec(
        name="arma_subsets",
        category="timeseries",
        description=(
            "Best-subset search over the lags of an ARMA model (Hannan and "
            "Rissanen): a long autoregression supplies the residuals, then "
            "every subset of lags of the series and of the residuals is ranked "
            "by BIC, AIC, Cp or adjusted R2, exactly, by branch and bound. "
            "R TSA::armasubsets."
        ),
        params=[
            _Y,
            ParamSpec(
                "ar_lags", "int | list", False, 5, "Candidate lags of the series"
            ),
            ParamSpec(
                "ma_lags", "int | list", False, 5, "Candidate lags of the residuals"
            ),
            _DATA,
            ParamSpec("max_size", "int", False, 8, "Largest number of lags"),
            ParamSpec("n_best", "int", False, 1, "Subsets kept for each size"),
            ParamSpec(
                "criterion",
                "str",
                False,
                "bic",
                "Order of the table",
                ["bic", "aic", "cp", "adj_r2"],
            ),
            ParamSpec(
                "ar_order",
                "int",
                False,
                None,
                "Order of the long autoregression; by AIC when omitted",
            ),
        ],
        returns="ARMASubsetsResult",
        example="sp.arma_subsets(y, ar_lags=13, ma_lags=13)",
        tags=[
            "arma",
            "model selection",
            "subset",
            "armasubsets",
            "hannan-rissanen",
            "order selection",
        ],
        reference="hannan1982recursive; furnival1974regressions; cryer2008time",
        assumptions=["The series is stationary and invertible"],
        pre_conditions=["Difference an integrated series first"],
        failure_modes=[
            _fail(
                "Too few observations for the candidate lags",
                "Give fewer candidate lags or a longer series.",
                _SHORT,
            ),
            _fail(
                "Lags that are not positive integers, or an unknown criterion",
                "Pass a highest lag or a list of positive lags.",
            ),
        ],
        not_recommended_when=[
            "Inference after the search: the standard errors of the chosen model "
            "ignore the selection"
        ],
        alternatives=["arima", "arfima"],
        typical_n_min=80,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_arma_subsets_parity.py: subsets, residual sums of "
            "squares, BIC and coefficients of TSA::armasubsets / leaps",
            "tests/test_arma_subsets.py: the search equals full enumeration",
        ],
    ),
    FunctionSpec(
        name="arima_bootstrap",
        category="timeseries",
        description=(
            "Parametric bootstrap of a fitted ARIMA model: simulate from the "
            "estimates with normal or resampled residuals, refit, and report "
            "standard errors, bias and percentile, basic or normal intervals. "
            "R TSA::arima.boot."
        ),
        params=[
            ParamSpec("result", "ARIMAResult", True, description="A fit of sp.arima"),
            ParamSpec("n_boot", "int", False, 999, "Replications"),
            ParamSpec(
                "errors",
                "str",
                False,
                "normal",
                "Innovations: normal, or centred residuals with replacement",
                ["normal", "residual"],
            ),
            ParamSpec(
                "start",
                "str",
                False,
                "stationary",
                "Start of each series: the stationary distribution, or the "
                "first observations of the sample",
                ["stationary", "conditional"],
            ),
            ParamSpec("seed", "int", False, None, "Seed"),
        ],
        returns="ARIMABootstrapResult",
        example="sp.arima_bootstrap(sp.arima(y, order=(1, 0, 1)), 499, seed=1)",
        tags=["bootstrap", "arima", "small sample", "arima.boot", "bias"],
        reference="cryer2008time",
        assumptions=["The ARIMA orders are right and the innovations are iid"],
        pre_conditions=["A converged fit inside the stationary region"],
        failure_modes=[
            _fail(
                "The fit has regressors or is not an ARIMA fit",
                "Bootstrap a model of the series alone.",
            ),
            _fail(
                "Many replications do not converge",
                "Read n_failed; lower the orders when it is large.",
                "statspai.ConvergenceWarning",
            ),
        ],
        not_recommended_when=[
            "A root on the unit circle: the bootstrap is not consistent there"
        ],
        alternatives=["arima", "bootstrap_series"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            _PARITY + "test_arima_bootstrap_parity.py: distribution of the "
            "estimates against TSA::arima.boot and simulation in R",
            "tests/test_arima_bootstrap.py: seeds, units, differencing, the "
            "three intervals and the count of failed replications",
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "arimax": [_PARITY + "test_arimax_parity.py", "tests/test_arimax.py"],
    "arima_outliers": [_PARITY + "test_arimax_parity.py", "tests/test_arimax.py"],
    "arma_subsets": [
        _PARITY + "test_arma_subsets_parity.py",
        "tests/test_arma_subsets.py",
    ],
    "arima_bootstrap": [
        _PARITY + "test_arima_bootstrap_parity.py",
        "tests/test_arima_bootstrap.py",
    ],
}
