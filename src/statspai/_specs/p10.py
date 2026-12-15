"""Specs: linear system GMM, cointegrating regressions, least trimmed
squares, the discrete Riccati equation and finance arithmetic."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..registry import FailureMode, FunctionSpec, ParamSpec

_INCOMPATIBLE = "statspai.MethodIncompatibility"


def _fail(
    symptom: str, remedy: str, exception: str = _INCOMPATIBLE, alternative: str = ""
) -> FailureMode:
    return FailureMode(
        symptom=symptom, exception=exception, remedy=remedy, alternative=alternative
    )


_ALPHA = ParamSpec("alpha", "float", False, 0.05, "Significance level")

SPECS: List[FunctionSpec] = [
    FunctionSpec(
        name="gmm_system",
        category="regression",
        description=(
            "Linear GMM for several equations, each with its own instruments: "
            "two-step, one-step or iterated, with a weight matrix that covers "
            "the moments of all equations (robust, homoskedastic, clustered or "
            "HAC), linear constraints within and across equations and Hansen's "
            "J test. 3SLS, FIVE and SUR are the homoskedastic cases. Stata "
            "gmm (eq1: ...) (eq2: ...), instruments(eq1: ...)."
        ),
        params=[
            ParamSpec(
                "equations",
                "dict",
                True,
                description="{name: (dep, exog, endog, instruments)}; exog "
                "instrument themselves, the last two entries are optional",
            ),
            ParamSpec("data", "DataFrame", True, description="One row per unit"),
            ParamSpec(
                "instruments",
                "list",
                False,
                None,
                "Excluded instruments of the equations without their own list",
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "twostep",
                "Number of weighting steps (Stata twostep, onestep, igmm)",
                ["twostep", "onestep", "iterative"],
            ),
            ParamSpec(
                "wmatrix",
                "str",
                False,
                "robust",
                "Moment covariance that is inverted into the weight (Stata "
                "wmatrix()); 'unadjusted' with common instruments is 3SLS",
                ["robust", "unadjusted", "cluster", "hac"],
            ),
            ParamSpec(
                "first_step",
                "str",
                False,
                "2sls",
                "First-step weight: 2SLS by equation or the identity",
                ["2sls", "identity"],
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                None,
                "Moment covariance of the standard errors; default as wmatrix",
                ["robust", "unadjusted", "cluster", "hac"],
            ),
            ParamSpec(
                "constraints",
                "str | list",
                False,
                None,
                "Linear constraints, e.g. '[demand]price = [supply]price'",
            ),
            ParamSpec(
                "cluster", "str | array", False, None, "Labels for wmatrix='cluster'"
            ),
            ParamSpec(
                "kernel",
                "str",
                False,
                "bartlett",
                "Kernel of wmatrix='hac'",
                ["bartlett", "parzen", "quadratic-spectral"],
            ),
            ParamSpec("lags", "int", False, None, "HAC lags; default 4 (n/100)^(2/9)"),
            ParamSpec(
                "center", "bool", False, False, "Centre the moments (Stata center)"
            ),
            ParamSpec("constant", "bool", False, True, "Constant in every equation"),
            ParamSpec("maxiter", "int", False, 100, "Limit of method='iterative'"),
            ParamSpec("tol", "float", False, 1e-10, "Tolerance of 'iterative'"),
            _ALPHA,
        ],
        returns="GMMSystemResult",
        example=(
            "sp.gmm_system({'demand': ('qd', ['inc'], ['p'], ['cost']), "
            "'supply': ('qs', ['cost'], ['p'], ['inc'])}, data=df)"
        ),
        tags=[
            "gmm",
            "system",
            "simultaneous equations",
            "instrumental variables",
            "3sls",
            "j test",
            "stata gmm",
        ],
        reference="hayashi2000econometrics",
        assumptions=[
            "The instruments of each equation are uncorrelated with its error",
            "Rows are independent, or wmatrix='cluster' / 'hac' is used",
        ],
        pre_conditions=[
            "Every equation has at least as many excluded instruments as "
            "endogenous regressors",
            "wmatrix='hac' needs rows in time order",
        ],
        failure_modes=[
            _fail(
                "An equation has fewer excluded instruments than endogenous "
                "regressors",
                "Add instruments to that equation or treat the regressor as "
                "exogenous.",
                "statspai.IdentificationFailure",
            ),
            _fail(
                "There are fewer clusters than moments, so the weight cannot be "
                "inverted",
                "Use wmatrix='unadjusted' or 'robust' with vce='cluster'.",
                "statspai.IdentificationFailure",
                "sp.three_sls",
            ),
        ],
        alternatives=["three_sls", "sureg", "gmm", "ivreg"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_system_gmm_parity.py: 15 Stata 18 gmm "
            "fits (weights, covariances, cross-equation constraint, iterated)",
            "tests/test_system_gmm.py: equality with sp.three_sls, 2SLS when "
            "just identified",
        ],
    ),
    FunctionSpec(
        name="cointreg",
        category="timeseries",
        description=(
            "Cointegrating regression with standard errors valid for z tests: "
            "fully modified OLS (FMOLS), canonical cointegrating regression "
            "(CCR) and dynamic OLS (DOLS) with leads and lags fixed or chosen "
            "by AIC / BIC. Bartlett, Parzen or quadratic spectral kernel, "
            "Andrews or Newey-West bandwidth, VAR prewhitening. Stata cointreg "
            "(st0272), R cointReg, EViews Cointegrating Regression."
        ),
        params=[
            ParamSpec("data", "DataFrame", True, description="Series in time order"),
            ParamSpec("y", "str", True, description="Dependent variable, I(1)"),
            ParamSpec("x", "str | list", True, description="I(1) regressors"),
            ParamSpec(
                "method", "str", False, "fmols", "Estimator", ["fmols", "ccr", "dols"]
            ),
            ParamSpec(
                "trend",
                "str",
                False,
                "c",
                "Deterministic terms of the equation: none, constant, linear, "
                "quadratic trend",
                ["n", "c", "ct", "ctt"],
            ),
            ParamSpec(
                "x_trend",
                "str",
                False,
                None,
                "Deterministic terms of the regressors (fmols, ccr); default "
                "as trend",
                ["n", "c", "ct", "ctt"],
            ),
            ParamSpec(
                "kernel",
                "str",
                False,
                "bartlett",
                "Kernel of the long-run covariance",
                ["bartlett", "parzen", "qs", "none"],
            ),
            ParamSpec(
                "bandwidth",
                "float | str",
                False,
                "nwfixed",
                "Kernel scale (Newey-West lags + 1) or the rule 'nwfixed', "
                "'rule', 'andrews' or 'newey-west'",
            ),
            ParamSpec("prewhite", "int", False, 0, "Order of the prewhitening VAR"),
            ParamSpec(
                "leads",
                "int | str",
                False,
                1,
                "Leads of dx for dols, or 'aic' / 'bic' to select leads and lags",
            ),
            ParamSpec("lags", "int", False, None, "Lags of dx; default as leads"),
            ParamSpec("max_order", "int", False, None, "Largest order tried"),
            ParamSpec(
                "vce",
                "str",
                False,
                "rescaled",
                "Standard errors of dols",
                ["rescaled", "hac", "ols"],
            ),
            ParamSpec(
                "df_adjust",
                "bool",
                False,
                None,
                "Multiply the variance by T / (T - K); default True for dols only",
            ),
            ParamSpec(
                "first_step_sample",
                "str",
                False,
                "common",
                "Rows of the first-step OLS: T - 1 (Stata) or all T (R)",
                ["common", "all"],
            ),
            ParamSpec("time", "str", False, None, "Column to sort by"),
            _ALPHA,
        ],
        returns="CointRegResult",
        example='sp.cointreg(df, "consumption", ["income"], method="fmols")',
        tags=[
            "cointegration",
            "fmols",
            "dols",
            "ccr",
            "long-run",
            "unit root",
            "cointreg",
        ],
        reference=(
            "phillips1990statistical; park1992canonical; stock1993simple; "
            "saikkonen1991asymptotically; wang2012long"
        ),
        assumptions=[
            "y and x are integrated of order one and cointegrated",
            "The regressors are not cointegrated among themselves",
        ],
        pre_conditions=["One time series in order, without gaps"],
        failure_modes=[
            _fail(
                "The prewhitening VAR is not stationary",
                "Use prewhite=0, or check that the regressors are I(1) and not "
                "I(2).",
            ),
            _fail(
                "Too few rows for the leads and lags of dols",
                "Lower leads= / lags= / max_order=, or use method='fmols'.",
                "statspai.DataInsufficient",
            ),
        ],
        not_recommended_when=[
            "The residuals have a unit root: test with sp.engle_granger first",
        ],
        alternatives=["ardl", "johansen", "engle_granger", "phillips_ouliaris"],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_cointreg_parity.py: 11 Stata st0272 "
            "fits (single-precision limit 2e-7), Stata newey, R cointReg "
            "(DOLS; standard errors of FMOLS)",
            "tests/test_cointreg.py: bias removed on a known cointegrating "
            "vector, prewhitened covariances against the fitted VAR",
        ],
    ),
    FunctionSpec(
        name="ltsreg",
        category="regression",
        description=(
            "Least trimmed squares regression (FAST-LTS): minimises the sum of "
            "the h smallest squared residuals, flags outliers, bad leverage "
            "points included, and refits by least squares without them. Small "
            "samples are searched exhaustively. R robustbase::ltsReg, "
            "MASS::lqs(method = 'lts')."
        ),
        params=[
            ParamSpec("formula", "str", True, description="e.g. 'y ~ x1 + x2'"),
            ParamSpec("data", "DataFrame", True, description="One row per unit"),
            ParamSpec(
                "coverage",
                "float",
                False,
                0.5,
                "Share of the observations fitted, 0.5 (most resistant) to 1",
            ),
            ParamSpec(
                "h", "int", False, None, "Number of residuals kept, instead of coverage"
            ),
            ParamSpec(
                "reweight",
                "bool",
                False,
                True,
                "Report least squares on the observations not flagged; False: "
                "raw LTS without standard errors",
            ),
            ParamSpec(
                "small_sample",
                "bool",
                False,
                True,
                "Correct the residual scales for small-sample bias",
            ),
            ParamSpec("n_resample", "int", False, 500, "Random elemental starts"),
            ParamSpec("n_keep", "int", False, 10, "Candidates iterated to the end"),
            ParamSpec("seed", "int", False, 0, "Seed"),
            _ALPHA,
        ],
        returns="EconometricResults",
        example='sp.ltsreg("y ~ x1 + x2", data=df)',
        tags=[
            "robust",
            "outliers",
            "leverage",
            "lts",
            "least trimmed squares",
            "breakdown point",
            "ltsreg",
            "lqs",
        ],
        reference="rousseeuw1984least; rousseeuw2006computing; pison2002small",
        assumptions=[
            "More than half of the observations follow the linear model",
            "Their errors are symmetric with a common variance",
        ],
        pre_conditions=["More than twice as many rows as coefficients"],
        failure_modes=[
            _fail(
                "h or more observations lie exactly on one plane, so the scale "
                "is zero",
                "Look at that subset; a discrete outcome or copied rows cause it.",
                "statspai.DataInsufficient",
            ),
            _fail(
                "The observations kept do not identify every coefficient",
                "Drop dummies that are 1 for outliers only, or raise coverage=.",
                "statspai.IdentificationFailure",
                "sp.robreg",
            ),
        ],
        not_recommended_when=[
            "The aim is inference: sp.robreg (MM) has standard errors that allow "
            "for the weighting",
        ],
        alternatives=["robreg", "rreg", "qreg"],
        typical_n_min=20,
        validation_status="validated",
        validation_notes=[
            "tests/reference_parity/test_robust_fluctuation_parity.py: "
            "coefficients, scales and weights of robustbase::ltsReg without "
            "small-sample factors; objective never above ltsReg or lqs",
            "tests/test_ltsreg.py: enumeration by hand, equivariance, scale "
            "factor on normal samples",
        ],
    ),
    FunctionSpec(
        name="dare",
        category="timeseries",
        description=(
            "Stabilising solution of the discrete algebraic Riccati equation, "
            "with the gain, the closed-loop matrix and its eigenvalues: the "
            "linear-quadratic regulator and the steady state of the Kalman "
            "filter. MATLAB idare / dare, QuantEcon solve_discrete_riccati."
        ),
        params=[
            ParamSpec("A", "matrix", True, description="State transition, n x n"),
            ParamSpec("B", "matrix", True, description="Control loading, n x k"),
            ParamSpec("Q", "matrix", True, description="State weight, symmetric"),
            ParamSpec("R", "matrix", True, description="Control weight, symmetric"),
            ParamSpec("S", "matrix", False, None, "Cross weight, n x k"),
        ],
        returns="RiccatiResult",
        example="sp.dare(A=1.0, B=1.0, Q=1.0, R=1.0)",
        tags=["riccati", "dare", "control", "lqr", "kalman", "state space"],
        reference="arnold1984generalized",
        assumptions=["The matrices do not change over time"],
        pre_conditions=["(A, B) is stabilisable and (A, Q) detectable"],
        failure_modes=[
            _fail(
                "An unstable direction of A is not reached by B",
                "Check B, and that A and B are not transposed.",
                "statspai.ConvergenceFailure",
            ),
            _fail("The shapes of A and B do not fit", "A is n x n and B is n x k."),
        ],
        alternatives=["kalman_steady_state", "kalman_filter"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            "tests/test_riccati.py: scalar closed form, limit of the "
            "finite-horizon recursion",
        ],
    ),
    FunctionSpec(
        name="kalman_steady_state",
        category="timeseries",
        description=(
            "Steady state of the Kalman filter with constant matrices: limits "
            "of the predicted and filtered covariances, the innovations "
            "covariance, the Kalman gain and the half-life of old data, from "
            "the discrete Riccati equation. QuantEcon "
            "Kalman.stationary_values."
        ),
        params=[
            ParamSpec("F", "matrix", True, description="State transition"),
            ParamSpec("G", "matrix", True, description="Loading of the observables"),
            ParamSpec("Q", "matrix", True, description="State noise covariance"),
            ParamSpec("R", "matrix", True, description="Observation noise covariance"),
        ],
        returns="KalmanSteadyState",
        example="sp.kalman_steady_state(F=1.0, G=1.0, Q=0.25, R=1.0)",
        tags=["kalman", "state space", "riccati", "steady state", "gain"],
        reference="arnold1984generalized",
        assumptions=["The system matrices do not change over time"],
        pre_conditions=["Every non-stationary state is observed and has noise"],
        failure_modes=[
            _fail(
                "A state with a unit or explosive root that the observables do "
                "not reveal",
                "Drop that state or add an observable that loads on it.",
                "statspai.ConvergenceFailure",
            ),
            _fail(
                "Q or R is not symmetric or has the wrong size",
                "Q has the size of F, R one row per observable.",
            ),
        ],
        alternatives=["dare", "kalman_filter", "statespace"],
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            "tests/test_riccati.py: closed form of the local level model, limit "
            "of sp.kalman_filter",
        ],
    ),
]


_WHEN = ParamSpec(
    "when",
    "str",
    False,
    "end",
    "Payments at the end or the beginning",
    ["end", "begin"],
)
_NUMBERS = {
    "rate": "Interest rate per period (0.05 is five per cent)",
    "nper": "Number of periods",
    "pmt": "Payment each period, negative when paid out",
    "pv": "Present value, positive when received now",
    "fv": "Future value, the balance at the end",
    "per": "Period asked for, counted from 1",
    "finance_rate": "Rate paid on the outlays",
    "reinvest_rate": "Rate earned on the receipts",
}
_FLOWS = ParamSpec("values", "list", True, description="Cash flows, outlays negative")
_DATES = ParamSpec("dates", "list", True, description="One date per cash flow")
_GUESS = ParamSpec(
    "guess", "float", False, 0.0, "With several rates, return the one nearest to it"
)
_ALL = ParamSpec("all_roots", "bool", False, False, "Return every rate as an array")


def _number(name: str, optional: bool = False) -> ParamSpec:
    if optional:
        return ParamSpec(name, "float", False, 0.0, _NUMBERS[name])
    return ParamSpec(name, "float", True, description=_NUMBERS[name])


def _finance(
    name: str,
    description: str,
    params: List[ParamSpec],
    example: str,
    alternatives: List[str],
    failure: Optional[FailureMode] = None,
    tags: Any = (),
) -> FunctionSpec:
    second = failure or _fail(
        "when= is neither 'end' nor 'begin'", "Use one of the two, or 0 / 1."
    )
    return FunctionSpec(
        name=name,
        category="utils",
        description=description,
        params=params,
        returns="float | numpy.ndarray",
        example=example,
        tags=["finance", "time value of money", *tags],
        assumptions=["The interest rate is constant over the periods"],
        pre_conditions=["Signs: money received is positive, money paid negative"],
        failure_modes=[
            _fail(
                "The result has the wrong sign",
                "Enter outlays with a minus sign: a loan received is positive "
                "and its payments negative.",
                "",
            ),
            second,
        ],
        alternatives=alternatives,
        typical_n_min=1,
        validation_status="validated",
        validation_notes=[
            (
                "tests/test_time_value.py: the examples of Excel's XNPV and XIRR "
                "help pages"
                if name.startswith("x")
                else "tests/reference_parity/test_time_value_parity.py: "
                "numpy-financial 1.0.0 on 40 cash-flow sets and 30 annuities"
            ),
            "tests/test_time_value.py: identities and several rates",
        ],
    )


_NO_RATE = _fail(
    "No rate sets the net present value to zero, so the result is NaN",
    "The flows need at least one change of sign; compare projects by npv " "instead.",
    "",
    "sp.mirr",
)
_BAD_DATES = _fail(
    "dates= and values= differ in length, or a date cannot be read",
    "Give one date per cash flow.",
)
_RATE_GUESS = ParamSpec("guess", "float", False, None, "Choose the rate nearest to it")

SPECS += [
    _finance(
        "npv",
        "Net present value of equally spaced cash flows, the first at time 0. "
        "numpy-financial npv; Excel NPV discounts the first flow too.",
        [_number("rate"), _FLOWS],
        "sp.npv(0.08, [-100, 60, 60])",
        ["irr", "xnpv", "pv"],
        _fail("A cash flow is missing", "Replace it by 0 or drop the project."),
        ["npv", "discounting", "project evaluation"],
    ),
    _finance(
        "irr",
        "Internal rate of return: the rate at which the net present value is "
        "zero. Finds every such rate, warns when there are several and returns "
        "the one nearest to guess=. numpy-financial irr, Excel IRR.",
        [_FLOWS, _GUESS, _ALL],
        "sp.irr([-100, 60, 60])",
        ["mirr", "npv", "xirr"],
        _NO_RATE,
        ["irr", "internal rate of return"],
    ),
    _finance(
        "mirr",
        "Modified internal rate of return with separate finance and "
        "reinvestment rates; always unique. numpy-financial mirr, Excel MIRR.",
        [_FLOWS, _number("finance_rate"), _number("reinvest_rate")],
        "sp.mirr([-100, 60, 60], 0.08, 0.05)",
        ["irr", "npv"],
        _fail(
            "All flows have the same sign, so the result is NaN",
            "The flows need an outlay and a receipt.",
            "",
        ),
        ["mirr"],
    ),
    _finance(
        "xnpv",
        "Net present value of dated cash flows at an annual rate, years of 365 "
        "days. Excel XNPV.",
        [_number("rate"), _FLOWS, _DATES],
        "sp.xnpv(0.08, [-100, 110], ['2024-01-01', '2024-12-31'])",
        ["xirr", "npv"],
        _BAD_DATES,
        ["xnpv"],
    ),
    _finance(
        "xirr",
        "Annual internal rate of return of dated cash flows. Excel XIRR.",
        [_FLOWS, _DATES, _GUESS, _ALL],
        "sp.xirr([-100, 110], ['2024-01-01', '2024-12-31'])",
        ["irr", "xnpv"],
        _BAD_DATES,
        ["xirr"],
    ),
    _finance(
        "pv",
        "Present value of an annuity and a final amount. numpy-financial pv, "
        "Excel PV.",
        [_number("rate"), _number("nper"), _number("pmt"), _number("fv", True), _WHEN],
        "sp.pv(0.004, 360, -5.0)",
        ["fv", "pmt", "npv"],
        tags=["annuity", "present value"],
    ),
    _finance(
        "fv",
        "Future value of a present amount and an annuity. numpy-financial fv, "
        "Excel FV.",
        [_number("rate"), _number("nper"), _number("pmt"), _number("pv"), _WHEN],
        "sp.fv(0.004, 120, -100.0, 0.0)",
        ["pv", "pmt"],
        tags=["annuity", "savings"],
    ),
    _finance(
        "pmt",
        "Constant payment that pays off a loan or reaches a balance. "
        "numpy-financial pmt, Excel PMT.",
        [_number("rate"), _number("nper"), _number("pv"), _number("fv", True), _WHEN],
        "sp.pmt(0.004, 360, 200000)",
        ["ipmt", "ppmt", "pv"],
        tags=["loan", "mortgage", "annuity"],
    ),
    _finance(
        "nper",
        "Number of periods until a loan is paid off or a balance reached. "
        "numpy-financial nper, Excel NPER.",
        [_number("rate"), _number("pmt"), _number("pv"), _number("fv", True), _WHEN],
        "sp.nper(0.004, -1000, 150000)",
        ["pmt", "pv"],
        _fail(
            "The payment does not cover the interest, so the result is NaN",
            "Raise the payment.",
            "",
        ),
        ["loan"],
    ),
    _finance(
        "interest_rate",
        "Interest rate per period of an annuity. numpy-financial rate, Excel "
        "RATE (the name rate belongs to the causal-forest metric here).",
        [
            _number("nper"),
            _number("pmt"),
            _number("pv"),
            _number("fv", True),
            _WHEN,
            _RATE_GUESS,
        ],
        "sp.interest_rate(360, -954.83, 200000)",
        ["irr", "pmt"],
        _NO_RATE,
        ["loan", "yield"],
    ),
    _finance(
        "ipmt",
        "Interest part of one payment of a loan. numpy-financial ipmt, Excel " "IPMT.",
        [
            _number("rate"),
            _number("per"),
            _number("nper"),
            _number("pv"),
            _number("fv", True),
            _WHEN,
        ],
        "sp.ipmt(0.004, 1, 360, 200000)",
        ["ppmt", "pmt"],
        tags=["loan", "amortization"],
    ),
    _finance(
        "ppmt",
        "Principal part of one payment of a loan. numpy-financial ppmt, Excel " "PPMT.",
        [
            _number("rate"),
            _number("per"),
            _number("nper"),
            _number("pv"),
            _number("fv", True),
            _WHEN,
        ],
        "sp.ppmt(0.004, 1, 360, 200000)",
        ["ipmt", "pmt"],
        tags=["loan", "amortization"],
    ),
]

_PARITY = "tests/reference_parity/"
_FINANCE = [_PARITY + "test_time_value_parity.py", "tests/test_time_value.py"]

EVIDENCE: Dict[str, List[str]] = {
    "gmm_system": [_PARITY + "test_system_gmm_parity.py", "tests/test_system_gmm.py"],
    "cointreg": [_PARITY + "test_cointreg_parity.py", "tests/test_cointreg.py"],
    "ltsreg": [
        _PARITY + "test_robust_fluctuation_parity.py",
        "tests/test_ltsreg.py",
    ],
    "dare": ["tests/test_riccati.py"],
    "kalman_steady_state": ["tests/test_riccati.py"],
    **{
        spec.name: _FINANCE[1:] if spec.name.startswith("x") else _FINANCE
        for spec in SPECS
        if spec.category == "utils"
    },
    # mirr has no identity test in tests/test_time_value.py.
    "mirr": _FINANCE[:1],
}
