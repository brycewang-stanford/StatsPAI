"""Specs of the panel round: LM tests, Keane-Runkle, EC systems, FE tobit."""

from __future__ import annotations

from typing import List

from ..registry import FailureMode, FunctionSpec, ParamSpec


def _data(*more: ParamSpec) -> List[ParamSpec]:
    first = ParamSpec(
        "data", "DataFrame", True, None, "Long panel, one row per unit and period"
    )
    return [first, *more]


_ID = ParamSpec("id", "str", True, None, "Unit identifier column")
_TIME = ParamSpec("time", "str", True, None, "Period column")
_ALPHA = ParamSpec("alpha", "float", False, 0.05, "1 - confidence level")

SPECS = [
    FunctionSpec(
        name="panel_lm_test",
        category="panel",
        description=(
            "Lagrange multiplier tests on the residuals of pooled OLS: is there "
            "a unit effect, a time effect or serial correlation? Breusch-Pagan, "
            "Honda, King-Wu, standardised LM and Gourieroux-Holly-Monfort tests "
            "for one-way and two-way error components (Stata xttest0, R "
            "plm::plmtest), the Bera-Sosa-Escudero-Yoon tests robust to the "
            "other departure and the joint test (Stata xttest1, "
            "plm::pbsytest), and Baltagi-Li (plm::pbltest)."
        ),
        params=_data(
            ParamSpec(
                "formula",
                "str",
                True,
                None,
                "Pooled regression whose errors are tested, 'y ~ x1 + x2'",
            ),
            _ID,
            _TIME,
            ParamSpec(
                "test",
                "str",
                False,
                "all",
                "One family of tests, or every one of them",
                ["all", "bp", "honda", "kw", "slm", "ghm", "alm", "baltagi_li"],
            ),
            ParamSpec(
                "effect",
                "str",
                False,
                None,
                "Keep only the tests against this alternative",
                ["individual", "time", "twoways"],
            ),
            ParamSpec(
                "convention",
                "str",
                False,
                "score",
                "Scale of the lag products in the alm rows: the likelihood "
                "score, or the one Stata xttest1 and plm::pbsytest use, which "
                "over-rejects in short panels",
                ["score", "xttest1"],
            ),
        ),
        returns="PanelLMTestResult",
        example='sp.panel_lm_test(df, "y ~ x1 + x2", id="firm", time="year")',
        tags=["panel", "specification_test", "random_effects", "xttest1", "plmtest"],
        reference="breusch1980lagrange, honda1985testing, bera2001tests",
        assumptions=[
            "The regressors are uncorrelated with the error components "
            "(otherwise a rejection can come from the mean, see sp.hausman_test)",
            "Errors are normal or the number of units is large",
        ],
        pre_conditions=[
            "At least two units with two periods",
            "(id, time) identifies a row",
        ],
        failure_modes=[
            FailureMode(
                symptom="Repeated (id, time) rows",
                exception="MethodIncompatibility",
                remedy="Aggregate or drop the duplicated rows.",
                alternative="",
            ),
            FailureMode(
                symptom="No unit with two periods, or no residual degrees of "
                "freedom",
                exception="DataInsufficient",
                remedy="Check id= and time=; use fewer regressors.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "The question is whether the effects are correlated with the "
            "regressors: use sp.hausman_test",
        ],
        alternatives=["panel", "hausman_test"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "Unit-effect statistic equals Stata 18 xttest0, the alm rows equal "
            "xttest1, and bp / honda / kw / ghm / Baltagi-Li equal plm 2.6.7 "
            "(tests/reference_parity/test_panel_lm_parity.py).",
        ],
    ),
    FunctionSpec(
        name="keane_runkle",
        category="panel",
        description=(
            "Forward-filtered two-stage least squares for panels with "
            "predetermined instruments and errors of any serial correlation "
            "(Keane and Runkle 1992; SSC xtkr for Stata). An alternative to "
            "Arellano-Bond GMM that uses few moments. Variables can carry "
            "Stata's lag and difference operators."
        ),
        params=_data(
            ParamSpec("y", "str", True, None, "Outcome, e.g. 'D.y'"),
            ParamSpec(
                "x", "str | list[str]", False, None, "Exogenous regressors, e.g. 'D.x'"
            ),
            ParamSpec(
                "endog",
                "str | list[str]",
                False,
                None,
                "Endogenous regressors, lagged outcome included ('L.D.y')",
            ),
            ParamSpec(
                "instruments",
                "str | list[str]",
                False,
                None,
                "Excluded instruments; lag lists such as 'L(1/2).x' are read",
            ),
            _ID,
            _TIME,
            ParamSpec("constant", "bool", False, True, "Include a constant"),
            ParamSpec(
                "time_demean",
                "bool",
                False,
                False,
                "Subtract period means first (xtkr, tdum)",
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                None,
                "GLS variance, or clustered on the unit",
                ["nonrobust", "robust"],
            ),
            _ALPHA,
        ),
        returns="EconometricResults",
        example=(
            'sp.keane_runkle(df, y="D.y", x="D.x", endog="L.D.y", '
            'instruments=["L2.y", "L.x"], id="firm", time="year")'
        ),
        tags=["panel", "dynamic_panel", "iv", "serial_correlation", "xtkr"],
        reference="keane1992estimation",
        assumptions=[
            "The instruments of a period are uncorrelated with the errors of "
            "that period and all later ones",
            "Every unit has the same covariance of the errors over time "
            "(not needed for consistency, nor for vce='robust')",
        ],
        pre_conditions=[
            "More units than periods",
            "At least as many excluded instruments as endogenous regressors",
        ],
        failure_modes=[
            FailureMode(
                symptom="Fewer independent instruments than coefficients",
                exception="IdentificationFailure",
                remedy="Add instruments, or lags of those there are.",
                alternative="sp.xtabond",
            ),
            FailureMode(
                symptom="No complete rows after taking lags and differences",
                exception="DataInsufficient",
                remedy="Declare the step of the panel with sp.xtset(data, id=, "
                "time=, delta=) when it is observed every second year.",
                alternative="",
            ),
        ],
        alternatives=["xtabond", "xtivreg"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            "Coefficients equal SSC xtkr on Stata 18 to 1e-9; its standard "
            "errors are these times one scalar near one "
            "(tests/reference_parity/test_keane_runkle_parity.py).",
        ],
    ),
    FunctionSpec(
        name="panel_system",
        category="panel",
        description=(
            "Systems of panel equations with error components: random-effects "
            "SUR, Baltagi's EC3SLS and the fixed-effects versions, with "
            "constraints across equations (R plm with a list of formulas; "
            "Stata has no command). Unit effects and idiosyncratic errors are "
            "correlated across equations. Balanced and unbalanced panels."
        ),
        params=[
            ParamSpec(
                "equations",
                "dict",
                True,
                None,
                "Equation name to (y, exog), (y, exog, endog) or (y, exog, "
                "endog, own instruments)",
            ),
            ParamSpec("data", "DataFrame", True, None, "Long panel"),
            _ID,
            ParamSpec(
                "time", "str", False, None, "Period column; for inst_method 'am', 'bms'"
            ),
            ParamSpec(
                "instruments",
                "str | list[str]",
                False,
                None,
                "Excluded instruments common to all equations; the exogenous "
                "regressors of every equation are added",
            ),
            ParamSpec(
                "within_instruments",
                "str | list[str] | dict",
                False,
                None,
                "Regressors or instruments correlated with the unit effects: "
                "only their within part is used; a dict sets them by equation",
            ),
            ParamSpec(
                "model",
                "str",
                False,
                "re",
                "Error components or fixed effects",
                ["re", "fe"],
            ),
            ParamSpec(
                "inst_method",
                "str",
                False,
                "baltagi",
                "Within part and unit means (EC3SLS), GLS-transformed levels "
                "(G3SLS), or the values in every period added (balanced panels)",
                ["baltagi", "bvk", "am", "bms"],
            ),
            ParamSpec(
                "random_method",
                "str",
                False,
                "swar",
                "Residuals behind the covariance matrices: within and between, "
                "pooled, or within",
                ["swar", "walhus", "amemiya"],
            ),
            ParamSpec(
                "sigma_e",
                "array",
                False,
                None,
                "Known covariance of the idiosyncratic errors across equations",
            ),
            ParamSpec(
                "sigma_u",
                "array",
                False,
                None,
                "Known covariance of the unit effects across equations",
            ),
            ParamSpec(
                "iterate",
                "bool",
                False,
                False,
                "Update the covariance matrices until the coefficients settle",
            ),
            ParamSpec("maxiter", "int", False, 100, "Iteration limit"),
            ParamSpec(
                "tol", "float", False, 1e-9, "Relative change of the coefficients"
            ),
            ParamSpec(
                "constraints",
                "list[str]",
                False,
                None,
                "Linear restrictions, '[cost]pl = [share]Intercept'",
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                "nonrobust",
                "GLS variance, or clustered on the unit",
                ["nonrobust", "robust"],
            ),
            _ALPHA,
        ],
        returns="PanelSystemResult",
        example=(
            'sp.panel_system({"demand": ("q", ["income"], ["price"]), '
            '"supply": ("price", ["cost"])}, df, id="market", time="year")'
        ),
        tags=["panel", "sur", "3sls", "system", "random_effects", "ec3sls"],
        reference="baltagi1980seemingly, baltagi1981simultaneous, avery1977error",
        assumptions=[
            "Unit effects are uncorrelated with the regressors and instruments "
            "not listed in within_instruments (model='re')",
            "Common instruments are exogenous in every equation",
            "Errors are homoskedastic and serially uncorrelated apart from the "
            "unit effect (not needed for vce='robust')",
        ],
        pre_conditions=[
            "Every variable of the system is observed in a row that enters",
            "More units than between instruments",
        ],
        failure_modes=[
            FailureMode(
                symptom="The between (or within) regression of an equation is not "
                "identified",
                exception="MethodIncompatibility",
                remedy="Set random_method='amemiya' or 'walhus', or add "
                "instruments.",
                alternative="",
            ),
            FailureMode(
                symptom="The covariance across equations is singular, as with "
                "shares that add up to one",
                exception="NumericalInstability",
                remedy="Drop one of the share equations.",
                alternative="",
            ),
        ],
        not_recommended_when=[
            "Only one equation matters: sp.panel or sp.xtivreg does not carry "
            "the misspecification of the others over to it",
        ],
        alternatives=["sureg", "three_sls", "xtivreg", "panel"],
        typical_n_min=50,
        validation_status="validated",
        validation_notes=[
            "Coefficients equal plm 2.6.7 to 1e-8 at plm's covariance matrices, "
            "for SUR, EC3SLS, restricted and within systems "
            "(tests/reference_parity/test_panel_system_parity.py).",
            "Equals GLS with the full covariance matrix on an unbalanced panel, "
            "and solves the Gaussian likelihood equations when iterated "
            "(tests/test_panel_system.py).",
        ],
    ),
    FunctionSpec(
        name="xttobit_fe",
        category="panel",
        description=(
            "Fixed-effects tobit by trimmed least squares or trimmed LAD "
            "(Honore 1992): censored or truncated outcomes with a unit effect "
            "left free and no distribution assumed (R plm::pldv(model='fd'), "
            "pantob for Stata). Use it where dummies in a tobit are "
            "inconsistent and the random effects of sp.xttobit are not credible."
        ),
        params=_data(
            ParamSpec("y", "str", True, None, "Outcome, censored rows at the limit"),
            ParamSpec(
                "x", "str | list[str]", True, None, "Regressors that vary over time"
            ),
            _ID,
            ParamSpec(
                "time", "str", False, None, "Period column; for pairs='adjacent'"
            ),
            ParamSpec("ll", "float", False, None, "Limit from below"),
            ParamSpec("ul", "float", False, None, "Limit from above"),
            ParamSpec(
                "sample",
                "str",
                False,
                "censored",
                "Are the limit observations in the data, or never observed?",
                ["censored", "truncated"],
            ),
            ParamSpec(
                "loss",
                "str",
                False,
                "lsq",
                "Trimmed least squares or trimmed absolute deviations",
                ["lsq", "lad"],
            ),
            ParamSpec(
                "pairs",
                "str",
                False,
                "all",
                "Compare all periods of a unit or successive ones",
                ["all", "adjacent"],
            ),
            ParamSpec(
                "vce",
                "str",
                False,
                None,
                "Clustered sandwich (censored least squares only, its default) "
                "or bootstrap over units",
                ["robust", "bootstrap"],
            ),
            ParamSpec("reps", "int", False, 200, "Bootstrap replications"),
            ParamSpec("seed", "int", False, None, "Seed of the bootstrap"),
            _ALPHA,
        ),
        returns="EconometricResults",
        example=(
            'sp.xttobit_fe(df, y="hours", x=["wage", "kids"], id="person", '
            'time="year", ll=0)'
        ),
        tags=["panel", "tobit", "censored", "fixed_effects", "pldv", "pantob"],
        reference="honore1992trimmed",
        assumptions=[
            "Given the regressors and the unit effect, the errors of a unit have "
            "the same distribution in every period",
            "Censoring is at a known limit, the same for all observations",
        ],
        pre_conditions=[
            "Two or more observations per unit",
            "Censored rows are recorded exactly at ll (or ul)",
        ],
        failure_modes=[
            FailureMode(
                symptom="Values of y beyond the limit",
                exception="MethodIncompatibility",
                remedy="Clip y at the limit, or correct ll= / ul=.",
                alternative="",
            ),
            FailureMode(
                symptom="No regressor varies within units",
                exception="IdentificationFailure",
                remedy="A fixed-effects estimator cannot estimate it.",
                alternative="sp.xttobit",
            ),
        ],
        not_recommended_when=[
            "Predictions or effects on the observed outcome are needed: the unit "
            "effects are not estimated",
            "Nothing is censored: the within estimator is more efficient",
        ],
        alternatives=["xttobit", "panel", "tobit"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            "Least squares point estimates equal plm 2.6.7 pldv on the same "
            "bytes (censored 1e-8, truncated 1e-6, its optimiser's tolerance); "
            "pldv's standard errors are too small and are not followed "
            "(tests/reference_parity/test_xttobit_fe_parity.py).",
            "Recovers the latent coefficients for both samples and both losses "
            "(tests/test_xttobit_fe.py).",
        ],
    ),
]

EVIDENCE = {
    "panel_lm_test": ["tests/reference_parity/test_panel_lm_parity.py"],
    "keane_runkle": ["tests/reference_parity/test_keane_runkle_parity.py"],
    "panel_system": ["tests/reference_parity/test_panel_system_parity.py"],
    "xttobit_fe": ["tests/reference_parity/test_xttobit_fe_parity.py"],
}
