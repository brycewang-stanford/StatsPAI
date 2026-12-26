"""Validation-scope maps for survival, multilevel, time-series and
decomposition estimators.

``sp.cox`` / ``kaplan_meier`` / ``survreg``, ``sp.mixed`` / ``melogit``,
``sp.arima`` / ``var`` / ``local_projections`` and ``sp.oaxaca`` / ``rifreg``.
Same contract as the maps in :mod:`statspai.validation_scope` (which imports
and registers these): every row lists the configurations its artifact runs
and the outputs it compares; nothing is inferred from a neighbouring cell.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

_RP = "tests/reference_parity/"
_R = "tests/r_parity/"
_EST_SE = ("estimate", "se")
_ESI = ("estimate", "se", "interval")
_SURV = _RP + "test_scope_survival_parity.py"
_MIX = _RP + "test_scope_multilevel_parity.py"
_TS = _RP + "test_scope_timeseries_parity.py"
_DEC = _RP + "test_scope_decomposition_parity.py"

Cfg = Dict[str, Optional[str]]


def _bool(v: Any) -> str:
    return "true" if v else "false"


def _set(v: Any) -> str:
    return "set" if v is not None and v is not False and v != [] else "none"


def _call_options(r: Any) -> Dict[str, Any]:
    """Arguments of the recorded public call with its defaults filled in.

    Empty when no call was recorded or it cannot be bound (an alias): the
    dimensions read from it are then reported as unchecked.
    """
    from .core._call_record import get_call_record

    rec = get_call_record(r)
    if rec is None:
        return {}
    import statspai as sp

    try:
        bound = inspect.signature(getattr(sp, rec.function)).bind(
            *rec.args, **rec.kwargs
        )
    except (AttributeError, TypeError):
        return {}
    bound.apply_defaults()
    return dict(bound.arguments)


# --------------------------------------------------------------------------- #
#  Extractors: only what the fit recorded
# --------------------------------------------------------------------------- #
def _x_cox(r: Any) -> Cfg:
    mi = dict(getattr(r, "model_info", None) or {})
    robust = str(mi.get("robust") or "nonrobust").lower()
    if robust == "survey":
        vce = "survey"
    elif robust.startswith("cluster"):
        vce = "cluster"
    else:
        vce = "robust" if robust in ("hc0", "robust") else "model"
    ssc = "none"
    if vce in ("robust", "cluster"):
        # not given: no factor for robust (R), G/(G - 1) for cluster (Stata)
        ssc = str(mi.get("ssc") or ("r" if vce == "robust" else "stata")).lower()
    weights = "none"
    if mi.get("weights"):
        if vce == "robust":
            weights = "frequency" if mi.get("weights_unit") == "copy" else "sampling"
        else:
            declared = mi.get("weights_as")
            weights = "sampling" if declared == "sampling" else "frequency"
            if vce == "cluster" and not mi.get("weights_declared"):
                weights = "sampling"
    return {
        "ties": str(mi.get("ties", "efron")).lower(),
        "strata": _set(mi.get("strata")),
        "entry": _set(mi.get("start")),
        "vce": vce,
        "ssc": ssc,
        "weights": weights,
        "tvc": _set(mi.get("tvc")),
    }


def _x_km(r: Any) -> Cfg:
    mi = dict(getattr(r, "model_info", None) or {})
    if not mi:
        return {}
    se = str(mi.get("se_method"))
    return {
        "vce": "survey" if se == "survey_linearization" else se,
        "conf_type": str(mi.get("conf_type") or "none"),
        "entry": _set(mi.get("start")),
        "weights": _set(mi.get("weights")),
        "cluster": _set(mi.get("cluster")),
    }


def _x_survreg(r: Any) -> Cfg:
    mi = dict(getattr(r, "model_info", None) or {})
    vce = str(mi.get("vce") or "nonrobust").lower()
    anc = "ancillary" in mi
    return {
        "dist": str(mi.get("distribution")).lower(),
        "metric": str(mi.get("metric")).lower(),
        "vce": {"nonrobust": "model"}.get(vce, vce),
        "entry": _set(mi.get("start")),
        "frailty": str(mi.get("frailty") or "none").lower(),
        "shared": _set(mi.get("shared")),
        "ancillary": (
            _set(mi.get("ancillary") or mi.get("ancillary2") or None) if anc else None
        ),
    }


def _random_part(r: Any, levels: int) -> Tuple[str, str]:
    """(layout, structure) of the random effects."""
    opt = getattr(r, "_options", None) or {}
    if opt.get("crossed"):
        layout = "crossed"
    else:
        layout = "nested" if levels > 1 else "one_level"
    slopes = getattr(r, "_x_random", None)
    no_cons = bool(opt.get("noconstant"))
    if not slopes:
        return layout, "none" if no_cons else "intercept"
    if no_cons:
        return layout, "slopes_only"
    cov = str(getattr(r, "_cov_type", "")).lower()
    named = ("unstructured", "diagonal", "identity")
    return layout, cov if layout == "one_level" and cov in named else "other"


def _x_mixed(r: Any) -> Cfg:
    opt = getattr(r, "_options", None)
    if opt is None:
        return {}
    layout, random = _random_part(r, len(getattr(r, "_group_cols", None) or []))
    return {
        "method": str(getattr(r, "_method", None)).lower(),
        "layout": layout,
        "random": random,
        "vce": str(getattr(r, "_vce", None)).lower(),
        "df": str(opt["dfmethod"] or "normal").lower(),
        "residuals": str(opt["residuals"]).lower(),
        "residuals_by": _set(opt["residuals_by"]),
        "residual_covariates": _set(opt["residual_covariates"]),
    }


def _x_melogit(r: Any) -> Cfg:
    opt = getattr(r, "_options", None)
    if opt is None:
        return {}
    nested = getattr(r, "_nested_groups", None)
    layout, random = _random_part(r, len(nested) if nested else 1)
    q = int(opt["nAGQ"])
    return {
        "layout": layout,
        "random": random,
        "vce": str(getattr(r, "_vce", None)).lower(),
        "integration": (
            "laplace" if q == 1 else "agq_2_to_14" if q < 15 else "agq_15_up"
        ),
        "outcome": "binary" if opt["trials"] is None else "binomial",
        "offset": _set(opt["offset"]),
    }


def _x_arima(r: Any) -> Cfg:
    mi = dict(getattr(r, "model_info", None) or {})
    order = tuple(getattr(r, "order", None) or (0, 0, 0))
    seasonal = tuple(getattr(r, "seasonal_order", None) or ())
    det = getattr(r, "_det", None)
    boundary = _call_options(r).get("boundary")
    return {
        "method": None if mi.get("method") is None else str(mi["method"]),
        "vce": None if mi.get("vce") is None else str(mi["vce"]),
        "seasonal": "set" if any(seasonal[:3]) else "none",
        "differenced": _bool(order[1] or (len(seasonal) > 1 and seasonal[1])),
        "deterministic": (
            "none" if det is None else det if det in ("const", "drift") else "other"
        ),
        "exog": "set" if getattr(r, "exog_names", None) else "none",
        "order": "fixed" if getattr(r, "candidates", None) is None else "selected",
        "boxcox": _set(getattr(r, "boxcox", None)),
        "boundary": None if boundary is None else str(boundary),
    }


def _x_var(r: Any) -> Cfg:
    exog = "none"
    if getattr(r, "_exog", None):
        exog = "lagged" if getattr(r, "_exog_lags", 0) else "contemporaneous"
    constraints: Optional[str] = "none"
    if getattr(r, "_constraints", None) is not None:
        constraints = {True: "isure", False: "noisure"}.get(
            getattr(r, "_isure", None)  # type: ignore[arg-type]
        )
    return {
        "trend": str(getattr(r, "_trend", None)),
        "exog": exog,
        "constraints": constraints,
        "se_df": str(getattr(r, "se_df", None)),
    }


_LP_DESIGN = {
    "direct": "direct",
    "lpirfs_cholesky": "cholesky",
    "linear": "linear",
    "iv": "iv",
    "panel": "panel",
    "panel_iv": "panel_iv",
    "state_direct": "state_direct",
    "state_cholesky": "state_cholesky",
}


def _x_lp(r: Any) -> Cfg:
    opt = _call_options(r)
    design = _LP_DESIGN.get(str(getattr(r, "method", None)))
    if not opt or design is None:
        return {"design": design}
    panel = design.startswith("panel")
    if design == "direct" and not opt["auto_lag"]:
        design = "direct_no_auto_lag"
    vce = opt["vce"] or ("cluster" if panel else "hac")
    return {
        "design": design,
        "vce": str(vce).lower(),
        "dfk": "unset" if opt["dfk"] is None else _bool(opt["dfk"]),
        "common_sample": _bool(opt["common_sample"]),
        "cumulative": _bool(opt["cumulative"]),
        "trend": str(opt["trend"]),
        "panel_effect": str(opt["panel_effect"]).lower() if panel else "not_a_panel",
        "diff_shock": _bool(opt["diff_shock"]),
    }


def _x_oaxaca(r: Any) -> Cfg:
    return {
        "reference": str(getattr(r, "reference", None)).lower(),
        "means": str(getattr(r, "means", None)),
        "vce": str(getattr(r, "vce", None)),
    }


def _x_rifreg(r: Any) -> Cfg:
    stat = str(getattr(r, "statistic", None))
    return {
        "statistic": stat,
        "quantile_convention": (
            str(getattr(r, "quantile_convention", None))
            if stat in ("quantile", "iqr")
            else "not_used"
        ),
    }


# --------------------------------------------------------------------------- #
#  Maps
# --------------------------------------------------------------------------- #
def register(add: Callable[[Any], None], vs: Any) -> None:
    """Add the maps through ``validation_scope._add`` (``vs`` is that module)."""
    _Row, _Scope, _vals = vs._Row, vs._Scope, vs._vals

    def cells(base: Mapping[str, str], over: Mapping[str, str]) -> Dict[str, Any]:
        """``base`` with ``over`` on top; values are space-separated lists."""
        return {k: _vals(*v.split()) for k, v in {**base, **over}.items()}

    def maker(base: Mapping[str, str], entry: str) -> Callable[..., Any]:
        def row(
            artifact: str,
            outputs: Tuple[str, ...],
            compares: str,
            kind: str = "T2",
            **over: str,
        ) -> Any:
            return _Row(kind, artifact, cells(base, over), outputs, compares, entry)

        return row

    vce_invariant = (
        ("estimate",),
        "the point estimate is computed before, and independently of, the "
        "covariance estimator",
    )

    # -------------------------------------------------------------------- cox
    row = maker(
        {
            "ties": "efron breslow",
            "strata": "none",
            "entry": "none",
            "vce": "model",
            "ssc": "none",
            "weights": "none",
            "tvc": "none",
        },
        "sp.cox(...)",
    )
    WEIGHTED = _RP + "test_survival_weighted_parity.py"
    EPI = _RP + "test_gaps_epi_parity.py"
    TVC = _RP + "test_cox_tvc_parity.py"
    BOTH = "none set"
    JOINT = _ESI + ("joint_test",)
    COXPH = "coefficients, SEs, p-values, limits and LR / Wald / score tests vs R coxph"
    STCOX = "coefficients, SEs, p-values and limits vs Stata stcox"
    TVC_TXT = "tvc() / texp() coefficients and SEs vs Stata stcox"
    add(
        _Scope(
            "cox",
            {
                "ties": ("efron", "breslow", "exact", "exactm"),
                "strata": ("none", "set"),
                "entry": ("none", "set"),
                "vce": ("model", "robust", "cluster", "survey"),
                "ssc": ("none", "r", "stata"),
                "weights": ("none", "frequency", "sampling"),
                "tvc": ("none", "set"),
            },
            _x_cox,
            (
                row(_SURV, JOINT, COXPH, strata=BOTH, entry=BOTH),
                row(
                    _SURV,
                    JOINT,
                    COXPH + ", integer case weights",
                    strata=BOTH,
                    entry=BOTH,
                    weights="frequency",
                ),
                row(
                    _SURV,
                    JOINT,
                    COXPH + " (robust = TRUE, cluster =)",
                    strata=BOTH,
                    entry=BOTH,
                    vce="robust cluster",
                    ssc="r",
                    weights="none sampling",
                ),
                row(
                    _SURV,
                    JOINT,
                    COXPH + " (ties = 'exact')",
                    ties="exact",
                    strata=BOTH,
                ),
                row(
                    _SURV,
                    _ESI,
                    STCOX + ", exactp",
                    ties="exact",
                    strata=BOTH,
                    entry=BOTH,
                ),
                row(
                    _RP + "test_cox_exactm_parity.py",
                    _ESI,
                    STCOX + ", exactm",
                    ties="exactm",
                    strata=BOTH,
                    entry=BOTH,
                ),
                row(_SURV, _ESI, STCOX, strata=BOTH, entry=BOTH),
                row(
                    _SURV,
                    _ESI,
                    STCOX + ", vce(robust | cluster)",
                    strata=BOTH,
                    entry=BOTH,
                    vce="robust cluster",
                    ssc="stata",
                ),
                row(
                    _SURV,
                    _ESI,
                    STCOX + " [fw=]",
                    ties="breslow",
                    strata=BOTH,
                    entry=BOTH,
                    weights="frequency",
                ),
                row(
                    _SURV,
                    _ESI,
                    STCOX + " [fw=] / [pw=], vce(robust | cluster)",
                    ties="breslow",
                    strata=BOTH,
                    entry=BOTH,
                    vce="robust cluster",
                    ssc="stata",
                    weights="frequency sampling",
                ),
                row(
                    WEIGHTED,
                    _EST_SE,
                    "coefficients and SEs vs R coxph on propensity-weighted and "
                    "counting-process data, 1e-10",
                    vce="robust cluster",
                    ssc="r",
                    weights="sampling",
                ),
                row(
                    EPI,
                    _EST_SE,
                    "exact partial likelihood vs R coxph and Stata exactp",
                    ties="exact",
                ),
                row(
                    _RP + "test_survey_causal_parity.py",
                    _EST_SE,
                    "coefficients and linearised SEs vs R survey::svycoxph",
                    ties="efron",
                    vce="survey",
                ),
                row(TVC, _EST_SE, TVC_TXT + " and R coxph(tt =)", tvc="set"),
                row(
                    TVC,
                    _EST_SE,
                    TVC_TXT + " and R coxph(tt =), delayed entry",
                    ties="efron",
                    entry="set",
                    tvc="set",
                ),
                row(
                    TVC,
                    _EST_SE,
                    TVC_TXT + ", vce(robust)",
                    vce="robust",
                    ssc="stata",
                    tvc="set",
                ),
                row(
                    TVC,
                    _EST_SE,
                    "tvc coefficients and SEs vs R coxph(tt =, cluster = id)",
                    ties="breslow",
                    vce="robust",
                    ssc="r",
                    tvc="set",
                ),
                row(
                    TVC,
                    _EST_SE,
                    TVC_TXT + " and R coxph(tt =), strata and clusters",
                    ties="efron",
                    strata="set",
                    vce="cluster",
                    ssc="r stata",
                    tvc="set",
                ),
                row(
                    TVC,
                    _EST_SE,
                    TVC_TXT + " [pw=]",
                    ties="breslow",
                    vce="robust",
                    ssc="stata",
                    weights="sampling",
                    tvc="set",
                ),
            ),
            invariant={"vce": vce_invariant, "ssc": vce_invariant},
            note="ssc 'r' is no small-sample factor, 'stata' N/(N - 1) or "
            "G/(G - 1); when it is not given, robust uses 'r' and cluster "
            "'stata'. Integer weights with Efron ties follow R's weighted "
            "Efron rule, which is not the fit of the duplicated rows; Stata "
            "refuses weights with efron.",
        )
    )

    # ----------------------------------------------------------- kaplan_meier
    row = maker(
        {
            "vce": "greenwood",
            "conf_type": "plain log log-log",
            "entry": "none",
            "weights": "none",
            "cluster": "none",
        },
        "sp.kaplan_meier(...)",
    )
    SURVFIT = "survival, SE and limits at every failure time vs R survfit"
    STS = "survival, SE and log-log limits vs Stata sts generate"
    add(
        _Scope(
            "kaplan_meier",
            {
                "vce": ("greenwood", "ij", "xie_liu", "survey"),
                "conf_type": ("plain", "log", "log-log", "none"),
                "entry": ("none", "set"),
                "weights": ("none", "set"),
                "cluster": ("none", "set"),
            },
            _x_km,
            (
                row(_SURV, _ESI, SURVFIT + ", 1e-10", entry=BOTH),
                row(_SURV, _ESI, SURVFIT + ", frequency weights", weights="set"),
                row(_SURV, _ESI, SURVFIT + ", real weights", vce="ij", weights="set"),
                row(_SURV, _ESI, SURVFIT + ", clusters", vce="ij", cluster="set"),
                row(_SURV, _ESI, STS, conf_type="log-log", entry=BOTH),
                row(_SURV, _ESI, STS + " [fw=]", conf_type="log-log", weights="set"),
                row(WEIGHTED, _ESI, SURVFIT, vce="ij", conf_type="plain"),
                row(
                    WEIGHTED,
                    _ESI,
                    SURVFIT + ", weighted and clustered, with and without entry",
                    vce="ij",
                    conf_type="log-log",
                    entry=BOTH,
                    weights="set",
                    cluster="set",
                ),
                row(
                    _RP + "test_survey_causal_parity.py",
                    _EST_SE,
                    "survival and linearised SE vs R survey",
                    vce="survey",
                    conf_type="log",
                ),
            ),
            invariant={
                "vce": vce_invariant,
                "cluster": vce_invariant,
                "conf_type": (
                    _EST_SE,
                    "the transformation enters the limits only; std_err is the "
                    "standard error of S(t) for every conf_type",
                ),
            },
            note="With group= each curve is computed from the rows of its group "
            "alone, so a grouped fit has the evidence of the ungrouped one. "
            "Limits were compared at 95% and 90%. RMST, quantiles and log-rank "
            "tests are not part of this map.",
        )
    )

    # ---------------------------------------------------------------- survreg
    row = maker(
        {
            "dist": "weibull exponential",
            "metric": "aft ph",
            "vce": "model",
            "entry": "none",
            "frailty": "none",
            "shared": "none",
            "ancillary": "none",
        },
        "sp.survreg(...)",
    )
    ALL3 = "model robust cluster"
    STREG = "coefficients, ancillary parameters, SEs, p-values and limits vs streg"
    FRAIL = _RP + "test_survreg_gompertz_frailty_stata_parity.py"
    SHARED = _RP + "test_survreg_shared_streg_parity.py"
    ANC = _RP + "test_survreg_ggamma_parity.py"
    STREG_OLD = _RP + "test_survreg_streg_stata_parity.py"
    FR_TXT = "coefficients, ln(theta) and SEs vs Stata streg, frailty()"
    SH_TXT = "coefficients and SEs vs Stata streg, shared()"
    ANC_TXT = "coefficients and SEs vs Stata streg, ancillary()"
    add(
        _Scope(
            "survreg",
            {
                "dist": (
                    "weibull",
                    "exponential",
                    "lognormal",
                    "loglogistic",
                    "gompertz",
                    "ggamma",
                ),
                "metric": ("aft", "ph"),
                "vce": ("model", "robust", "cluster", "streg", "opg"),
                "entry": ("none", "set"),
                "frailty": ("none", "gamma", "invgaussian"),
                "shared": ("none", "set"),
                "ancillary": ("none", "set"),
            },
            _x_survreg,
            (
                row(_SURV, _ESI, STREG, vce=ALL3, entry=BOTH),
                row(
                    _SURV,
                    _ESI,
                    STREG,
                    dist="lognormal loglogistic ggamma",
                    metric="aft",
                    vce=ALL3,
                    entry=BOTH,
                ),
                row(
                    _SURV,
                    _ESI,
                    STREG,
                    dist="gompertz",
                    metric="ph",
                    vce=ALL3,
                    entry=BOTH,
                ),
                row(
                    _SURV,
                    _ESI,
                    "coefficients, SEs, p-values and limits vs R survreg",
                    dist="weibull exponential lognormal loglogistic",
                    metric="aft",
                ),
                row(
                    STREG_OLD,
                    _EST_SE,
                    FR_TXT,
                    dist="weibull",
                    metric="aft",
                    vce="model robust",
                    frailty="gamma",
                ),
                row(
                    FRAIL,
                    _EST_SE,
                    FR_TXT,
                    dist="weibull",
                    metric="ph",
                    frailty="gamma invgaussian",
                ),
                row(
                    FRAIL,
                    _EST_SE,
                    FR_TXT,
                    dist="weibull",
                    metric="aft",
                    frailty="invgaussian",
                ),
                row(
                    FRAIL,
                    _EST_SE,
                    FR_TXT + ", vce(robust)",
                    dist="exponential",
                    metric="ph",
                    vce="robust",
                    frailty="invgaussian",
                ),
                row(
                    FRAIL,
                    _EST_SE,
                    SH_TXT,
                    dist="exponential",
                    metric="ph",
                    frailty="gamma",
                    shared="set",
                ),
                row(
                    FRAIL,
                    ("estimate",),
                    "coefficients vs Stata streg, shared(); the exact-information "
                    "SE differs from streg's analytic Hessian and agrees with "
                    "ml d0 on the same likelihood to 1e-5",
                    dist="weibull",
                    metric="ph",
                    frailty="gamma invgaussian",
                    shared="set",
                ),
                row(
                    SHARED,
                    _EST_SE,
                    SH_TXT + ", with streg's own information matrix",
                    dist="weibull exponential gompertz",
                    metric="ph",
                    vce="streg",
                    frailty="gamma invgaussian",
                    shared="set",
                ),
                row(
                    SHARED,
                    _EST_SE,
                    SH_TXT,
                    dist="lognormal loglogistic",
                    metric="aft",
                    vce="streg",
                    frailty="gamma",
                    shared="set",
                ),
                row(
                    ANC,
                    _EST_SE,
                    ANC_TXT,
                    dist="weibull ggamma lognormal",
                    metric="aft",
                    ancillary="set",
                ),
                row(
                    ANC,
                    _EST_SE,
                    ANC_TXT,
                    dist="weibull gompertz",
                    metric="ph",
                    ancillary="set",
                ),
            ),
            invariant={"vce": vce_invariant},
            note="vce 'streg' reproduces the information matrix Stata uses for "
            "shared frailty; the default is the exact observed information.",
        )
    )

    # ------------------------------------------------------------------ mixed
    row = maker(
        {
            "method": "reml ml",
            "layout": "one_level",
            "random": "intercept unstructured diagonal",
            "vce": "oim",
            "df": "normal",
            "residuals": "independent",
            "residuals_by": "none",
            "residual_covariates": "none",
        },
        "sp.mixed(...)",
    )
    RES = _RP + "test_mixed_residuals_parity.py"
    MIXED = (
        "fixed effects, SEs, p-values and limits (1e-6) and variance "
        "components with their SEs (5e-6) vs Stata mixed"
    )
    LMER = "fixed effects, SEs, p-values and limits (1e-6) vs R lme4::lmer"
    KR = "SEs, degrees of freedom, p-values and limits vs "
    RES_TXT = "fixed effects and SEs (1e-6) and residual parameters vs Stata mixed, "
    CR = "; crossed factors 5e-6, where Stata stops"
    add(
        _Scope(
            "mixed",
            {
                "method": ("reml", "ml"),
                "layout": ("one_level", "nested", "crossed"),
                "random": (
                    "intercept",
                    "unstructured",
                    "diagonal",
                    "identity",
                    "slopes_only",
                    "none",
                    "other",
                ),
                "vce": ("oim", "robust", "cluster"),
                "df": ("normal", "kroger", "kroger_firstorder"),
                "residuals": (
                    "independent",
                    "exchangeable",
                    "ar1",
                    "ar",
                    "ma",
                    "banded",
                    "toeplitz",
                    "exponential",
                    "unstructured",
                ),
                "residuals_by": ("none", "set"),
                "residual_covariates": ("none", "set"),
            },
            _x_mixed,
            (
                row(
                    _MIX,
                    _ESI,
                    MIXED,
                    random="intercept unstructured diagonal identity",
                ),
                row(
                    _MIX,
                    _ESI,
                    MIXED + CR,
                    layout="nested crossed",
                    random="intercept",
                ),
                row(
                    _MIX,
                    _ESI,
                    MIXED + ", vce(robust | cluster)",
                    method="ml",
                    random="intercept unstructured diagonal identity",
                    vce="robust cluster",
                ),
                row(
                    _MIX,
                    _ESI,
                    MIXED + ", vce(robust | cluster)",
                    method="ml",
                    layout="nested",
                    random="intercept",
                    vce="robust cluster",
                ),
                row(
                    _MIX,
                    _ESI,
                    KR + "Stata mixed, dfmethod(kroger)",
                    method="reml",
                    random="intercept unstructured diagonal identity",
                    df="kroger",
                ),
                row(
                    _MIX,
                    _ESI,
                    KR + "Stata mixed, dfmethod(kroger) and R lmerTest" + CR,
                    method="reml",
                    layout="nested crossed",
                    random="intercept",
                    df="kroger",
                ),
                row(_MIX, _ESI, LMER),
                row(_MIX, _ESI, LMER, layout="nested crossed", random="intercept"),
                row(
                    _MIX,
                    _ESI,
                    KR + "R lmerTest (Kenward-Roger)",
                    method="reml",
                    df="kroger",
                ),
                row(
                    _R + "25_lmm.py",
                    _EST_SE,
                    "fixed effects and SEs vs lme4 and Stata mixed",
                    method="reml",
                    random="intercept",
                ),
                row(
                    RES,
                    _EST_SE,
                    RES_TXT + "residuals(ar | ma | exponential)",
                    method="ml",
                    random="intercept",
                    residuals="ar ma exponential",
                ),
                row(
                    RES,
                    _EST_SE,
                    RES_TXT + "residuals(ar 2) reml",
                    method="reml",
                    random="intercept",
                    residuals="ar",
                ),
                row(
                    RES,
                    _EST_SE,
                    RES_TXT + "no random effect (banded of order 2: SEs 3e-6)",
                    method="ml",
                    random="none",
                    residuals="ar toeplitz exponential banded",
                ),
                row(
                    RES,
                    _EST_SE,
                    RES_TXT + "residuals(ar 1), vce(robust | cluster)",
                    method="ml",
                    random="intercept",
                    vce="robust cluster",
                    residuals="ar1",
                ),
                row(
                    RES,
                    _EST_SE,
                    RES_TXT + "no random effect, vce(robust)",
                    method="ml",
                    random="none",
                    vce="robust",
                    residuals="exchangeable unstructured ma",
                ),
                row(
                    RES,
                    _EST_SE,
                    RES_TXT + "variances by group, vce(robust)",
                    method="ml",
                    random="unstructured",
                    vce="robust",
                    residuals_by="set",
                ),
                row(
                    RES,
                    ("se",),
                    "SEs and degrees of freedom vs Stata mixed, "
                    "dfmethod(kroger) with residuals()",
                    method="reml",
                    random="intercept",
                    df="kroger_firstorder",
                    residuals="ar ma toeplitz exponential",
                ),
                row(
                    RES,
                    ("estimate",),
                    "fixed effects vs a Stata ml evaluator and nlme varExp; "
                    "SEs agree with nlme to 1e-5 only",
                    random="intercept",
                    residual_covariates="set",
                ),
            ),
            invariant={
                "vce": vce_invariant,
                "df": (
                    ("estimate",),
                    "degrees of freedom enter after the fit",
                ),
            },
            note="The random dimension reads 'other' for slopes at some level of "
            "a nested or crossed model. 'normal' is Stata's and lme4's z.",
        )
    )

    # ---------------------------------------------------------------- melogit
    row = maker(
        {
            "layout": "one_level",
            "random": "intercept unstructured diagonal",
            "vce": "oim",
            "integration": "agq_15_up",
            "outcome": "binary",
            "offset": "none",
        },
        "sp.melogit(...)",
    )
    GLMM = _RP + "test_glmm_multilevel_parity.py"
    MEL = "coefficients, SEs, p-values and limits vs Stata melogit, "
    add(
        _Scope(
            "melogit",
            {
                "layout": ("one_level", "nested", "crossed"),
                "random": (
                    "intercept",
                    "unstructured",
                    "diagonal",
                    "identity",
                    "slopes_only",
                    "none",
                    "other",
                ),
                "vce": ("oim", "robust", "cluster"),
                "integration": ("laplace", "agq_2_to_14", "agq_15_up"),
                "outcome": ("binary", "binomial"),
                "offset": ("none", "set"),
            },
            _x_melogit,
            (
                row(_MIX, _ESI, MEL + "intpoints(15)", vce="oim robust cluster"),
                row(_MIX, _ESI, MEL + "intpoints(15) binomial()", outcome="binomial"),
                row(_MIX, _ESI, MEL + "intmethod(laplace)", integration="laplace"),
                row(
                    _MIX,
                    _EST_SE,
                    "coefficients (1e-6 SE) and SEs (5e-6) vs lme4::glmer, nAGQ = 1",
                    integration="laplace",
                ),
                row(
                    _MIX,
                    _EST_SE,
                    "coefficients and SEs vs lme4::glmer, nAGQ = 3, 5, 7, 10",
                    random="intercept",
                    integration="agq_2_to_14",
                ),
                row(
                    GLMM,
                    _EST_SE,
                    "coefficients and SEs vs Stata melogit with two nested "
                    "levels, intpoints(15), 2e-6 (quadrature error in Stata)",
                    layout="nested",
                    random="intercept",
                ),
                row(
                    GLMM,
                    _EST_SE,
                    "coefficients (1e-6) and SEs (5e-6) vs glmmTMB, nested levels",
                    layout="nested",
                    random="intercept",
                    integration="laplace",
                ),
                row(
                    GLMM,
                    ("estimate",),
                    "coefficients vs Stata melogit intmethod(laplace), crossed "
                    "factors, 5e-6",
                    layout="crossed",
                    random="intercept",
                    integration="laplace",
                ),
            ),
            invariant={"vce": vce_invariant},
            note="The default is the Laplace approximation (nAGQ=1); Stata's is "
            "7 quadrature points. With 2 to 14 points the answer depends on "
            "how the nodes are adapted: ours follow lme4 (nodes recomputed at "
            "every parameter value), and Stata at 7 points is within 1e-4, "
            "a gap that vanishes from 15 points on.",
        )
    )

    # ------------------------------------------------------------------ arima
    row = maker(
        {
            "method": "statespace",
            "vce": "opg oim robust",
            "seasonal": "none",
            "differenced": "false",
            "deterministic": "const",
            "exog": "none",
            "order": "fixed",
            "boxcox": "none",
            "boundary": "interior",
        },
        "sp.arima(...)",
    )
    #: the models of the grid: (cells, who ran them)
    grid = (
        ({"exog": BOTH}, "ml css condition innovations_mle"),
        ({"deterministic": "none"}, "ml css condition innovations_mle"),
        ({"differenced": "true", "deterministic": "none"}, "ml css condition"),
        ({"differenced": "true", "deterministic": "drift"}, "stata"),
        ({"seasonal": "set", "exog": "set"}, "ml css"),
        (
            {"seasonal": "set", "differenced": "true", "deterministic": "none"},
            "ml css",
        ),
        ({"differenced": "true", "deterministic": "none", "exog": "set"}, "ml css"),
    )
    GAP = "5e-6 of a standard error, SEs 5e-6 (observed 2e-6 and 1.3e-6)"
    arima_rows = []
    for over, who in grid:
        arima_rows.append(
            row(
                _TS,
                _ESI,
                "coefficients, SEs, p-values and limits vs Stata arima; " + GAP,
                **over,
            )
        )
        if "ml" in who.split():
            arima_rows.append(
                row(
                    _TS,
                    _EST_SE,
                    "coefficients and information-matrix SEs vs R "
                    "stats::arima(method = 'ML'); " + GAP,
                    **{**over, "vce": "oim"},
                )
            )
        if "css" in who.split():
            arima_rows.append(
                row(
                    _TS,
                    _EST_SE,
                    "coefficients and information-matrix SEs vs R "
                    "stats::arima(method = 'CSS'); " + GAP,
                    **{**over, "vce": "oim", "method": "css"},
                )
            )
        if "condition" in who.split():
            arima_rows.append(
                row(
                    _TS,
                    _EST_SE,
                    "coefficients and SEs vs Stata arima, condition; " + GAP,
                    **{**over, "method": "condition"},
                )
            )
        if "innovations_mle" in who.split():
            arima_rows.append(
                row(
                    _TS,
                    _ESI,
                    "coefficients, SEs, p-values and limits vs Stata arima; " + GAP,
                    **{**over, "method": "innovations_mle"},
                )
            )
    add(
        _Scope(
            "arima",
            {
                "method": ("statespace", "innovations_mle", "css", "condition"),
                "vce": ("opg", "oim", "robust"),
                "seasonal": ("none", "set"),
                "differenced": ("false", "true"),
                "deterministic": ("none", "const", "drift", "other"),
                "exog": ("none", "set"),
                "order": ("fixed", "selected"),
                "boxcox": ("none", "set"),
                "boundary": ("interior", "adopt"),
            },
            _x_arima,
            tuple(arima_rows),
            invariant={"vce": vce_invariant},
            note="order 'selected' (auto=True) is not compared here: the search "
            "path is ours. Refit the chosen order to read its evidence. "
            "Forecasts are not part of this map.",
        )
    )

    # -------------------------------------------------------------------- var
    row = maker(
        {
            "trend": "c n ct",
            "exog": "none",
            "constraints": "none",
            "se_df": "stata unbiased",
        },
        "sp.var(...)",
    )
    VAR = "coefficients, SEs, p-values and limits vs Stata var"
    add(
        _Scope(
            "var",
            {
                "trend": ("c", "n", "ct"),
                "exog": ("none", "contemporaneous", "lagged"),
                "constraints": ("none", "isure", "noisure"),
                "se_df": ("stata", "ml", "r", "unbiased"),
            },
            _x_var,
            (
                row(_TS, _ESI, VAR + " (and dfk small), lags 1, 2 and 4"),
                row(
                    _TS,
                    _ESI,
                    VAR + " with exog()",
                    trend="c",
                    exog="contemporaneous",
                ),
                row(
                    _TS,
                    _ESI,
                    VAR + " with constraints(), iterated and one-step",
                    trend="c",
                    constraints="isure noisure",
                    se_df="stata",
                ),
                row(
                    _TS,
                    _EST_SE,
                    "coefficients, SEs and p-values vs R vars::VAR, lags 1, 2, 4",
                    se_df="r",
                ),
                row(
                    _R + "33_var.py",
                    _EST_SE,
                    "coefficients and SEs vs R vars::VAR and Stata var",
                    trend="c",
                    se_df="stata r",
                ),
            ),
            invariant={"se_df": vce_invariant},
            note="se_df 'stata' divides by T and uses the normal; 'r' and "
            "'unbiased' divide by T - m and use t, as vars::VAR and Stata's "
            "var, dfk small. The limits under 'r' were not compared (its "
            "p-values were). Impulse responses, tests and forecasts have "
            "their own artifacts and are not part of this map.",
        )
    )

    # ------------------------------------------------------ local_projections
    row = maker(
        {
            "design": "linear",
            "vce": "hac",
            "dfk": "unset",
            "common_sample": "false",
            "cumulative": "false",
            "trend": "0",
            "panel_effect": "not_a_panel",
            "diff_shock": "false",
        },
        "sp.local_projections(...)",
    )
    CAUSAL = _RP + "test_ts_causal_parity.py"
    LPIRFS = "responses and SEs at every horizon vs R lpirfs::"
    add(
        _Scope(
            "local_projections",
            {
                "design": (
                    "direct",
                    "direct_no_auto_lag",
                    "linear",
                    "iv",
                    "cholesky",
                    "state_direct",
                    "state_cholesky",
                    "panel",
                    "panel_iv",
                ),
                "vce": ("hac", "robust", "ols", "cluster", "driscoll_kraay"),
                "dfk": ("unset", "true", "false"),
                "common_sample": ("false", "true"),
                "cumulative": ("false", "true"),
                "trend": ("0", "1", "2"),
                "panel_effect": (
                    "not_a_panel",
                    "individual",
                    "time",
                    "twoways",
                    "none",
                ),
                "diff_shock": ("false", "true"),
            },
            _x_lp,
            (
                row(
                    _TS,
                    _EST_SE,
                    LPIRFS + "lp_lin_iv with one truncation lag for all horizons",
                    design="direct",
                ),
                row(
                    _TS,
                    _ESI,
                    "responses, SEs and limits vs Stata lpirf, with and without dfk",
                    vce="hac robust ols",
                    dfk="true false",
                    common_sample="true",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    "responses and SEs vs Stata lpirf, vce(robust | hac)",
                    vce="hac robust",
                    common_sample="true",
                ),
                row(CAUSAL, _EST_SE, LPIRFS + "lp_lin_iv", cumulative="false true"),
                row(
                    CAUSAL,
                    _EST_SE,
                    LPIRFS + "lp_lin_iv(use_twosls = TRUE)",
                    design="iv",
                    trend="0 1",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    LPIRFS + "lp_lin_iv(use_twosls = TRUE, use_nw = FALSE)",
                    design="iv",
                    vce="ols",
                ),
                row(
                    _R + "34_lp.py",
                    _EST_SE,
                    LPIRFS + "lp_lin (unit Cholesky shock)",
                    design="cholesky",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    "both regimes' responses and SEs vs R lpirfs::lp_nl_iv",
                    design="state_direct",
                    trend="0 1",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    "both regimes' responses and SEs vs R lpirfs::lp_nl",
                    design="state_cholesky",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    LPIRFS + "lp_lin_panel defaults",
                    design="panel",
                    vce="ols",
                    cumulative="true",
                    panel_effect="individual",
                    diff_shock="true",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    LPIRFS + "lp_lin_panel, clustered by unit",
                    design="panel",
                    vce="cluster",
                    panel_effect="individual none",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    LPIRFS + "lp_lin_panel, two-way effects and vcovSCC",
                    design="panel",
                    vce="driscoll_kraay",
                    panel_effect="twoways",
                ),
                row(
                    CAUSAL,
                    _EST_SE,
                    LPIRFS + "lp_lin_panel(iv_reg = TRUE)",
                    design="panel_iv",
                    vce="ols",
                    panel_effect="individual",
                ),
            ),
            invariant={"vce": vce_invariant, "dfk": vce_invariant},
            note="design 'direct' is the call without an explicit design option: "
            "one automatic lag of outcome and shock, Newey-West with "
            "round(1.5 H) lags at every horizon (lpirfs' own default is h + 1).",
        )
    )

    # ----------------------------------------------------------------- oaxaca
    row = maker(
        {
            "reference": "0 1 reimers cotton",
            "means": "fixed stochastic",
            "vce": "robust analytic",
        },
        "sp.oaxaca(...)",
    )
    add(
        _Scope(
            "oaxaca",
            {
                "reference": ("0", "1", "pooled", "cotton", "reimers"),
                "means": ("fixed", "stochastic"),
                "vce": ("robust", "analytic"),
            },
            _x_oaxaca,
            (
                row(
                    _DEC,
                    _ESI,
                    "explained, unexplained, detailed and threefold parts with "
                    "SEs, detailed p-values and the limits of the group means "
                    "and gap vs Stata oaxaca, 1e-9",
                ),
                row(
                    _RP + "test_oaxaca_analytic_parity.py",
                    _EST_SE,
                    "twofold and detailed parts vs Stata oaxaca's default",
                    means="stochastic",
                    vce="analytic",
                ),
                row(
                    _RP + "test_gaps_econ_parity.py",
                    _EST_SE,
                    "twofold and detailed parts vs Stata oaxaca, vce(robust)",
                    means="stochastic",
                    vce="robust",
                ),
                row(
                    _DEC,
                    ("estimate",),
                    "explained and unexplained parts vs Stata oaxaca, omega and "
                    "R oaxaca (weight -1)",
                    reference="pooled",
                    means="fixed",
                    vce="robust",
                ),
            ),
            invariant={"vce": vce_invariant, "means": vce_invariant},
            note="Stata's default standard errors are means='stochastic', "
            "vce='analytic'; ours are means='fixed', vce='robust' (Stata: "
            "vce(robust) fixed). reference='pooled': the three regressions "
            "carry their own HC1 factors where Stata's suest uses N/(N - 1), so "
            "its SEs differ and are not covered.",
        )
    )

    # ----------------------------------------------------------------- rifreg
    row = maker(
        {"statistic": "quantile", "quantile_convention": "dineq rifreg"},
        "sp.rifreg(...)",
    )
    RIFHD = "coefficients and OLS SEs vs Stata rifhdreg, 1e-9"
    add(
        _Scope(
            "rifreg",
            {
                "statistic": (
                    "quantile",
                    "mean",
                    "variance",
                    "std",
                    "log_var",
                    "iqr",
                    "gini",
                    "theil_t",
                    "theil_l",
                    "atkinson",
                ),
                "quantile_convention": (
                    "statspai",
                    "dineq",
                    "rifreg",
                    "rifhdreg",
                    "not_used",
                ),
            },
            _x_rifreg,
            (
                row(
                    _DEC,
                    _EST_SE,
                    RIFHD,
                    statistic="mean variance std log_var gini theil_t theil_l "
                    "atkinson",
                    quantile_convention="not_used",
                ),
                row(
                    _DEC,
                    _EST_SE,
                    "coefficients and OLS SEs on dineq::rif, 1e-9",
                    statistic="variance gini",
                    quantile_convention="not_used",
                ),
                row(
                    _DEC,
                    _EST_SE,
                    "coefficients and OLS SEs at the 10th, 25th, 50th and 90th "
                    "percentile on dineq::rif / rifreg::rifreg, 1e-9",
                ),
                row(
                    _DEC,
                    _EST_SE,
                    "coefficients and OLS SEs of the interquartile range on "
                    "dineq::rif, 1e-9",
                    statistic="iqr",
                    quantile_convention="dineq",
                ),
                row(
                    _DEC,
                    _EST_SE,
                    "coefficients and OLS SEs at the 10th, 25th, 50th and 90th "
                    "percentile and of the interquartile range vs Stata "
                    "rifhdreg, 1e-9",
                    statistic="quantile iqr",
                    quantile_convention="rifhdreg",
                ),
                row(
                    _DEC,
                    _EST_SE,
                    "our own quantile and bandwidth rule is no reference's: "
                    "up to 0.09 standard errors from Stata rifhdreg",
                    kind="T4",
                    quantile_convention="statspai",
                ),
            ),
            note="Standard errors are classical OLS standard errors of the RIF "
            "regression (rifhdreg's default); they treat the statistic and the "
            "density as known. The result reports no p-values or limits.",
        )
    )
