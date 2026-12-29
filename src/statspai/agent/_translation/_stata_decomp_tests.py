"""Oaxaca-Blinder, panel unit roots, simultaneous quantiles and the
multinomial probit in Stata syntax.

``oaxaca`` (SSC) -> ``sp.oaxaca``, ``xtunitroot`` -> ``sp.panel_unitroot``,
``sqreg`` -> ``sp.sqreg`` and ``mprobit`` -> ``sp.mprobit``. ``hausman``
compares two stored fits, so on its own it has nothing to translate; an
``sp.stata`` session runs it after ``estimates store``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from ._stata import _emit_error
from ._stata_lexer import StataCommand
from ._stata_more_models import _vce
from ._stata_panel import _NEEDS_PANEL, _panel_of
from ._stata_panel_gls import _call, _need_columns, _outcome, _refuse

__all__ = ["HANDLERS"]

Payload = Dict[str, Any]


def _number(raw: Any) -> Optional[float]:
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


# ------------------------------------------------------------- Oaxaca-Blinder
#: Options of ``oaxaca`` for which ``sp.oaxaca`` has no equivalent, and what
#: to do instead.
_OAXACA_OTHER = {
    "pooled": "pooled puts the group indicator in the pooled model; sp.oaxaca "
    "has the pooled model without it (Stata: omega)",
    "swap": "swap reverses the groups; code by() the other way round",
    "logit": "the nonlinear decomposition is not available; see sp.fairlie",
    "probit": "the nonlinear decomposition is not available; see sp.fairlie",
}


def _h_oaxaca(cmd: StataCommand) -> Payload:
    """``oaxaca y x, by(g) [weight(0|1|.5) omega fixed suest vce()]``."""
    parsed = _outcome(cmd, "oaxaca")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    group = str(opts.get("by") or "").split()
    if len(group) != 1:
        return _refuse("oaxaca", "by() with one variable is required")
    for option, why in _OAXACA_OTHER.items():
        if option in opts:
            return _refuse("oaxaca", why)
    if opts.get("threefold"):
        return _refuse("oaxaca", "threefold(reverse) is not available")
    args: Payload = {"y": parsed[0], "group": group[0], "x": parsed[1]}
    twofold = [o for o in ("weight", "omega", "threefold") if o in opts]
    if len(twofold) > 1:
        return _refuse("oaxaca", f"{' and '.join(twofold)} exclude each other")
    if "weight" in opts:
        value = _number(opts.get("weight"))
        # weight(1): the coefficients of Group 1, sp's Group A
        reference: Any = {1.0: 0, 0.0: 1, 0.5: "reimers"}.get(
            value if value is not None else -1.0
        )
        if reference is None:
            return _refuse(
                "oaxaca",
                f"weight({opts.get('weight')}) is not available; weight(1), "
                "weight(0) and weight(0.5) are",
            )
        args["reference"] = reference
    elif "omega" in opts:
        if opts.get("omega"):
            return _refuse("oaxaca", "omega() with model options is not available")
        args["reference"] = "pooled"
    else:
        args["reference"] = 0
    if opts.get("suest") or opts.get("fixed"):
        return _refuse("oaxaca", "suest and fixed are read without an argument")
    wanted: Payload = {}
    bad = _vce(cmd, wanted, ("analytic",))
    if bad is not None or "cluster" in wanted:
        return _refuse(
            "oaxaca", f"vce({bad or 'cluster ' + wanted['cluster']}) is not available"
        )
    vce = wanted.get("vce", "analytic")
    if "nosuest" in opts and "omega" in opts:
        return _refuse("oaxaca", "omega with nosuest is not available")
    if "suest" in opts or "omega" in opts:
        vce = "suest"
    args["vce"] = vce
    args["means"] = "fixed" if "fixed" in opts else "stochastic"
    # detail is the default of the current oaxaca, an option of older versions
    if "nodetail" in opts and "detail" not in opts:
        args["detail"] = False
    notes: List[str] = []
    semantics = [
        "Group 1 of Stata is sp's Group A, the lower value of by(). "
        "result.group_means holds group_1, group_2 and the difference; "
        "result.overall the components with their standard errors "
        "(endowments / coefficients / interaction for the threefold form, "
        "explained / unexplained for the twofold form)."
    ]
    if not twofold or twofold == ["threefold"]:
        semantics.append(
            "Stata's default is the threefold decomposition: read "
            "result.overall['endowments'], ['coefficients'] and "
            "['interaction']. explained / unexplained are the twofold form at "
            "the coefficients of Group 1."
        )
    if "detail" in opts or "nodetail" not in opts:
        semantics.append(
            "result.detailed has the explained part by regressor; Stata also "
            "lists the unexplained and the threefold parts by regressor."
        )
    return _call("oaxaca", args, notes, semantics)


# ---------------------------------------------------------- panel unit roots
_UNITROOT = ("llc", "ht", "breitung", "ips", "fisher", "hadri")


def _h_xtunitroot(cmd: StataCommand) -> Payload:
    """``xtunitroot llc|ips|fisher|hadri y`` -> ``sp.panel_unitroot``."""
    words = [str(w) for w in cmd.varlist]
    test = words[0].lower() if words else ""
    if test not in _UNITROOT or len(words) != 2:
        return _refuse(
            "xtunitroot",
            f"expected `xtunitroot <test> varname`, <test> one of {_UNITROOT}",
        )
    if test in ("ht", "breitung"):
        return _refuse(
            "xtunitroot",
            f"the {test} test is not available; llc, ips, fisher and hadri are",
        )
    refused = _need_columns("xtunitroot", words[1:])
    if refused is not None:
        return refused
    opts = cmd.options
    if "t" in opts and not opts.get("t"):
        return _refuse("xtunitroot", "write the option t out as trend")
    trend = "ct" if "trend" in opts else "n" if "noconstant" in opts else "c"
    if "trend" in opts and "noconstant" in opts:
        return _refuse("xtunitroot", "trend and noconstant exclude each other")
    unit, time = _panel_of(cmd)
    args: Payload = {"variable": words[1], "id": unit, "time": time, "test": test}
    semantics: List[str] = []
    if test == "fisher":
        if "pperron" in opts or "dfuller" not in opts:
            return _refuse(
                "xtunitroot",
                "fisher is available with dfuller; pperron is not translated",
            )
        for option in ("drift", "noconstant"):
            if option in opts:
                return _refuse("xtunitroot", f"fisher with {option} is not available")
        semantics.append(
            "result.details has P, Z, L and Pm with their p-values. L* follows "
            "Choi (2001) and R plm; Stata scales it by a constant with 5N+3 "
            "where its manual has 5N+4, so its L* is closer to zero by the "
            "factor sqrt((5N+3)/(5N+4))."
        )
    if test == "ips" and "noconstant" in opts:
        return _refuse("xtunitroot", "ips has no noconstant option")
    if test != "hadri":
        raw = opts.get("lags")
        if raw is None and test == "ips":
            return _refuse(
                "xtunitroot",
                "ips without lags() reports Z-t-tilde-bar, which is not available; "
                "ips with lags(0) reports W-t-bar, which is",
            )
        if raw is None and test == "fisher":
            return _refuse("xtunitroot", "fisher needs lags(#)")
        lags = 1 if raw is None else _number(raw)
        if lags is None or lags < 0 or lags != int(lags):
            return _refuse(
                "xtunitroot",
                f"lags({raw}) is not available: one lag order for all panels, as a "
                "number",
            )
        args["lags"] = int(lags)
    args["trend"] = trend
    if test == "hadri":
        if "noconstant" in opts:
            return _refuse("xtunitroot", "hadri has no noconstant option")
        args["robust"] = "robust" in opts
    args["convention"] = "stata"
    if test == "llc":
        semantics.append(
            "result.statistic is the adjusted t*, details['t_delta'] the "
            "unadjusted t."
        )
        if trend == "ct":
            semantics.append(
                "With a trend and 35 to 45 periods left after lags, Stata's t* "
                "differs: its table has .971 where Levin, Lin and Chu (and R "
                "plm) have .871 at 40 periods."
            )
    return _call(
        "panel_unitroot",
        args,
        [_NEEDS_PANEL] if "<" in unit + time else [],
        semantics,
    )


# ---------------------------------------------------- simultaneous quantiles
def _h_sqreg(cmd: StataCommand) -> Payload:
    """``sqreg y x [, quantiles(# # ...) reps(#)]`` -> ``sp.sqreg``."""
    parsed = _outcome(cmd, "sqreg")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    raw = str(opts.get("quantiles") or ".5").replace(",", " ").split()
    quantiles: List[float] = []
    for word in raw:
        q = _number(word)
        if q is not None and q >= 1:  # a percentage
            q = q / 100.0
        if q is None or not 0 < q < 1:
            return _refuse("sqreg", f"quantiles({' '.join(raw)}) is not understood")
        quantiles.append(q)
    draws = opts.get("reps", 20)
    reps = _number(draws)
    if reps is None or reps < 2 or reps != int(reps):
        return _refuse("sqreg", f"reps({draws}) is not a number of draws")
    args: Payload = {
        "y": parsed[0],
        "x": parsed[1],
        "quantiles": quantiles,
        "reps": int(reps),
    }
    return _call(
        "sqreg",
        args,
        [],
        [
            "The standard errors are bootstrapped with numpy's generator: the "
            "same procedure as Stata, other draws. Give sp.sqreg a seed= to "
            "repeat them. Coefficients are named q25:x and q25:Intercept."
        ],
    )


# ------------------------------------------------------- multinomial probit
def _h_mprobit(cmd: StataCommand) -> Payload:
    """``mprobit y x [, baseoutcome(#) noconstant vce()]`` -> ``sp.mprobit``."""
    parsed = _outcome(cmd, "mprobit")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    if "probitparam" in opts:
        return _refuse(
            "mprobit",
            "probitparam is not available; its coefficients are those of the "
            "command without it divided by sqrt(2)",
        )
    args: Payload = {"y": parsed[0], "case_vars": parsed[1]}
    raw = opts.get("baseoutcome")
    if raw is not None:
        base = _number(raw)
        if base is None or base != int(base):
            return _refuse(
                "mprobit",
                f"baseoutcome({raw}) is read as a value of the outcome, not a label",
            )
        args["base"] = int(base)
    args["correlation"] = "independent"
    args["stddev"] = "homoskedastic"
    if "noconstant" in opts:
        args["constants"] = False
    bad = _vce(cmd, args, ("oim",))
    if bad is not None:
        return _refuse("mprobit", f"vce({bad}) is not translated")
    if args.get("vce") == "oim":
        del args["vce"]
    notes: List[str] = []
    if "intpoints" in opts:
        notes.append(
            f"intpoints({opts.get('intpoints')}) is not passed on: sp.mprobit's "
            "own rule is accurate to about 1e-8, the limit of Stata's results "
            "as intpoints() grows."
        )
    semantics = [
        "Coefficients are named <outcome>:<variable> and <outcome>:_cons. "
        "Without baseoutcome() both programs take the most frequent outcome as "
        "the base."
    ]
    return _call("mprobit", args, notes, semantics)


# ------------------------------------------------------------------- hausman
def _h_hausman(cmd: StataCommand) -> Payload:
    """``hausman a b`` works on stored results, which one line does not have."""
    return _emit_error(
        "hausman compares two stored fits, so one line has nothing to run. In "
        "one sp.stata call: fit, `estimates store`, fit, `estimates store`, "
        "`hausman consistent efficient`. In Python: sp.hausman(consistent, "
        "efficient) on two fitted results, or sp.hausman_test(df, y, x, id, "
        "time) for fixed against random effects.",
        command="hausman",
        suggestions=["sp.hausman(consistent, efficient)"],
    )


HANDLERS: Dict[str, Callable[..., Payload]] = {
    "hausman": _h_hausman,
    "mprobit": _h_mprobit,
    "oaxaca": _h_oaxaca,
    "sqreg": _h_sqreg,
    "xtunitroot": _h_xtunitroot,
}
