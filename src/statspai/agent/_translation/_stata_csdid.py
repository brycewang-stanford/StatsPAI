"""``csdid`` and ``csdid2`` -> ``sp.callaway_santanna``.

The two commands share a syntax and differ in defaults. Each translation
passes ``parity=`` for its program and writes the options that matter out:

* ``csdid`` uses short gaps (``base_period='varying'``) unless ``long2``;
  ``csdid2`` always uses long gaps (``'universal'``) unless ``short``, and
  accepts ``long`` / ``long2`` without effect.
* ``csdid2`` has no ``method(ipw)``, ``pscoretrim()`` or ``wboot``, and stops
  on ``notyet asinr``.
* ``ivar()`` left out means repeated cross-sections (``panel=False``).
* ``agg()`` aggregates the fit, which is ``sp.estat(result, kind)``.

Registered through ``_stata_did.HANDLERS``. Evidence:
``tests/reference_parity/test_csdid2_Stata_parity.py``.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ._stata import _emit, _emit_error
from ._stata_lexer import StataCommand

__all__ = ["_h_csdid", "_h_csdid2"]

_AGGREGATIONS = ("simple", "group", "calendar", "event")


def _h_csdid(cmd: StataCommand) -> Dict[str, Any]:
    """``csdid y [x], [ivar(id)] time(t) gvar(g)`` ->
    ``sp.callaway_santanna(parity='stata')``."""
    return _csdid(cmd, "csdid")


def _h_csdid2(cmd: StataCommand) -> Dict[str, Any]:
    """``csdid2 y [x], [ivar(id)] time(t) gvar(g)`` ->
    ``sp.callaway_santanna(parity='csdid2')``."""
    return _csdid(cmd, "csdid2")


def _csdid(cmd: StataCommand, command: str) -> Dict[str, Any]:
    # csdid method() -> estimator=; the table in docs/guides/
    # callaway_santanna.md, shared with sp.callaway_santanna(method=).
    # method(ipw) is Abadie's IPW, StatsPAI's 'ipw_abadie'.
    from ...did.callaway_santanna import CSDID_METHODS

    second = command == "csdid2"
    if not cmd.varlist:
        return _emit_error(f"{command} requires an outcome variable", command=command)
    opts = cmd.options
    y, xs = cmd.varlist[0], list(cmd.varlist[1:])
    i = opts.get("ivar") or opts.get("id")
    t = opts.get("tvar") or opts.get("time")
    g = opts.get("gvar") or opts.get("cohort")
    missing = [name for name, val in (("time", t), ("gvar", g)) if not val]
    if missing:
        return _emit_error(
            f"{command} translation needs {missing} option(s); supply them "
            "via Stata's `time()` / `gvar()`.",
            command=command,
        )
    notes: List[str] = []
    lost: List[str] = []
    args: Dict[str, Any] = {"y": y}
    if i:
        args["i"] = i
    args.update(t=t, g=g)
    if xs:
        args["x"] = xs
    methods = {k: v for k, v in CSDID_METHODS.items() if not (second and k == "ipw")}
    method = (opts.get("method") or "dripw").split()[0].lower()
    if method not in methods:
        return _emit_error(
            f"{command} method({method}) has no sp.callaway_santanna estimator; "
            f"translated methods: {sorted(methods)}.",
            command=command,
        )
    args["estimator"] = methods[method]
    bare = [name for name in CSDID_METHODS if name in opts]
    if bare and not second:
        # csdid's syntax ends in `*`, so a method written as a bare option
        # (as drdid takes it) is accepted and discarded: the fit is the
        # one method() or the default selects.
        notes.append(
            f"csdid takes the estimator as method(); the bare option "
            f"{', '.join(bare)} is accepted by csdid and has no effect, so "
            f"the call is method({method}), as Stata runs it."
        )
    elif bare:
        lost.extend(bare)
    args["parity"] = "csdid2" if second else "stata"
    if second:
        opts.get("long"), opts.get("long2")  # accepted by csdid2, no effect
        args["base_period"] = "varying" if "short" in opts else "universal"
    else:
        if "long" in opts:
            lost.append("long")
            notes.append(
                "csdid `long` flips the sign of the pre-treatment cells, which "
                "sp.callaway_santanna does not mirror; translated as `long2`."
            )
        args["base_period"] = (
            "universal" if "long2" in opts or "long" in lost else "varying"
        )
    if "notyet" in opts:
        if second and "asinr" in opts:
            return _emit_error(
                "csdid2 stops with a conformability error on `notyet asinr` "
                "(version 1.3), so there is no result to reproduce. `csdid` "
                "has the option, and so does "
                "sp.callaway_santanna(notyet_cutoff='asinr').",
                command=command,
                suggestions=[],
            )
        args["control_group"] = "notyettreated"
        args["notyet_cutoff"] = "asinr" if "asinr" in opts else "cohort"
    else:
        opts.get("asinr")  # no effect without notyet
    # Neither program drops a control for a high propensity score unless
    # csdid's pscoretrim() says so; sp.callaway_santanna's default is 0.995,
    # R did's.
    args["pscore_trim"] = 1.0
    trim = None if second else opts.get("pscoretrim")
    if trim is not None:
        try:
            args["pscore_trim"] = float(trim or "")
        except ValueError:
            lost.append("pscoretrim")
            notes.append(f"pscoretrim({trim}) is not a number.")
    cluster = opts.get("cluster")
    if cluster:
        args["clustervars"] = cluster.split()[0]
    if not i:
        args["panel"] = False
    weighted = cmd.weight is not None
    if cmd.weight is not None and not second and cmd.weight[0] != "iw":
        return _emit_error(
            "csdid takes [iw=] only and stops on any other weight; csdid2 "
            "takes [pw=].",
            command=command,
            suggestions=[],
        )
    if weighted and not second and i:
        args["weights_period"] = "earlier"
    agg = (opts.get("agg") or "attgt").split()[0].lower()
    if agg not in (*_AGGREGATIONS, "attgt"):
        return _emit_error(
            f"{command} agg({agg}) is not translated; the aggregations are "
            "attgt, simple, group, calendar and event.",
            command=command,
            suggestions=[],
        )
    if second:
        notes.extend(_csdid2_differences(method, xs, panel=bool(i), weighted=weighted))

    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit(
        "callaway_santanna", args, f"sp.callaway_santanna(data=df, {kw})", notes
    )
    out["untranslated_options"] = lost
    out["iweight_is_sampling"] = True
    out["rows_need"] = [g]
    if agg != "attgt":
        out["postprocess"] = {
            "tool": "estat",
            "arguments": {"test": agg, "print_results": False},
            "returned": True,
        }
    if second:
        defaults = (
            "csdid2 defaults written out: base_period='universal' (long gaps) "
            "unless short; notyet_cutoff='cohort'; pscore_trim=1.0 (no control "
            "is dropped for a high propensity score)."
        )
    else:
        defaults = (
            "csdid defaults written out: base_period='varying' (short gaps) "
            "unless long2; notyet_cutoff='cohort' unless asinr; "
            "pscore_trim=1.0 (csdid drops no control for a high propensity "
            "score unless pscoretrim() says so). csdid's method(ipw) is "
            "estimator='ipw_abadie'."
        )
    out["semantics"] = [
        defaults,
        f"Stata leaves out the rows where {g} is missing, and never-treated "
        f"units are {g} = 0. sp.stata(line, data=df) does the same; the "
        "sp.callaway_santanna call reads a missing cohort as never treated.",
    ]
    return out


def _csdid2_differences(
    method: str, xs: List[str], *, panel: bool, weighted: bool
) -> List[str]:
    """Where csdid2's standard errors are its own (csdid and R DRDID agree
    with StatsPAI)."""
    notes = []
    if not panel and (method == "reg" or not xs):
        notes.append(
            "Without ivar(), csdid2's standard errors for method(reg), and for "
            "every method without covariates, are smaller than these: it "
            "scales the comparison rows by the whole subsample instead of "
            "their own cell. csdid and R DRDID give the standard errors of "
            "this call; the estimates are the same."
        )
    if panel and weighted and method == "dripw" and xs:
        notes.append(
            "With weights and covariates, csdid2's method(dripw) differs from "
            "csdid, R DRDID and this call: by about 1e-7 in the estimates and "
            "up to 5% in the standard errors on the test data. Its other "
            "methods agree."
        )
    return notes
