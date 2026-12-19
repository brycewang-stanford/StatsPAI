"""Translation of StataNow's ``xtswitchdid`` to ``sp.did_multiplegt_dyn``.

Written from the manual entry ([CAUSAL] xtswitchdid); the numbers it prints
are reproduced in ``tests/external_parity/test_xtswitchdid_manual.py``.
Registered through ``_stata_did.HANDLERS``.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ._stata import _emit, _emit_error, _equations
from ._stata_lexer import StataCommand
from ._stata_panel import _NEEDS_PANEL, _panel_of

__all__ = ["HANDLERS"]

_NAME = "xtswitchdid"

#: Options that change the numbers and have no counterpart in the call.
_LOST = {
    "path": (
        "path(): sp.did_multiplegt_dyn selects the k most frequent treatment "
        "paths with by_path=k, not one given path."
    ),
    "nolistwise": (
        "nolistwise: the handling of rows with a missing outcome or covariate "
        "has not been compared with sp.did_multiplegt_dyn."
    ),
}


def _refuse(message: str) -> Dict[str, Any]:
    return _emit_error(f"{_NAME}: {message}", command=_NAME, suggestions=[])


def _h_xtswitchdid(cmd: StataCommand) -> Dict[str, Any]:
    """``xtswitchdid (y [x]) (d), group(g) neffects(#) [...]`` ->
    ``sp.did_multiplegt_dyn``.

    ``neffects(k)`` is ``dynamic=k-1`` (exposure 1 is horizon 0). The command
    normalizes unless ``raw`` is given. ``group()`` must be the panel
    variable: a coarser group is fitted on cell means, which a single call
    cannot express.
    """
    eqs = _equations(list(cmd.varlist))
    if eqs is None or len(eqs) != 2 or any(words for _, words in eqs):
        return _refuse("expected `xtswitchdid (y [x]) (treatment), group(g)`.")
    (outcome, _), (treatment, _) = eqs
    if not outcome or len(treatment) != 1:
        return _refuse("expected one outcome and one treatment variable.")
    if any(ch in v for v in [*outcome, *treatment] for ch in ".#():*"):
        return _refuse("only plain variable names are translated.")
    opts = cmd.options
    group = (opts.get("group") or "").strip()
    if not group:
        return _refuse("group() is required.")
    unit, time = _panel_of(cmd)
    if "<" not in unit and unit != group:
        return _refuse(
            f"group({group}) is coarser than the panel variable {unit}. The "
            f"command then fits {group}-by-period means, weighted by the "
            "number of panels. Collapse the data to those means first, and "
            "pass the number of panels as weights=."
        )
    raw_n = opts.get("neffects")
    if raw_n is None:
        return _refuse(
            "without neffects() the command estimates every exposure the data "
            "allow, which the command line alone does not say. Add "
            "neffects(#); the number of periods minus one is the maximum."
        )
    if not raw_n.strip().isdigit() or int(raw_n) < 1:
        return _refuse(f"neffects({raw_n}) is not a positive integer.")

    notes: List[str] = [_NEEDS_PANEL] if "<" in time else []
    lost: List[str] = []
    args: Dict[str, Any] = {
        "y": outcome[0],
        "group": group,
        "time": time,
        "treatment": treatment[0],
        "dynamic": int(raw_n) - 1,
        "se_method": "analytic",
        "aggregation": "switchers",
    }
    semantics = [
        "Exposure k of the command is horizon k-1 in result.detail. "
        "`estat total` is the result's estimate.",
        "The command drops incomplete rows but keeps the calendar; "
        "sp.did_multiplegt_dyn ranks the periods. If a whole period is "
        "missing, keep its rows with the outcome missing and the treatment "
        "filled in.",
    ]
    if "raw" not in opts:
        args["normalized"] = True
        semantics.append(
            "The normalizing dose of the command sums the treatment over "
            "complete rows; ours also counts known treatments of rows whose "
            "outcome is missing. Without missing values the two are equal."
        )
    if len(outcome) > 1:
        args["controls"] = list(outcome[1:])
    for option, argument, mapping in (
        ("switchgroup", "switchers", {"all": None, "in": "in", "out": "out"}),
        ("controlgroup", "control", {"all": None, "never": "never_treated"}),
    ):
        value = opts.get(option)
        if value is None:
            continue
        if value.strip() not in mapping:
            return _refuse(f"{option}({value}) is not one of {', '.join(mapping)}.")
        target = mapping[value.strip()]
        if target is not None:
            args[argument] = target
    if "commonswitchers" in opts:
        args["same_switchers"] = True
        semantics.append(
            "commonswitchers asks that the last exposure be estimable; "
            "same_switchers=True asks it of every exposure. They differ only "
            "for switchers with a missing outcome in between."
        )
    supergroup = (opts.get("supergroup") or "").strip()
    if supergroup:
        if len(outcome) > 1:
            lost.append("supergroup")
            notes.append(
                "supergroup() with covariates: the command estimates one "
                "covariate slope per initial treatment across supergroups; "
                "trends_nonparam= estimates it within each, so the effects "
                "differ."
            )
        else:
            args["trends_nonparam"] = [supergroup]
    vce = (opts.get("vce") or "").split()
    if vce and vce[0] == "cluster" and len(vce) == 2:
        if vce[1] != group:
            args["cluster"] = vce[1]
    elif vce and vce != ["robust"]:
        lost.append("vce")
        notes.append(
            f"vce({opts.get('vce')}) is not translated; vce(robust) and "
            "vce(cluster c) are."
        )
    for option, why in _LOST.items():
        if option in opts:
            lost.append(option)
            notes.append(why)
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit(
        "did_multiplegt_dyn",
        args,
        f"sp.did_multiplegt_dyn(data=df, {kw})",
        notes,
        semantics=semantics,
    )
    out["untranslated_options"] = lost
    return out


HANDLERS = {_NAME: _h_xtswitchdid}
