"""Translations of the user-written difference-in-differences commands.

``csdid`` and ``csdid2`` map to ``sp.callaway_santanna`` (handlers in
``_stata_csdid``); ``drdid`` to ``sp.drdid``; ``fuzzydid`` to ``sp.fuzzy_did`` (handler
in ``_stata_fuzzydid``); ``xtswitchdid`` to ``sp.did_multiplegt_dyn``
(``_stata_switchdid``); ``did2s`` to the general form of
``sp.gardner_did``; ``jwdid`` to ``sp.jwdid``; ``csdid_estat`` and the
``estat simple | group | calendar | event`` that both ``csdid`` and ``jwdid``
define map to ``sp.estat``, which aggregates with the conventions of the
command the result came from.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional

from ._stata import _emit, _emit_error, _expand_abbreviations, _numlist
from ._stata_csdid import _h_csdid, _h_csdid2
from ._stata_fuzzydid import _h_fuzzydid
from ._stata_lexer import StataCommand
from ._stata_switchdid import _h_xtswitchdid

__all__ = ["HANDLERS", "POSTEST", "did_aggregation"]

#: drdid's estimator flags -> ``sp.drdid`` arguments. The command's default
#: is ``drimp``; ``sp.drdid``'s defaults are the same estimator, and are
#: written out so the call does not depend on them.
_DRDID_METHODS: Dict[str, Dict[str, Any]] = {
    "drimp": {"est_method": "dr", "method": "imp"},
    "dripw": {"est_method": "dr", "method": "trad"},
    "reg": {"est_method": "reg"},
    "stdipw": {"est_method": "ipw", "normalized": True},
    "ipw": {"est_method": "ipw", "normalized": False},
}

_AGGREGATIONS = ("simple", "group", "calendar", "event")
_CELL_TABLES = ("pretrend", "attgt")

#: dripw (with or without rc1) on repeated cross-sections: the translation
#: reproduces the SE Stata prints; the note says what the default would give.
_DRIPW_RC_SE_NOTE = (
    "Standard error of dripw on repeated cross-sections: the call passes "
    "variance_convention='reference', which reproduces the SE Stata's drdid "
    "prints (it carries the estimation effect of the pre-period comparison "
    "regression with the opposite sign). StatsPAI's default, "
    "variance_convention='delta' (the influence function of Sant'Anna and "
    "Zhao 2020, Appendix B; the default since 1.40.0), gives the "
    "asymptotically correct SE when the propensity model is misspecified "
    "(95% interval coverage 0.95 against 0.81 for the reference SE in a "
    "Monte Carlo); drop the argument to use it. The ATT is the same."
)


def _plain_names(names: List[str], command: str) -> Optional[Dict[str, Any]]:
    for name in names:
        if any(ch in name for ch in ".#():*"):
            return _emit_error(
                f"{command}: the factor-variable term {name!r} is not "
                "translated; create the indicator columns first and list them.",
                command=command,
                suggestions=[],
            )
    return None


def _h_drdid(cmd: StataCommand) -> Dict[str, Any]:
    """``drdid y [x], [ivar(id)] time(t) treatment(d) [estimator]`` ->
    ``sp.drdid``.

    With ``ivar()`` the data are a two-period panel; without it, repeated
    cross-sections. ``all`` prints the five estimators side by side, which
    is five calls, and ``ipwra`` has no counterpart: both are refused.
    """
    if not cmd.varlist:
        return _emit_error("drdid requires an outcome variable", command="drdid")
    opts = cmd.options
    y, xs = cmd.varlist[0], list(cmd.varlist[1:])
    bad = _plain_names(xs, "drdid")
    if bad:
        return bad
    time, treat = opts.get("time"), opts.get("treatment")
    if not time or not treat:
        return _emit_error(
            "drdid needs `time(<period variable>)` and "
            "`treatment(<treated-group indicator>)`.",
            command="drdid",
        )
    if "all" in opts:
        if any(name in opts for name in (*_DRDID_METHODS, "rc1")):
            return _emit_error(
                "drdid: all is every estimator; it does not combine with "
                "another estimator option.",
                command="drdid",
            )
        all_args: Dict[str, Any] = {
            "y": y,
            "treat": treat.split()[0],
            "time": time.split()[0],
        }
        if xs:
            all_args["covariates"] = xs
        if opts.get("ivar"):
            all_args["id"] = (opts.get("ivar") or "").split()[0]
        all_args["est_method"] = "all"
        lost_all: List[str] = []
        notes_all: List[str] = []
        if not opts.get("ivar"):
            all_args["variance_convention"] = "reference"
            notes_all.append(_DRIPW_RC_SE_NOTE)
        raw = opts.get("pscoretrim")
        if raw is not None:
            try:
                all_args["trim_level"] = float(raw)
            except ValueError:
                lost_all.append("pscoretrim")
                notes_all.append(f"pscoretrim({raw}) is not a number.")
        kw = ", ".join(f"{k}={v!r}" for k, v in all_args.items())
        out = _emit("drdid", all_args, f"sp.drdid(data=df, {kw})", notes_all)
        out["untranslated_options"] = lost_all
        out["semantics"] = [
            "The estimators are the rows of result.detail; the result "
            "itself is drimp. On a panel Stata also prints sipwra, which "
            "sp.drdid does not have."
        ]
        return out
    if "ipwra" in opts:
        return _emit_error(
            "drdid, ipwra (inverse-probability-weighted regression "
            "adjustment) has no sp.drdid estimator; the doubly robust ones "
            "are drimp and dripw.",
            command="drdid",
            suggestions=[],
        )
    chosen = [name for name in _DRDID_METHODS if name in opts]
    if len(chosen) > 1:
        return _emit_error(
            f"drdid: only one estimator may be selected, got {chosen}.",
            command="drdid",
        )
    method = chosen[0] if chosen else "drimp"
    args: Dict[str, Any] = {
        "y": y,
        "treat": treat.split()[0],
        "time": time.split()[0],
    }
    if xs:
        args["covariates"] = xs
    ivar = opts.get("ivar")
    if ivar:
        args["id"] = ivar.split()[0]
    args.update(_DRDID_METHODS[method])
    notes: List[str] = []
    lost: List[str] = []
    if "rc1" in opts:
        if ivar or args["est_method"] != "dr":
            lost.append("rc1")
            notes.append(
                "rc1 selects the not-locally-efficient doubly robust "
                "estimator for repeated cross-sections; it does not apply "
                "to this call."
            )
        else:
            args["locally_efficient"] = False
    raw_trim = opts.get("pscoretrim")
    if raw_trim is not None:
        try:
            args["trim_level"] = float(raw_trim)
        except ValueError:
            lost.append("pscoretrim")
            notes.append(f"pscoretrim({raw_trim}) is not a number.")
    if not ivar and args.get("est_method") == "dr" and args.get("method") == "trad":
        args["variance_convention"] = "reference"
        notes.append(_DRIPW_RC_SE_NOTE)
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("drdid", args, f"sp.drdid(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    out["semantics"] = [
        "drdid needs exactly two periods in the estimation sample; the "
        "later one is the post-treatment period."
        + (
            ""
            if chosen
            else " No estimator was named, so this is drdid's default, drimp."
        )
    ]
    return out


def _h_jwdid(cmd: StataCommand) -> Dict[str, Any]:
    """``jwdid y [x], ivar(id) tvar(t) gvar(g) [never method() hettype()]``
    -> ``sp.jwdid``, whose result is the fit followed by ``estat simple``."""
    if not cmd.varlist:
        return _emit_error("jwdid requires an outcome variable", command="jwdid")
    opts = cmd.options
    y, xs = cmd.varlist[0], list(cmd.varlist[1:])
    ivar = opts.get("ivar")
    tvar = opts.get("tvar") or opts.get("time")
    gvar = opts.get("gvar")
    trtvar = opts.get("trtvar")
    if trtvar is not None:
        return _emit_error(
            "jwdid, trtvar() builds the cohort from a treatment indicator; "
            "sp.jwdid takes the first-treatment period. Create it "
            "(the first period with the indicator on, 0 if never) and pass "
            "it as gvar().",
            command="jwdid",
            suggestions=[],
        )
    if not (ivar and tvar and gvar):
        return _emit_error(
            "jwdid translation needs `ivar()`, `tvar()` and `gvar()`. "
            "Without ivar() jwdid uses cohort instead of unit fixed "
            "effects, which is sp.etwfe(fe='cohort').",
            command="jwdid",
        )
    args: Dict[str, Any] = {
        "y": y,
        "ivar": ivar.split()[0],
        "tvar": tvar.split()[0],
        "gvar": gvar.split()[0],
    }
    if xs:
        args["x"] = xs
    notes: List[str] = []
    lost: List[str] = []
    method = opts.get("method")
    if method is not None:
        head = method.replace(",", " ").split()
        if len(head) == 1 and head[0].lower() in {
            "regress",
            "reghdfe",
            "ppmlhdfe",
            "poisson",
            "logit",
        }:
            name = head[0].lower()
            if name != "reghdfe":
                args["method"] = name
        else:
            lost.append("method")
            notes.append(
                f"method({method}): only regress, ppmlhdfe, poisson and "
                "logit, without options of their own, are translated."
            )
    if "never" in opts:
        args["never"] = True
    hettype = opts.get("hettype")
    if hettype is not None:
        args["hettype"] = hettype.strip().lower()
    exovar = opts.get("exovar")
    if exovar:
        args["exovar"] = exovar.split()
    cluster = opts.get("cluster")
    if cluster:
        args["cluster"] = cluster.split()[0]
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("jwdid", args, f"sp.jwdid(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    out["semantics"] = [
        "The result's estimate is jwdid followed by `estat simple`; "
        "`estat event | group | calendar` aggregate the same fit."
    ]
    return out


_FE_TERM = re.compile(r"^i\.([^\W\d]\w*)(?:#i\.([^\W\d]\w*))?$")
_NAME = re.compile(r"^[^\W\d]\w*$")
_STAGE2_FACTOR = re.compile(r"^i(?:b\d+)?\.[^\W\d]\w*$")


def _h_did2s(cmd: StataCommand) -> Dict[str, Any]:
    """``did2s y, first_stage() second_stage() treatment(D) cluster(c)
    [unit(u)]`` -> ``sp.gardner_did`` in its general form.

    ``unit(u)`` demeans within ``u`` on the untreated rows, which is a unit
    fixed effect in the first stage. A second stage that is the treatment
    dummy itself is the static ATT and is left to the default.
    """
    from ._stata import _expand_abbreviations

    if len(cmd.varlist) != 1:
        return _emit_error("did2s takes one outcome variable", command="did2s")
    opts = cmd.options
    first, second = opts.get("first_stage"), opts.get("second_stage")
    treat, cluster = opts.get("treatment"), opts.get("cluster")
    if not (first and second and treat and cluster):
        return _emit_error(
            "did2s needs first_stage(), second_stage(), treatment() and " "cluster().",
            command="did2s",
        )
    treat = treat.split()[0]
    fe: List[str] = []
    unit = opts.get("unit")
    if unit:
        fe.append(unit.split()[0])
    err, first_tokens = _expand_abbreviations(first.split(), cmd.columns)
    if err:
        return _emit_error(f"did2s first_stage(): {err}", command="did2s")
    controls: List[str] = []
    for tok in first_tokens:
        m = _FE_TERM.match(tok)
        if m:
            spec = m.group(1) if m.group(2) is None else f"{m.group(1)}#{m.group(2)}"
            if spec not in fe:
                fe.append(spec)
        elif _NAME.match(tok):
            controls.append(tok)
        else:
            return _emit_error(
                f"did2s first_stage(): the term {tok!r} is not translated; "
                "fixed effects `i.x`, cells `i.a#i.b` and plain covariates "
                "are.",
                command="did2s",
                suggestions=[],
            )
    # Stata reads `ib0. x` as `ib0.x`
    second = re.sub(r"\b(i(?:b\d+)?\.)\s+(?=[^\W\d])", r"\1", second)
    err, second_tokens = _expand_abbreviations(second.split(), cmd.columns)
    if err:
        return _emit_error(f"did2s second_stage(): {err}", command="did2s")
    for tok in second_tokens:
        if not (_NAME.match(tok) or _STAGE2_FACTOR.match(tok)):
            return _emit_error(
                f"did2s second_stage(): the term {tok!r} is not translated; "
                "columns and `i.x` / `ib<k>.x` are.",
                command="did2s",
                suggestions=[],
            )
    args: Dict[str, Any] = {"y": cmd.varlist[0], "treat": treat, "fe": fe}
    if controls:
        args["controls"] = controls
    if second_tokens not in ([treat], [f"i.{treat}"]):
        args["second_stage"] = second_tokens
    args["cluster"] = cluster.split()[0]
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("gardner_did", args, f"sp.gardner_did(data=df, {kw})")
    out["semantics"] = [
        "The second stage has no intercept. With several second-stage "
        "terms the coefficients are in result.detail and result.estimate "
        "is NaN."
    ]
    return out


def did_aggregation(
    command: str, kind: str, opts: Dict[str, Optional[str]]
) -> Dict[str, Any]:
    """``estat <kind>`` after ``csdid`` / ``jwdid`` -> ``sp.estat(result, kind)``.

    ``pretrend`` and ``attgt`` follow ``csdid`` / ``csdid2`` only. After
    ``jwdid``, ``predict(xb)`` is ``sp.etwfe_emfx(..., scale='link')``, and
    the option ``pretrend`` of ``estat event`` adds a test that the result
    carries (``.pretrend_test()``).

    ``post``, ``estore()``, ``esave()`` and ``replace`` decide where Stata
    keeps the table and are read so they are not reported as lost; the
    aggregated result is what the call returns.
    """
    for name in ("post", "estore", "esave", "replace", "plot"):
        opts.get(name)
    args: Dict[str, Any] = {"test": kind}
    raw = opts.get("window")
    if raw is not None:
        try:
            lo, hi = sorted(int(v) for v in raw.replace(",", " ").split())
        except ValueError:
            return _emit_error(
                f"{command} {kind}: window({raw}) is not two integers.",
                command=command,
                suggestions=[],
            )
        if kind not in ("event", *_CELL_TABLES):
            return _emit_error(
                f"{command} {kind}: window() applies to event, pretrend and attgt.",
                command=command,
                suggestions=[],
            )
        args["window"] = (lo, hi)
    pretest: List[str] = []
    if kind == "event" and "pretrend" in opts:
        pretest.append(
            "The option pretrend prints a joint test that the pre-treatment "
            "effects are zero besides the table: it is .pretrend_test() of "
            "the result this call returns."
        )
    index = kind not in _CELL_TABLES and raw is None
    if index and (opts.get("predict") or "").strip().lower() == "xb":
        args = {"type": kind, "scale": "link"}
        if kind == "event":
            args["include_leads"] = True
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
        return _emit(
            "etwfe_emfx",
            args,
            f"sp.etwfe_emfx(result, {shown})",
            semantics=[
                "predict(xb): effects on the linear index, log points after "
                "a Poisson model. After the linear model they are the ones "
                "of estat without the option; Stata then uses the t "
                "distribution for its p-values and intervals, the normal one "
                "is used here.",
                *pretest,
            ],
        )
    args["print_results"] = False
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
    if kind in _CELL_TABLES:
        return _emit(
            "estat",
            args,
            f"sp.estat(result, {shown})",
            semantics=_cell_table_semantics(kind, windowed=raw is not None),
        )
    semantics = [
        "After sp.callaway_santanna this is sp.aggte with csdid's "
        "conventions (cohort shares held fixed in the group average; "
        "estimated after csdid2); "
        "after sp.jwdid it is sp.etwfe_emfx."
    ]
    if raw is not None:
        semantics.append(_LONG2_WINDOW)
    semantics += pretest
    return _emit(
        "estat",
        args,
        f"sp.estat(result, {shown})",
        semantics=semantics,
    )


_LONG2_WINDOW = (
    "window() counts event times as the output labels them. After "
    "`csdid, long2`, csdid counts the pre-treatment ones one period later "
    "than its own labels: its window(-3 2) lists Tm4 to Tp2, which is "
    "window=(-4, 2) here."
)


def _cell_table_semantics(kind: str, *, windowed: bool) -> List[str]:
    if kind == "attgt":
        out = ["The ATT(g, t) of the sp.callaway_santanna fit, as a table."]
        if windowed:
            out.append(
                "csdid2 lists the cells inside window(); csdid ignores "
                "window() here and lists every cell."
            )
        return out
    out = [
        "The joint test that the pre-treatment ATT(g, t) of the "
        "sp.callaway_santanna fit are zero."
    ]
    if windowed:
        out.append(
            f"{_LONG2_WINDOW} When window() holds no pre-treatment cell, "
            "sp.estat raises; csdid2 then shows the result of the previous "
            "test, if there was one."
        )
    return out


def _h_csdid_estat(cmd: StataCommand) -> Dict[str, Any]:
    """``csdid_estat simple | group | calendar | event | pretrend | attgt
    [, window(a b)]``."""
    if not cmd.varlist:
        return _emit_error(
            "csdid_estat needs a subcommand: simple, group, calendar, event, "
            "pretrend or attgt.",
            command="csdid_estat",
            suggestions=[],
        )
    kind = cmd.varlist[0].lower()
    if kind not in (*_AGGREGATIONS, *_CELL_TABLES) or len(cmd.varlist) > 1:
        return _emit_error(
            f"csdid_estat {' '.join(cmd.varlist)} is not translated; the "
            "subcommands are simple, group, calendar, event, pretrend and "
            "attgt.",
            command="csdid_estat",
            suggestions=[],
        )
    return did_aggregation("csdid_estat", kind, cmd.options)


def _option_varlist(
    cmd: StataCommand, name: str, command: str
) -> "tuple[Optional[Dict[str, Any]], List[str]]":
    """The variables named in a varlist option, wildcards and ranges expanded."""
    raw = cmd.options.get(name)
    if not raw:
        return None, []
    err, names = _expand_abbreviations(raw.split(), cmd.columns)
    if err:
        return _emit_error(f"{command} {name}(): {err}", command=command), []
    bad = _plain_names(names, command)
    return bad, names


def _positional(
    cmd: StataCommand, command: str, labels: str, at_least: int, at_most: int
) -> Optional[Dict[str, Any]]:
    if not at_least <= len(cmd.varlist) <= at_most:
        return _emit_error(
            f"{command} is positional: `{command} {labels}`.", command=command
        )
    return _plain_names(list(cmd.varlist), command)


def _h_twowayfeweights(cmd: StataCommand) -> Dict[str, Any]:
    """``twowayfeweights Y G T D [D0], type(feTR | fdTR) [controls()
    other_treatments() test_random_weights() weight()]`` ->
    ``sp.twowayfeweights``.

    ``type(feS)`` and ``type(fdS)`` have no counterpart and are refused.
    """
    name = "twowayfeweights"
    bad = _positional(cmd, name, "Y G T D [D0]", 4, 5)
    if bad:
        return bad
    opts = cmd.options
    kind = (opts.get("type") or "").strip()
    if kind not in ("feTR", "fdTR"):
        return _emit_error(
            f"twowayfeweights, type({kind}) is not translated: sp.twowayfeweights "
            "has type='feTR' (fixed effects regression) and 'fdTR' (first-"
            "difference regression).",
            command=name,
            suggestions=[],
        )
    y, group, time, treat = cmd.varlist[:4]
    args: Dict[str, Any] = {"y": y, "group": group, "time": time, "treat": treat}
    if kind == "fdTR":
        if len(cmd.varlist) != 5:
            return _emit_error(
                "twowayfeweights, type(fdTR) takes five variables: the first "
                "differences of the outcome and of the treatment, and the "
                "treatment in levels last.",
                command=name,
            )
        args["type"] = "fdTR"
        args["treat_level"] = cmd.varlist[4]
    elif len(cmd.varlist) == 5:
        return _emit_error(
            "twowayfeweights, type(feTR) takes four variables (Y G T D).",
            command=name,
        )
    for option, argument in (
        ("controls", "covariates"),
        ("other_treatments", "other_treatments"),
        ("test_random_weights", "test_random_weights"),
    ):
        bad, names = _option_varlist(cmd, option, name)
        if bad:
            return bad
        if names:
            args[argument] = names
    if opts.get("weight"):
        args["weights"] = (opts.get("weight") or "").split()[0]
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return _emit("twowayfeweights", args, f"sp.twowayfeweights(data=df, {kw})", [])


def _h_did_multiplegt_dyn(cmd: StataCommand) -> Dict[str, Any]:
    """``did_multiplegt_dyn Y G T D, effects() placebo() ...`` ->
    ``sp.did_multiplegt_dyn`` with the analytic variance and the
    switcher-weighted average, which is what the command reports.

    ``effects(k)`` is ``dynamic=k-1``: the command's ``Effect_1`` is the
    effect at the switch period, horizon 0.
    """
    name = "did_multiplegt_dyn"
    bad = _positional(cmd, name, "Y G T D", 4, 4)
    if bad:
        return bad
    opts = cmd.options
    y, group, time, treat = cmd.varlist
    args: Dict[str, Any] = {
        "y": y,
        "group": group,
        "time": time,
        "treatment": treat,
    }
    notes: List[str] = []
    lost: List[str] = []
    for option, default in (("effects", 1), ("placebo", 0)):
        raw = opts.get(option)
        try:
            value = default if raw is None else int(raw)
        except ValueError:
            return _emit_error(
                f"did_multiplegt_dyn, {option}({raw}) is not an integer.",
                command=name,
            )
        if option == "effects":
            if value < 1:
                return _emit_error(
                    "did_multiplegt_dyn, effects() must be at least 1.", command=name
                )
            args["dynamic"] = value - 1
        else:
            args["placebo"] = value
    args["se_method"] = "analytic"
    args["aggregation"] = "switchers"
    switchers = opts.get("switchers")
    if switchers is not None:
        if switchers.strip() in ("in", "out"):
            args["switchers"] = switchers.strip()
        else:
            lost.append("switchers")
            notes.append(f"switchers({switchers}) is neither in nor out.")
    if "only_never_switchers" in opts:
        args["control"] = "never_treated"
    for flag in ("normalized", "same_switchers", "normalized_weights"):
        if flag in opts:
            args[flag] = True
    design = opts.get("design")
    if design is not None:
        share, _, where = design.partition(",")
        try:
            covered = float(share) if share.strip() else 1.0
        except ValueError:
            covered = -1.0
        if 0 < covered <= 1 and where.strip() in ("", "console"):
            args["design"] = covered
        else:
            lost.append("design")
            notes.append(
                f"design({design}): only `design(p, console)` with a share p "
                "is translated; the table is model_info['design']."
            )
    paths = opts.get("by_path")
    if paths is not None:
        if paths.strip().isdigit() and int(paths) > 0:
            args["by_path"] = int(paths)
        else:
            lost.append("by_path")
            notes.append(f"by_path({paths}) is not a number of paths.")
    equal = opts.get("effects_equal")
    if equal is not None:
        text = equal.replace('"', "").strip()
        if text == "all":
            args["effects_equal"] = True
        else:
            bounds = _numlist(text)
            if bounds is None or len(bounds) != 2:
                lost.append("effects_equal")
                notes.append(
                    f"effects_equal({equal}) is neither all nor a pair of bounds."
                )
            else:
                # the command numbers effects from 1, sp horizons from 0
                args["effects_equal"] = (bounds[0] - 1, bounds[1] - 1)
    for option in ("controls", "trends_nonparam"):
        bad, names = _option_varlist(cmd, option, name)
        if bad:
            return bad
        if names:
            args[option] = names
    if opts.get("continuous") is not None:
        try:
            degree = int(opts.get("continuous") or "")
        except ValueError:
            degree = -1
        if degree > 0:
            args["continuous"] = degree
        elif degree != 0:
            lost.append("continuous")
            notes.append(f"continuous({opts.get('continuous')}) is not a degree.")
    if opts.get("weight"):
        args["weights"] = (opts.get("weight") or "").split()[0]
    if opts.get("cluster"):
        args["cluster"] = (opts.get("cluster") or "").split()[0]
    level = opts.get("ci_level")
    if level is not None:
        try:
            args["alpha"] = round(1 - float(level) / 100.0, 10)
        except ValueError:
            lost.append("ci_level")
            notes.append(f"ci_level({level}) is not a number.")
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit(
        "did_multiplegt_dyn", args, f"sp.did_multiplegt_dyn(data=df, {kw})", notes
    )
    out["untranslated_options"] = lost
    out["semantics"] = [
        "Effect_k of the command is relative_time k-1 in "
        "model_info['event_study']; Placebo_k is relative_time -k. "
        "Av_tot_eff is the result's estimate.",
        "On an unbalanced panel with a non-binary treatment the command can "
        "discard a not-yet-switched group as a control because of what its "
        "treatment does after it switches (it drops the periods of a "
        "baseline treatment that have no control, then the groups whose "
        "remaining post-switch treatment averages to their baseline). "
        "sp.did_multiplegt_dyn keeps such a group, so a few switchers more "
        "can have an estimable effect; otherwise the numbers are the same.",
    ]
    return out


def _h_did_multiplegt_stat(cmd: StataCommand) -> Dict[str, Any]:
    """``did_multiplegt_stat Y G T D [, estimator() placebo() exact_match
    switchers() order() noextrapolation]`` -> ``sp.did_multiplegt_stat``.

    The command's default is the doubly robust adjustment, so
    ``exact_match=False`` is written out unless the option is given.
    """
    name = "did_multiplegt_stat"
    if len(cmd.varlist) == 5:
        return _emit_error(
            "did_multiplegt_stat with an instrument (Y G T D Z) is not "
            "translated: sp.did_multiplegt_stat has the AS and the WAS, not "
            "the IV-WAS.",
            command=name,
            suggestions=[],
        )
    bad = _positional(cmd, name, "Y G T D", 4, 4)
    if bad:
        return bad
    opts = cmd.options
    y, group, time, treat = cmd.varlist
    args: Dict[str, Any] = {"y": y, "id": group, "time": time, "treat": treat}
    notes: List[str] = []
    lost: List[str] = []
    asked = (opts.get("estimator") or "").lower().split()
    if set(asked) - {"as", "was"}:
        return _emit_error(
            f"did_multiplegt_stat, estimator({opts.get('estimator')}) is not "
            "translated: sp.did_multiplegt_stat has as and was.",
            command=name,
            suggestions=[],
        )
    if asked:
        args["estimator"] = asked[0] if len(asked) == 1 else tuple(asked)
    if opts.get("placebo") is not None:
        try:
            args["placebo"] = int(opts.get("placebo") or "")
        except ValueError:
            return _emit_error(
                f"{name}, placebo({opts.get('placebo')}) is not an integer.",
                command=name,
            )
    exact = "exact_match" in opts
    args["exact_match"] = exact
    side = opts.get("switchers")
    if side is not None:
        if side.strip() in ("up", "down"):
            args["switchers"] = side.strip()
        else:
            lost.append("switchers")
            notes.append(f"switchers({side}) is neither up nor down.")
    if opts.get("order") is not None:
        try:
            orders = [int(v) for v in (opts.get("order") or "").split()]
        except ValueError:
            orders = []
        if len(orders) in (1, 4):
            args["order"] = orders[0] if len(orders) == 1 else tuple(orders)
        else:
            lost.append("order")
            notes.append(f"order({opts.get('order')}) is not one or four integers.")
    if "noextrapolation" in opts:
        args["extrapolate"] = False
    method = opts.get("estimation_method")
    if method is not None and method.strip().lower() != "dr":
        lost.append("estimation_method")
        notes.append(f"estimation_method({method}): only dr is translated.")
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit(name, args, f"sp.did_multiplegt_stat(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    out["semantics"] = [
        "AS, WAS and their placebos are the rows with level == 'aggregate' "
        "of result.detail."
    ]
    if not exact and (not asked or "as" in asked):
        out["semantics"].append(
            "Without exact_match, the command's AS is this AS times the "
            "period's share of switchers among the units used: it divides "
            "the sum of the slopes by switchers and stayers. The AS here is "
            "the one of the paper; the WAS is the same in both."
        )
    return out


#: What ``did_had, bw_method()`` hands to ``lprobust, bwselect()``.
_DID_HAD_BANDWIDTHS = (
    "mse-dpi",
    "mse-rot",
    "imse-dpi",
    "imse-rot",
    "ce-dpi",
    "ce-rot",
)


def _h_did_had(cmd: StataCommand) -> Dict[str, Any]:
    """``did_had Y G T D, effects() placebo() [kernel() bw_method() dynamic
    trends_lin yatchew level()]`` -> ``sp.did_had``."""
    name = "did_had"
    bad = _positional(cmd, name, "Y G T D", 4, 4)
    if bad:
        return bad
    opts = cmd.options
    y, group, time, treat = cmd.varlist
    args: Dict[str, Any] = {"y": y, "group": group, "time": time, "treat": treat}
    notes: List[str] = []
    lost: List[str] = []
    for option in ("effects", "placebo"):
        raw = opts.get(option)
        if raw is None:
            continue
        try:
            args[option] = int(raw)
        except ValueError:
            return _emit_error(
                f"did_had, {option}({raw}) is not an integer.", command=name
            )
    kernel = opts.get("kernel")
    if kernel is not None:
        short = {
            "epa": "epanechnikov",
            "tri": "triangular",
            "uni": "uniform",
            "gau": "gaussian",
        }
        key = kernel.strip().lower()
        if key in short or key in short.values():
            args["kernel"] = short.get(key, key)
        else:
            lost.append("kernel")
            notes.append(f"kernel({kernel}) is not one of epa, tri, uni, gau.")
    method = opts.get("bw_method")
    if method is not None:
        choice = method.strip().strip('"').lower()
        if choice in _DID_HAD_BANDWIDTHS:
            args["bandwidth"] = choice
        else:
            lost.append("bw_method")
            notes.append(
                f"bw_method({method}) is not one of {', '.join(_DID_HAD_BANDWIDTHS)}."
            )
    for flag in ("dynamic", "trends_lin", "yatchew"):
        if flag in opts:
            args[flag] = True
    level = opts.get("level")
    if level is not None:
        try:
            args["alpha"] = float(level)
        except ValueError:
            lost.append("level")
            notes.append(f"level({level}) is not a number.")
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("did_had", args, f"sp.did_had(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    return out


def _h_did_multiplegt_old(cmd: StataCommand) -> Dict[str, Any]:
    """``did_multiplegt_old Y G T D [, robust_dynamic dynamic() placebo()
    breps() cluster() controls() seed()]`` -> ``sp.did_multiplegt``.

    Without ``robust_dynamic`` this is DID_M with the command's forward-
    difference placebos and, with ``controls()``, the main estimate's slopes
    in the placebos (``placebo_controls='main'``). ``robust_dynamic`` maps to
    ``robust_dynamic=True``, the first-time-switcher DID_l estimators; the
    command itself refuses ``dynamic()`` without it, and so does this
    translation. ``firstdiff_placebo`` maps to ``firstdiff_placebo=True``
    with ``robust_dynamic``; without it the command ignores the option (its
    placebos are first differences already), and so does the translation.
    ``e(effect_average)`` is ``model_info['effect_average']``.
    """
    name = cmd.command
    if cmd.varlist and cmd.varlist[0].startswith("("):
        return _emit_error(
            f"`{cmd.raw.strip()}` names no mode of did_multiplegt: they are "
            "(dyn), (stat), (had) and (old).",
            command=name,
        )
    bad = _positional(cmd, name, "Y G T D", 4, 4)
    if bad:
        return bad
    opts = cmd.options
    robust = "robust_dynamic" in opts
    if not robust and opts.get("dynamic") not in (None, "0"):
        return _emit_error(
            f"{name}, dynamic() requires robust_dynamic (the command refuses "
            "it otherwise). Add robust_dynamic, or use `did_multiplegt_dyn Y "
            "G T D, effects() placebo()`, which translates to "
            "sp.did_multiplegt_dyn.",
            command=name,
            suggestions=["did_multiplegt_dyn"],
        )
    y, group, time, treat = cmd.varlist
    args: Dict[str, Any] = {
        "y": y,
        "group": group,
        "time": time,
        "treatment": treat,
    }
    notes: List[str] = []
    if name == "did_multiplegt":
        notes.append(
            "did_multiplegt without a mode is the command as it was before "
            "its modes, now `did_multiplegt (old)`; the current version on "
            "SSC stops and asks for one. Its authors recommend "
            "`did_multiplegt (dyn)` (sp.did_multiplegt_dyn) for an outcome "
            "that can depend on past treatments."
        )
    if robust:
        args["robust_dynamic"] = True
        if "firstdiff_placebo" in opts:
            args["firstdiff_placebo"] = True
    else:
        # the command's placebos are forward differences
        args["placebo_sign"] = "r"
        if "firstdiff_placebo" in opts:
            notes.append(
                "firstdiff_placebo without robust_dynamic changes nothing in "
                "the command (checked in Stata 18: identical placebos); the "
                "placebos are first differences already, so it is dropped."
            )
    lost: List[str] = []
    for option, argument, default in (
        ("placebo", "placebo", None),
        ("dynamic", "dynamic", None),
        ("breps", "n_boot", 50),
        ("seed", "seed", None),
    ):
        raw = opts.get(option)
        if raw is None:
            if default is not None:
                args[argument] = default
            continue
        try:
            args[argument] = int(raw)
        except ValueError:
            lost.append(option)
            notes.append(f"{option}({raw}) is not an integer.")
    bad, names = _option_varlist(cmd, "controls", name)
    if bad:
        return bad
    if names:
        args["controls"] = names
        if not robust and args.get("placebo"):
            # the command's placebos reuse the main estimate's slopes
            args["placebo_controls"] = "main"
    if opts.get("cluster"):
        args["cluster"] = (opts.get("cluster") or "").split()[0]
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit("did_multiplegt", args, f"sp.did_multiplegt(data=df, {kw})", notes)
    out["untranslated_options"] = lost
    out["semantics"] = [
        "Standard errors are from a cluster bootstrap, as the command's: "
        "they agree with Stata's up to the draws, not digit by digit."
    ]
    if robust and args.get("dynamic"):
        out["semantics"].append(
            "e(effect_average) is result.model_info['effect_average']."
        )
    return out


HANDLERS: Dict[str, Callable[[StataCommand], Dict[str, Any]]] = {
    "csdid": _h_csdid,
    "csdid2": _h_csdid2,
    "did2s": _h_did2s,
    "twowayfeweights": _h_twowayfeweights,
    "did_multiplegt_dyn": _h_did_multiplegt_dyn,
    "did_multiplegt_stat": _h_did_multiplegt_stat,
    "did_had": _h_did_had,
    "did_multiplegt": _h_did_multiplegt_old,
    "did_multiplegt_old": _h_did_multiplegt_old,
    "drdid": _h_drdid,
    "jwdid": _h_jwdid,
    "csdid_estat": _h_csdid_estat,
    "csdid2_estat": _h_csdid_estat,
    "fuzzydid": _h_fuzzydid,
    "xtswitchdid": _h_xtswitchdid,
}
POSTEST: FrozenSet[Callable[[StataCommand], Dict[str, Any]]] = frozenset(
    {_h_csdid_estat}
)
