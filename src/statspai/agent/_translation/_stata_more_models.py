"""Translations of single-equation commands added in batch 7 (2026-12).

* ``hetregress y x, het(z) [twostep]`` -> ``sp.hetregress`` (Stata 18,
  ML and two-step, 1e-6 / 1e-8: ``test_hetregress_stata_parity.py``).
* ``asclogit y x, case() alternatives() casevars() basealternative()`` and
  ``cmclogit`` -> ``sp.clogit(alt=, case_vars=, base=)``. The base is
  written out: Stata 18 takes the first alternative in sort order when
  ``basealternative()`` is not given (checked on Stata 18 MP with the most
  chosen alternative not the first one).
* The count models of ``sp.count_reg``'s family: ``gnbreg``, ``gpoisson``,
  ``cpoisson``, ``tnbreg [, dispersion()]``, ``qcount``.
* ``xtscc y x [, fe lag(#)]`` (Hoechle) -> ``sp.panel(robust='driscoll-
  kraay', dk_lags=, ssc='stata')``, the panel declared by ``xtset``.
* ``cointreg y x, est() kernel() bwidth() bmeth()`` (Wang and Wu, st0272) ->
  ``sp.cointreg``. The command's own default bandwidth rule
  (``bmeth(neweyw)``) is computed differently and is refused; ``dlead()`` /
  ``dlag()`` are swapped in the command (its ``dlead`` counts lags).
* ``hegy4`` -> ``sp.hegy_test(period=4)``, ``lomodrs`` ->
  ``sp.rescaled_range_test``, ``alpha`` -> ``sp.cronbach_alpha``,
  ``orthpoly`` -> ``sp.orthpoly``, ``orthog`` -> ``sp.orthog``.

Every handler reads options by their full name (abbreviations are expanded
before, :mod:`._stata_options`); what it cannot carry over is refused or
listed in ``untranslated_options``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ._stata import _build_formula, _emit, _emit_error, _split_varlist_y_x
from ._stata_lexer import StataCommand

__all__ = ["HANDLERS"]

_NAME = re.compile(r"[A-Za-z_]\w*\Z")


def _pairs(lead: List[str], args: Dict[str, Any], skip: tuple = ()) -> str:
    return ", ".join(lead + [f"{k}={v!r}" for k, v in args.items() if k not in skip])


def _plain(words: List[str]) -> bool:
    return all(_NAME.match(w) for w in words)


def _vce(
    cmd: StataCommand, args: Dict[str, Any], allowed: tuple = ("oim", "opg")
) -> Optional[str]:
    """``robust`` / ``vce(robust | cluster c | oim | opg)`` into ``vce=`` /
    ``cluster=``; the text of anything else."""
    opts = cmd.options
    words = str(opts.get("vce") or "").split()
    head = words[0].lower() if words else ""
    cluster = opts.get("cluster")
    if head == "cluster" and len(words) == 2:
        cluster = words[1]
    elif head == "cluster":
        return " ".join(words)
    if cluster:
        args["vce"] = "cluster"
        args["cluster"] = str(cluster).split()[0]
    elif "robust" in opts or head == "robust":
        args["vce"] = "robust"
    elif head in allowed:
        args["vce"] = head
    elif head:
        return " ".join(words)
    return None


def _offsets(cmd: StataCommand, args: Dict[str, Any]) -> None:
    for name in ("exposure", "offset"):
        value = cmd.options.get(name)
        if value:
            args[name] = str(value).strip()


# ---------------------------------------------------------------- hetregress
def _h_hetregress(cmd: StataCommand) -> Dict[str, Any]:
    """``hetregress y x [, het(z) twostep noconstant vce()]``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("hetregress requires an outcome", command="hetregress")
    opts = cmd.options
    het = str(opts.get("het") or "").split()
    if not _plain(het):
        return _emit_error(
            f"hetregress: het({' '.join(het)}) takes plain variable names here; "
            "create factor or operator terms as columns first",
            command="hetregress",
            suggestions=["hetregress"],
        )
    formula = _build_formula(y, xs)
    args: Dict[str, Any] = {"formula": formula}
    if het:
        args["het"] = het
    if "twostep" in opts:
        args["method"] = "twostep"
    if "noconstant" in opts:
        args["noconstant"] = True
    bad = _vce(cmd, args, ("oim",))
    if bad is not None or (args.get("method") == "twostep" and "vce" in args):
        return _emit_error(
            f"hetregress: vce({bad or args.get('vce')}) is not translated"
            + (" with twostep" if args.get("method") == "twostep" else ""),
            command="hetregress",
            suggestions=["hetregress"],
        )
    semantics = [
        "Coefficients: the mean equation, then lnsigma2:<z> and "
        "lnsigma2:Intercept, the variance equation Stata labels lnsigma2."
    ]
    code = f"sp.hetregress({_pairs(['data=df'], args)})"
    return _emit("hetregress", args, code, semantics=semantics)


# ---------------------------------------------------------- asclogit / cm
def _base_value(text: str) -> Any:
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() else number


def _choice(cmd: StataCommand, case: str, alt: str) -> Dict[str, Any]:
    name = cmd.command
    if not cmd.varlist:
        return _emit_error(f"{name} requires an outcome", command=name)
    y, alt_vars = cmd.varlist[0], list(cmd.varlist[1:])
    opts = cmd.options
    case_vars = str(opts.get("casevars") or "").split()
    if not _plain(alt_vars + case_vars):
        return _emit_error(
            f"{name}: factor-variable and operator terms are not translated; "
            "create the columns first",
            command=name,
            suggestions=["clogit"],
        )
    args: Dict[str, Any] = {"y": y, "x": alt_vars, "group": case, "alt": alt}
    if case_vars:
        args["case_vars"] = case_vars
    base = opts.get("basealternative")
    semantics: List[str] = []
    if base:
        args["base"] = _base_value(str(base).strip())
    else:
        semantics.append(
            "Base alternative: the first in sort order, Stata 18's default "
            "(also when another alternative is chosen more often)."
        )
    if "noconstant" in opts:
        args["alt_constants"] = False
    vce = str(opts.get("vce") or "").strip().lower()
    if "robust" in opts or vce == "robust":
        args["robust"] = "robust"
    elif vce not in ("", "oim"):
        return _emit_error(
            f"{name}: vce({vce}) is not translated",
            command=name,
            suggestions=["clogit"],
        )
    semantics.append(
        "Case-specific coefficients are named <alternative>:<var> and the "
        "constants <alternative>:Intercept (Stata's <alternative>:_cons)."
    )
    code = f"sp.clogit({_pairs(['data=df'], args)})"
    return _emit("clogit", args, code, semantics=semantics)


def _h_asclogit(cmd: StataCommand) -> Dict[str, Any]:
    """``asclogit y x, case(id) alternatives(alt) [casevars() ...]``."""
    case = str(cmd.options.get("case") or "").strip()
    alt = str(cmd.options.get("alternatives") or "").strip()
    if not case or not alt:
        return _emit_error(
            "asclogit requires case() and alternatives()",
            command="asclogit",
            suggestions=["clogit"],
        )
    return _choice(cmd, case, alt)


def _h_cmclogit(cmd: StataCommand) -> Dict[str, Any]:
    """``cmclogit y x [, casevars() ...]``; the case and alternative
    variables come from ``cmset``, which sp.stata reads."""
    out = _choice(cmd, "<cmset caseid>", "<cmset altvar>")
    if out.get("ok"):
        out.setdefault("notes", []).append(
            "The case and alternative variables are declared by `cmset caseid "
            "altvar` in another line: replace <cmset caseid> and <cmset "
            "altvar>. sp.stata reads the cmset line."
        )
        out["untranslated_options"] = ["cmset"]
    return out


# --------------------------------------------------------------- count models
def _count(cmd: StataCommand, tool: str, extra: Dict[str, Any]) -> Dict[str, Any]:
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error(f"{cmd.command} requires an outcome", command=cmd.command)
    formula = _build_formula(y, xs)
    if "noconstant" in cmd.options:
        formula += " - 1"
    args: Dict[str, Any] = {"formula": formula, **extra}
    _offsets(cmd, args)
    bad = _vce(cmd, args)
    if bad is not None:
        return _emit_error(
            f"{cmd.command}: vce({bad}) is not translated",
            command=cmd.command,
            suggestions=[tool],
        )
    # sp.tnbreg takes data first: formula by keyword works for all five
    lead = [f"formula={formula!r}", "data=df"]
    code = f"sp.{tool}({_pairs(lead, args, ('formula',))})"
    return _emit(tool, args, code)


def _h_gnbreg(cmd: StataCommand) -> Dict[str, Any]:
    lnalpha = str(cmd.options.get("lnalpha") or "").split()
    if not _plain(lnalpha):
        return _emit_error(
            "gnbreg: lnalpha() takes plain variable names here",
            command="gnbreg",
            suggestions=["gnbreg"],
        )
    return _count(cmd, "gnbreg", {"lnalpha": lnalpha} if lnalpha else {})


def _h_gpoisson(cmd: StataCommand) -> Dict[str, Any]:
    return _count(cmd, "gpoisson", {})


def _limit(text: Optional[str]) -> Any:
    if text is None or not str(text).strip():
        return None
    word = str(text).strip()
    try:
        number = float(word)
    except ValueError:
        return word
    return int(number) if number.is_integer() else number


def _h_cpoisson(cmd: StataCommand) -> Dict[str, Any]:
    extra = {}
    for name in ("ll", "ul"):
        value = _limit(cmd.options.get(name))
        if value is not None:
            extra[name] = value
    if not extra:
        return _emit_error(
            "cpoisson: give ll() or ul() (without them the model is poisson)",
            command="cpoisson",
            suggestions=["poisson"],
        )
    return _count(cmd, "cpoisson", extra)


def _h_tnbreg(cmd: StataCommand) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    ll = _limit(cmd.options.get("ll"))
    if ll is not None:
        if not isinstance(ll, int):
            return _emit_error(
                f"tnbreg: ll({ll}) must be a number here",
                command="tnbreg",
                suggestions=["tnbreg"],
            )
        extra["ll"] = ll
    disp = str(cmd.options.get("dispersion") or "").strip().lower()
    if disp:
        word = "constant" if "constant".startswith(disp) and len(disp) >= 1 else ""
        word = word or ("mean" if "mean".startswith(disp) else "")
        if not word:
            return _emit_error(
                f"tnbreg: dispersion({disp}) is not mean or constant",
                command="tnbreg",
                suggestions=["tnbreg"],
            )
        if word == "constant":
            extra["dispersion"] = "constant"
    return _count(cmd, "tnbreg", extra)


def _h_qcount(cmd: StataCommand) -> Dict[str, Any]:
    """``qcount y x, quantile(#) repetition(#)`` (Machado-Santos Silva)."""
    opts = cmd.options
    raw = opts.get("quantile") or opts.get("q")
    if raw is None:
        return _emit_error(
            "qcount requires quantile()", command="qcount", suggestions=["qcount"]
        )
    try:
        q = float(str(raw))
    except ValueError:
        return _emit_error(f"qcount: quantile({raw}) is not a number", command="qcount")
    extra: Dict[str, Any] = {"quantile": q / 100 if q >= 1 else q}
    reps = opts.get("repetition") or opts.get("rep")
    if reps:
        extra["reps"] = int(float(str(reps)))
    out = _count(cmd, "qcount", extra)
    if out.get("ok"):
        out.setdefault("semantics", []).append(
            "The coefficients average over draws of jittering noise; "
            "sp.qcount's draws are not Stata's, so they agree within "
            "simulation error, not digit for digit."
        )
    return out


# ---------------------------------------------------------------- stintreg
_ST_DISTS = {
    "exponential": "exponential", "e": "exponential", "exp": "exponential",
    "weibull": "weibull", "w": "weibull",
    "gompertz": "gompertz", "gom": "gompertz",
    "lognormal": "lognormal", "lnormal": "lognormal", "ln": "lognormal",
    "loglogistic": "loglogistic", "llogistic": "loglogistic", "ll": "loglogistic",
    "ggamma": "ggamma", "gg": "ggamma",
}  # fmt: skip


def _h_stintreg(cmd: StataCommand) -> Dict[str, Any]:
    """``stintreg x, interval(lo hi) distribution(d) [time | nohr]
    [ancillary() anc2() vce()]`` -> ``sp.stintreg``."""
    xs = list(cmd.varlist)
    opts = cmd.options
    bounds = str(opts.get("interval") or "").split()
    if len(bounds) != 2 or not _plain(bounds + xs):
        return _emit_error(
            "stintreg needs interval(lower upper) and plain variable names",
            command="stintreg",
            suggestions=["stintreg"],
        )
    raw = str(opts.get("distribution") or "").strip().lower()
    dist = _ST_DISTS.get(raw)
    if dist is None:
        return _emit_error(
            f"stintreg: distribution({raw or '<none>'}) is not translated "
            "(Stata requires it)",
            command="stintreg",
            suggestions=["stintreg"],
        )
    aft = "time" in opts or "tratio" in opts
    if dist == "gompertz" and aft:
        return _emit_error(
            "stintreg, dist(gompertz) has no accelerated failure-time form",
            command="stintreg",
        )
    if dist in ("lognormal", "loglogistic", "ggamma"):
        metric = "aft"
    else:
        metric = "aft" if aft else "ph"
    args: Dict[str, Any] = {
        "lower": bounds[0], "upper": bounds[1], "x": xs, "dist": dist,
        "metric": metric,
    }  # fmt: skip
    for option, key in (("ancillary", "ancillary"), ("anc2", "ancillary2")):
        names = str(opts.get(option) or "").split()
        if names:
            args[key] = names
    bad = _vce(cmd, args, ("oim", "opg"))
    if bad is not None:
        return _emit_error(
            f"stintreg: vce({bad}) is not translated",
            command="stintreg",
            suggestions=["stintreg"],
        )
    if args.get("vce") == "oim":
        del args["vce"]
    if args.get("vce") == "cluster":
        del args["vce"]  # cluster= implies it
    notes: List[str] = []
    if metric == "ph" and "nohr" not in opts:
        notes.append(
            "stintreg prints hazard ratios unless `nohr` is given; the "
            "coefficients here are log hazard ratios."
        )
    code = f"sp.stintreg({_pairs(['data=df'], args)})"
    return _emit("stintreg", args, code, notes)


# ------------------------------------------------------------------- xtscc
def _h_xtscc(cmd: StataCommand) -> Dict[str, Any]:
    """``xtscc y x [, fe lag(#)]`` -> Driscoll-Kraay standard errors."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None:
        return _emit_error("xtscc requires an outcome", command="xtscc")
    opts = cmd.options
    entity = opts.get("i") or "<panel_id>"
    time = opts.get("t") or "<time_var>"
    args: Dict[str, Any] = {
        "formula": _build_formula(y, xs),
        "entity": entity,
        "time": time,
        "method": "fe" if "fe" in opts else "pooled",
        "robust": "driscoll-kraay",
        "ssc": "stata",
    }
    lag = opts.get("lag")
    if lag:
        args["dk_lags"] = int(float(str(lag)))
    _ = opts.get("pooled")  # the default; read so it is not reported
    for bad in ("ase", "re", "wls"):
        if bad in opts:
            return _emit_error(
                f"xtscc: {bad} is not translated",
                command="xtscc",
                suggestions=["panel"],
            )
    notes: List[str] = []
    if entity == "<panel_id>":
        notes.append(
            "Couldn't recover the panel-id from this command alone "
            "(Stata's `xtset id time` lives in another line). Replace "
            "<panel_id> and <time_var>; sp.stata reads the xtset line."
        )
    semantics = [
        "ssc='stata': xtscc's scaling T/(T-1) (N-1)/(N-K) and t(T-1); "
        "without lag() the lag is floor(4 (T/100)^(2/9)), xtscc's default."
    ]
    code = f"sp.panel(df, {args['formula']!r}, " + _pairs([], args, ("formula",)) + ")"
    return _emit("panel", args, code, notes, semantics=semantics)


# ----------------------------------------------------------------- cointreg
_KERNELS = {"bartlett": "bartlett", "qs": "qs", "parzen": "parzen"}


def _h_cointreg(cmd: StataCommand) -> Dict[str, Any]:
    """``cointreg y x, est() kernel() bwidth() | bmeth() ...`` (st0272)."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs or not _plain([y] + xs):
        return _emit_error(
            "cointreg needs an outcome and plain regressor names",
            command="cointreg",
            suggestions=["cointreg"],
        )
    opts = cmd.options
    args: Dict[str, Any] = {"y": y, "x": xs}
    est = str(opts.get("est") or "fmols").strip().lower()
    if est not in ("fmols", "ccr", "dols"):
        return _emit_error(
            f"cointreg: est({est}) is not fmols, ccr or dols", command="cointreg"
        )
    if est != "fmols":
        args["method"] = est
    kernel = str(opts.get("kernel") or "bartlett").strip().lower()
    if kernel not in _KERNELS:
        return _emit_error(
            f"cointreg: kernel({kernel}) is not translated", command="cointreg"
        )
    if kernel != "bartlett":
        args["kernel"] = _KERNELS[kernel]
    bwidth = opts.get("bwidth")
    bmeth = str(opts.get("bmeth") or "").strip().lower()
    if bwidth:
        args["bandwidth"] = float(str(bwidth))
    elif bmeth in ("nwfixed", "andrews"):
        args["bandwidth"] = bmeth
    else:
        return _emit_error(
            "cointreg: the command's default bandwidth rule bmeth(neweyw) "
            "is computed differently by sp.cointreg; give bwidth(#) or "
            "bmeth(nwfixed | andrews)",
            command="cointreg",
            suggestions=["cointreg"],
        )
    eqtrend = opts.get("eqtrend")
    if "noconstant" in opts:
        args["trend"] = "n"
    elif eqtrend is not None:
        order = int(float(str(eqtrend)))
        if order not in (0, 1):
            return _emit_error(
                f"cointreg: eqtrend({order}) is not translated", command="cointreg"
            )
        if order == 1:
            args["trend"] = "ct"
    xtrend = opts.get("xtrend")
    if xtrend is not None:
        order = int(float(str(xtrend)))
        if order not in (0, 1):
            return _emit_error(
                f"cointreg: xtrend({order}) is not translated", command="cointreg"
            )
        args["x_trend"] = "ct" if order == 1 else "c"
    lost: List[str] = []
    if "nodivn" in opts:
        args["df_adjust"] = False
        if est == "dols":
            lost.append("nodivn")
    if est == "dols":
        # the command's dlead() counts lags and its dlag() leads
        lead, lag = opts.get("dlead"), opts.get("dlag")
        if lag is not None:
            args["leads"] = int(float(str(lag)))
        if lead is not None:
            args["lags"] = int(float(str(lead)))
    for name in ("vlag", "dic", "dmax", "dvar", "dvce", "vic", "blag"):
        if opts.get(name) is not None or name in opts:
            lost.append(name)
    semantics = [
        "st0272's dlead() counts the lags of dx and dlag() the leads; "
        "translated by meaning (leads= / lags=)."
    ]
    notes: List[str] = []
    if "nodivn" in lost:
        notes.append(
            "est(dols) nodivn: the command forgets to divide the long-run "
            "variance by T, so its standard errors are sqrt(T) times too "
            "large; not reproduced."
        )
    code = f"sp.cointreg({_pairs(['df'], args)})"
    out = _emit("cointreg", args, code, notes, semantics=semantics)
    out["untranslated_options"] = lost
    return out


# ------------------------------------------------------------ tests, scales
def _one_series(cmd: StataCommand, name: str) -> Optional[str]:
    if len(cmd.varlist) != 1 or not _plain(cmd.varlist):
        return None
    return cmd.varlist[0]


def _h_hegy4(cmd: StataCommand) -> Dict[str, Any]:
    """``hegy4 y [, lags(#)]`` -> ``sp.hegy_test(period=4)``."""
    y = _one_series(cmd, "hegy4")
    if y is None:
        return _emit_error("hegy4 tests one series", command="hegy4")
    args: Dict[str, Any] = {"y": y, "period": 4}
    lags = cmd.options.get("lags")
    lost: List[str] = []
    if lags is not None:
        words = str(lags).split()
        if len(words) != 1:
            lost.append("lags")
        else:
            args["lags"] = int(float(words[0]))
    if cmd.options.get("det") is not None:
        lost.append("det")
    semantics = [
        "Statistics and the regression follow R uroot::hegy.test "
        "(sp.hegy_test); p-values are simulated for the regression at hand."
    ]
    code = f"sp.hegy_test({_pairs([], args)}, data=df)"
    out = _emit("hegy_test", args, code, semantics=semantics)
    out["untranslated_options"] = lost
    return out


def _h_lomodrs(cmd: StataCommand) -> Dict[str, Any]:
    """``lomodrs y`` has a counterpart whose sample convention differs."""
    return _emit_error(
        "lomodrs is not translated line by line: sp.rescaled_range_test(df, "
        "y=..., lags=q) computes Lo's modified R/S statistic over all n "
        "observations; lomodrs centres with the full-sample mean but takes the "
        "range and the autocovariances over the last n-q periods, which "
        "changes the statistic (by a few percent when the range falls in the "
        "first q periods).",
        command="lomodrs",
        suggestions=[],
        statspai_functions=["rescaled_range_test"],
    )


def _h_alpha(cmd: StataCommand) -> Dict[str, Any]:
    """``alpha a b c, asis [std casewise min() item]`` -> ``sp.cronbach_alpha``."""
    items = list(cmd.varlist)
    if len(items) < 2 or not _plain(items):
        return _emit_error("alpha needs two or more item variables", command="alpha")
    opts = cmd.options
    if "asis" not in opts:
        return _emit_error(
            "alpha without asis reverses the items that enter the scale "
            "negatively, which sp.cronbach_alpha does not do. Add asis (the "
            "same number when every item enters positively) or reverse-score "
            "those items first.",
            command="alpha",
            suggestions=["cronbach_alpha"],
        )
    args: Dict[str, Any] = {"items": items}
    if "std" in opts:
        args["standardized"] = True
    # Stata's alpha uses every non-missing pair unless casewise is given
    args["missing"] = "casewise" if "casewise" in opts else "pairwise"
    if opts.get("min"):
        args["min_items"] = int(float(str(opts.get("min"))))
    lost = [n for n in ("reverse", "generate") if n in opts]
    code = f"sp.cronbach_alpha({_pairs(['df'], args)})"
    out = _emit("cronbach_alpha", args, code)
    out["untranslated_options"] = lost
    return out


def _h_orthpoly(cmd: StataCommand) -> Dict[str, Any]:
    """``orthpoly x, generate(p1-p3) | poly() degree(#)``."""
    if len(cmd.varlist) != 1 or not _plain(cmd.varlist):
        return _emit_error("orthpoly takes one variable", command="orthpoly")
    opts = cmd.options
    degree = int(float(str(opts.get("degree") or 1)))
    args: Dict[str, Any] = {"variable": cmd.varlist[0], "degree": degree}
    lost = [n for n in ("generate", "poly") if opts.get(n)]
    code = f"sp.orthpoly({_pairs(['df'], args)})"
    out = _emit(
        "orthpoly",
        args,
        code,
        [
            "sp.orthpoly returns the new columns; name them as generate() "
            "does and join them to df."
        ],
    )
    out["untranslated_options"] = lost
    return out


def _h_orthog(cmd: StataCommand) -> Dict[str, Any]:
    """``orthog x z, generate(q1 q2)``."""
    if not cmd.varlist or not _plain(cmd.varlist):
        return _emit_error("orthog takes variable names", command="orthog")
    args: Dict[str, Any] = {"variables": list(cmd.varlist)}
    lost = [n for n in ("generate", "matrix") if cmd.options.get(n)]
    code = f"sp.orthog({_pairs(['df'], args)})"
    out = _emit(
        "orthog",
        args,
        code,
        ["sp.orthog returns the new columns; rename them as generate() does."],
    )
    out["untranslated_options"] = lost
    return out


HANDLERS = {
    "hetregress": _h_hetregress,
    "asclogit": _h_asclogit,
    "cmclogit": _h_cmclogit,
    "gnbreg": _h_gnbreg,
    "gpoisson": _h_gpoisson,
    "cpoisson": _h_cpoisson,
    "tnbreg": _h_tnbreg,
    "qcount": _h_qcount,
    "xtscc": _h_xtscc,
    "stintreg": _h_stintreg,
    "cointreg": _h_cointreg,
    "hegy4": _h_hegy4,
    "lomodrs": _h_lomodrs,
    "alpha": _h_alpha,
    "orthpoly": _h_orthpoly,
    "orthog": _h_orthog,
}
