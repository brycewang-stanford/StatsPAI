"""Stochastic frontiers, panel GLS / PCSE and panel IV in Stata syntax.

``frontier`` -> ``sp.frontier``, ``xtfrontier`` -> ``sp.xtfrontier``,
``xtgls`` -> ``sp.panel_fgls``, ``xtpcse`` -> ``sp.xtpcse`` and ``xtivreg``
-> ``sp.xtivreg``. ``logistic`` is ``logit`` with the coefficients printed as
odds ratios.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ._stata import (
    STATA_COMMAND_MAP,
    _emit,
    _emit_error,
    _parse_iv_varlist,
    _split_varlist_y_x,
)
from ._stata_lexer import StataCommand
from ._stata_more_models import _plain, _vce
from ._stata_panel import _NEEDS_PANEL, _panel_of

__all__ = ["HANDLERS"]

Payload = Dict[str, Any]


def _refuse(command: str, why: str) -> Payload:
    return _emit_error(f"{command}: {why}", command=command, suggestions=[])


def _need_columns(command: str, names: Sequence[str]) -> Optional[Payload]:
    """Refuse factor-variable terms: the targets take column names."""
    bad = [str(x) for x in names if not str(x).isidentifier()]
    if not bad:
        return None
    return _refuse(
        command,
        f"{', '.join(bad)} is not a plain variable; the target takes columns "
        "only. Create the indicator / interaction columns first (sp.stata "
        "does this for `generate`).",
    )


def _choice(raw: Optional[str], words: Dict[str, str]) -> Optional[str]:
    """The value whose Stata word starts with ``raw`` (None when no match)."""
    text = str(raw or "").strip().lower()
    hits = [value for word, value in words.items() if text and word.startswith(text)]
    return hits[0] if len(hits) == 1 else None


def _outcome(cmd: StataCommand, command: str) -> Union[Payload, tuple]:
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _refuse(command, "needs an outcome and at least one regressor")
    return _need_columns(command, [y, *xs]) or (y, list(xs))


def _call(tool: str, args: Payload, notes: List[str], semantics: List[str]) -> Payload:
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return _emit(tool, args, f"sp.{tool}(df, {kw})", notes, semantics=semantics)


# ------------------------------------------------------------------ frontiers
_SCALE = (
    "sp reports ln_sigma_u and ln_sigma_v, the logs of the standard "
    "deviations; Stata's lnsig2u and lnsig2v are logs of the variances, i.e. "
    "twice those numbers, with twice the standard error."
)


def _h_frontier(cmd: StataCommand) -> Payload:
    """``frontier y x [, distribution() uhet() vhet() cm() cost vce()]``."""
    parsed = _outcome(cmd, "frontier")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    args: Payload = {"y": parsed[0], "x": parsed[1]}
    dist = "half-normal"
    if opts.get("distribution") is not None:
        found = _choice(
            opts.get("distribution"),
            {
                "hnormal": "half-normal",
                "exponential": "exponential",
                "tnormal": "truncated-normal",
            },
        )
        if found is None:
            return _refuse(
                "frontier", f"distribution({opts.get('distribution')}) is not known"
            )
        dist = found
    args["dist"] = dist
    for option, name in (("uhet", "usigma"), ("vhet", "vsigma"), ("cm", "emean")):
        raw = opts.get(option)
        if raw is None:
            continue
        words = str(raw).split()
        if not words or not _plain(words):
            return _refuse(
                "frontier",
                f"{option}({raw}) takes plain variable names here, with a constant",
            )
        args[name] = words
    if "emean" in args and dist != "truncated-normal":
        return _refuse("frontier", "cm() needs distribution(tnormal)")
    if dist == "truncated-normal" and {"usigma", "vsigma"} & set(args):
        return _refuse("frontier", "uhet() and vhet() need hnormal or exponential")
    if "cost" in opts:
        args["cost"] = True
    bad = _vce(cmd, args)
    if bad is not None:
        return _refuse("frontier", f"vce({bad}) is not translated")
    if args.get("vce") == "cluster":
        args["vce"] = "robust"
    return _call("frontier", args, [], [_SCALE])


def _h_xtfrontier(cmd: StataCommand) -> Payload:
    """``xtfrontier y x, ti | tvd [cost]`` -> ``sp.xtfrontier``."""
    parsed = _outcome(cmd, "xtfrontier")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    if ("ti" in opts) == ("tvd" in opts):
        return _refuse("xtfrontier", "one of ti and tvd is required")
    unit, time = _panel_of(cmd)
    args: Payload = {
        "y": parsed[0],
        "x": parsed[1],
        "id": unit,
        "time": time,
        "model": "ti" if "ti" in opts else "tvd",
        "dist": "truncated-normal",
    }
    if "cost" in opts:
        args["cost"] = True
    bad = _vce(cmd, args, ("oim",))
    if bad is not None or args.get("vce", "oim") != "oim":
        return _refuse(
            "xtfrontier", f"vce({bad or args['vce']}) is not an option of the command"
        )
    return _call(
        "xtfrontier",
        args,
        [_NEEDS_PANEL] if "<" in unit + time else [],
        [
            "Stata's u_i is truncated normal with a free mean, so "
            "dist='truncated-normal' (sp's default is half-normal). "
            "sp reports ln_sigma_u and ln_sigma_v; Stata's lnsigma2 is "
            "ln(sigma_u^2 + sigma_v^2) and its lgtgamma is the logit of "
            "sigma_u^2 / (sigma_u^2 + sigma_v^2)."
        ],
    )


# ---------------------------------------------------------------- GLS and PCSE
def _h_xtgls(cmd: StataCommand) -> Payload:
    """``xtgls y x [, panels() corr() igls]`` -> ``sp.panel_fgls``."""
    parsed = _outcome(cmd, "xtgls")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    unit, time = _panel_of(cmd)
    args: Payload = {
        "y": parsed[0],
        "x": parsed[1],
        "id": unit,
        "time": time,
        "panels": "homoskedastic",
        "corr": "independent",
    }
    choices = {
        "panels": {
            "iid": "homoskedastic",
            "heteroskedastic": "heteroskedastic",
            "correlated": "correlated",
        },
        "corr": {"independent": "independent", "ar1": "ar1", "psar1": "psar1"},
    }
    for name, words in choices.items():
        if opts.get(name) is None:
            continue
        found = _choice(opts.get(name), words)
        if found is None:
            return _refuse("xtgls", f"{name}({opts.get(name)}) is not known")
        args[name] = found
    if opts.get("rhotype") is not None and not "regress".startswith(
        str(opts.get("rhotype")).strip().lower()[:7] or "?"
    ):
        return _refuse(
            "xtgls",
            f"rhotype({opts.get('rhotype')}) is not translated; sp.panel_fgls "
            "has the default, rhotype(regress)",
        )
    semantics = ["z statistics and variances divided by N, as xtgls without nmk."]
    if "igls" in opts:
        # Stata counts the first GLS fit as an iteration; its default limit is
        # c(maxiter) = 300 and its default tolerance 1e-7
        try:
            steps = int(opts.get("iterate") or 300)
            tol = float(opts.get("tolerance") or 1e-7)
        except ValueError:
            return _refuse("xtgls", "iterate() and tolerance() take numbers")
        if steps > 1:
            args.update(igls=True, maxiter=steps - 1, tol=tol)
        semantics.append(
            "igls stops on the largest change of a coefficient; Stata divides "
            "that change by |b| + 1, so it can stop a few steps earlier."
        )
    if "force" in opts:
        opts.get("force")
        semantics.append(
            "force: with corr(ar1) or corr(psar1) and gaps in time, "
            "sp.panel_fgls warns and takes lags between consecutive rows, "
            "which is what force does; without force Stata stops."
        )
    return _call(
        "panel_fgls",
        args,
        [_NEEDS_PANEL] if "<" in unit + time else [],
        semantics,
    )


def _h_xtpcse(cmd: StataCommand) -> Payload:
    """``xtpcse y x [, correlation() rhotype() ...]`` -> ``sp.xtpcse``."""
    parsed = _outcome(cmd, "xtpcse")
    if isinstance(parsed, dict):
        return parsed
    opts = cmd.options
    unit, time = _panel_of(cmd)
    args: Payload = {"y": parsed[0], "x": parsed[1], "id": unit, "time": time}
    choices = {
        "correlation": {"independent": "independent", "ar1": "ar1", "psar1": "psar1"},
        "rhotype": {
            "regress": "regress",
            "freg": "freg",
            "tscorr": "tscorr",
            "dw": "dw",
        },
    }
    for name, words in choices.items():
        if opts.get(name) is None:
            continue
        found = _choice(opts.get(name), words)
        if found is None:
            return _refuse("xtpcse", f"{name}({opts.get(name)}) is not translated")
        args[name] = found
    for flag in ("np1", "hetonly", "independent", "pairwise", "nmk", "noconstant"):
        if flag in opts:
            args[flag] = True
    opts.get("casewise")  # the default, spelled out
    return _call("xtpcse", args, [_NEEDS_PANEL] if "<" in unit + time else [], [])


# ------------------------------------------------------------------- panel IV
def _h_xtivreg(cmd: StataCommand) -> Payload:
    """``xtivreg y x (d = z) [, re | fe | be | fd ...]`` -> ``sp.xtivreg``."""
    if not cmd.varlist:
        return _refuse("xtivreg", "needs an outcome")
    parsed = _parse_iv_varlist(list(cmd.varlist), "xtivreg")
    if isinstance(parsed, dict):
        return parsed
    y, exog, endog, instruments = parsed
    refused = _need_columns("xtivreg", [y, *exog, *endog, *instruments])
    if refused:
        return refused
    opts = cmd.options
    methods = [m for m in ("re", "fe", "be", "fd") if m in opts]
    if len(methods) > 1:
        return _refuse("xtivreg", f"{' and '.join(methods)} may not be combined")
    method = methods[0] if methods else "re"
    unit, time = _panel_of(cmd)
    args: Payload = {"y": y}
    if exog:
        args["x"] = list(exog)
    args.update(
        endog=list(endog), instruments=list(instruments), id=unit, method=method
    )
    missing = "<" in unit
    if method == "fd":
        args["time"] = time
        missing = missing or "<" in time
    for flag in ("ec2sls", "nosa", "small", "first", "regress"):
        if flag in opts:
            args[flag] = True
    if method != "re" and ("ec2sls" in args or "nosa" in args):
        return _refuse("xtivreg", "ec2sls and nosa need the random-effects model")
    bad = _vce(cmd, args, ("conventional",))
    if bad is not None:
        return _refuse("xtivreg", f"vce({bad}) is not translated")
    if args.get("vce") == "conventional":
        del args["vce"]
    return _call("xtivreg", args, [_NEEDS_PANEL] if missing else [], [])


# ------------------------------------------------------------------- logistic
def _h_logistic(cmd: StataCommand) -> Payload:
    """``logistic y x`` -> ``sp.logit``: the fit of ``logit``."""
    out = STATA_COMMAND_MAP["logit"](cmd)
    if out.get("tool") is not None:
        out.setdefault("semantics", []).append(
            "logistic prints odds ratios, exp(coefficient); the result holds "
            "the coefficients and their standard errors, as logit does."
        )
    return out


HANDLERS: Dict[str, Callable[..., Payload]] = {
    "frontier": _h_frontier,
    "xtfrontier": _h_xtfrontier,
    "xtgls": _h_xtgls,
    "xtpcse": _h_xtpcse,
    "xtivreg": _h_xtivreg,
    "logistic": _h_logistic,
}
