"""``xtevent`` -> ``sp.xtevent``.

``xtevent`` (Freyaldenhoven, Hansen, Perez Perez and Shapiro, version 3.1.0,
MIT licence) is the event study of a policy that may be continuous and change
several times per unit. Three things differ from most estimation commands:

* ``if`` and ``in`` choose the rows of the regression, but the leads and lags
  of the policy are read from every row. Filtering the data first would lose
  the rows near the edge of the sample, so the qualifier becomes ``subset=``.
* ``panelvar()`` and ``timevar()`` may come from ``xtset``.
* ``pre()``, ``post()``, ``overidpre()`` and ``overidpost()`` are another way
  to write the window, and ``pre()`` also moves the normalised event time.

Registered through ``HANDLERS``. Evidence:
``tests/reference_parity/test_xtevent_translation_Stata_parity.py``.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ._stata import _emit, _emit_error, _expand_abbreviations, _numlist
from ._stata_lexer import StataCommand

__all__ = ["HANDLERS"]

_NAME = re.compile(r"^[^\W\d]\w*$")
_PERIODS = ("pre", "post", "overidpre", "overidpost")

_NEEDS_PANEL = (
    "Couldn't recover the panel declaration from this command alone "
    "(Stata's `xtset id time` lives in another line). Replace <panel_id> "
    "and <panel_time> with the actual columns."
)

#: Options without a counterpart in ``sp.xtevent``, and where to go instead.
_NO_COUNTERPART = {
    "impute": "impute() fills the policy outside the observed periods, which "
    "keeps rows that this call drops. Fill the policy column first.",
    "sunabraham": "sunabraham is sp.sun_abraham.",
    "cohort": "cohort() is the Sun and Abraham estimator, sp.sun_abraham.",
    "control_cohort": "control_cohort() belongs to the Sun and Abraham "
    "estimator, sp.sun_abraham.",
    "repeatedcs": "repeatedcs (several observations per unit and period) has "
    "no counterpart in sp.xtevent.",
    "nofe": "sp.xtevent always includes the unit effects.",
    "note": "sp.xtevent always includes the period effects.",
    "savek": "savek() adds the event-time variables to the data; sp.xtevent "
    "does not return them.",
    "kvars": "kvars() reuses saved event-time variables; sp.xtevent builds "
    "them from the policy.",
}


class _Refusal(Exception):
    """A line Stata stops on, or one ``sp.xtevent`` cannot reproduce."""


def _integers(text: str, option: str, count: Tuple[int, ...]) -> List[int]:
    words = text.split()
    if len(words) not in count or not all(re.fullmatch(r"[+-]?\d+", w) for w in words):
        raise _Refusal(
            f"{option}({text}) is not "
            + ("an integer." if count == (1,) else "one or two integers.")
        )
    return [int(w) for w in words]


def _columns(cmd: StataCommand, words: List[str], where: str) -> List[str]:
    err, names = _expand_abbreviations(words, cmd.columns)
    if err:
        raise _Refusal(f"{where}: {err}")
    bad = [name for name in names if not _NAME.match(name)]
    if bad:
        raise _Refusal(
            f"{where}: {', '.join(bad)} is not a plain variable name. "
            "sp.xtevent takes columns, so create factor indicators, "
            "interactions and lags first and list them."
        )
    return names


def _one_column(cmd: StataCommand, option: str) -> Optional[str]:
    raw = (cmd.options.get(option) or "").strip()
    if not raw:
        return None
    names = _columns(cmd, raw.split(), f"{option}()")
    if len(names) != 1:
        raise _Refusal(f"{option}({raw}) takes one variable.")
    return names[0]


def _window(cmd: StataCommand) -> Tuple[Union[int, Tuple[int, int]], Optional[int]]:
    """The window, and the normalised event time that ``pre()`` implies."""
    opts = cmd.options
    raw = (opts.get("window") or "").strip()
    given = [name for name in _PERIODS if name in opts]
    if raw and given:
        raise _Refusal(f"window() is not allowed with {given[0]}().")
    if raw.lower() in ("max", "balanced"):
        raise _Refusal(
            f"window({raw}) chooses the window from the data and needs "
            "impute(), which sp.xtevent does not have. Write the window as "
            "numbers."
        )
    if raw:
        ends = _integers(raw, "window", (1, 2))
        if len(ends) == 1:
            if ends[0] < 1:
                raise _Refusal(f"window({raw}) must be a positive integer.")
            return ends[0], None
        lo, hi = ends
        implied = None
    elif len(given) == len(_PERIODS):
        pre, post, over_pre, over_post = (
            _integers((opts[name] or "").strip(), name, (1,))[0] for name in _PERIODS
        )
        if min(pre, post, over_pre, over_post) < 0:
            raise _Refusal("pre(), post(), overidpre() and overidpost() are >= 0.")
        lo, hi = -(pre + over_pre), post + over_post - 1
        implied = -pre - 1 if pre else None
    else:
        raise _Refusal(
            "window() is required unless static, or all of pre(), post(), "
            "overidpre() and overidpost(), are given."
        )
    if lo > -1 or hi < 0:
        raise _Refusal(
            f"the window {lo} to {hi} needs at least one period before the "
            "event and the period of the event."
        )
    return (lo, hi), implied


def _trend(raw: str, lost: List[str], notes: List[str]) -> Dict[str, Any]:
    """``trend(# [, method(gmm|ols) saveoverlay])``."""
    head, _, sub = raw.partition(",")
    start = _integers(head.strip(), "trend", (1,))[0]
    args: Dict[str, Any] = {"trend": start}
    method = re.search(r"\bmethod\(\s*(\w+)\s*\)", sub)
    if method is not None:
        if method.group(1).lower() not in ("gmm", "ols"):
            raise _Refusal(f"trend(): method({method.group(1)}) is gmm or ols.")
        args["trend_method"] = method.group(1).lower()
        sub = sub.replace(method.group(0), " ")
    rest = [
        w
        for w in sub.split()
        if not re.fullmatch(r"saveov(?:e(?:r(?:l(?:ay?)?)?)?)?", w)
    ]
    if rest:
        lost.append("trend")
        notes.append(f"trend(): the suboption {' '.join(rest)} is not translated.")
    return args


def _proxy_iv(cmd: StataCommand, raw: str) -> Union[str, List[Union[int, str]]]:
    if raw.lower() == "select":
        return "select"
    out: List[Union[int, str]] = []
    for word in raw.split():
        numbers = _numlist(word)
        if numbers is not None:
            out.extend(numbers)
        else:
            out.extend(_columns(cmd, [word], "proxyiv()"))
    return out


def _absorb(cmd: StataCommand, raw: str) -> str:
    """``addabsorb(a b#c)`` -> ``"a + b^c"``."""
    terms = []
    for word in raw.split():
        parts = [re.sub(r"^i\.", "", part) for part in word.split("#")]
        if "" in parts:
            raise _Refusal(f"addabsorb(): {word} is not translated.")
        terms.append("^".join(_columns(cmd, parts, "addabsorb()")))
    return " + ".join(terms)


def _variance(
    cmd: StataCommand, lost: List[str], notes: List[str], *, proxy: bool
) -> Dict[str, Any]:
    opts = cmd.options
    words = (opts.get("vce") or "").split()
    source = "vce"
    if words and words[0].lower() == "cluster":
        names = words[1:]
    elif (opts.get("cluster") or "").strip():
        names, source = str(opts["cluster"]).split(), "cluster"
    else:
        names = []
    if names:
        columns = _columns(cmd, names, f"{source}()")
        if len(columns) == 1:
            return {"cluster": columns[0]}
        lost.append(source)
        notes.append("sp.xtevent clusters on one variable.")
        return {}
    if "robust" in opts or (words and words[0].lower() == "robust"):
        if proxy:
            notes.append(
                "With proxy(), vce(robust) is clustered on the panel unit, as "
                "xtivreg does."
            )
        return {"vce": "robust"}
    if words and words[0].lower() not in ("unadjusted", "ols"):
        lost.append("vce")
    return {}


def _h_xtevent(cmd: StataCommand) -> Dict[str, Any]:
    """``xtevent y [x], policyvar(z) [panelvar() timevar()] window()`` ->
    ``sp.xtevent``."""
    try:
        return _translate(cmd)
    except _Refusal as why:
        return _emit_error(f"xtevent: {why}", command="xtevent", suggestions=[])


def _translate(cmd: StataCommand) -> Dict[str, Any]:
    opts = cmd.options
    if not cmd.varlist:
        raise _Refusal("needs an outcome variable.")
    if cmd.weight is not None:
        raise _Refusal(f"[{cmd.weight[0]}=]: sp.xtevent takes no weights.")
    y, *xs = _columns(cmd, list(cmd.varlist), "the variable list")
    policy = _one_column(cmd, "policyvar")
    if policy is None:
        raise _Refusal("option policyvar() required.")
    notes: List[str] = []
    lost: List[str] = []
    semantics: List[str] = []

    # sp.stata hands an earlier xtset over as i() and t()
    panel = _one_column(cmd, "panelvar") or _one_column(cmd, "i") or "<panel_id>"
    time = _one_column(cmd, "timevar") or "<panel_time>"
    if "<" in panel or "<" in time:
        notes.append(_NEEDS_PANEL)
    args: Dict[str, Any] = {"y": y, "policy": policy, "panel": panel, "time": time}
    if xs:
        args["covariates"] = xs

    static = "static" in opts
    proxies = _columns(cmd, (opts.get("proxy") or "").split(), "proxy()")
    instruments = (opts.get("proxyiv") or "").strip()
    trend = (opts.get("trend") or "").strip()
    if instruments and not proxies:
        raise _Refusal("proxyiv() needs proxy().")
    if trend and proxies:
        raise _Refusal("proxy() and trend() are not allowed together.")
    if static:
        clash = [n for n in ("window", *_PERIODS, "trend", "diffavg") if n in opts]
        if clash:
            raise _Refusal(f"static is not allowed with {clash[0]}.")
        if proxies:
            raise _Refusal("static with proxy() has no counterpart in sp.xtevent.")
        args["static"] = True
        opts.get("norm")  # no event times to normalise
    else:
        args["window"], implied = _window(cmd)
        norm = -1
        if (opts.get("norm") or "").strip():
            norm = _integers(str(opts["norm"]).strip(), "norm", (1,))[0]
        if norm == -1 and implied is not None:
            norm = implied
            semantics.append(
                f"pre() allows for anticipation, so xtevent normalises event "
                f"time {norm} instead of -1."
            )
        if norm != -1:
            args["norm"] = norm
    if trend:
        args.update(_trend(trend, lost, notes))
        window = args["window"]
        first = -window if isinstance(window, int) else window[0]
        if args.get("trend_method", "gmm") == "gmm" and args["trend"] > first:
            notes.append(
                f"trend({args['trend']}) starts after the window does ({first}). "
                "The estimates are those of xtevent 3.1.0. Its standard errors "
                f"put the trend's weights on the coefficients from {first} on; "
                "sp.xtevent puts them on the coefficients the trend was fitted "
                "to, which is the delta method."
            )
    if proxies:
        args["proxy"] = proxies
        if instruments:
            args["proxy_iv"] = _proxy_iv(cmd, instruments)

    if "reghdfe" in opts:
        if proxies:
            raise _Refusal(
                "reghdfe with proxy() runs ivreghdfe; sp.xtevent fits proxies "
                "as xtivreg, fe does. Drop reghdfe for that fit."
            )
        args["engine"] = "reghdfe"
    extra = (opts.get("addabsorb") or "").strip()
    if extra:
        if "reghdfe" not in opts:
            raise _Refusal("addabsorb() is only allowed with reghdfe.")
        args["absorb"] = _absorb(cmd, extra)
    args.update(_variance(cmd, lost, notes, proxy=bool(proxies)))

    if "diffavg" in opts:
        if trend:
            lost.append("diffavg")
            notes.append("diffavg with trend() is not available in sp.xtevent.")
        else:
            semantics.append("diffavg is result.model_info['diffavg'].")
    for name, why in _NO_COUNTERPART.items():
        if name in opts:
            lost.append(name)
            notes.append(why)

    if not static:
        semantics.append(
            "The event-time coefficients are result.model_info['event_study'] "
            "(the covariates are in ['coef_table']). result.estimate is the mean "
            "of the post-event ones, which xtevent does not print."
        )
    if cmd.if_cond or cmd.in_range:
        semantics.append(
            "xtevent applies if / in to the rows of the regression and still "
            "reads the leads and lags from every row. Pass the condition as "
            "subset=; filtering df first gives another sample. sp.stata(line, "
            "data=df) passes it."
        )
    kw = ", ".join(f"{k}={v!r}" for k, v in args.items())
    out = _emit(
        "xtevent", args, f"sp.xtevent(data=df, {kw})", notes, semantics=semantics
    )
    out["untranslated_options"] = lost
    out["sample_as_subset"] = True
    return out


HANDLERS: Dict[str, Callable[[StataCommand], Dict[str, Any]]] = {"xtevent": _h_xtevent}
