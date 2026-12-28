"""Limited-outcome, count, mixed and panel-binary commands.

The estimators were compared with Stata long before their commands were
translated. Each handler writes out the defaults in which the two differ:
the integration method and points of the mixed models, the independent
random effects of ``mixed`` and ``me*``, maximum likelihood for ``mixed``.

Evidence: ``tests/reference_parity/test_stata_more_commands_parity.py``
(Stata 18, every coefficient and standard error of each command).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ._stata import _build_formula, _emit, _emit_error, _split_varlist_y_x
from ._stata_lexer import StataCommand
from ._stata_more_models import _vce

__all__ = ["HANDLERS"]


def _code(tool: str, args: Dict[str, Any]) -> str:
    return f"sp.{tool}(data=df, {', '.join(f'{k}={v!r}' for k, v in args.items())})"


def _refuse(cmd: StataCommand, why: str) -> Dict[str, Any]:
    return _emit_error(f"{cmd.command}: {why}", command=cmd.command, suggestions=[])


def _emit_with_vce(
    cmd: StataCommand,
    tool: str,
    args: Dict[str, Any],
    *,
    style: str = "vce",
    semantics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Add the variance and write the call.

    ``style='robust'``: the function spells it ``robust='robust'`` /
    ``cluster=``. A ``vce()`` neither side names is refused.
    """
    given: Dict[str, Any] = {}
    bad = _vce(cmd, given, ("oim",))
    if bad is not None:
        return _refuse(cmd, f"vce({bad}) is not translated")
    kind = given.get("vce")
    if kind == "cluster":
        args["cluster"] = given["cluster"]
        if style == "vce":
            args["vce"] = "cluster"
    elif kind == "robust":
        args["robust" if style == "robust" else "vce"] = "robust"
    return _emit(tool, args, _code(tool, args), semantics=semantics)


def _number(cmd: StataCommand, name: str) -> Any:
    """The number in ``name(#)``; a string if it is not one."""
    raw = str(cmd.options.get(name) or "").strip()
    try:
        value = float(raw)
    except ValueError:
        return raw
    return int(value) if value.is_integer() else value


def _limits(cmd: StataCommand, args: Dict[str, Any]) -> Optional[str]:
    """``ll(#)`` / ``ul(#)`` into ``args``; what is wrong with them."""
    for name in ("ll", "ul"):
        if name in cmd.options:
            value = _number(cmd, name)
            if isinstance(value, str):
                return f"{name}({value}) needs a number; write {name}(#)"
            args[name] = value
    return None


# -------------------------------------------------------- one-equation models
def _h_intreg(cmd: StataCommand) -> Dict[str, Any]:
    """``intreg lo hi x [, het(z) noconstant vce()]``."""
    if len(cmd.varlist) < 2:
        return _refuse(cmd, "two outcomes are needed, the lower and the upper limit")
    lower, upper, xs = cmd.varlist[0], cmd.varlist[1], list(cmd.varlist[2:])
    args: Dict[str, Any] = {"formula": _build_formula(f"{lower} + {upper}", xs)}
    if "het" in cmd.options:
        het = str(cmd.options["het"] or "")
        if "," in het or not het.split():
            return _refuse(cmd, "het() takes a variable list, without options")
        args["het"] = het.split()
    return _emit_with_vce(cmd, "intreg", args)


def _h_rreg(cmd: StataCommand) -> Dict[str, Any]:
    """``rreg y x``: Huber then biweight iterations at Stata's tuning."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _refuse(cmd, "an outcome and a regressor are needed")
    args = {"formula": _build_formula(y, xs)}
    return _emit("rreg", args, _code("rreg", args))


def _h_tpoisson(cmd: StataCommand) -> Dict[str, Any]:
    """``tpoisson y x [, ll(#) ul(#) vce()]``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _refuse(cmd, "an outcome and a regressor are needed")
    args: Dict[str, Any] = {"formula": _build_formula(y, xs)}
    if "ul" in cmd.options and "ll" not in cmd.options:
        args["ll"] = None  # truncated on the right only
    bad = _limits(cmd, args)
    if bad is not None:
        return _refuse(cmd, bad)
    return _emit_with_vce(cmd, "tpoisson", args)


def _h_zero_inflated(cmd: StataCommand) -> Dict[str, Any]:
    """``zip`` / ``zinb y x, inflate(z | _cons) [vce()]``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _refuse(cmd, "an outcome and a regressor are needed")
    inflate = str(cmd.options.get("inflate") or "").split()
    if not inflate or any("," in w or "(" in w for w in inflate):
        return _refuse(cmd, "inflate() needs a variable list or _cons")
    args: Dict[str, Any] = {
        "y": y,
        "x": xs,
        "inflate": [] if inflate == ["_cons"] else inflate,
    }
    tool = "zip_model" if cmd.command == "zip" else "zinb"
    return _emit_with_vce(cmd, tool, args, style="robust")


def _h_hetprobit(cmd: StataCommand) -> Dict[str, Any]:
    """``hetprobit y x, het(z) [noconstant vce()]``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    het = str(cmd.options.get("het") or "")
    if y is None or not xs or not het.split() or "," in het:
        return _refuse(cmd, "an outcome, regressors and het(varlist) are needed")
    args: Dict[str, Any] = {"y": y, "x": xs, "het": het.split()}
    if "noconstant" in cmd.options:
        args["noconstant"] = True
    return _emit_with_vce(cmd, "hetprobit", args)


def _h_fracreg(cmd: StataCommand) -> Dict[str, Any]:
    """``fracreg logit | probit y x [, vce()]``."""
    words = list(cmd.varlist)
    link = {"logit": "logit", "logi": "logit", "probit": "probit"}.get(
        words[0].lower() if words else ""
    )
    if link is None or len(words) < 3:
        return _refuse(cmd, "write fracreg logit or fracreg probit, then y and x")
    args: Dict[str, Any] = {"y": words[1], "x": words[2:], "link": link}
    if "het" in cmd.options:
        return _refuse(cmd, "het() is not translated")
    return _emit_with_vce(cmd, "fracreg", args, style="robust")


def _h_betareg(cmd: StataCommand) -> Dict[str, Any]:
    """``betareg y x [, scale(z) link(logit) vce()]``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _refuse(cmd, "an outcome and a regressor are needed")
    args: Dict[str, Any] = {"y": y, "x": xs}
    scale = str(cmd.options.get("scale") or "")
    if "," in scale:
        return _refuse(cmd, "scale() takes a variable list, without options")
    if scale.split():
        args["z"] = scale.split()
    link = str(cmd.options.get("link") or "logit").strip().lower()
    if link not in ("logit", "probit", "cloglog", "loglog"):
        return _refuse(cmd, f"link({link}) is not translated")
    if link != "logit":
        args["link"] = link
    return _emit_with_vce(cmd, "betareg", args, style="robust")


# -------------------------------------------------------- two-equation models
def _equations(words: List[str]) -> Optional[List[Tuple[str, List[str]]]]:
    """``(y1 = x z) (y2 = w)`` as ``[(y1, [x, z]), (y2, [w])]``."""
    text = " ".join(words)
    found = re.findall(
        r"\(([^()=]+)=?([^()=]*)\)", re.sub(r"C\((\w+)\)", r"C<\1>", text)
    )
    if re.sub(r"\([^()]*\)", "", re.sub(r"C\((\w+)\)", r"C<\1>", text)).strip():
        return None
    out = []
    for lhs, rhs in found:
        names = lhs.replace(",", " ").split()
        if len(names) != 1:
            return None
        terms = [t.replace("<", "(").replace(">", ")") for t in rhs.split()]
        out.append((names[0], terms))
    return out


def _h_biprobit(cmd: StataCommand) -> Dict[str, Any]:
    """``biprobit y1 y2 x`` and ``biprobit (y1 = x) (y2 = z)``."""
    words = list(cmd.varlist)
    if words and words[0].startswith("("):
        eqs = _equations(words)
        if eqs is None or len(eqs) != 2:
            return _refuse(cmd, "write two equations, (y1 = x) (y2 = z)")
        (y1, x1), (y2, x2) = eqs
    else:
        if len(words) < 3:
            return _refuse(cmd, "two outcomes and a regressor are needed")
        y1, y2, x1 = words[0], words[1], words[2:]
        x2 = x1
    if not x1 or not x2:
        return _refuse(cmd, "an equation without regressors is not translated")
    args: Dict[str, Any] = {"y1": y1, "y2": y2, "x1": x1, "x2": list(x2)}
    if "partial" in cmd.options:
        return _refuse(cmd, "partial observability is not translated")
    return _emit_with_vce(cmd, "biprobit", args, style="robust")


def _h_heckprobit(cmd: StataCommand) -> Dict[str, Any]:
    """``heckprobit y x, select([d =] z) [vce()]``."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    select = str(cmd.options.get("select") or "")
    if y is None or not xs or not select.strip() or "," in select:
        return _refuse(cmd, "an outcome, regressors and select(d = z) are needed")
    lhs, eq, rhs = select.partition("=")
    args: Dict[str, Any] = {"y": y, "x": xs}
    if eq:
        args["select"] = lhs.strip()
    args["z"] = (rhs if eq else lhs).split()
    if not args["z"]:
        return _refuse(cmd, "select() names no covariates")
    return _emit_with_vce(cmd, "heckprobit", args)


# ------------------------------------------------------------ grouped outcomes
def _h_clogit(cmd: StataCommand) -> Dict[str, Any]:
    """``clogit y x, group(g) [vce()]``; ``strata()`` is the same option."""
    y, xs = _split_varlist_y_x(cmd.varlist)
    group = cmd.options.get("group") or cmd.options.get("strata")
    if y is None or not xs or not group:
        return _refuse(cmd, "an outcome, regressors and group() are needed")
    args = {"y": y, "x": xs, "group": str(group).strip()}
    return _emit_with_vce(cmd, "clogit", args, style="robust")


def _panel(cmd: StataCommand) -> str:
    return str(cmd.options.get("i") or cmd.options.get("id") or "<panel_id>").strip()


_UNKNOWN_PANEL = (
    "The panel is declared by an earlier `xtset`: replace <panel_id> with the "
    "unit column. sp.stata reads the declaration."
)


def _with_panel_note(out: Dict[str, Any], unit: str) -> Dict[str, Any]:
    if out.get("ok") and unit == "<panel_id>":
        out["notes"] = list(out.get("notes") or []) + [_UNKNOWN_PANEL]
    return out


_ME = {
    "xtlogit": "melogit",
    "xtprobit": "meprobit",
    "xtpoisson": "mepoisson",
}


def _h_xt_binary(cmd: StataCommand) -> Dict[str, Any]:
    """``xtlogit`` / ``xtprobit`` / ``xtpoisson``.

    ``fe`` is the conditional likelihood: ``sp.clogit``, and for the Poisson
    ``sp.fepois``, where conditioning and dummies give the same fit. ``re``
    is the gamma effect of ``sp.xtpoisson``; with a normal effect it is a
    random-intercept model, integrated with 12 mean-variance adaptive points.
    """
    name = cmd.command
    y, xs = _split_varlist_y_x(cmd.varlist)
    if y is None or not xs:
        return _refuse(cmd, "an outcome and a regressor are needed")
    unit = _panel(cmd)
    if "pa" in cmd.options:
        return _refuse(cmd, "pa is the GEE: write it as xtgee")
    if "fe" in cmd.options:
        if name == "xtprobit":
            return _refuse(cmd, "Stata has no fixed-effects probit")
        if name == "xtlogit":
            args: Dict[str, Any] = {"y": y, "x": xs, "group": unit}
            return _with_panel_note(_emit("clogit", args, _code("clogit", args)), unit)
        # Stata's vce(robust) of a conditional likelihood is clustered on the
        # unit, and neither variance has a small-sample factor
        given: Dict[str, Any] = {}
        bad = _vce(cmd, given, ("oim",))
        if bad is not None or given.get("vce") == "cluster":
            return _refuse(cmd, "only vce(oim) and vce(robust) are translated")
        args = {
            "fml": f"{_build_formula(y, xs)} | {unit}",
            "vcov": {"CRV1": unit} if given.get("vce") == "robust" else "iid",
            "ssc": {"adj": False, "cluster_adj": False},
        }
        return _with_panel_note(_emit("fepois", args, _code("fepois", args)), unit)
    if name == "xtpoisson" and "normal" not in cmd.options:
        cmd.options.get("re")
        args = {"y": y, "x": xs, "id": unit}
        for option in ("exposure", "offset"):
            if cmd.options.get(option):
                args[option] = str(cmd.options[option]).strip()
        return _with_panel_note(
            _emit("xtpoisson", args, _code("xtpoisson", args)), unit
        )
    points: Any = 12
    if "intpoints" in cmd.options:
        points = _number(cmd, "intpoints")
        if not isinstance(points, int):
            return _refuse(cmd, "intpoints() needs a whole number")
    cmd.options.get("re"), cmd.options.get("normal")
    args = {
        "y": y,
        "x_fixed": xs,
        "group": unit,
        "nAGQ": points,
        "intmethod": "mvaghermite",
    }
    semantics = [
        "The variance of the random intercept is reported; Stata prints its "
        "logarithm (/lnsig2u) and the standard deviation (sigma_u)."
    ]
    out = _emit(_ME[name], args, _code(_ME[name], args), semantics=semantics)
    return _with_panel_note(out, unit)


# --------------------------------------------------------------- mixed models
_COVARIANCE = {
    "independent": "diagonal",
    "identity": "identity",
    "unstructured": "unstructured",
}


def _random_part(
    words: List[str],
) -> Tuple[Optional[str], List[str], List[str], List[str]]:
    """``(problem, fixed terms, groups, random slopes)`` of a ``||`` command."""
    text = " ".join(words)
    head, *levels = [part.strip() for part in text.split("||")]
    groups: List[str] = []
    slopes: List[str] = []
    for level in levels:
        m = re.fullmatch(r"([^\W\d]\w*)\s*:\s*(.*)", level)
        if m is None:
            return f"the level {level!r} is not `group: varlist`", [], [], []
        groups.append(m.group(1))
        terms = m.group(2).split()
        if any(not re.fullmatch(r"[^\W\d]\w*", t) for t in terms):
            return (
                "random slopes take plain variable names here (no R. or i.)",
                [],
                [],
                [],
            )
        if terms and len(levels) > 1:
            return "random slopes with nested levels are not translated", [], [], []
        slopes = terms
    if not groups:
        return "no `|| group:` was given", [], [], []
    return None, head.split(), groups, slopes


def _h_mixed(cmd: StataCommand) -> Dict[str, Any]:
    """``mixed`` and ``melogit`` / ``meprobit`` / ``mepoisson`` / ``menbreg`` /
    ``meologit`` / ``meoprobit``."""
    name, opts = cmd.command, cmd.options
    why, head, groups, slopes = _random_part(list(cmd.varlist))
    if why is not None or not head:
        return _refuse(cmd, why or "an outcome is needed")
    args: Dict[str, Any] = {
        "y": head[0],
        "x_fixed": head[1:],
        "group": groups[0] if len(groups) == 1 else groups,
    }
    if slopes:
        args["x_random"] = slopes
        given = str(opts.get("covariance") or "independent").strip().lower()
        full = [c for c in _COVARIANCE if len(given) >= 2 and c.startswith(given)]
        if len(full) != 1:
            return _refuse(cmd, f"covariance({given}) is not translated")
        args["cov_type"] = _COVARIANCE[full[0]]
    if "noconstant" in opts:
        if not slopes:
            return _refuse(cmd, "noconstant without a random slope")
        args["noconstant"] = True
    if name == "mixed":
        # ml is the default since Stata 13 (xtmixed's was reml)
        args["method"] = "reml" if "reml" in opts else "ml"
        opts.get("ml")
        return _emit_with_vce(cmd, "mixed", args)
    points: Any = 7
    if "intpoints" in opts:
        points = _number(cmd, "intpoints")
        if not isinstance(points, int):
            return _refuse(cmd, "intpoints() needs a whole number")
    method = str(opts.get("intmethod") or "mvaghermite").strip().lower()
    if method == "laplace":
        points = 1
    elif method != "mvaghermite":
        return _refuse(cmd, f"intmethod({method}) is not translated")
    if len(groups) > 1:
        return _refuse(
            cmd,
            f"nested levels: the standard errors of sp.{name} follow R's glmmTMB "
            "there, about 1% from Stata's. Call it with group=[outer, inner]",
        )
    varies = any(dict.get(opts, k) is not None for k in ("vce", "cluster"))
    if points > 1 and (slopes or varies or dict.__contains__(opts, "robust")):
        return _refuse(
            cmd,
            "with random slopes or a robust variance the nodes here are "
            "placed by another rule than Stata's, so a few points give "
            f"other digits. Call sp.{name} with nAGQ raised until the estimates "
            "settle, or write intmethod(laplace)",
        )
    args["nAGQ"] = points
    if points > 1:
        args["intmethod"] = method
    tool = name
    if name == "meoprobit":
        tool, args["link"] = "meologit", "probit"
    if cmd.options.get("offset"):
        args["offset"] = str(cmd.options["offset"]).strip()
    return _emit_with_vce(cmd, tool, args)


HANDLERS = {
    "intreg": _h_intreg,
    "rreg": _h_rreg,
    "tpoisson": _h_tpoisson,
    "zip": _h_zero_inflated,
    "zinb": _h_zero_inflated,
    "hetprobit": _h_hetprobit,
    "hetprob": _h_hetprobit,
    "fracreg": _h_fracreg,
    "betareg": _h_betareg,
    "biprobit": _h_biprobit,
    "heckprobit": _h_heckprobit,
    "heckprob": _h_heckprobit,
    "clogit": _h_clogit,
    "xtlogit": _h_xt_binary,
    "xtprobit": _h_xt_binary,
    "xtpoisson": _h_xt_binary,
    "mixed": _h_mixed,
    "melogit": _h_mixed,
    "meprobit": _h_mixed,
    "mepoisson": _h_mixed,
    "menbreg": _h_mixed,
    "meologit": _h_mixed,
    "meoprobit": _h_mixed,
}
