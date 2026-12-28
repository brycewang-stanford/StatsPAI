"""R model calls whose estimator is in StatsPAI: mixed, limited, count, robust.

``lme4``, ``MASS`` (``glm.nb``, ``polr``), ``nnet::multinom``, ``survival``
(``survreg``, ``clogit``), ``AER::tobit``, ``truncreg``, ``pscl``, ``betareg``,
``quantreg::rq``, ``estimatr``, ``geepack::geeglm``, ``sampleSelection`` and the
generalised linear models of ``fixest``. Each handler writes out the defaults in
which R and the function here differ, and refuses a formula it cannot carry over.

Evidence: ``tests/reference_parity/test_r_calls_parity.py`` runs every translation
and compares each coefficient and standard error with what R prints.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ._r import (
    _column,
    _emit,
    _emit_error,
    _h_feols,
    _offset_argument,
    _split_top_level,
    _strip_quotes,
    _unread,
)

__all__ = ["HANDLERS"]

_NAME = r"(?:[^\W\d]|\.)[\w.]*"
_FACTOR = re.compile(rf"(?:as\.)?factor\(\s*({_NAME})\s*\)\Z")


def _call(tool: str, args: Dict[str, Any], lead: Tuple[str, ...] = ()) -> str:
    words = [repr(args[k]) for k in lead] + ["data=df"]
    words += [f"{k}={v!r}" for k, v in args.items() if k not in lead]
    return f"sp.{tool}({', '.join(words)})"


def _formula_of(
    pos: List[str], kw: Dict[str, str]
) -> Tuple[Optional[str], Optional[str]]:
    raw = pos[0] if pos else kw.get("formula")
    text = _strip_quotes(raw or "").strip()
    lhs, sep, rhs = text.partition("~")
    if not sep or not lhs.strip() or not rhs.strip():
        return None, None
    return lhs.strip(), rhs.strip()


def _outcome(lhs: str) -> str:
    """``factor(y)`` / ``ordered(y)`` on the left: the levels are read here."""
    m = re.fullmatch(rf"(?:as\.)?(?:factor|ordered)\(\s*({_NAME})\s*\)", lhs)
    return m.group(1) if m else lhs


def _true(kw: Dict[str, str], name: str, default: bool = False) -> bool:
    raw = kw.get(name)
    if raw is None:
        return default
    return _strip_quotes(raw).upper() in ("TRUE", "T")


def _number(raw: Optional[str]) -> Optional[float]:
    text = _strip_quotes(raw or "").strip()
    if text in ("Inf", "-Inf"):
        return float(text.replace("Inf", "inf"))
    try:
        return float(text)
    except ValueError:
        return None


# How long R iterates and what it stores: read, and nothing to carry over.
_HARMLESS = frozenset(
    "control trace Hess maxit reltol abstol maxMethod tol gradtol".split()
)


def _finish(
    out: Dict[str, Any], kw: Dict[str, str], read: Tuple[str, ...]
) -> Dict[str, Any]:
    for name in _HARMLESS.intersection(read):
        kw.get(name)
    return _unread(out, kw, read)


# ------------------------------------------------------------------- lme4
def _lme4_formula(
    fn: str, pos: List[str], kw: Dict[str, str]
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """``(lhs, rhs, why it is not translated)``.

    The mixed models read an lme4 formula themselves, so it is handed over as it
    was written and they refuse what they cannot fit.
    """
    lhs, rhs = _formula_of(pos, kw)
    if lhs is None or rhs is None or not re.search(r"\([^()]*\|[^()]*\)", rhs):
        return None, None, f"{fn} needs a formula `y ~ x + (1 | group)`"
    fixed = re.sub(r"\([^()]*\|[^()]*\)", "", rhs)
    if re.search(r"(^|\+)\s*0\s*(\+|$)|-\s*1\b", fixed):
        return None, None, f"{fn}: a fixed part without intercept is not supported"
    return lhs, rhs, None


def _h_lmer(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``lmer(y ~ x + (x | g), data, REML=)`` -> ``sp.mixed``."""
    lhs, rhs, why = _lme4_formula("lmer", pos, kw)
    if why:
        return _emit_error(why, command="lmer")
    args = {"y": f"{lhs} ~ {rhs}"}
    if not _true(kw, "REML", True):
        args["method"] = "ml"
    return _finish(
        _emit("mixed", args, _call("mixed", args)),
        kw,
        ("formula", "REML", "control"),
    )


_GLMER_TOOL = {
    ("binomial", "logit"): "melogit",
    ("binomial", "probit"): "meprobit",
    ("poisson", "log"): "mepoisson",
}


def _h_glmer(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``glmer(y ~ x + (1 | g), data, family, nAGQ)`` -> ``sp.melogit`` ..."""
    from ._r import _R_DEFAULT_LINK, _R_FAMILY

    lhs, rhs, why = _lme4_formula("glmer", pos, kw)
    if why:
        return _emit_error(why, command="glmer")
    raw = _strip_quotes(kw.get("family", "")).strip()
    m = _R_FAMILY.match(raw)
    if m is None:
        return _emit_error(
            "glmer needs family = binomial or poisson; without one R fits lmer",
            command="glmer",
        )
    family = m.group("name").lower()
    link = _strip_quotes(m.group("link") or "") or _R_DEFAULT_LINK.get(family)
    tool = _GLMER_TOOL.get((family, str(link)))
    if tool is None:
        return _emit_error(
            f"glmer(family = {raw}) is not translated: lme4 profiles the "
            "dispersion of the other families in its own way. See sp.meglm.",
            command="glmer",
            family=raw,
        )
    args: Dict[str, Any] = {"y": f"{lhs} ~ {rhs}"}
    trials = re.fullmatch(
        rf"cbind\(\s*({_NAME})\s*,\s*({_NAME})\s*-\s*({_NAME})\s*\)", str(lhs)
    )
    if trials and trials.group(1) == trials.group(3) and family == "binomial":
        args = {"y": f"{trials.group(1)} ~ {rhs}", "trials": trials.group(2)}
    elif "cbind(" in str(lhs):
        return _emit_error(
            f"glmer: the outcome {lhs!r} is not translated. trials= names a "
            "column: write cbind(s, n - s) with the number of trials in a "
            "column n",
            command="glmer",
        )
    if "nAGQ" in kw:
        points = _number(kw["nAGQ"])
        if points is None or points < 1:
            return _emit_error(
                "glmer(nAGQ = 0) skips the joint optimisation, which no "
                "function here does; use nAGQ = 1",
                command="glmer",
            )
        args["nAGQ"] = int(points)
    if link == "probit" and args.get("nAGQ", 1) < 9:
        return _emit_error(
            "glmer with the probit link: the Laplace approximation of lme4 uses "
            "the expected information and sp.meprobit the observed one (as "
            "glmmTMB and Stata), so the estimates differ by about one percent. "
            "Both agree with nAGQ = 9 or more",
            command="glmer",
        )
    return _finish(
        _emit(tool, args, _call(tool, args)),
        kw,
        ("formula", "family", "nAGQ", "control"),
    )


# ------------------------------------------------------------ fixest glm
def _h_fepois(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``fepois(y ~ x | f, data, vcov / cluster)``: read as ``feols``."""
    if "offset" in kw:
        return _emit_error(
            "the offset of a count or binary model with absorbed effects is not "
            "translated; sp.poisson(offset=) takes the effects as C(fe)",
            command=kw.get("__fn__"),
        )
    out = _h_feols(pos, kw, _)
    if not out.get("ok"):
        return out
    if out.get("tool") != "feols" or "| (" in str(out["arguments"].get("fml")):
        return _emit_error("fepois: only `y ~ x | f` is translated", command="fepois")
    out["tool"] = "fepois"
    out["python_code"] = out["python_code"].replace("sp.feols(", "sp.fepois(", 1)
    return out


def _h_feglm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``feglm(y ~ x | f, data, family = binomial)`` -> ``sp.feglm``."""
    from ._r import _R_DEFAULT_LINK, _R_FAMILY

    raw = _strip_quotes(kw.get("family", "gaussian")).strip()
    m = _R_FAMILY.match(raw)
    name = m.group("name").lower() if m else raw.lower()
    link = _strip_quotes(m.group("link") or "") if m else ""
    if name in ("logit", "probit"):
        family: Optional[str] = name
    elif name == "poisson" and link in ("", "log"):
        return _h_fepois(pos, kw, _)
    elif name == "binomial":
        family = {"": "logit", "logit": "logit", "probit": "probit"}.get(link)
    elif name == "gaussian" and link in ("", _R_DEFAULT_LINK["gaussian"]):
        family = "gaussian"
    else:
        family = None
    if family is None:
        return _emit_error(
            f"feglm(family = {raw}) is not translated; sp.feglm has gaussian, "
            "logit and probit",
            command="feglm",
        )
    if "offset" in kw:
        return _emit_error(
            "the offset of a count or binary model with absorbed effects is not "
            "translated; sp.poisson(offset=) takes the effects as C(fe)",
            command=kw.get("__fn__"),
        )
    out = _h_feols(pos, kw, _)
    if not out.get("ok") or out.get("tool") != "feols":
        return _emit_error("feglm: only `y ~ x | f` is translated", command="feglm")
    if "weights" in out["arguments"]:
        return _emit_error("feglm: weights are not translated", command="feglm")
    out["tool"] = "feglm"
    out["arguments"]["family"] = family
    out["python_code"] = (
        out["python_code"].replace("sp.feols(", "sp.feglm(", 1)[:-1]
        + f", family={family!r})"
    )
    return out


# ----------------------------------------------------- categorical outcomes
def _h_glm_nb(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``MASS::glm.nb``: standard errors at the estimated theta."""
    lhs, rhs = _formula_of(pos, kw)
    if lhs is None or _strip_quotes(kw.get("link", "log")) != "log":
        return _emit_error("glm.nb needs a formula and the log link", command="glm.nb")
    args = {"formula": f"{lhs} ~ {rhs}", "information": "expected"}
    offset = _offset_argument(kw)
    if offset:
        args[offset[0]] = offset[1]
    return _finish(
        _emit("nbreg", args, _call("nbreg", args, ("formula",))),
        kw,
        ("formula", "link", "control") + (("offset",) if offset else ()),
    )


def _h_polr(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``MASS::polr`` -> ``sp.ologit`` / ``sp.oprobit``."""
    lhs, rhs = _formula_of(pos, kw)
    method = _strip_quotes(kw.get("method", "logistic"))
    tool = {"logistic": "ologit", "probit": "oprobit"}.get(method)
    if lhs is None or tool is None:
        return _emit_error(
            f"polr(method = {method!r}): only a formula with 'logistic' or "
            "'probit' is translated",
            command="polr",
        )
    args = {"formula": f"{_outcome(lhs)} ~ {rhs}"}
    return _finish(
        _emit(tool, args, _call(tool, args, ("formula",))),
        kw,
        ("formula", "method", "Hess", "control"),
    )


def _h_multinom(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``nnet::multinom`` -> ``sp.mlogit``; the first level is the base."""
    lhs, rhs = _formula_of(pos, kw)
    if lhs is None:
        return _emit_error("multinom needs a formula", command="multinom")
    args = {"formula": f"{_outcome(lhs)} ~ {rhs}"}
    return _finish(
        _emit("mlogit", args, _call("mlogit", args, ("formula",))),
        kw,
        ("formula", "trace", "maxit", "reltol", "abstol", "Hess"),
    )


# --------------------------------------------------------------- survival
def _h_survreg(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``survival::survreg(Surv(t, d) ~ x, dist=)`` -> ``sp.survreg``."""
    lhs, rhs = _formula_of(pos, kw)
    dist = _strip_quotes(kw.get("dist", "weibull"))
    known = {
        "weibull": "weibull",
        "exponential": "exponential",
        "lognormal": "lognormal",
        "loglogistic": "loglogistic",
    }
    m = re.fullmatch(rf"Surv\(\s*({_NAME})\s*,\s*({_NAME})\s*\)", lhs or "")
    if (
        m is None
        or dist not in known
        or re.search(r"\b(strata|cluster|frailty)\(", rhs or "")
    ):
        return _emit_error(
            "survreg: `Surv(time, status) ~ x` with a weibull, exponential, "
            "lognormal or loglogistic distribution is translated, without "
            "strata(), cluster() or frailty() terms",
            command="survreg",
        )
    args: Dict[str, Any] = {
        "formula": f"{m.group(1)} ~ {rhs}",
        "event": m.group(2),
        "dist": known[dist],
    }
    cluster = _column(kw.get("cluster"))
    if cluster:
        args["cluster"] = cluster
    read = ("formula", "dist", "control") + (("cluster",) if cluster else ())
    return _finish(
        _emit("survreg", args, _call("survreg", args, ("formula",))), kw, read
    )


def _h_clogit(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``survival::clogit(y ~ x + strata(g))`` -> ``sp.clogit``."""
    lhs, rhs = _formula_of(pos, kw)
    strata = re.findall(rf"\bstrata\(\s*({_NAME})\s*\)", rhs or "")
    method = _strip_quotes(kw.get("method", "exact"))
    if lhs is None or len(strata) != 1 or method != "exact" or "cluster(" in str(rhs):
        return _emit_error(
            "clogit: `y ~ x + strata(g)` with one stratum column and the exact "
            "method is translated",
            command="clogit",
        )
    terms = [t for t in _split_top_level(str(rhs), "+") if "strata(" not in t]
    args = {"formula": f"{lhs} ~ {' + '.join(terms)}", "group": strata[0]}
    return _finish(
        _emit("clogit", args, _call("clogit", args, ("formula",))),
        kw,
        ("formula", "method", "control"),
    )


# --------------------------------------------------- censored and truncated
def _h_tobit(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``AER::tobit`` / ``censReg::censReg`` (left = 0, right = Inf)."""
    lhs, rhs = _formula_of(pos, kw)
    left = _number(kw.get("left", "0"))
    right = _number(kw.get("right", "Inf"))
    dist = _strip_quotes(kw.get("dist", "gaussian"))
    if lhs is None or left is None or right is None or dist != "gaussian":
        return _emit_error(
            "tobit: a formula with numeric left / right limits and the "
            "gaussian distribution is translated",
            command="tobit",
        )
    args: Dict[str, Any] = {
        "formula": f"{lhs} ~ {rhs}",
        "ll": None if left == float("-inf") else left,
        "ul": None if right == float("inf") else right,
    }
    return _finish(
        _emit("tobit", args, _call("tobit", args)),
        kw,
        ("formula", "left", "right", "dist", "control"),
    )


def _h_truncreg(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``truncreg::truncreg(y ~ x, point = 0, direction = "left")``."""
    lhs, rhs = _formula_of(pos, kw)
    point = _number(kw.get("point", "0"))
    side = _strip_quotes(kw.get("direction", "left"))
    kw.get("method")  # the optimiser of maxLik
    if lhs is None or point is None or side not in ("left", "right"):
        return _emit_error("truncreg needs a formula and a point", command="truncreg")
    args = {"formula": f"{lhs} ~ {rhs}", "ll" if side == "left" else "ul": point}
    return _finish(
        _emit("truncreg", args, _call("truncreg", args)),
        kw,
        ("formula", "point", "direction", "reltol", "method"),
    )


# ------------------------------------------------------------- two-part
def _two_parts(rhs: str) -> Tuple[List[str], List[str]]:
    """``x | z`` as two term lists; without a bar both parts have ``x``."""
    first, bar, second = rhs.partition("|")

    def terms(text: str) -> List[str]:
        coded = [t.strip() for t in _split_top_level(text, "+")]
        return [_FACTOR.sub(r"C(\1)", t) for t in coded if t and t != "1"]

    return terms(first), terms(second) if bar else terms(first)


def _h_two_part(
    fn: str, pos: List[str], kw: Dict[str, str]
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    lhs, rhs = _formula_of(pos, kw)
    dist = _strip_quotes(kw.get("dist", "poisson"))
    link = _strip_quotes(kw.get("link", "logit"))
    zero = _strip_quotes(kw.get("zero.dist", "binomial"))
    if lhs is None or dist not in ("poisson", "negbin") or link != "logit":
        why = f"{fn}: dist = 'poisson' or 'negbin' with the logit link is translated"
        return _emit_error(why, command=fn), None, dist
    if zero != "binomial":
        return _emit_error(f"{fn}: zero.dist = {zero!r}", command=fn), None, dist
    x, z = _two_parts(str(rhs))
    plain = all(re.fullmatch(rf"{_NAME}|C\({_NAME}\)", t) for t in x + z)
    if not plain or not x:
        return (
            _emit_error(
                f"{fn}: the terms must be columns or factor(column); create "
                "transformed terms as columns first",
                command=fn,
            ),
            None,
            dist,
        )
    return None, {"y": lhs, "x": x, "z": z}, dist


def _h_zeroinfl(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``pscl::zeroinfl(y ~ x | z, dist=)`` -> ``sp.zip_model`` / ``sp.zinb``."""
    error, parts, dist = _h_two_part("zeroinfl", pos, kw)
    if error is not None or parts is None:
        return error or {}
    args = {"y": parts["y"], "x": parts["x"], "inflate": parts["z"]}
    tool = "zip_model" if dist == "poisson" else "zinb"
    return _finish(
        _emit(tool, args, _call(tool, args)),
        kw,
        ("formula", "dist", "link", "control", "zero.dist"),
    )


def _h_hurdle(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``pscl::hurdle(y ~ x | z, dist=)`` -> ``sp.hurdle``."""
    error, parts, dist = _h_two_part("hurdle", pos, kw)
    if error is not None or parts is None:
        return error or {}
    args = {"y": parts["y"], "x": parts["x"], "zero": parts["z"]}
    args["count_model"] = "poisson" if dist == "poisson" else "negbin"
    return _finish(
        _emit("hurdle", args, _call("hurdle", args)),
        kw,
        ("formula", "dist", "link", "control", "zero.dist"),
    )


def _h_betareg(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``betareg::betareg(y ~ x | z, link=)``: expected information."""
    lhs, rhs = _formula_of(pos, kw)
    link = _strip_quotes(kw.get("link", "logit"))
    if lhs is None or link not in ("logit", "probit", "cloglog", "loglog"):
        return _emit_error(
            f"betareg(link = {link!r}) is not translated", command="betareg"
        )
    first, bar, second = str(rhs).partition("|")
    x, z = _two_parts(f"{first}|{second or '1'}")
    args: Dict[str, Any] = {"y": lhs, "x": x, "link": link, "information": "expected"}
    notes = []
    if bar and z:
        args["z"] = z
    else:
        notes.append(
            "betareg reports a constant precision phi itself; here it is "
            "ln(phi) (`_cons_phi`)."
        )
    return _finish(
        _emit("betareg", args, _call("betareg", args), notes),
        kw,
        ("formula", "link", "control"),
    )


# ------------------------------------------------------------- quantreg
def _h_rq(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``quantreg::rq(y ~ x, tau=)`` -> ``sp.qreg``."""
    lhs, rhs = _formula_of(pos, kw)
    tau = _number(kw.get("tau", "0.5"))
    kw.get("method")  # the algorithm; every one ends on the same minimum
    if lhs is None or tau is None or not 0 < tau < 1:
        return _emit_error(
            "rq: a formula with one tau is translated; call sp.qreg once per "
            "quantile (sp.sqreg for joint standard errors)",
            command="rq",
        )
    args = {"formula": f"{lhs} ~ {rhs}", "quantile": tau, "vce": "nid"}
    notes = [
        "Standard errors: summary(fit, se = 'nid'). summary.rq's own default "
        "is the rank inversion interval below 1,001 rows."
    ]
    return _finish(
        _emit("qreg", args, _call("qreg", args), notes),
        kw,
        ("formula", "tau", "method"),
    )


# ------------------------------------------------------------- estimatr
_SE_PLAIN = {
    "HC0": "hc0",
    "HC1": "hc1",
    "stata": "hc1",
    "HC2": "hc2",
    "HC3": "hc3",
    "classical": "nonrobust",
}


def _estimatr_vce(kw: Dict[str, str]) -> Tuple[Optional[str], Dict[str, Any]]:
    """The arguments of ``se_type`` / ``clusters``; or what is not translated."""
    se = _strip_quotes(kw.get("se_type", "")) or None
    clusters = kw.get("clusters")
    if clusters is None:
        kind = _SE_PLAIN.get(se or "HC2")
        if kind is None:
            return f"se_type = {se!r}", {}
        return None, {"robust": kind}
    column = _column(clusters)
    if column is None:
        return "clusters must be a column", {}
    if se == "stata":
        return None, {"cluster": column}
    if se in (None, "CR2"):
        return None, {"cluster": column, "vce": "CR2"}
    return f"se_type = {se!r} with clusters", {}


def _h_lm_robust(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``estimatr::lm_robust(y ~ x, data, clusters=, se_type=)``."""
    lhs, rhs = _formula_of(pos, kw)
    bad, how = _estimatr_vce(kw)
    if lhs is None or bad is not None:
        return _emit_error(
            f"lm_robust: {bad or 'a formula is needed'} is not translated",
            command="lm_robust",
        )
    args: Dict[str, Any] = {"formula": f"{lhs} ~ {rhs}", **how}
    read = ["formula", "se_type", "clusters"]
    weights = _column(kw.get("weights"))
    if weights:
        args["weights"] = weights
        read.append("weights")
    return _finish(
        _emit("regress", args, _call("regress", args, ("formula",))), kw, tuple(read)
    )


def _h_iv_robust(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``estimatr::iv_robust(y ~ d + x | z + x)``."""
    lhs, rhs = _formula_of(pos, kw)
    bad, how = _estimatr_vce(kw)
    first, bar, second = str(rhs or "").partition("|")
    regressors = [t.strip() for t in _split_top_level(first, "+") if t.strip()]
    given = [t.strip() for t in _split_top_level(second, "+") if t.strip()]
    endogenous = [t for t in regressors if t not in given]
    excluded = [t for t in given if t not in regressors]
    if lhs is None or not bar or bad is not None or not endogenous or not excluded:
        return _emit_error(
            f"iv_robust: {bad or 'write y ~ d + x | z + x'}: not translated",
            command="iv_robust",
        )
    exogenous = [t for t in regressors if t in given]
    inside = f"({' + '.join(endogenous)} ~ {' + '.join(excluded)})"
    args = {"formula": f"{lhs} ~ {' + '.join(exogenous + [inside])}", **how}
    return _finish(
        _emit("iv", args, _call("iv", args, ("formula",))),
        kw,
        ("formula", "se_type", "clusters"),
    )


# -------------------------------------------------------------- geepack
def _h_geeglm(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``geepack::geeglm(y ~ x, id=, family=, corstr=)`` -> ``sp.gee``."""
    from ._r import _R_DEFAULT_LINK, _R_FAMILY

    lhs, rhs = _formula_of(pos, kw)
    unit = _column(kw.get("id"))
    m = _R_FAMILY.match(_strip_quotes(kw.get("family", "gaussian")).strip())
    family = m.group("name").lower() if m else ""
    corstr = _strip_quotes(kw.get("corstr", "independence"))
    if (
        lhs is None
        or unit is None
        or family not in ("gaussian", "binomial", "poisson")
        or corstr not in ("independence", "exchangeable")
    ):
        return _emit_error(
            "geeglm: a formula, an id column, a gaussian, binomial or poisson "
            "family and corstr = 'independence' or 'exchangeable' are "
            "translated. geepack estimates 'ar1' from all pairs of a cluster; "
            "sp.gee(corstr='ar1') uses the adjacent ones, as gee::gee",
            command="geeglm",
        )
    args = {"formula": f"{lhs} ~ {rhs}", "id": unit, "family": family}
    link = _strip_quotes(m.group("link") or "") if m else ""
    if link and link != _R_DEFAULT_LINK.get(family):
        args["link"] = link
    args["corstr"] = corstr
    if corstr == "exchangeable":
        args["dof_correction"] = False
    return _finish(
        _emit("gee", args, _call("gee", args, ("formula",))),
        kw,
        ("formula", "id", "family", "corstr", "control"),
    )


# ------------------------------------------------------- sampleSelection
def _h_selection(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``selection(d ~ z, y ~ x, method=)`` and ``heckit(d ~ z, y ~ x)``."""
    fn = kw.get("__fn__", "selection")
    default = "2step" if fn == "heckit" else "ml"
    method = {"2step": "twostep", "ml": "ml"}.get(
        _strip_quotes(kw.get("method", default))
    )
    texts = [pos[0] if pos else kw.get("selection"), None]
    texts[1] = pos[1] if len(pos) > 1 else kw.get("outcome")
    equations = []
    for text in texts:
        lhs, sep, rhs = _strip_quotes(text or "").partition("~")
        terms = [_FACTOR.sub(r"C(\1)", t.strip()) for t in _split_top_level(rhs, "+")]
        if not sep or not all(re.fullmatch(rf"{_NAME}|C\({_NAME}\)", t) for t in terms):
            equations = []
            break
        equations.append((lhs.strip(), terms))
    if len(equations) != 2 or method is None or len(pos) > 2 and "list(" in pos[1]:
        return _emit_error(
            f"{fn}: two formulas, `d ~ z` and `y ~ x`, with columns or "
            "factor(column) are translated",
            command=fn,
        )
    (select, z), (y, x) = equations
    args = {"y": y, "x": x, "select": select, "z": z, "method": method}
    return _finish(
        _emit("heckman", args, _call("heckman", args)),
        kw,
        ("selection", "outcome", "method", "maxMethod", "tol", "reltol", "gradtol"),
    )


HANDLERS = {
    "lmer": _h_lmer,
    "glmer": _h_glmer,
    "fepois": _h_fepois,
    "feglm": _h_feglm,
    "glm.nb": _h_glm_nb,
    "polr": _h_polr,
    "multinom": _h_multinom,
    "survreg": _h_survreg,
    "clogit": _h_clogit,
    "tobit": _h_tobit,
    "censReg": _h_tobit,
    "truncreg": _h_truncreg,
    "zeroinfl": _h_zeroinfl,
    "hurdle": _h_hurdle,
    "betareg": _h_betareg,
    "rq": _h_rq,
    "lm_robust": _h_lm_robust,
    "iv_robust": _h_iv_robust,
    "geeglm": _h_geeglm,
    "heckit": _h_selection,
    "selection": _h_selection,
}
