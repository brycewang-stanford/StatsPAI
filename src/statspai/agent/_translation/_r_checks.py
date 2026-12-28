"""What R users run around a regression: diagnostics, comparisons, curves.

``bptest`` / ``bgtest`` / ``dwtest`` / ``resettest`` / ``vif`` / ``lrtest`` /
``phtest`` take a fitted model, written in the call or by its name. The others read
a data frame. Evidence: ``tests/reference_parity/test_r_checks_parity.py`` runs each
translation and compares it with R.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from ._r import (
    _column,
    _column_list,
    _dollar_column,
    _emit,
    _emit_error,
    _h_rdrobust,
    _parse_c_vector,
    _split_top_level,
    _strip_quotes,
    _unread,
    from_r,
)
from ._r_models import _HARMLESS, _call, _number, _true
from ._r_terms import data_restriction
from ._r_tests import HANDLERS as _TESTS
from ._r_tests import _columns, _finish, _level

__all__ = ["HANDLERS"]

_NAME = r"(?:[^\W\d]|\.)[\w.]*"
_SURV = re.compile(
    rf"(?:survival::)?Surv\(\s*({_NAME})\s*,\s*({_NAME})\s*(?:,\s*({_NAME})\s*)?\)"
    r"\s*~(.*)",
    re.S,
)


# How R iterates and what it prints: nothing to carry over
_ITERATION = "control trace trace.it thresh maxit digits verbose algorithm slab".split()


_one_model_table = _TESTS["anova"]


class _NotRead(ValueError):
    """The call has a part without counterpart; the text says which."""


def _refusing(fn: str, handler: Any) -> Any:
    """The handler with :class:`_NotRead` turned into the reply of a refusal."""

    def read(pos: List[str], kw: Dict[str, str], rest: List[str]) -> Dict[str, Any]:
        try:
            for name in _ITERATION:  # each handler decides; from_r sees them as read
                kw.get(name)
            out: Dict[str, Any] = handler(pos, kw, rest)
            return out
        except _NotRead as exc:
            return _emit_error(f"{fn}: {exc}", command=fn)

    return read


# ------------------------------------------------------------- the fitted model
def _fit(text: str, kw: Dict[str, str], functions: str) -> Tuple[str, str, List[str]]:
    """``(code, formula, notes)`` of a fit in the call, or of the name of one."""
    text = text.strip()
    if re.fullmatch(_NAME, text):
        return text, "", [f"`{text}` is the fitted StatsPAI result."]
    if "~" in text and re.match(rf"{_NAME}\s*~", text):  # bptest(y ~ x, data = df)
        text = f"lm({text}, data = {kw.get('data', 'df')})"
    m = re.match(rf"(?:\w+::)?({_NAME})\s*\(", text)
    if m is None or m.group(1) not in functions.split():
        raise _NotRead(f"a fit of {functions.replace(' ', ', ')} is read, not {text!r}")
    out = from_r(text)
    if not out["ok"]:
        raise _NotRead(out["error"])
    lost = [name for name in out["dropped"] if name not in _HARMLESS]
    if lost:
        raise _NotRead(
            f"{', '.join(lost)} of the fit cannot be carried over; "
            "translate the fit first, then name it here"
        )
    formula = out["arguments"].get("formula") or out["arguments"].get("model") or ""
    notes = [] if out["dropped"] else list(out["notes"])
    return out["python_code"], str(formula), notes


def _first(pos: List[str], kw: Dict[str, str], *names: str) -> str:
    for name in names:
        if name in kw:
            return kw[name]
    if not pos:
        raise _NotRead("needs a fitted model")
    return pos[0]


def _estat(
    fit: Tuple[str, str, List[str]],
    test: str,
    options: Dict[str, Any],
    kw: Dict[str, str],
    read: str,
) -> Dict[str, Any]:
    code, _, notes = fit
    words = "".join(f", {k}={v!r}" for k, v in options.items())
    out = _emit(
        "estat",
        {"test": test, **options},
        f"sp.estat({code}, {test!r}{words})",
        notes,
    )
    return _unread(out, kw, tuple(read.split()))


def _h_bptest(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``bptest``: Koenker's version unless ``studentize = FALSE``."""
    fit = _fit(_first(pos, kw, "formula"), kw, "lm")
    options: Dict[str, Any] = {}
    if not _true(kw, "studentize", True):
        options["version"] = "normal"
    if "varformula" in kw:
        rhs = kw["varformula"].strip().lstrip("~").strip()
        terms = [t.strip() for t in rhs.split("+")]
        if re.match(r"fitted(\.values)?\(", rhs):
            options["variables"] = "fitted"
        elif all(re.fullmatch(_NAME, t) for t in terms):
            options["variables"] = terms
        else:
            raise _NotRead("varformula names regressors of the model or fitted(m)")
    return _estat(fit, "hettest", options, kw, "formula studentize varformula")


def _h_bgtest(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    fit = _fit(_first(pos, kw, "formula"), kw, "lm")
    order = _number(kw.get("order", "1"))
    if order is None or order != int(order):
        raise _NotRead("order is one whole number")
    options: Dict[str, Any] = {"lags": int(order)}
    if _strip_quotes(kw.get("type", "Chisq")) == "F":
        options["version"] = "fstat"
    if _number(kw.get("fill", "0")) != 0:
        raise _NotRead(
            "fill = 0 is translated; sp.estat(fit, 'bgodfrey', fill='drop') leaves "
            "out the first rows as Stata does, which is not the statistic of R"
        )
    return _estat(fit, "bgodfrey", options, kw, "formula order type fill")


def _h_dwtest(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    code, _formula, notes = _fit(_first(pos, kw, "formula"), kw, "lm")
    args: Dict[str, Any] = {}
    side = _strip_quotes(kw.get("alternative", "greater"))
    if side != "greater":
        args["alternative"] = {"two.sided": "two-sided"}.get(side, side)
    if "exact" in kw and kw["exact"].strip() != "NULL":
        args["exact"] = _true(kw, "exact")
    words = "".join(f", {k}={v!r}" for k, v in args.items())
    out = _emit("dwtest", args, f"sp.dwtest({code}{words})", notes)
    return _unread(out, kw, ("formula", "alternative", "exact", "iterations", "tol"))


def _h_resettest(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    fit = _fit(_first(pos, kw, "formula"), kw, "lm")
    power = kw.get("power", "2:3").strip()
    m = re.fullmatch(r"(?:2\s*:\s*)?(\d+)", power)
    if m is None or (":" not in power and power != "2"):
        raise _NotRead("power is 2 or 2:k")
    options: Dict[str, Any] = {"powers": int(m.group(1))}
    kind = _strip_quotes(kw.get("type", "fitted"))
    if kind == "regressor":
        options["rhs"] = True
    elif kind != "fitted":
        raise _NotRead(f"type = {kind!r} has no counterpart")
    return _estat(fit, "reset", options, kw, "formula power type")


def _h_vif(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    fit = _fit(_first(pos, kw, "mod"), kw, "lm")
    if re.search(r"\bC\(|factor\(|[:*]", fit[1].replace("**", "")):
        raise _NotRead(
            "with factors or interactions car reports generalized VIFs, one per "
            "term; sp.estat(fit, 'vif') has one per column"
        )
    return _estat(fit, "vif", {}, kw, "mod")


_LIKELIHOOD = "lm glm glm.nb polr multinom coxph clogit survreg tobit betareg zeroinfl"


def _h_lrtest(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    fits = [_fit(p, kw, _LIKELIHOOD) for p in pos]
    if len(fits) != 2:
        raise _NotRead("two fitted models are compared, the smaller one first")
    codes = [f[0] for f in fits]
    notes = list(dict.fromkeys(n for f in fits for n in f[2]))
    out = _emit("lrtest", {}, f"sp.lrtest({', '.join(codes)})", notes)
    out["notes"].append("The first model is the restricted one, the second the full.")
    return _unread(out, kw, ("object",))


def _h_anova(pos: List[str], kw: Dict[str, str], rest: List[str]) -> Dict[str, Any]:
    """``anova(m1, m2, ...)`` compares models; one model has its own table."""
    if len(pos) < 2 or kw.get("__fn__") != "anova":
        table: Dict[str, Any] = _one_model_table(pos, kw, rest)
        return table
    fits = [_fit(p, kw, "lm glm glm.nb polr multinom coxph") for p in pos]
    args: Dict[str, Any] = {}
    test = _strip_quotes(kw.get("test", ""))
    if test:
        if test not in ("F", "Chisq", "LRT"):
            raise _NotRead(f"test = {test!r} has no counterpart")
        args["test"] = "F" if test == "F" else "chi2"
    words = "".join(f", {k}={v!r}" for k, v in args.items())
    notes = list(dict.fromkeys(n for f in fits for n in f[2]))
    code = f"sp.anova({', '.join(f[0] for f in fits)}{words})"
    return _unread(_emit("anova", args, code, notes), kw, ("object", "test"))


def _h_phtest(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``phtest(fe, re)`` and ``phtest(y ~ x, data, index = )``."""
    if _strip_quotes(kw.get("method", "chisq")) != "chisq":
        raise _NotRead("method = 'chisq' is translated")
    first = pos[0].strip() if pos else kw.get("x", "")
    read = ("x", "x2", "method", "model", "index")
    if "~" in first and not re.match(r"(?:plm::)?plm\s*\(", first):
        model = _parse_c_vector(kw.get("model", 'c("within", "random")'))
        if len(model) != 2 or "index" not in kw:
            raise _NotRead("needs index = c(unit, time) and two models")
        if len(pos) > 1 and data_restriction(pos[1]) is not None:
            raise _NotRead("filter the data frame first")
        texts = [
            f'plm({first}, data = df, index = {kw["index"]}, model = "{m}")'
            for m in model
        ]
    else:
        texts = [first, pos[1] if len(pos) > 1 else kw.get("x2", "")]
    fits = [_fit(t, kw, "plm") for t in texts]
    code = f"sp.hausman({fits[0][0]}, {fits[1][0]})"
    out = _emit("hausman", {}, code, list(dict.fromkeys(fits[0][2] + fits[1][2])))
    return _unread(out, kw, read)


# --------------------------------------------------------------- pairs of groups
def _pairs(y: str, by: str, adjust: str, notes: List[str]) -> Dict[str, Any]:
    fit = f"sp.regress({f'{y} ~ C({by})'!r}, data=df)"
    args = {"variable": by, "adjust": adjust}
    return _emit(
        "pwcompare", args, f"sp.pwcompare({fit}, df, {by!r}, adjust={adjust!r})", notes
    )


def _h_tukey(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``TukeyHSD(aov(y ~ factor(g), data = df))``."""
    _code, formula, _notes = _fit(_first(pos, kw, "x"), kw, "aov")
    m = re.fullmatch(
        rf"\s*({_NAME})\s*~\s*"
        rf"(?:(?:C|factor|as\.factor)\(\s*({_NAME})\s*\)|({_NAME}))\s*",
        formula,
    )
    if m is None:
        raise _NotRead(
            "aov(y ~ g) with one factor is translated; with more terms R compares "
            "means that are not adjusted for the others"
        )
    args: Dict[str, Any] = {}
    if not _level(kw, args):
        raise _NotRead("conf.level is a number")
    by = m.group(2) or m.group(3)
    out = _pairs(m.group(1), by, "tukey", [])
    if args:
        out["arguments"].update(args)
        out["python_code"] = out["python_code"][:-1] + f", alpha={args['alpha']!r})"
    read = ["x", "conf.level", "ordered"]
    which = re.sub(
        r"^(?:as\.)?factor\((.*)\)$", r"\1", _strip_quotes(kw.get("which", ""))
    )
    if which == by:
        read.append("which")
    return _unread(out, kw, tuple(read))


def _h_pairwise_t(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    y = _dollar_column(pos[0] if pos else kw.get("x", ""))
    by = _dollar_column(pos[1] if len(pos) > 1 else kw.get("g", ""))
    if not y or not by:
        raise _NotRead("needs columns, pairwise.t.test(df$y, df$g)")
    if _true(kw, "paired") or not _true(kw, "pool.sd", True):
        raise _NotRead("the pooled standard deviation (the default) is translated")
    adjust = _strip_quotes(kw.get("p.adjust.method", kw.get("p.adj", "holm")))
    if adjust not in ("holm", "bonferroni", "none"):
        raise _NotRead(
            f"p.adjust.method = {adjust!r}: take adjust='none' and pass the p-values "
            "to sp.adjust_pvalues"
        )
    column = "pvalue" if adjust == "none" else "pvalue_adj"
    out = _pairs(y, by, adjust, [f"R prints the column `{column}`."])
    return _finish(out, kw, ("x", "g", "p.adjust.method", "p.adj", "pool.sd", "paired"))


def _h_p_adjust(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    raw = (pos[0] if pos else kw.get("p", "")).strip()
    method = _strip_quotes(kw.get("method", "holm"))
    ours = {"BH": "bh", "fdr": "bh", "BY": "by"}.get(method, method)
    args: Dict[str, Any] = {"method": ours}
    numbers = [_number(p) for p in _parse_c_vector(raw)]
    column = _dollar_column(raw)
    if raw.startswith("c(") and None not in numbers:
        args = {"pvalues": numbers, **args}
        code = f"sp.adjust_pvalues({numbers!r}, method={ours!r})"
    elif column:
        # p.adjust leaves missing values out of the count of tests
        code = f"sp.adjust_pvalues(df[{column!r}].dropna(), method={ours!r})"
    else:
        raise _NotRead("needs p-values, c(0.01, 0.04), or a column, df$p")
    if ours == "none":
        raise _NotRead("method = 'none' returns the p-values as they are")
    return _unread(_emit("adjust_pvalues", args, code), kw, ("p", "method"))


# --------------------------------------------------------------------- survival
def _surv(pos: List[str], kw: Dict[str, str]) -> Tuple[Dict[str, Any], str]:
    text = _strip_quotes(pos[0] if pos else kw.get("formula", "")).strip()
    m = _SURV.fullmatch(text)
    if m is None:
        raise _NotRead("Surv([start,] time, event) ~ g with column names is translated")
    if m.group(3):
        args = {"duration": m.group(2), "event": m.group(3), "start": m.group(1)}
    else:
        args = {"duration": m.group(1), "event": m.group(2)}
    return args, m.group(4).strip()


def _group(term: str) -> str:
    m = re.fullmatch(rf"(?:(?:as\.)?factor|C)\(\s*({_NAME})\s*\)|({_NAME})", term)
    if m is None:
        raise _NotRead("one group column is translated; combine several into one first")
    return m.group(1) or m.group(2)


def _h_survfit(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``survfit(Surv(t, e) ~ g)``: the interval is on the log scale in R."""
    args, rhs = _surv(pos, kw)
    if rhs != "1":
        args["group"] = _group(rhs)
    kind = _strip_quotes(kw.get("conf.type", "log"))
    if kind not in ("log", "log-log", "plain"):
        raise _NotRead(f"conf.type = {kind!r} has no counterpart")
    args["conf_type"] = kind
    read = ["formula", "conf.type"]
    if "conf.int" in kw:
        level = _number(kw["conf.int"])
        if level is None or not 0 < level < 1:
            raise _NotRead("conf.int is a number between 0 and 1")
        args["alpha"] = round(1 - level, 10)
        read.append("conf.int")
    for key in ("weights", "cluster"):
        column = _column(kw.get(key))
        if column:
            args[key] = column
            read.append(key)
    if "cluster" in args or _true(kw, "robust"):
        args["se_method"] = "ij"
    read.append("robust")
    out = _emit("kaplan_meier", args, _call("kaplan_meier", args))
    return _unread(out, kw, tuple(read))


def _h_survdiff(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    args, rhs = _surv(pos, kw)
    if "start" in args:
        raise _NotRead("Surv(time, event) without a start is translated")
    groups = []
    for term in (t.strip() for t in _split_top_level(rhs, "+")):
        m = re.fullmatch(rf"strata\(\s*({_NAME})\s*\)", term)
        if m:
            args["strata"] = m.group(1)
        else:
            groups.append(term)
    if len(groups) != 1:
        raise _NotRead("one group column is translated")
    args["group"] = _group(groups[0])
    rho = _number(kw.get("rho", "0"))
    if rho is None:
        raise _NotRead("rho is a number")
    if rho:
        args["rho"] = rho
    out = _emit("logrank_test", args, _call("logrank_test", args))
    return _unread(out, kw, ("formula", "rho"))


# ----------------------------------------------------------- one-line estimators
def _h_ks(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``ks.test(y ~ g, data)`` and ``ks.test(df$x, "pnorm", m, s)``."""
    y, by, _other = _columns(pos[:1], {})
    second = (pos[1] if len(pos) > 1 else kw.get("y", "")).strip()
    if y is None or (not by and _strip_quotes(second) not in ("pnorm", "punif")):
        raise _NotRead(
            'needs `y ~ g`, or `df$x` with "pnorm" or "punif"; two vectors go into '
            "one column with a group column"
        )
    if by and second:
        raise _NotRead("a formula takes no second sample")
    args: Dict[str, Any] = {"y": y}
    if by:
        args["by"] = by
    else:
        normal = _strip_quotes(second) == "pnorm"
        args["cdf"] = "normal" if normal else "uniform"
        names = ("mean", "sd") if normal else ("min", "max")
        given = [_number(p) for p in pos[2:]]
        params = [0.0, 1.0]
        for i, name in enumerate(names):
            value = given[i] if i < len(given) else _number(kw.get(name, str(i)))
            if value is None:
                raise _NotRead(f"{name} is a number")
            params[i] = value
        args["cdf_params"] = params
    exact = kw.get("exact", "NULL").strip()
    if exact == "NULL":
        note = (
            "R takes the exact p-value in small samples without ties (fewer than 100 "
            "values, or 10,000 pairs of values); pass exact=True for it."
        )
        notes = [note]
    else:
        args["exact"] = _true(kw, "exact")
        notes = []
    out = _emit("ksmirnov", args, _call("ksmirnov", args), notes)
    return _finish(out, kw, ("x", "y", "exact", "mean", "sd", "min", "max"))


def _h_nls(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``nls(y ~ a * exp(b * x), df, start = list(a = 1, b = 0))``."""
    text = _strip_quotes(pos[0] if pos else kw.get("formula", "")).strip()
    lhs, tilde, rhs = text.partition("~")
    m = re.fullmatch(r"(?:list|c)\s*\((.*)\)", kw.get("start", "").strip(), re.S)
    if not tilde or m is None:
        raise _NotRead("needs a formula and start = list(a = 1, b = 0)")
    start: Dict[str, float] = {}
    for part in _split_top_level(m.group(1), ","):
        name, eq, value = part.partition("=")
        number = _number(value)
        if not eq or number is None:
            raise _NotRead("start has one number for each parameter")
        start[name.strip()] = number
    if re.search(r"\bSS\w+\(", rhs):
        raise _NotRead("self-starting models are not translated; write the formula out")
    names = "|".join(re.escape(n) for n in sorted(start, key=len, reverse=True))
    model = re.sub(rf"(?<![\w.])({names})(?![\w.(])", r"{\1}", rhs.strip())
    args: Dict[str, Any] = {"formula": f"{lhs.strip()} ~ {model}", "start": start}
    read = ["formula", "start", "control", "trace", "algorithm", "model"]
    weights = _column(kw.get("weights"))
    if weights:
        args["weights"] = weights
        read.append("weights")
    return _unread(_emit("nls", args, _call("nls", args)), kw, tuple(read))


_RMA_READ = "yi vi sei method test level slab control digits verbose".split()


def _h_rma(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``metafor::rma(yi, vi, data = df)``; REML unless told otherwise."""
    if "mods" in kw or (pos and "~" in pos[0]):
        raise _NotRead(
            "moderators are not translated; see the method .meta_regression() of "
            "sp.meta_analysis(...)"
        )
    effect = _dollar_column(pos[0] if pos else kw.get("yi", ""))
    vi = _dollar_column(pos[1] if len(pos) > 1 else kw.get("vi", ""))
    sei = _dollar_column(kw.get("sei", ""))
    if not effect or not (vi or sei):
        raise _NotRead("needs the columns yi and vi, or yi and sei")
    method = _strip_quotes(kw.get("method", "REML"))
    ours = {"FE": "fixed", "EE": "fixed", "CE": "fixed"}.get(method, method)
    if ours not in ("REML", "DL", "ML", "PM", "fixed"):
        raise _NotRead(f"method = {method!r} has no counterpart")
    args: Dict[str, Any] = {"method": ours}
    test = _strip_quotes(kw.get("test", "z"))
    if test in ("knha", "hksj"):
        args["hksj"] = True
    elif test != "z":
        raise _NotRead(f"test = {test!r} has no counterpart")
    if "level" in kw:
        level = _number(kw["level"])
        if level is None:
            raise _NotRead("level is a number")
        args["alpha"] = round(1 - (level / 100 if level > 1 else level), 10)
    se = f"df[{sei!r}]" if sei else f"df[{vi!r}] ** 0.5"
    words = "".join(f", {k}={v!r}" for k, v in args.items())
    code = f"sp.meta_analysis(df[{effect!r}], {se}{words})"
    out = _emit("meta_analysis", args, code)
    out["notes"].append("effects= and se= are columns of the data (see the code).")
    return _unread(out, kw, tuple(_RMA_READ))


def _h_loess(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    text = _strip_quotes(pos[0] if pos else kw.get("formula", "")).strip()
    y, tilde, rhs = (p.strip() for p in text.partition("~"))
    xs = [t.strip() for t in re.split(r"[+*]", rhs)]
    if not tilde or not all(re.fullmatch(_NAME, v) for v in [y, *xs]):
        raise _NotRead("needs y ~ x (or y ~ x1 + x2) with column names")
    args: Dict[str, Any] = {"y": y, "x": xs[0] if len(xs) == 1 else xs}
    for key, kind in (("span", float), ("degree", int)):
        if key in kw:
            value = _number(kw[key])
            if value is None:
                raise _NotRead(f"{key} is a number")
            args[key] = kind(value)
    if "family" in kw:
        args["family"] = _strip_quotes(kw["family"])
    read = ["formula", "span", "degree", "family"]
    weights = _column(kw.get("weights"))
    if weights:
        args["weights"] = weights
        read.append("weights")
    m = re.fullmatch(r"\s*(?:stats::)?loess\.control\((.*)\)\s*", kw.get("control", ""))
    control = {re.sub(r"[\s\"']", "", c) for c in m.group(1).split(",")} if m else set()
    if "surface=direct" in control:
        args["surface"] = "direct"
    if control <= {"surface=direct", "surface=interpolate", "statistics=exact"}:
        read.append("control")
    notes = []
    if args.get("family") != "symmetric" and "statistics=exact" not in control:
        notes.append(
            "The fitted values are those of R; the standard errors are R's with "
            'statistics = "exact" (its default approximates them).'
        )
    if len(xs) > 1 and "surface" not in args:
        notes.append(
            "R interpolates between the vertices of a grid for several regressors; "
            'sp.loess fits at every point, R\'s loess.control(surface = "direct").'
        )
    out = _emit("loess", args, _call("loess", args), notes)
    return _unread(out, kw, tuple(read))


def _h_sensemakr(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``sensemakr(lm(y ~ d + x, df), treatment = "d", ...)``, or a formula."""
    first = _first(pos, kw, "model", "formula")
    if re.fullmatch(_NAME, first.strip()):
        raise _NotRead("write the model in the call, sensemakr(lm(y ~ d + x, df), ...)")
    formula = _fit(first, kw, "lm")[1]
    y, _tilde, rhs = (p.strip() for p in formula.partition("~"))
    terms = [t.strip() for t in _split_top_level(rhs, "+")]
    treat = _strip_quotes(kw.get("treatment", ""))
    if treat not in terms:
        raise _NotRead("treatment names a term of the model")
    controls = [t for t in terms if t != treat]
    if not all(re.fullmatch(_NAME, t) for t in [y, *terms]):
        raise _NotRead("the terms of the model must be columns")
    args: Dict[str, Any] = {"y": y, "treat": treat, "controls": controls}
    if "benchmark_covariates" in kw:
        named = _parse_c_vector(kw["benchmark_covariates"])
        if not set(named) <= set(controls):
            raise _NotRead("benchmark_covariates names controls of the model")
        args["benchmark"] = named
    for key in ("kd", "ky"):
        if key in kw:
            m = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", kw[key])
            if m:
                numbers: List[Any] = list(range(int(m.group(1)), int(m.group(2)) + 1))
            else:
                numbers = [_number(v) for v in _parse_c_vector(kw[key])]
            if None in numbers:
                raise _NotRead(f"{key} holds numbers")
            args[key] = numbers
    alpha = _number(kw.get("alpha", "0.05"))
    if alpha is None:
        raise _NotRead("alpha is a number")
    if alpha != 0.05:
        args["alpha"] = alpha
    if _number(kw.get("q", "1")) != 1:
        raise _NotRead("q = 1 (an effect brought to zero) is translated")
    out = _emit("sensemakr", args, _call("sensemakr", args))
    read = "model formula treatment benchmark_covariates kd ky alpha q"
    return _unread(out, kw, tuple(read.split()))


def _h_rdbwselect(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """The arguments ``rdrobust`` and ``rdbwselect`` share, and ``all``."""
    every = _true(kw, "all")
    shared = {k: v for k, v in kw.items() if k != "all"}
    kw.get("all")
    out = _h_rdrobust(pos, shared, [])
    if not out["ok"]:
        return {**out, "command": "rdbwselect"}
    args = out["arguments"]
    if "weights" in args:
        raise _NotRead("weights are not translated")
    if every:
        args["all"] = True
    words = ", ".join(["df"] + [f"{k}={v!r}" for k, v in args.items()])
    out.update(tool="rdbwselect", python_code=f"sp.rdbwselect({words})")
    for key in shared:  # what _h_rdrobust read
        kw.get(key)
    return out


def _h_glmnet(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``glmnet(x, y, lambda = )`` and ``cv.glmnet(x, y, foldid = )``."""
    cv = kw.get("__fn__") == "cv.glmnet"
    x = _column_list(pos[0] if pos else kw.get("x", ""))
    y = _dollar_column(pos[1] if len(pos) > 1 else kw.get("y", ""))
    if not x or not y or (len(x) == 1 and "$" not in str(pos[:1]) + kw.get("x", "")):
        raise _NotRead(
            'needs columns: glmnet(as.matrix(df[, c("x1", "x2")]), df$y); build the '
            "columns of a model.matrix() first"
        )
    family = _strip_quotes(kw.get("family", "gaussian"))
    if family not in ("gaussian", "binomial", "multinomial"):
        raise _NotRead(f"family = {family!r} has no counterpart")
    args: Dict[str, Any] = {"y": y, "x": x, "cv": cv}
    if family != "gaussian":
        args["family"] = family
    read = ["x", "y", "family", "thresh", "maxit", "trace.it"]
    numbers = {"alpha": "alpha", "nlambda": "n_lambda"}
    numbers["lambda.min.ratio"] = "lambda_min_ratio"
    if cv:
        numbers["nfolds"] = "n_folds"
    for theirs, ours in numbers.items():
        if theirs in kw:
            value = _number(kw[theirs])
            if value is None:
                raise _NotRead(f"{theirs} is a number")
            whole = ours in ("n_lambda", "n_folds")
            args[ours] = int(value) if whole else value
            read.append(theirs)
    for theirs, ours in (("lambda", "lambda_"), ("penalty.factor", "penalty_factor")):
        if theirs in kw:
            values = [_number(v) for v in _parse_c_vector(kw[theirs])]
            if None in values:
                raise _NotRead(f"{theirs} holds numbers")
            args[ours] = values
            read.append(theirs)
    for flag in ("standardize", "intercept"):
        if flag in kw:
            args[flag] = _true(kw, flag, True)
            read.append(flag)
    notes = []
    if cv:
        fold = _dollar_column(kw.get("foldid", ""))
        if fold:
            args["foldid"] = fold
            read.append("foldid")
        else:
            notes.append(
                "The folds are random in both programs; the same foldid= gives the "
                "same numbers."
            )
        measure = _strip_quotes(kw.get("type.measure", "default"))
        if measure in ("default", "deviance") or (
            measure == "mse" and family == "gaussian"
        ):
            read.append("type.measure")
        notes.append("rule='min' is lambda.min, rule='1se' is lambda.1se.")
    out = _emit("glmnet", args, _call("glmnet", args), notes)
    return _unread(out, kw, tuple(read))


HANDLERS = {
    fn: _refusing(fn, handler)
    for fn, handler in {
        "bptest": _h_bptest,
        "bgtest": _h_bgtest,
        "dwtest": _h_dwtest,
        "resettest": _h_resettest,
        "vif": _h_vif,
        "lrtest": _h_lrtest,
        "anova": _h_anova,
        "phtest": _h_phtest,
        "TukeyHSD": _h_tukey,
        "pairwise.t.test": _h_pairwise_t,
        "p.adjust": _h_p_adjust,
        "survfit": _h_survfit,
        "survdiff": _h_survdiff,
        "ks.test": _h_ks,
        "nls": _h_nls,
        "rma": _h_rma,
        "loess": _h_loess,
        "sensemakr": _h_sensemakr,
        "rdbwselect": _h_rdbwselect,
        "glmnet": _h_glmnet,
        "cv.glmnet": _h_glmnet,
    }.items()
}
