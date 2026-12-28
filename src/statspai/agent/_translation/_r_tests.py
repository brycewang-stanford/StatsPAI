"""R's classic tests: ``t.test``, ``wilcox.test``, ``cor.test`` and others.

The columns are read from a formula ``y ~ g`` or from vectors ``df$y``, ``df$x``.
Evidence: ``tests/reference_parity/test_r_calls_parity.py`` runs each translation
and compares the statistic, the p-value and the interval with R.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ._r import (
    _column,
    _dollar_column,
    _emit,
    _emit_error,
    _parse_c_vector,
    _split_top_level,
    _strip_quotes,
    _unread,
)
from ._r_models import _call, _number, _outcome, _true

__all__ = ["HANDLERS"]

_NAME = r"(?:[^\W\d]|\.)[\w.]*"
_VECTORS = (
    "{fn} needs columns: write `y ~ g` or `df$y`, `df$x`. Put computed vectors in "
    "the data frame first"
)


def _columns(
    pos: List[str], kw: Dict[str, str]
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """``(y, by, other)`` of ``y ~ g`` / ``df$y, df$x``; y is None if unreadable."""
    first = pos[0] if pos else kw.get("formula", kw.get("x"))
    text = _strip_quotes(first or "").strip()
    lhs, tilde, rhs = (part.strip() for part in text.partition("~"))
    if tilde:
        by = _outcome(rhs)  # factor(g) is g
        if re.fullmatch(_NAME, lhs) and rhs == "1":
            return lhs, None, None
        if re.fullmatch(_NAME, lhs) and re.fullmatch(_NAME, by):
            return lhs, by, None
        return None, None, None
    y = _dollar_column(text) if "$" in text or "[[" in text else None
    second = pos[1] if len(pos) > 1 else kw.get("y")
    if second is None:
        return y, None, None
    other = _dollar_column(second) if "$" in second or "[[" in second else None
    return (y, None, other) if other else (None, None, None)


def _level(kw: Dict[str, str], args: Dict[str, Any]) -> bool:
    if "conf.level" not in kw:
        return True
    level = _number(kw["conf.level"])
    if level is None or not 0 < level < 1:
        return False
    args["alpha"] = round(1 - level, 10)
    return True


def _finish(
    out: Dict[str, Any], kw: Dict[str, str], read: Tuple[str, ...], one_sided: str = ""
) -> Dict[str, Any]:
    """Report what was not read; ``alternative`` is in the result of some tests."""
    side = _strip_quotes(kw.get("alternative", "two.sided"))
    if "two.sided".startswith(side):
        return _unread(out, kw, read + ("alternative",))
    if one_sided:
        name = one_sided.format("less" if "less".startswith(side) else "greater")
        out["notes"].append(
            f"The p-value of alternative = {side!r} is {name} of the result; its "
            "interval is the two-sided one."
        )
    return _unread(out, kw, read)


def _h_t_test(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``t.test``: Welch unless ``var.equal = TRUE``."""
    y, by, other = _columns(pos, kw)
    mu = _number(kw.get("mu", "0"))
    args: Dict[str, Any] = {"y": y}
    if y is None or mu is None or not _level(kw, args):
        return _emit_error(_VECTORS.format(fn="t.test"), command="t.test")
    paired = _true(kw, "paired")
    equal = _true(kw, "var.equal")
    if by:
        if paired:
            return _emit_error("t.test: a formula with paired = TRUE", command="t.test")
        args["by"] = by
    if other:
        args["other"] = other
        args["paired"] = paired
    if (by or other) and not paired and not equal:
        args["unequal"] = True
    if mu:
        if (by or other) and not paired:
            return _emit_error(
                "t.test: mu= with two samples is not translated; subtract it from "
                "one of them",
                command="t.test",
            )
        args["mu"] = mu
    read = ("formula", "x", "y", "mu", "paired", "var.equal", "conf.level")
    out = _emit("ttest", args, _call("ttest", args))
    return _finish(out, kw, read, "`pvalue_{}`")


def _h_wilcox(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``wilcox.test``: exact in small samples, corrected otherwise."""
    y, by, other = _columns(pos, kw)
    mu = _number(kw.get("mu", "0"))
    paired = _true(kw, "paired")
    if y is None or mu is None or (by and (mu or paired)):
        return _emit_error(_VECTORS.format(fn="wilcox.test"), command="wilcox.test")
    if other and not paired:
        return _emit_error(
            "wilcox.test(x, y): the rank-sum test here takes the two samples in one "
            "column with a group column, wilcox.test(y ~ g)",
            command="wilcox.test",
        )
    if other and mu:
        return _emit_error("wilcox.test: mu= with pairs", command="wilcox.test")
    exact = kw.get("exact")
    how: Dict[str, Any] = {
        "exact": (
            _true(kw, "exact") if exact and _strip_quotes(exact) != "NULL" else "auto"
        ),
        "correction": _true(kw, "correct", True),
    }
    read = ("formula", "x", "y", "mu", "paired", "exact", "correct", "conf.level")
    kw.get("conf.level")
    if _true(kw, "conf.int"):
        read = tuple(r for r in read if r != "conf.level")
    else:
        read += ("conf.int",)
    notes = []
    if how["exact"] is True:
        notes.append(
            "With ties R replaces exact = TRUE by the normal approximation; here "
            "the exact distribution of the tied ranks is used."
        )
    if by:
        args = {"y": y, "by": by, **how}
        return _finish(_emit("ranksum", args, _call("ranksum", args), notes), kw, read)
    args = {"y": y}
    if other:
        args["other"] = other
    elif mu:
        args["value"] = mu
    args.update(how, zeros="drop")
    return _finish(_emit("signrank", args, _call("signrank", args), notes), kw, read)


def _h_group_test(tool: str, fn: str) -> Any:
    def handler(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
        y, by, other = _columns(pos, kw)
        if by is None and len(pos) < 2 and "g" in kw:
            by = _dollar_column(kw["g"])
        elif by is None and other and fn == "kruskal.test":
            by = other  # kruskal.test(df$y, df$g)
        if y is None or by is None:
            return _emit_error(f"{fn} needs `y ~ g` with two columns", command=fn)
        args = {"y": y, "by": by}
        return _finish(
            _emit(tool, args, _call(tool, args)), kw, ("formula", "x", "g", "y")
        )

    return handler


def _h_oneway(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``oneway.test(y ~ g, var.equal = TRUE)``; the default is Welch's test."""
    if not _true(kw, "var.equal"):
        return _emit_error(
            "oneway.test is Welch's test unless var.equal = TRUE; sp.oneway is the "
            "classic analysis of variance",
            command="oneway.test",
            suggestions=["oneway"],
        )
    y, by, _other = _columns(pos, kw)
    if y is None or by is None:
        return _emit_error("oneway.test needs `y ~ g`", command="oneway.test")
    args = {"y": y, "by": by}
    return _finish(
        _emit("oneway", args, _call("oneway", args)), kw, ("formula", "var.equal")
    )


def _h_shapiro(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    y, by, other = _columns(pos, kw)
    if y is None or by or other:
        return _emit_error(
            "shapiro.test needs one column, df$y", command="shapiro.test"
        )
    args = {"variables": y}
    return _finish(_emit("swilk", args, _call("swilk", args)), kw, ("x",))


def _h_cor_test(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    first = _strip_quotes(pos[0] if pos else kw.get("formula", "")).strip()
    m = re.fullmatch(rf"~\s*({_NAME})\s*\+\s*({_NAME})", first)
    if m:
        x: Optional[str] = m.group(1)
        y: Optional[str] = m.group(2)
    else:
        x, by, y = _columns(pos, kw)
        if by:
            x = None
    method = _strip_quotes(kw.get("method", "pearson"))
    args: Dict[str, Any] = {"x": x, "y": y}
    if x is None or y is None or method != "pearson" or not _level(kw, args):
        return _emit_error(
            "cor.test: two columns (df$x, df$y or ~ x + y) with Pearson's "
            "coefficient are translated. method = 'spearman' and 'kendall' use exact "
            "p-values in R; sp.spearman and sp.ktau use the large-sample ones",
            command="cor.test",
            suggestions=["spearman", "ktau"],
        )
    return _finish(
        _emit("cor_test", args, _call("cor_test", args)),
        kw,
        ("formula", "x", "y", "method", "conf.level"),
    )


def _h_var_test(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    y, by, other = _columns(pos, kw)
    args: Dict[str, Any] = {"y": y}
    if y is None or not (by or other) or not _level(kw, args):
        return _emit_error(_VECTORS.format(fn="var.test"), command="var.test")
    args["by" if by else "other"] = by or other
    notes = [
        "R prints the ratio of the variances and its interval; `estimate` and `ci` "
        "are the ratio of the standard deviations, their square roots."
    ]
    return _finish(
        _emit("sdtest", args, _call("sdtest", args), notes),
        kw,
        ("formula", "x", "y", "conf.level"),
        "`pvalue_{}`",
    )


def _h_prop_test(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``prop.test(c(x1, x2), c(n1, n2), correct =)``: X-squared is z squared."""
    given = [pos[0] if pos else kw.get("x"), pos[1] if len(pos) > 1 else kw.get("n")]
    parts = [[_number(v) for v in _parse_c_vector(g or "")] for g in given]
    args: Dict[str, Any] = {}
    if (
        any(len(p) != 2 or None in p for p in parts)
        or "p" in kw
        or not _level(kw, args)
    ):
        return _emit_error(
            "prop.test: two counts and two totals, prop.test(c(x1, x2), c(n1, n2)), "
            "are translated",
            command="prop.test",
            suggestions=["prtest", "bitest"],
        )
    counts, totals = parts
    args = {
        "n": [int(v) for v in totals if v is not None],
        "proportion": [c / n for c, n in zip(counts, totals) if c is not None and n],
        "correct": _true(kw, "correct", True),
        **args,
    }
    code = f"sp.prtest({', '.join(f'{k}={v!r}' for k, v in args.items())})"
    return _finish(
        _emit("prtest", args, code),
        kw,
        ("x", "n", "correct", "conf.level"),
        "`pvalue_{}`",
    )


def _in_r_order(formula: str) -> str:
    """
    The formula with its terms in the order R fits them.

    Sequential sums of squares depend on the order. ``sp.anova`` takes the
    terms as written (Stata's rule); R puts every main effect before the
    interactions, those of two factors before those of three, and so on.
    """
    import patsy

    left, right = formula.split("~", 1)
    try:
        terms = list(patsy.ModelDesc.from_formula(f"~ {right}").rhs_termlist)
    except patsy.PatsyError:  # sp.anova reports what is wrong with it
        return formula
    ordered = sorted(terms, key=lambda t: len(t.factors))
    if ordered == terms:
        return formula
    names = [t.name() for t in ordered if t.factors]
    no_constant = [] if any(not t.factors for t in terms) else ["0"]
    return f"{left.strip()} ~ {' + '.join(no_constant + names)}"


def _h_aov(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``aov(y ~ factor(g) + x, data)``: sequential sums of squares."""
    formula = _strip_quotes(pos[0] if pos else kw.get("formula", "")).strip()
    if "~" not in formula or re.search(r"\bError\s*\(", formula):
        return _emit_error(
            "aov: a formula without Error() strata is translated", command="aov"
        )
    formula = _in_r_order(formula)
    args = {"model": formula, "typ": 1}
    code = f"sp.anova({formula!r}, df, typ=1)"
    return _finish(_emit("anova", args, code), kw, ("formula",))


def _h_anova(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``anova(lm(...))``, type I, and ``car::Anova(lm(...), type =)``."""
    from ._r import from_r

    fn = kw.get("__fn__", "anova")
    fit = pos[0].strip() if pos else kw.get("mod", kw.get("object", ""))
    m = re.match(r"(?:stats::)?(lm|aov)\s*\(", fit)
    kind = {"1": 1, "2": 2, "II": 2, "3": 3, "III": 3}.get(
        _strip_quotes(kw.get("type", "2")) if fn == "Anova" else "1"
    )
    if m is None or len(pos) > 1 or kind is None:
        return _emit_error(
            f"{fn}: the table of one model written in the call, {fn}(lm(y ~ x, "
            "df)), is translated; sp.anova(m1, m2) compares fitted models",
            command=fn,
            suggestions=["anova"],
        )
    model = from_r(fit)
    if not model["ok"]:
        return model
    if model["dropped"] or set(model["arguments"]) - {"formula", "model", "typ"}:
        return _emit_error(
            f"{fn}: a fit with weights, an offset or a chosen sample is not "
            "translated; see sp.anova(formula, data, weights=)",
            command=fn,
        )
    formula = model["arguments"].get("formula") or model["arguments"]["model"]
    if kind == 1:
        formula = _in_r_order(formula)
    args = {"model": formula, "typ": kind}
    notes = []
    if kind == 3:
        notes.append(
            "R gives this table when the factors have sum-to-zero contrasts "
            "(contr.sum); with its default contrasts the type III rows of the terms "
            "inside an interaction have no meaning."
        )
    code = f"sp.anova({formula!r}, df, typ={kind})"
    return _finish(_emit("anova", args, code, notes), kw, ("type", "mod", "object"))


def _h_fisher(pos: List[str], kw: Dict[str, str], _: List[str]) -> Dict[str, Any]:
    """``fisher.test(table(df$a, df$b))`` or ``fisher.test(df$a, df$b)``."""
    given = [pos[0] if pos else kw.get("x", "")]
    given += [pos[1] if len(pos) > 1 else kw.get("y", "")]
    m = re.fullmatch(r"table\((.*)\)", given[0].strip(), flags=re.S)
    if m:
        given = _split_top_level(m.group(1))
    names = [_column(g) for g in given if g]
    args: Dict[str, Any] = {}
    if len(names) != 2 or None in names or not _level(kw, args):
        return _emit_error(
            "fisher.test: two columns, fisher.test(table(df$a, df$b)), are translated",
            command="fisher.test",
            suggestions=["fisher_test"],
        )
    args = {"row": names[0], "col": names[1], **args}
    return _finish(
        _emit("fisher_test", args, _call("fisher_test", args)),
        kw,
        ("x", "y", "conf.level"),
        "`pvalue_{}`",
    )


HANDLERS = {
    "aov": _h_aov,
    "anova": _h_anova,
    "Anova": _h_anova,
    "fisher.test": _h_fisher,
    "t.test": _h_t_test,
    "wilcox.test": _h_wilcox,
    "kruskal.test": _h_group_test("kwallis", "kruskal.test"),
    "oneway.test": _h_oneway,
    "shapiro.test": _h_shapiro,
    "cor.test": _h_cor_test,
    "var.test": _h_var_test,
    "prop.test": _h_prop_test,
}
