"""Function-call terms (``np.log(y)``, ``I(x**2)``) for the native ``sp.feols``.

pyfixest evaluates ``np.log(hp)`` and ``I(hp ** 2)`` in a formula; the
native engine reads plain columns only. When pyfixest is not installed, or
``backend='native'`` is asked for, :func:`materialize_calls` evaluates each
such term once into a generated column and rewrites the formula, and
:func:`restore_names` puts the terms back on the fitted result, so the
coefficients carry the names pyfixest gives them.

Only whole ``+``-separated terms are rewritten: ``np.<f>(...)``,
``numpy.<f>(...)``, ``I(...)`` and ``log(...)``, ``sqrt(...)`` ... on
either side of ``~``, in the IV part, not in the fixed-effect part.
Infinite values (``np.log(0)``) become
missing and their rows are dropped, as fixest drops them. Anything else
(``np.log(x):z``, a function call among the fixed effects) is left as
written and refused with the native engine's message.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

#: Functions a term may call without ``np.``, the ones of every other formula of sp
FORMULA_FUNCTIONS: Dict[str, Any] = {
    f: getattr(np, f)
    for f in ("log", "log2", "log10", "log1p", "exp", "expm1", "sqrt", "abs")
}
_CALL = re.compile(
    r"^(?:(?:np|numpy)\.[A-Za-z_][A-Za-z0-9_.]*|I|"
    + "|".join(FORMULA_FUNCTIONS)
    + r")\(.*\)\Z",
    re.S,
)


def _is_call(term: str) -> bool:
    """One function call and nothing else: ``np.log(x) * np.log(z)`` crosses two
    terms."""
    if not _CALL.match(term):
        return False
    depth = 0
    for place, ch in enumerate(term):
        depth += {"(": 1, ")": -1}.get(ch, 0)
        if ch == ")" and depth == 0:
            return place == len(term) - 1
    return False


def _split_top(text: str, sep: str) -> List[str]:
    """Split on ``sep`` outside parentheses and brackets."""
    out: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return out


class _Columns(Mapping[str, Any]):
    """Names in an evaluated term: the data's columns as float arrays."""

    def __init__(self, data: pd.DataFrame) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        if key in self._data.columns:
            return pd.to_numeric(self._data[key], errors="raise").to_numpy(
                dtype=np.float64
            )
        raise KeyError(key)

    def __iter__(self) -> Any:
        return iter(self._data.columns)

    def __len__(self) -> int:
        return len(self._data.columns)


#: numpy functions a term may call besides the ufuncs (np.log, np.exp, ...).
_SAFE_NP_FUNCS = frozenset({"clip", "round", "around", "where"})


def _check_term(term: str) -> ast.Expression:
    """Parse ``term`` and refuse anything but arithmetic on columns.

    A term may use column names, numbers, arithmetic and comparison
    operators, ``I(...)`` and calls of numpy ufuncs (or ``np.clip`` /
    ``np.round`` / ``np.where``) written ``np.f(...)`` or ``numpy.f(...)``.
    Attribute access, other calls, subscripts and lambdas are refused, so
    formula text cannot reach files or other objects.
    """
    try:
        tree = ast.parse(term, mode="eval")
    except SyntaxError as exc:
        raise MethodIncompatibility(
            f"sp.feols: could not read the term {term!r}: {exc.msg}.",
            recovery_hint="Create the transformed column in the data and use "
            "its name in the formula.",
            diagnostics={"term": term},
        ) from exc
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.BoolOp,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Call,
        ast.Attribute,
        ast.operator,
        ast.unaryop,
        ast.cmpop,
        ast.boolop,
        ast.keyword,
    )
    for node in ast.walk(tree):
        bad = not isinstance(node, allowed)
        if isinstance(node, ast.Attribute):
            fn = getattr(np, node.attr, None)
            bad = not (
                isinstance(node.value, ast.Name)
                and node.value.id in ("np", "numpy")
                and (isinstance(fn, np.ufunc) or node.attr in _SAFE_NP_FUNCS)
            )
        elif isinstance(node, ast.Call):
            f = node.func
            bad = not (
                (isinstance(f, ast.Name) and f.id in {"I", *FORMULA_FUNCTIONS})
                or isinstance(f, ast.Attribute)
            )
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            bad = True
        if bad:
            raise MethodIncompatibility(
                f"sp.feols: the term {term!r} uses "
                f"{type(node).__name__} {ast.unparse(node)!r}, which a formula "
                "term cannot contain.",
                recovery_hint="Terms may use columns, numbers, arithmetic, "
                "I(...) and numpy ufuncs such as np.log(x); create any other "
                "transformation as a column first.",
                diagnostics={"term": term},
            )
    return tree


def _evaluate(term: str, data: pd.DataFrame) -> np.ndarray:
    env = {"__builtins__": {}, "np": np, "numpy": np, "I": lambda v: v}
    env.update(FORMULA_FUNCTIONS)
    code = compile(_check_term(term), "<formula term>", "eval")
    try:
        # The tree was vetted by _check_term: names, numbers, operators,
        # I() and numpy ufunc calls only.
        value = eval(code, env, _Columns(data))  # nosec B307
    except NameError as exc:
        raise MethodIncompatibility(
            f"sp.feols: the term {term!r} names something that is not a "
            f"column of the data ({exc}).",
            recovery_hint="Check the spelling, or create the column first.",
            diagnostics={"term": term},
        ) from exc
    except (TypeError, ValueError, AttributeError, SyntaxError) as exc:
        raise MethodIncompatibility(
            f"sp.feols: could not evaluate the term {term!r}: "
            f"{type(exc).__name__}: {exc}",
            recovery_hint="Create the transformed column in the data and use "
            "its name in the formula.",
            diagnostics={"term": term},
        ) from exc
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(len(data), float(arr))
    if arr.shape != (len(data),):
        raise MethodIncompatibility(
            f"sp.feols: the term {term!r} does not give one value per row "
            f"(shape {arr.shape}).",
            diagnostics={"term": term},
        )
    return np.where(np.isfinite(arr), arr, np.nan)


def _display_name(term: str) -> str:
    """The term as pyfixest (formulaic) names it: ``np.power(x,2)`` ->
    ``np.power(x, 2)``, ``I(x**2)`` -> ``I(x ** 2)``."""
    try:
        return ast.unparse(ast.parse(term, mode="eval"))
    except SyntaxError:
        return term


def materialize_calls(
    fml: str, data: pd.DataFrame
) -> Optional[Tuple[str, pd.DataFrame, Dict[str, str]]]:
    """``(formula, data, renames)`` with function-call terms evaluated into
    generated columns, or ``None`` when the formula has none."""
    if not isinstance(fml, str) or not isinstance(data, pd.DataFrame):
        return None
    parts = _split_top(fml, "|")
    head = _split_top(parts[0], "~")
    if len(head) != 2:
        return None
    # Which '|' parts carry terms: the head, and an IV part (one with '~').
    term_parts = {0}
    for k in range(1, len(parts)):
        if len(_split_top(parts[k], "~")) == 2:
            term_parts.add(k)
    new_cols: Dict[str, np.ndarray] = {}
    renames: Dict[str, str] = {}
    by_term: Dict[str, str] = {}

    def rewrite(side: str) -> str:
        terms = _split_top(side, "+")
        out = []
        for raw in terms:
            t = raw.strip()
            if t and _is_call(t):
                name = by_term.get(t)
                if name is None:
                    name = f"__fx{len(by_term)}__"
                    while name in data.columns:
                        name = f"_{name}_"
                    new_cols[name] = _evaluate(t, data)
                    by_term[t] = name
                    renames[name] = _display_name(t)
                out.append(f" {name} ")
            else:
                out.append(raw)
        return "+".join(out)

    new_parts = list(parts)
    for k in sorted(term_parts):
        sides = _split_top(parts[k], "~")
        new_parts[k] = "~".join(rewrite(s) for s in sides)
    if not new_cols:
        return None
    work = data.assign(**new_cols)
    return "|".join(new_parts), work, renames


def restore_names(res: Any, renames: Dict[str, str], fml: str) -> None:
    """Put the written terms back on a fitted result (in place)."""
    from .wrapper import _rename_terms

    _rename_terms(res, renames)
    mi = getattr(res, "model_info", None)
    if isinstance(mi, dict):
        mi["formula"] = fml
        mi["generated_terms"] = dict(renames)
    di = getattr(res, "data_info", None)
    if isinstance(di, dict):
        for key in ("dependent_var", "depvar"):
            if isinstance(di.get(key), str):
                di[key] = renames.get(di[key], di[key])
        X = di.get("X")
        if isinstance(X, pd.DataFrame):
            di["X"] = X.rename(columns=lambda c: renames.get(str(c), c))


_NATIVE_VCOV_MENU = "'iid', 'hetero' / 'HC1', {'CRV1': 'a'}, {'CRV1': 'a + b'}"


def no_native_route_error(
    fml: Any,
    data: Any,
    *,
    vcov: Any,
    cluster: Optional[str],
    weights: Optional[str],
    ssc: Any,
    fixef_rm: str,
    extra: Dict[str, Any],
    entry: str,
) -> Exception:
    """The ``MissingDependencyError`` for a call that needs pyfixest, saying
    which part of it the native engine cannot fit and what to use instead."""
    from ..exceptions import MissingDependencyError
    from . import _native

    reason = _native.plan(
        fml,
        data,
        vcov=vcov,
        cluster=cluster,
        weights=weights,
        ssc=ssc,
        fixef_rm=fixef_rm,
        extra=extra,
        multiway_ok=True,
        iv_ok=True,
    )
    if not isinstance(reason, str):
        reason = "the fit refused the design (absorbed or collinear regressors)"
    v = vcov.strip().upper() if isinstance(vcov, str) else None
    alt = (
        "For a model without absorbed fixed effects, sp.regress(formula, "
        "data, robust='hc1' | 'hc2' | 'hc3', cluster=...) fits it without "
        "pyfixest."
    )
    if v in ("HC2", "HC3"):
        why = (
            f"vcov={vcov!r} is outside the native variance menu "
            f"({_NATIVE_VCOV_MENU})"
        )
        alt = (
            f"Without fixed effects, sp.regress(formula, data, "
            f"robust={v.lower()!r}) gives it; with them, write the effects "
            "as C(fe) there."
        )
    elif ssc is not None:
        why = (
            "ssc= with two-way clustering, the IV form or a GLM is applied "
            "by pyfixest (the native engine applies it to OLS with iid / "
            "hetero / one-way CRV1)"
        )
    else:
        why = f"the native engine cannot fit it: {reason}"
    err = MissingDependencyError.for_package(
        "pyfixest", extra="fixest", purpose=f"this {entry} call"
    )
    err.message = (
        f"{entry}: pyfixest is not installed, and {why}. "
        f"Native calls: 'y ~ x1 + np.log(x2) | fe1 + fe2' (plain columns, "
        f"np.<f>() / I() terms, i() / C() factors, a:b products), the IV "
        f"form 'y ~ x | fe | d ~ z', vcov in {_NATIVE_VCOV_MENU}. Two "
        f"spellings need writing out: i(g) as i(g, ref=<level>), and C(g)*x "
        f"as C(g) + x + C(g):x."
    )
    err.recovery_hint = f"{err.recovery_hint}. {alt}"
    err.diagnostics["native_refusal"] = reason
    return err
