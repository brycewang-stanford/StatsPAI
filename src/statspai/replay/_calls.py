"""Turn an analysis into a callable, and its return value into numbers."""

from __future__ import annotations

import ast
from typing import Any, Callable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

Triple = Tuple[float, float, float]

#: Names that stand for the data table in a call written as text.
_DATA_NAMES = ("data", "df")
_EST = ("estimate", "est", "coef", "ate")
_SE = ("se", "std_error", "std_err", "stderr")
_P = ("p_value", "pvalue", "p")


def _bad_call(name: str, why: str) -> MethodIncompatibility:
    return MethodIncompatibility(
        f"analysis {name!r}: {why}",
        recovery_hint=(
            "Write the call as \"sp.feols('y ~ x', data=df)\" with literal "
            "arguments and `df` for the table, or pass a function that takes "
            "the table and returns the estimate."
        ),
        diagnostics={"analysis": name},
    )


def from_text(name: str, text: str) -> Callable[[pd.DataFrame], Any]:
    """``"sp.feols('y ~ x', data=df)"`` as a function of the table.

    The text is parsed, never evaluated: one call to a public ``sp``
    function whose arguments are literals or the table.
    """
    import statspai as sp

    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise _bad_call(name, f"not a Python expression ({exc.msg})") from exc
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sp"
    ):
        raise _bad_call(name, "text must be a single call sp.<function>(...)")
    public = node.func.attr
    fn = getattr(sp, public, None) if not public.startswith("_") else None
    if public not in sp.__all__ or not callable(fn):
        raise _bad_call(name, f"sp.{public} is not a public function")

    uses_table = False

    def value(arg: ast.expr) -> Any:
        nonlocal uses_table
        if isinstance(arg, ast.Name) and arg.id in _DATA_NAMES:
            uses_table = True
            return _TABLE
        try:
            return ast.literal_eval(arg)
        except ValueError:
            raise _bad_call(
                name, f"argument {ast.unparse(arg)!r} is not a literal"
            ) from None

    args = [value(a) for a in node.args]
    if any(k.arg is None for k in node.keywords):
        raise _bad_call(name, "**kwargs is not supported")
    kwargs = {str(k.arg): value(k.value) for k in node.keywords}
    if not uses_table:
        raise _bad_call(name, "the call does not use the table (`df` or `data`)")

    def run(table: pd.DataFrame) -> Any:
        return fn(
            *[table if a is _TABLE else a for a in args],
            **{k: table if v is _TABLE else v for k, v in kwargs.items()},
        )

    return run


class _Table:
    """Placeholder for the table in a parsed call."""


_TABLE = _Table()


def _number(value: Any) -> float:
    if value is None or isinstance(value, (str, bool)):
        return float("nan")
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return float("nan")
    return float(arr.reshape(-1)[0]) if arr.size == 1 else float("nan")


def _first(get: Callable[[str], Any], names: Tuple[str, ...]) -> float:
    for key in names:
        out = _number(get(key))
        if np.isfinite(out):
            return out
    return float("nan")


def _from_table(params: pd.Series, obj: Any, term: Optional[str]) -> Triple:
    names: List[Any] = list(params.index)
    if term is None:
        slopes = [
            n
            for n in names
            if str(n).lower() not in ("intercept", "_cons", "const", "(intercept)")
        ]
        if len(slopes) != 1:
            raise MethodIncompatibility(
                f"the result has {len(slopes)} coefficients and no headline "
                "estimate, so the one to compare is not determined",
                recovery_hint="Pass term='<coefficient name>'.",
                diagnostics={"coefficients": [str(n) for n in names[:50]]},
            )
        term = slopes[0]
    if term not in params.index:
        raise MethodIncompatibility(
            f"the result has no coefficient {term!r}",
            recovery_hint="Pass term= one of the coefficient names listed.",
            diagnostics={"coefficients": [str(n) for n in names[:50]]},
        )

    def cell(*attrs: str) -> float:
        for attr in attrs:
            column = getattr(obj, attr, None)
            if isinstance(column, pd.Series) and term in column.index:
                return _number(column[term])
        return float("nan")

    return (
        _number(params[term]),
        cell("std_errors", "bse", "se"),
        cell("pvalues", "pvalue", "p_values"),
    )


def headline(obj: Any, term: Optional[str] = None) -> Triple:
    """(estimate, standard error, p-value) of one analysis.

    The last two are NaN when the analysis does not report them.
    """
    params = getattr(obj, "params", None)
    if term is not None and isinstance(params, pd.Series):
        out = _from_table(params, obj, term)
    elif isinstance(obj, Mapping):
        out = (_first(obj.get, _EST), _first(obj.get, _SE), _first(obj.get, _P))
    elif isinstance(obj, (tuple, list, np.ndarray)) and 1 <= len(obj) <= 3:
        row = [_number(v) for v in obj] + [float("nan")] * 2
        out = (row[0], row[1], row[2])
    elif np.isfinite(_number(obj)):
        out = (_number(obj), float("nan"), float("nan"))
    elif np.isfinite(_first(lambda k: getattr(obj, k, None), _EST)):
        out = (
            _first(lambda k: getattr(obj, k, None), _EST),
            _first(lambda k: getattr(obj, k, None), _SE),
            _first(lambda k: getattr(obj, k, None), _P),
        )
    elif isinstance(params, pd.Series):
        out = _from_table(params, obj, None)
    else:
        raise MethodIncompatibility(
            f"cannot read an estimate from a {type(obj).__name__}",
            recovery_hint=(
                "Return a number, a tuple (estimate, se, p), a dict with key "
                "'estimate', or a StatsPAI result."
            ),
        )
    if not np.isfinite(out[0]):
        raise MethodIncompatibility(
            "the estimate is missing or not finite",
            recovery_hint="Return one finite number as the estimate.",
        )
    return out
