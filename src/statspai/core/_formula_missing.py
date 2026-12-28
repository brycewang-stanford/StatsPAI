"""Rows on which a comparison inside a formula has no answer.

``y ~ I(x > 0)`` on a row where ``x`` is missing: in Python ``nan > 0`` is ``False``,
so the row stayed in the sample as one with ``x <= 0``. R answers ``NA`` and
``na.omit`` drops the row, as every other term that reads a missing value does here.
:func:`undecided_rows` finds those rows. R's three-valued logic decides which they
are: ``NA & FALSE`` is ``FALSE`` and ``NA | TRUE`` is ``TRUE``, so such a row stays.

A term that says itself what a missing value means (``x.isna()``, ``x.fillna(0)``,
``x.isin([...])``) is left as it is.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

__all__ = ["undecided_rows", "drop_undecided_rows"]

_HAS_COMPARISON = re.compile(r"[<>]|[=!]=")
_HANDLES_MISSING = frozenset(
    "isna notna isnull notnull fillna isnan nan_to_num".split()
)


def _is_logical(node: ast.AST) -> bool:
    if isinstance(node, ast.Compare):
        return all(not isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
        return _is_logical(node.left) or _is_logical(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return _is_logical(node.operand)
    return False


def _logical_nodes(node: ast.AST) -> List[ast.AST]:
    """The outermost comparisons, with the ``&``, ``|`` and ``~`` around them."""
    if _is_logical(node):
        return [node]
    return [n for child in ast.iter_child_nodes(node) for n in _logical_nodes(child)]


def _names(node: ast.AST) -> Set[str]:
    found = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    for call in ast.walk(node):  # Q("a name")
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "Q":
            found |= {str(a.value) for a in call.args if isinstance(a, ast.Constant)}
    return found


def _handled(tree: ast.AST, inside: ast.AST) -> Set[str]:
    """Columns whose missing values the code treats outside ``inside``."""
    skip = {id(n) for n in ast.walk(inside)}
    found: Set[str] = set()
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or id(call) in skip:
            continue
        if getattr(call.func, "attr", "") in _HANDLES_MISSING:
            found |= _names(call)
    return found


def _nullable(col: pd.Series) -> pd.Series:
    """The column with ``pd.NA`` for missing, so that comparisons keep it."""
    if isinstance(col.dtype, np.dtype) and col.dtype.kind == "f":
        return col.astype("Float64")
    if isinstance(col.dtype, np.dtype) and col.dtype.kind in "iub":
        return col
    return col.astype(object).convert_dtypes()


def _no_answer(node: ast.AST, data: pd.DataFrame) -> np.ndarray:
    names = [c for c in _names(node) if c in data.columns]
    missing = {c: data[c].isna().to_numpy() for c in names}
    if not any(m.any() for m in missing.values()):
        return np.zeros(len(data), dtype=bool)
    from .utils import _FORMULA_FUNCTIONS

    space: Dict[str, Any] = dict(_FORMULA_FUNCTIONS)
    space["Q"] = lambda name: _nullable(data[name])
    space.update({c: _nullable(data[c]) for c in names})
    body: Any = node
    try:
        code = compile(ast.Expression(body), "<formula>", "eval")
        # the formula text is what patsy evaluates in the same namespace
        value = eval(code, {"__builtins__": {}}, space)  # nosec B307
        answer = pd.isna(value)
        answer = np.asarray(answer, dtype=bool).ravel()
        if len(answer) == len(data):
            return answer
    except (TypeError, ValueError, AttributeError, NameError, NotImplementedError):
        # an operation nullable columns do not support (dates): a missing operand
        # then leaves the comparison open
        answer = np.zeros(0, dtype=bool)
    out: np.ndarray = np.logical_or.reduce(list(missing.values()))
    return out


def undecided_rows(data: Any, codes: Iterable[str]) -> Optional[np.ndarray]:
    """Mask of the rows on which a comparison in ``codes`` is ``NA`` in R.

    ``codes`` are the factors of a formula as Python code. ``None`` when there is
    no such row.
    """
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        return None
    mask = np.zeros(len(data), dtype=bool)
    for code in codes:
        if not _HAS_COMPARISON.search(code):
            continue
        try:
            tree = ast.parse(code.strip(), mode="eval")
        except SyntaxError:  # the formula engine reports it
            continue
        for node in _logical_nodes(tree):
            handled = _handled(tree, node)
            if handled and _names(node) & handled:
                continue
            mask |= _no_answer(node, data)
    return mask if mask.any() else None


def drop_undecided_rows(data: Any, formula: Any) -> Any:
    """``data`` without the rows of :func:`undecided_rows`."""
    text = formula if isinstance(formula, str) else ""
    if text and not _HAS_COMPARISON.search(text):
        return data
    from ._formula_dtypes import formula_factor_codes

    mask = undecided_rows(data, formula_factor_codes(formula))
    return data if mask is None else data.loc[~mask]
