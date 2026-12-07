"""Designs of the two-part count models (zip / zinb / hurdle).

* ``split_bar_formula`` reads R ``pscl``'s ``y ~ count terms | zero terms``.
* ``equation_terms`` reads an ``inflate=`` / ``zero=`` list, where ``'1'``
  (or ``'Intercept'``, ``'_cons'``) is the constant alone.
* ``record_levels`` keeps the levels of every factor a term list expands,
  and ``design_matrix`` rebuilds one equation's design on new rows with
  those levels, so that ``predict(data)`` codes a factor as the fit did
  whatever levels the new rows happen to contain.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility


def _split_top(text: str, sep: str) -> List[str]:
    """Split ``text`` on ``sep`` outside parentheses / brackets."""
    parts: List[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def split_bar_formula(formula: str) -> Tuple[str, Optional[str]]:
    """``'y ~ a + b | z'`` -> ``('y ~ a + b', 'y ~ z')``; no bar -> second None.

    The second formula carries the outcome so that the shared term reader
    (``zeroinflated._formula_terms``) can read it. More than one bar is
    refused.
    """
    if "~" not in formula:
        return formula, None
    lhs, rhs = formula.split("~", 1)
    blocks = _split_top(rhs, "|")
    if len(blocks) == 1:
        return formula, None
    if len(blocks) > 2 or not blocks[1].strip():
        raise MethodIncompatibility(
            f"The formula {formula!r} has more than one '|' block or an "
            "empty one; write 'y ~ count terms | zero terms'.",
            recovery_hint="Use one bar: 'y ~ x1 + x2 | z1 + z2'.",
            diagnostics={"formula": formula},
        )
    return f"{lhs}~{blocks[0]}", f"{lhs}~{blocks[1]}"


#: Spellings of "the constant alone" accepted in ``inflate=`` / ``zero=``:
#: Stata ``inflate(_cons)``, R pscl ``| 1``, the library's ``Intercept``.
_CONSTANT_SPELLINGS = frozenset({"1", "intercept", "const", "_cons", "cons"})


def equation_terms(terms: Any) -> List[str]:
    """The regressor list of a second equation (``inflate=`` / ``zero=``)
    without the constant, which every equation carries anyway.

    ``['1']`` / ``['Intercept']`` / ``['_cons']`` (Stata's
    ``inflate(_cons)``) therefore mean the constant alone, as ``[]`` does.
    A bare string is one term, not a sequence of characters.
    """
    if isinstance(terms, str):
        terms = [terms]
    return [
        t
        for t in list(terms)
        if not (isinstance(t, str) and t.strip().lower() in _CONSTANT_SPELLINGS)
    ]


def _factor_columns_of(entry: str, data: pd.DataFrame) -> List[str]:
    """Columns an entry codes as a factor (``C(g)``, ``i.g``, a text or
    ``category`` column, or such a factor inside ``a:b``)."""
    from ..core._covariates import _factor_column, _is_categorical, _split_interaction

    out: List[str] = []
    for part in _split_interaction(entry) if ":" in entry else [entry]:
        named = _factor_column(part)
        col = named if named is not None else part
        if col in data.columns and (named is not None or _is_categorical(data[col])):
            out.append(col)
    return out


def record_levels(data: pd.DataFrame, terms: Sequence[str]) -> Dict[str, List[Any]]:
    """Levels (in coding order) of every factor the terms expand."""
    from ..core._covariates import _levels

    levels: Dict[str, List[Any]] = {}
    for entry in terms:
        if not isinstance(entry, str):
            continue
        for col in _factor_columns_of(entry, data):
            levels.setdefault(col, _levels(data[col]))
    return levels


def _padded(
    data: pd.DataFrame, levels: Dict[str, List[Any]]
) -> Tuple[pd.DataFrame, int]:
    """``data`` followed by scratch rows that show every fitted level.

    The expansion sorts the levels it sees, so the scratch rows make it
    code each factor exactly as at fit time. They are repeated so the
    frame is long enough for the identifier check of the expansion.
    """
    n = len(data)
    if not levels or n == 0:
        return data, n
    width = max(len(v) for v in levels.values())
    template = data.iloc[[0] * width].copy()
    for col, lv in levels.items():
        values = list(lv) + [lv[0]] * (width - len(lv))
        if isinstance(data[col].dtype, pd.CategoricalDtype):
            template[col] = pd.Categorical(values, categories=data[col].cat.categories)
        else:
            template[col] = values
    reps = max(1, int(np.ceil((2 * width + 2) / width)))
    pad = pd.concat([template] * reps, ignore_index=True)
    out = pd.concat([data.reset_index(drop=True), pad], ignore_index=True)
    for col in levels:
        if isinstance(data[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype(data[col].dtype)
    return out, n


def design_matrix(
    data: pd.DataFrame,
    terms: Sequence[str],
    levels: Dict[str, List[Any]],
    columns: Sequence[str],
    function: str,
) -> np.ndarray:
    """One equation's design on ``data``: the fitted ``columns`` (``'const'``
    is the constant), built from the fit's ``terms`` with its factor
    ``levels``. A factor level the fit did not see is refused."""
    from .zeroinflated import _expand_terms

    for col, lv in levels.items():
        if col not in data.columns:
            raise MethodIncompatibility(
                f"predict(): the prediction data has no column {col!r}.",
                recovery_hint="Pass data with every variable of the fitted model.",
                diagnostics={"missing_columns": [col]},
            )
        unseen = set(data[col].dropna().unique()) - set(lv)
        if unseen:
            raise MethodIncompatibility(
                f"predict(): column {col!r} has level(s) the fit did not see: "
                f"{sorted(unseen, key=repr)[:5]}.",
                recovery_hint="Keep to the levels present at fit time.",
                diagnostics={"column": col},
            )
    frame, n = _padded(data, levels)
    frame, names = _expand_terms(frame, list(terms), function)
    wanted = [c for c in columns if c != "const"]
    missing = [c for c in wanted if c not in frame.columns]
    if missing:
        raise MethodIncompatibility(
            f"predict(): cannot rebuild the column(s) {missing} from the data.",
            recovery_hint="Pass data with every variable of the fitted model.",
            diagnostics={"missing_columns": missing},
        )
    parts = []
    for c in columns:
        if c == "const":
            parts.append(np.ones(len(frame)))
        else:
            parts.append(pd.to_numeric(frame[c], errors="raise").to_numpy(float))
    X = np.column_stack(parts) if parts else np.empty((len(frame), 0))
    return np.asarray(X[:n], dtype=float)
