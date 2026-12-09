"""Formula text and factor-level helpers of the design backends.

Split from ``_design.py`` (which re-exports every name here): the part of
a fitted formula that is a design (:func:`_structural_formula`), and the
record of the factor levels a model was fitted on
(:func:`fitted_factor_levels`, :func:`reject_unseen_levels`,
:func:`known_factor_levels`). None of it builds a matrix.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from ..exceptions import MethodIncompatibility


def _names_in(code: str, columns: set) -> List[str]:
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        return [c for c in columns if re.search(rf"\b{re.escape(c)}\b", code)]
    out: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in columns and node.id not in out:
            out.append(node.id)
    return out


def _without_absorbed_part(formula: str) -> str:
    """A fixest formula ``y ~ x | fe`` (or ``y ~ x | fe | d ~ z``) without
    its absorbed effects: ``y ~ x`` (``y ~ x + d``).

    Only a ``|`` outside every bracket separates the parts; one inside
    ``I(a | b)`` is an operator and stays. The absorbed effects carry no
    coefficient, so the equation of the coefficients is the first part
    plus the endogenous regressors of an IV part.
    """
    head, rhs = formula.split("~", 1)
    parts, depth, last = [], 0, 0
    for i, ch in enumerate(rhs):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "|" and depth == 0:
            parts.append(rhs[last:i])
            last = i + 1
    if not parts:
        return formula
    parts.append(rhs[last:])
    slopes = parts[0].strip()
    for extra in parts[2:]:
        if "~" in extra:
            endog = extra.split("~", 1)[0].strip()
            slopes = f"{slopes} + {endog}" if slopes not in ("", "1") else endog
    return f"{head}~ {slopes or '1'}"


def _structural_formula(formula: str) -> str:
    """An IV formula with its ``(endog ~ instruments)`` block replaced by
    the endogenous regressors: the equation the coefficients belong to.

    ``y ~ w + (np.log(x) ~ z1 + z2)`` becomes ``y ~ w + np.log(x)``; the
    linearmodels spelling ``[x ~ z]`` is read the same way. A formula
    without such a block is returned as it is.
    """
    if "~" not in formula:
        return formula
    formula = _without_absorbed_part(formula)
    head, rhs = formula.split("~", 1)
    if "~" not in rhs:
        return formula
    depth, start, opener = 0, -1, ""
    for i, ch in enumerate(rhs):
        if ch in "([":
            if depth == 0:
                start, opener = i, ch
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0 and start >= 0 and "~" in rhs[start:i]:
                closes = ")" if opener == "(" else "]"
                if ch != closes:
                    continue
                endog = rhs[start + 1 : i].split("~", 1)[0].strip()
                return f"{head}~{rhs[:start]}{endog}{rhs[i + 1 :]}"
    return formula


def fitted_factor_levels(design_info: Any, columns: Sequence[Any]) -> Dict[str, Any]:
    """Levels of each factor of a fitted formula, ``{column: [levels]}``.

    The reference level has no dummy, so the coefficient names alone do not
    say which values of a factor the model saw; this record (plain values,
    picklable) does, and :func:`reject_unseen_levels` reads it at prediction
    time.  Only factors that are one column of the data (``C(g)``, ``g``,
    ``C(g, Treatment(...))``) are recorded.
    """
    out: Dict[str, Any] = {}
    infos = getattr(design_info, "factor_infos", None) or {}
    names = {str(c) for c in columns}
    for factor, info in infos.items():
        if getattr(info, "type", None) != "categorical":
            continue
        code = str(getattr(factor, "code", ""))
        used = _names_in(code, names)
        bare = len(used) == 1 and (
            code == used[0] or re.match(rf"^C\(\s*{re.escape(used[0])}\s*[,)]", code)
        )
        if not bare:
            continue
        out[used[0]] = [c.item() if hasattr(c, "item") else c for c in info.categories]
    return out


def reject_unseen_levels(
    levels: Any,
    frame: pd.DataFrame,
    context: str = "predict()",
    only: Optional[Sequence[str]] = None,
) -> None:
    """Raise when ``frame`` holds a factor level the model was not fitted on.

    A dummy-coded design gives such a row zeros in every dummy of the
    factor, which is the row of the reference level: the prediction would
    be the reference level's, without a word. ``context`` names the caller
    in the message; ``only`` restricts the check to these columns.
    """
    if not isinstance(levels, dict):
        return
    for var, seen in levels.items():
        if var not in frame.columns or (only is not None and var not in only):
            continue
        known = set()
        for level in seen:
            known.add(str(level))
            try:
                known.add(float(level))
            except (TypeError, ValueError):
                continue
        unseen = []
        for value in pd.unique(frame[var].dropna()):
            try:
                number: Any = float(value)
            except (TypeError, ValueError):
                number = None
            if str(value) not in known and number not in known:
                unseen.append(value.item() if hasattr(value, "item") else value)
        if unseen:
            raise MethodIncompatibility(
                f"{context}: {var!r} takes the value(s) {unseen} in the new "
                f"data, which the model was not fitted on (levels at fit "
                f"time: {list(seen)}). The model has no coefficient for "
                f"them, so there is no prediction for these rows.",
                recovery_hint=(
                    "Drop these rows, recode them to a fitted level, or "
                    "refit the model on data that includes the level."
                ),
                diagnostics={"variable": var, "unseen_levels": unseen},
            )


def known_factor_levels(result: Any, design: Any = None) -> Dict[str, Any]:
    """Levels of each factor the fit saw, ``{column: [levels]}``.

    The record the fit wrote (``data_info['factor_levels']``), or, for a
    fit that wrote none, the levels ``design`` read off the estimation data
    (the base level and one level per dummy).
    """
    recorded = (getattr(result, "data_info", None) or {}).get("factor_levels")
    if isinstance(recorded, dict):
        return recorded
    factors = getattr(design, "factors", None) or {}
    return {var: list(levels) for var, (levels, _base) in factors.items()}
