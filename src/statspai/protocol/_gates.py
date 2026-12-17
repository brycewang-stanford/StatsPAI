"""Reading one number out of a result and holding it against a threshold."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, DataInsufficient

_MISSING = object()


def _unread(what: str) -> DataInsufficient:
    return DataInsufficient(what, recovery_hint="Name a number the step's result has.")


#: Columns or keys by which a row of a table can be named in a metric.
_ROW_KEYS = ("key", "name", "id", "term", "covariate", "step", "check")


def _child(obj: Any, name: str) -> Any:
    """``name`` inside ``obj``: a key, a column, a named row or an attribute."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key) == name:
                return value
        return _MISSING
    if isinstance(obj, pd.DataFrame):
        if name in obj.columns:
            return obj[name]
        for column in _ROW_KEYS:
            if column in obj.columns:
                hit = obj[obj[column].map(str) == name]
                if len(hit) == 1:
                    return dict(hit.iloc[0])
        return _MISSING
    if isinstance(obj, pd.Series):
        for key in obj.index:
            if str(key) == name:
                return obj[key]
        return _MISSING
    if isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, dict) and any(
                str(item.get(k)) == name for k in _ROW_KEYS if k in item
            ):
                return item
        return _MISSING
    if name.startswith("_"):
        return _MISSING
    value = getattr(obj, name, _MISSING)
    return _MISSING if callable(value) else value


def lookup(result: Any, metric: Any) -> Any:
    """The value ``metric`` names in ``result``.

    ``metric`` is a dotted path (``"pretrend_test.pvalue"``) or a list of
    its parts when one of them contains a dot. ``min:`` or ``max:`` before
    the path reduces a column to one number.
    """
    reduce = ""
    parts: List[str]
    if isinstance(metric, (list, tuple)):
        parts = [str(p) for p in metric]
    else:
        text = str(metric)
        if text.startswith(("min:", "max:")):
            reduce, text = text[:3], text[4:]
        parts = text.split(".")
    value: Any = result
    for part in parts:
        value = _child(value, part)
        if value is _MISSING:
            raise _unread(".".join(parts))
    if reduce:
        numbers = pd.to_numeric(pd.Series(list(value)), errors="coerce").dropna()
        if not len(numbers):
            raise _unread(".".join(parts))
        value = numbers.min() if reduce == "min" else numbers.max()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise _unread(".".join(parts) + " (not a finite number)")
    if not isinstance(value, (bool, int, float, str)):
        raise _unread(".".join(parts) + f" (a {type(value).__name__})")
    return value


def compare(left: Any, op: str, right: Any) -> bool:
    if op == "in":
        return left in list(right)
    if op == "not_in":
        return left not in list(right)
    if op == "==":
        return bool(left == right)
    if op == "!=":
        return bool(left != right)
    if isinstance(left, str) != isinstance(right, str):
        raise _unread(f"cannot compare {left!r} with {right!r}")
    return bool(
        {
            "<": left < right,
            "<=": left <= right,
            ">": left > right,
            ">=": left >= right,
        }[op]
    )


def evaluate(gate: Dict[str, Any], result: Any) -> Dict[str, Any]:
    """The decision one gate reaches on ``result``.

    A metric the result does not have counts as not met: a check that
    could not be read has not been passed.
    """
    on_fail = str(gate["on_fail"])
    metric = gate["metric"]
    out: Dict[str, Any] = {
        "metric": metric if isinstance(metric, str) else ".".join(map(str, metric)),
        "op": gate["op"],
        "threshold": gate["value"],
        "because": gate["because"],
    }
    try:
        wanted = gate["value"]
        if isinstance(wanted, dict) and set(wanted) == {"metric"}:
            wanted = out["threshold"] = lookup(result, wanted["metric"])
        out["value"] = lookup(result, metric)
        met = compare(out["value"], str(gate["op"]), wanted)
    except (DataInsufficient, TypeError) as exc:
        out["value"] = None
        out["note"] = f"not available: {exc.args[0] if exc.args else exc}"
        met = False
    out["outcome"] = "pass" if met else on_fail
    return out


def restrict(
    frame: pd.DataFrame, conditions: List[Dict[str, Any]]
) -> Tuple[pd.DataFrame, List[str]]:
    """The rows that meet every condition, and the conditions as text."""
    keep = pd.Series(True, index=frame.index)
    text = []
    for cond in conditions:
        column, op, value = cond["column"], cond["op"], cond["value"]
        if column not in frame.columns:
            raise ColumnNotFound(
                f"sample names column {column!r}, which is not in the data",
                recovery_hint="Check the step's sample block.",
                diagnostics={"missing_columns": [column]},
            )
        series = frame[column]
        if op == "in":
            keep &= series.isin(list(value))
        elif op == "not_in":
            keep &= ~series.isin(list(value))
        else:
            keep &= {
                "==": series.eq,
                "!=": series.ne,
                "<": series.lt,
                "<=": series.le,
                ">": series.gt,
                ">=": series.ge,
            }[op](value)
        text.append(f"{column} {op} {value}")
    return frame[keep], text
