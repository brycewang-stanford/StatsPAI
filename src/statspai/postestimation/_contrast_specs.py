"""What ``variables={name: change}`` means in ``sp.comparisons``.

One reading of the change for the index models (:mod:`.marginaleffects`)
and the limited-dependent-variable models (:mod:`._ldv_marginaleffects`),
with R ``marginaleffects``' vocabulary:

* numeric variable: a number, ``"sd"``, ``"2sd"``, ``"iqr"``, ``"minmax"``
  or a pair ``(low, high)``. The four named changes are statistics of the
  **estimation sample**, whatever rows ``newdata`` holds;
* factor: ``"reference"`` (the default, each level against the first),
  ``"sequential"``, ``"pairwise"``, ``"minmax"`` (last level against the
  first), their ``"rev"`` forms, or a pair ``(low, high)`` of levels.

Anything else is refused: a change that is not understood must not return
the default contrast under the caller's name.
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility, StatsPAIWarning
from ._design import _IDENT_RE, _REFERENCE

SAMPLE_CHANGES = ("sd", "2sd", "iqr", "minmax")
FACTOR_CHANGES = (
    "reference",
    "sequential",
    "pairwise",
    "minmax",
    "revreference",
    "revsequential",
    "revpairwise",
)


def is_number(value: Any) -> bool:
    """A real scalar (NumPy scalars included), not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _is_pair(spec: Any) -> bool:
    return isinstance(spec, (list, tuple, np.ndarray)) and len(spec) == 2


def numeric_change(
    fn: str,
    var: str,
    spec: Any,
    x: pd.Series,
    sample: Callable[[], pd.Series],
) -> Tuple[str, Any, Any]:
    """``(label, low, high)`` of a numeric variable: the values to write in
    its column. ``x`` is the column of the evaluation rows; ``sample()``
    returns the column of the estimation sample (or raises) and is called
    only for the changes that are statistics of it."""
    if spec is None or is_number(spec):
        step = 1.0 if spec is None else float(spec)
        return f"+{step:g}", x, x + step
    if isinstance(spec, str) and spec in SAMPLE_CHANGES:
        s = sample().astype(float)
        if spec in ("sd", "2sd"):
            # Centred on the sample mean for every row (marginaleffects'
            # rule, whatever its "x + sd/2" label suggests).
            half = float(s.std(ddof=1)) * (0.5 if spec == "sd" else 1.0)
            tag = "sd/2" if spec == "sd" else "sd"
            mid = float(s.mean())
            return f"(x + {tag}) - (x - {tag})", mid - half, mid + half
        if spec == "iqr":
            a, b = np.quantile(s, [0.25, 0.75])
            return "Q3 - Q1", float(a), float(b)
        return "Max - Min", float(s.min()), float(s.max())
    if _is_pair(spec) and all(is_number(v) for v in spec):
        return f"{spec[1]:g} - {spec[0]:g}", float(spec[0]), float(spec[1])
    raise MethodIncompatibility(
        f"{fn}: the change for {var!r} must be a number, a pair "
        f"(low, high), or one of 'sd', '2sd', 'iqr', 'minmax'; got {spec!r}.",
        recovery_hint="E.g. variables={'x': 5}, {'x': 'sd'} or {'x': (0, 10)}.",
        diagnostics={"variable": var, "change": repr(spec)},
    )


def _find_level(levels: Sequence[Any], value: Any) -> Optional[Any]:
    from .margins import _same_level

    for lev in levels:
        if _same_level(lev, value):
            return lev
    return None


def factor_changes(
    fn: str, var: str, spec: Any, levels: Sequence[Any]
) -> List[Tuple[str, Any, Any]]:
    """``(label, low level, high level)`` of each contrast of a factor with
    the fitted ``levels`` (the reference level first)."""
    levels = list(levels)
    n = len(levels)
    name = "reference" if spec is None else spec
    pairs: List[Tuple[Any, Any]]
    if isinstance(name, str) and name in FACTOR_CHANGES:
        kind = name[3:] if name.startswith("rev") else name
        if kind == "reference":
            pairs = [(levels[0], lev) for lev in levels[1:]]
        elif kind == "sequential":
            pairs = [(levels[i - 1], levels[i]) for i in range(1, n)]
        elif kind == "pairwise":
            pairs = [(levels[i], levels[j]) for j in range(1, n) for i in range(j)]
        else:
            pairs = [(levels[0], levels[-1])] if n > 1 else []
        if name.startswith("rev"):
            pairs = [(hi, lo) for lo, hi in pairs]
    elif _is_pair(spec):
        found = [_find_level(levels, v) for v in spec]
        absent = [v for v, f in zip(spec, found) if f is None]
        if absent:
            raise MethodIncompatibility(
                f"{fn}: {absent} not among the levels of the factor {var!r} "
                f"the model was fitted on: {levels}.",
                recovery_hint="Pass a pair (low, high) of fitted levels.",
                diagnostics={"variable": var, "levels": levels, "unknown": absent},
            )
        pairs = [(found[0], found[1])]
    else:
        raise MethodIncompatibility(
            f"{fn}: the change for the factor {var!r} must be a pair (low, "
            f"high) of its levels or one of {list(FACTOR_CHANGES)}; got {spec!r}.",
            recovery_hint=f"Levels of {var!r}: {levels}. E.g. "
            f"variables={{{var!r}: 'pairwise'}}.",
            diagnostics={"variable": var, "change": repr(spec), "levels": levels},
        )
    if not pairs:
        raise MethodIncompatibility(
            f"{fn}: the factor {var!r} has a single level ({levels}); there "
            "is nothing to contrast.",
            recovery_hint="Name other variables in variables=.",
            diagnostics={"variable": var, "levels": levels},
        )
    return [(f"{hi} - {lo}", lo, hi) for lo, hi in pairs]


def is_binary(
    fn: str, var: str, column: pd.Series, from_fit: bool, stacklevel: int = 5
) -> bool:
    """Whether a numeric variable is contrasted 1 - 0: both values 0 and 1,
    and no other, in ``column``. With the estimation sample out of reach
    (``from_fit`` False) a single 0 or 1 in the new rows does not say, and
    the choice made (a numeric variable) is warned about."""
    values = set(pd.unique(column.dropna()))
    if values == {0, 1}:
        return True
    if not from_fit and len(values) == 1 and values <= {0, 1}:
        warnings.warn(
            StatsPAIWarning(
                f"{fn}: {var!r} takes the single value {values.pop()} "
                "in newdata and the estimation data is no longer reachable, "
                "so it is contrasted as a numeric variable (+1), not 1 - 0.",
                recovery_hint=f"Pass variables={{{var!r}: (0, 1)}} for the "
                "contrast of a binary variable.",
            ),
            stacklevel=stacklevel,
        )
    return False


def design_levels(design: Any, var: str) -> Optional[List[Any]]:
    """Levels of a factor of ``design`` (a design backend or a margins
    context), the reference first; None when one of them is unnamed (the
    reference level of a fit whose rows are out of reach)."""
    found = (getattr(design, "factors", None) or {}).get(var)
    if found is None or any(isinstance(v, str) and v == _REFERENCE for v in found[0]):
        return None
    return list(found[0])


def column_from_stored_design(result: Any, var: str) -> Optional[pd.Series]:
    """The estimation-sample values of ``var`` read from the design matrix
    the fit stored, when ``var`` is itself a column of it; else None."""
    info = getattr(result, "data_info", None) or {}
    X, names = info.get("X"), info.get("var_names")
    if X is None or names is None or not _IDENT_RE.match(str(var)):
        return None
    names = [str(c) for c in names]
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != len(names) or names.count(str(var)) != 1:
        return None
    return pd.Series(X[:, names.index(str(var))].astype(float))


def sample_unavailable(fn: str, var: str, change: Any) -> MethodIncompatibility:
    """The refusal of a sample-based change when the sample is out of reach."""
    return MethodIncompatibility(
        f"{fn}: the change {change!r} for {var!r} is a statistic of the "
        "estimation sample, which is no longer reachable from the result "
        "(it holds only a weak reference to the DataFrame it was fitted on). "
        "The rows of newdata are not a substitute.",
        recovery_hint=f"Keep the estimation DataFrame alive, or pass the two "
        f"values: variables={{{var!r}: (low, high)}}.",
        diagnostics={"variable": var, "change": change},
    )


__all__ = [
    "FACTOR_CHANGES",
    "SAMPLE_CHANGES",
    "column_from_stored_design",
    "design_levels",
    "factor_changes",
    "is_binary",
    "is_number",
    "numeric_change",
    "sample_unavailable",
]
