"""Column checks around patsy's design for formula estimators.

Three things patsy does without a word, each handled here:

* pandas nullable columns (``Int64``, ``Float64``, ``boolean``) make its
  categorical sniffer fail with "Cannot interpret 'Int64Dtype()' as a data
  type" (:func:`numpy_nullable_columns` casts them to numpy first);
* an ``object`` column holding Python objects that are neither text nor
  numbers (a column of bound methods, of lists) is coded as a factor with
  one level per object (:func:`refuse_object_columns`);
* a term that expands to no column at all (a text column with a single
  level) disappears from the design (:func:`warn_empty_terms`).
"""

from __future__ import annotations

import datetime as _dt
import numbers
import re
import warnings
from typing import Any, List, Set

import numpy as np
import pandas as pd

from ._formula_dtypes import formula_factor_codes

__all__ = [
    "numpy_nullable_columns",
    "refuse_object_columns",
    "warn_empty_terms",
]

_NAME = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\b(?!\s*\()")
_QUOTED_NAME = re.compile(r"""\bQ\(\s*(["'])(.*?)\1\s*\)""")
_STRING = re.compile(r"""(["']).*?\1""")
_CATEGORICAL = re.compile(r"^\s*C\s*\(")
_BARE = re.compile(r"^\s*[A-Za-z_]\w*\s*$")


def _names_in(code: str) -> Set[str]:
    names = {m.group(2) for m in _QUOTED_NAME.finditer(code)}
    names |= set(_NAME.findall(_STRING.sub(" ", _QUOTED_NAME.sub(" ", code))))
    return names


def _is_nullable(dtype: Any) -> bool:
    """A pandas extension dtype holding numbers or booleans."""
    if isinstance(dtype, np.dtype) or isinstance(dtype, pd.CategoricalDtype):
        return False
    if not pd.api.types.is_extension_array_dtype(dtype):
        return False
    if isinstance(dtype, pd.SparseDtype) or getattr(dtype, "kind", "") == "M":
        return False
    return bool(
        pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype)
    )


def _factor_only_names(formula: Any, boolean: bool) -> Set[str]:
    """Columns the formula reads only as factor levels.

    ``C(g)`` reads ``g`` as levels; a bare name reads it as a number,
    except a boolean column, which patsy codes as a factor by itself.
    """
    if formula is None:
        return set()
    levels: Set[str] = set()
    values: Set[str] = set()
    for code in formula_factor_codes(formula):
        names = _names_in(code)
        if _CATEGORICAL.match(code) or (boolean and _BARE.match(code)):
            levels |= names
        else:
            values |= names
    return levels - values


def numpy_nullable_columns(data: pd.DataFrame, formula: Any = None) -> pd.DataFrame:
    """Cast pandas nullable numeric / boolean columns to numpy for patsy.

    Without missing values a column gets its numpy type (``Int64`` ->
    ``int64``, ``boolean`` -> ``bool``), so ``C(g)`` names its levels as
    for an ordinary integer column (``C(g)[T.2]``). With missing values a
    column read only as factor levels becomes ``object`` (missing as
    ``None``, which patsy drops; the level names stay ``T.2`` / ``T.True``);
    any other becomes ``float64`` with ``NaN``, dropped by listwise
    deletion. ``formula`` (a string or a patsy ``DesignInfo``) tells which
    columns are read as levels; without it every column with missing values
    becomes ``float64``. The frame is copied only when a column is cast.
    """
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        return data
    hits = [c for c, t in data.dtypes.items() if _is_nullable(t)]
    if not hits:
        return data
    out = {}
    as_levels = None
    as_levels_bool = None
    for col in hits:
        s = data[col]
        dtype = s.dtype
        is_bool = pd.api.types.is_bool_dtype(dtype)
        np_dtype = getattr(dtype, "numpy_dtype", None)
        if not s.isna().any():
            target = np.dtype(bool) if is_bool else np_dtype
            if target is None:
                target = np.dtype(float)
            out[col] = s.to_numpy(dtype=target)
            continue
        if is_bool or (np_dtype is not None and np_dtype.kind in "iu"):
            if is_bool:
                if as_levels_bool is None:
                    as_levels_bool = _factor_only_names(formula, True)
                levels = as_levels_bool
            else:
                if as_levels is None:
                    as_levels = _factor_only_names(formula, False)
                levels = as_levels
            if str(col) in levels:
                values = s.to_numpy(dtype=object, na_value=None)
                out[col] = np.array(
                    [v if v is None else v.item() if hasattr(v, "item") else v
                     for v in values],
                    dtype=object,
                )  # fmt: skip
                continue
        out[col] = s.to_numpy(dtype=float, na_value=np.nan)
    return data.assign(**out)


_LABEL_TYPES = (str, bytes, bool, np.bool_, numbers.Number, _dt.date, _dt.time,
                pd.Timestamp, pd.Period, pd.Timedelta)  # fmt: skip


def refuse_object_columns(data: pd.DataFrame, formula: Any) -> None:
    """Refuse an ``object`` column of the formula that holds Python objects.

    Text, numbers, booleans, dates and missing values are labels or values;
    anything else (a function, a bound method such as ``m.fitted_values``
    stored without calling it, a list) has no meaning as a regressor, and
    patsy coded it as a factor with one level per distinct object.
    """
    if not isinstance(data, pd.DataFrame):
        return
    names: Set[str] = set()
    for code in formula_factor_codes(formula):
        names |= _names_in(code)
    bad: List[str] = []
    for col in data.columns:
        if str(col) not in names or data[col].dtype != object:
            continue
        kind = pd.api.types.infer_dtype(data[col], skipna=True)
        if kind not in ("mixed", "unknown-array"):
            continue
        for v in data[col]:
            if v is None or isinstance(v, _LABEL_TYPES):
                continue
            if isinstance(v, float) and np.isnan(v):
                continue
            bad.append(f"{col} ({type(v).__name__})")
            break
    if bad:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"Formula column(s) {bad} hold Python objects that are neither "
            "text nor numbers, so they are neither a variable nor a label.",
            recovery_hint=(
                "Store the values themselves: call the method (for example "
                "result.fitted_values() or result.predict()) before assigning "
                "the column."
            ),
            diagnostics={"columns": bad},
        )


def warn_empty_terms(X: Any, formula: str, stacklevel: int = 4) -> None:
    """Warn about formula terms that expand to no design column.

    A factor with a single level (a text column that is constant on the
    estimation sample) codes to zero treatment dummies, and the term
    vanished from the fit without a record. R refuses such a factor
    ("contrasts can be applied only to factors with 2 or more levels");
    Stata keeps it as an omitted base level. Here the fit goes on without
    the term, and the warning names it.
    """
    info = getattr(X, "design_info", None)
    slices = getattr(info, "term_slices", None)
    if not slices:
        return
    empty = [
        term.name()
        for term, sl in slices.items()
        if sl.stop - sl.start == 0 and term.factors
    ]
    if not empty:
        return
    from ..exceptions import AssumptionWarning

    warnings.warn(
        AssumptionWarning(
            f"The term(s) {empty} of {formula!r} expand to no column: each "
            "is a factor with a single level in the estimation sample, so "
            "the model is fitted without it (no coefficient, nothing to "
            "estimate).",
            recovery_hint=(
                "Drop the term, or check the column: a text or category "
                "column that takes one value carries no variation."
            ),
            diagnostics={"empty_terms": empty, "formula": formula},
        ),
        stacklevel=stacklevel,
    )
