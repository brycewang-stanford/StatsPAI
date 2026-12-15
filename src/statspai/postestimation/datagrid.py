"""Grids of regressor values (``sp.datagrid``).

The rows at which predictions and comparisons are evaluated: chosen values
for some variables, typical values (means, modes) or every level for the
rest. Follows R ``marginaleffects::datagrid`` (GPL-3, run as a black box).
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["datagrid"]

GRID_TYPES = ("mean_or_mode", "balanced", "counterfactual", "dataframe")

Summary = Union[str, Callable[[pd.Series], Any]]


def _unique(x: pd.Series) -> List[Any]:
    """Distinct values, in category order or sorted."""
    x = x.dropna()
    if isinstance(x.dtype, pd.CategoricalDtype):
        seen = set(x)
        return [c for c in x.cat.categories if c in seen]
    return sorted(pd.unique(x), key=lambda v: (str(type(v)), v))


def _mode(x: pd.Series) -> Any:
    """The most frequent value; of several, the one that comes first."""
    counts = x.dropna().value_counts(sort=False)
    top = set(counts.index[counts == counts.max()])
    return next(v for v in x.dropna() if v in top)


def _fivenum(x: pd.Series) -> List[float]:
    """Tukey's five numbers (R ``fivenum``): the hinges, not quartiles."""
    v = np.sort(x.dropna().to_numpy(dtype=float))
    n = len(v)
    n4 = np.floor((n + 3) / 2) / 2
    at = np.array([1, n4, (n + 1) / 2, n + 1 - n4, n])
    low, high = np.floor(at).astype(int) - 1, np.ceil(at).astype(int) - 1
    return list(0.5 * (v[low] + v[high]))


_NAMED: Dict[str, Callable[[pd.Series], Any]] = {
    "mean": lambda x: float(x.mean()),
    "median": lambda x: float(x.median()),
    "mode": _mode,
    "min": lambda x: x.min(),
    "max": lambda x: x.max(),
    "range": lambda x: [x.min(), x.max()],
    "minmax": lambda x: [x.min(), x.max()],
    "unique": _unique,
    "fivenum": _fivenum,
    "threenum": lambda x: [
        float(x.mean() - x.std()),
        float(x.mean()),
        float(x.mean() + x.std()),
    ],
}


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, (str, bytes)) or np.ndim(value) == 0:
        return [value]
    return list(value)


def _apply(f: Summary, x: pd.Series, what: str) -> List[Any]:
    if isinstance(f, str):
        if f not in _NAMED:
            raise MethodIncompatibility(
                f"datagrid: {what}={f!r} is not a known summary.",
                recovery_hint=f"Use one of {sorted(_NAMED)} or a function of "
                "a Series.",
            )
        f = _NAMED[f]
    try:
        return _as_list(f(x))
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"datagrid: {what} cannot be applied to {x.name!r} "
            f"({type(exc).__name__}: {exc}).",
            recovery_hint="Choose the summary by type (FUN_numeric=, "
            "FUN_character= ...) or by variable (x='median').",
            diagnostics={"variable": str(x.name)},
        ) from exc


def _kind(x: pd.Series) -> str:
    """The type that decides a variable's default value."""
    if isinstance(x.dtype, pd.CategoricalDtype):
        return "factor"
    if pd.api.types.is_bool_dtype(x):
        return "logical"
    if not pd.api.types.is_numeric_dtype(x):
        if pd.api.types.is_datetime64_any_dtype(x):
            return "other"
        return "character"
    values = x.dropna().to_numpy(dtype=float)
    if len(values) and set(np.unique(values)) <= {0.0, 1.0}:
        return "binary"
    if len(values) and np.all(values == np.round(values)):
        return "integer"
    return "numeric"


def _rounded_mean(x: pd.Series) -> int:
    return int(np.rint(x.mean()))


def _defaults(grid_type: str) -> Dict[str, Summary]:
    level: Summary = "unique" if grid_type == "balanced" else "mode"
    return {
        "numeric": "mean",
        "integer": _rounded_mean,
        "other": "mode",
        "character": level,
        "factor": level,
        "logical": level,
        "binary": level,
    }


def _source_frame(
    model: Any, newdata: Optional[pd.DataFrame], response: bool
) -> pd.DataFrame:
    """The rows that are summarised: ``newdata`` or the model's sample,
    restricted to its variables."""
    if (model is None) == (newdata is None):
        raise MethodIncompatibility(
            "datagrid: pass model= or newdata=, one of the two.",
            recovery_hint="sp.datagrid(model=fit, x=[0, 1]) or "
            "sp.datagrid(newdata=df, x=[0, 1]).",
        )
    if newdata is not None:
        if not isinstance(newdata, pd.DataFrame):
            raise MethodIncompatibility("datagrid: newdata= must be a DataFrame.")
        return newdata.reset_index(drop=True)
    from ._design import design_for, model_setting
    from ._glmm_scale import glmm_sample
    from ._me_model import _fitted_frame
    from .margins import _estimation_sample, _outcome_columns, _outcome_name

    frame = _fitted_frame(model)
    if frame is None or not hasattr(model, "params"):
        raise MethodIncompatibility(
            "datagrid: the data this model was fitted on cannot be reached; "
            "pass newdata= instead of model=.",
            recovery_hint="sp.datagrid(newdata=<the estimation data>, ...).",
        )
    frame = glmm_sample(model, frame)
    design = design_for(model, frame)
    sample, _ = _estimation_sample(model, frame, design, restrict=True)
    keep = [v for v in design.variables if v in sample.columns]
    for key in ("offset", "exposure"):
        column = model_setting(model, key)
        if isinstance(column, str) and column in sample.columns:
            keep.append(column)
    if response:
        keep += [
            c for c in _outcome_columns(_outcome_name(model), sample) if c not in keep
        ]
    wanted = set(keep)
    return sample[[c for c in sample.columns if c in wanted]].reset_index(drop=True)


def _given_values(name: str, given: Any, x: pd.Series) -> List[Any]:
    """User-given values: a list, a scalar, a function, or a function's
    name when no row has that string as its value."""
    if callable(given):
        return _apply(given, x, name)
    if isinstance(given, str) and given in _NAMED:
        is_value = not pd.api.types.is_numeric_dtype(x) and bool((x == given).any())
        if not is_value:
            return _apply(given, x, name)
    return _as_list(given)


def _column(values: Sequence[Any], like: Optional[pd.Series]) -> pd.Series:
    """``values`` with the categories of the source column, when they fit."""
    out = pd.Series(list(values))
    if like is not None and isinstance(like.dtype, pd.CategoricalDtype):
        if out.isin(like.cat.categories).all():
            return pd.Series(pd.Categorical(out, dtype=like.dtype))
    return out


def datagrid(
    model: Any = None,
    newdata: Optional[pd.DataFrame] = None,
    *,
    by: Optional[Union[str, Sequence[str]]] = None,
    grid_type: str = "mean_or_mode",
    response: bool = False,
    FUN: Optional[Summary] = None,
    FUN_character: Optional[Summary] = None,
    FUN_factor: Optional[Summary] = None,
    FUN_logical: Optional[Summary] = None,
    FUN_numeric: Optional[Summary] = None,
    FUN_integer: Optional[Summary] = None,
    FUN_binary: Optional[Summary] = None,
    FUN_other: Optional[Summary] = None,
    **at: Any,
) -> pd.DataFrame:
    """Grid of regressor values for ``newdata=`` (``marginaleffects::datagrid``).

    Every combination of the values given for some variables, the other
    variables held at a typical value. Pass the result to
    :func:`predictions`, :func:`comparisons` or :func:`slopes` to evaluate a
    quantity at a chosen profile instead of averaging over the sample.

    Parameters
    ----------
    model : fitted result, optional
        The variables and the estimation sample of this fit are used.
    newdata : DataFrame, optional
        Summarise these rows instead. Pass one of ``model`` and ``newdata``.
    by : str or list of str, optional
        Compute the typical values within each group of these columns: one
        sub-grid per observed combination.
    grid_type : str, default 'mean_or_mode'
        What a variable that is not named gets. ``'mean_or_mode'``: the mean
        of a numeric variable (rounded when all its values are whole
        numbers), the mode of a string, categorical, boolean or 0/1 one.
        ``'balanced'``: every level of those, and the mean of the numeric
        ones. ``'counterfactual'``: its observed values, the whole data set
        repeated once per combination of the named values (``rowidcf`` is
        the original row). ``'dataframe'``: as ``'mean_or_mode'``, with the
        named vectors bound side by side instead of crossed.
    response : bool, default False
        With ``model=``, include the outcome column.
    FUN : str or callable, optional
        Summary applied to every variable that is not named: a function of a
        Series, or ``'mean'``, ``'median'``, ``'mode'``, ``'min'``,
        ``'max'``, ``'range'``, ``'unique'``, ``'fivenum'`` (Tukey's five
        numbers), ``'threenum'`` (mean and mean -/+ one sd).
    FUN_character, FUN_factor, FUN_logical, FUN_numeric, FUN_integer, \
FUN_binary, FUN_other : str or callable, optional
        The same for variables of one type (string, categorical dtype,
        boolean, numeric, whole-numbered, 0/1, anything else). They take
        precedence over ``FUN`` and ``grid_type``.
    **at
        Values by variable: a list, a single value, a function of the
        column, or the name of one of the summaries above
        (``x=[0, 1]``, ``age='fivenum'``, ``region='unique'``).

    Returns
    -------
    DataFrame
        One row per combination. The variables that were not named come
        first, then the named ones; the first varies slowest.

    Notes
    -----
    Missing values are left out of every summary. A tie between modes goes
    to the value that appears first in the data.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> d = pd.DataFrame({"y": [1.0, 2.5, 2.0, 4.0, 4.5, 6.0],
    ...                   "x": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
    ...                   "g": ["a", "b", "a", "b", "a", "b"]})
    >>> sp.datagrid(newdata=d, x=[1, 2], g="unique")
              y  x  g
    0  3.333333  1  a
    1  3.333333  1  b
    2  3.333333  2  a
    3  3.333333  2  b
    >>> fit = sp.regress("y ~ x + C(g)", data=d)
    >>> sp.predictions(fit, newdata=sp.datagrid(model=fit, g=["a", "b"])).shape[0]
    2
    """
    if grid_type not in GRID_TYPES:
        raise MethodIncompatibility(
            f"datagrid: grid_type must be one of {list(GRID_TYPES)}; got "
            f"{grid_type!r}.",
            recovery_hint="E.g. grid_type='balanced'.",
        )
    frame = _source_frame(model, newdata, response)
    if len(frame) == 0:
        raise MethodIncompatibility("datagrid: there are no rows to summarise.")
    unknown = [v for v in at if v not in frame.columns]
    if unknown:
        raise MethodIncompatibility(
            f"datagrid: {unknown} are not "
            + ("variables of the model." if newdata is None else "columns of newdata."),
            recovery_hint=f"Available: {[str(c) for c in frame.columns]}.",
            diagnostics={"unknown": unknown},
        )
    groups = [by] if isinstance(by, str) else list(by or [])
    absent = [g for g in groups if g not in frame.columns]
    if absent:
        raise MethodIncompatibility(
            f"datagrid: by= column(s) {absent} are not in the data.",
            recovery_hint=f"Available: {[str(c) for c in frame.columns]}.",
        )
    both = [g for g in groups if g in at]
    if both:
        raise MethodIncompatibility(
            f"datagrid: {both} cannot be both in by= and given values.",
            recovery_hint="Drop it from one of the two.",
        )
    if grid_type == "counterfactual":
        if groups:
            raise MethodIncompatibility(
                "datagrid: by= has no use with grid_type='counterfactual', which "
                "keeps every row.",
                recovery_hint="Drop by=.",
            )
        return _counterfactual(frame, at)

    chosen = _defaults(grid_type)
    by_type: Dict[str, Optional[Summary]] = {
        "character": FUN_character,
        "factor": FUN_factor,
        "logical": FUN_logical,
        "numeric": FUN_numeric,
        "integer": FUN_integer,
        "binary": FUN_binary,
        "other": FUN_other,
    }
    for kind, f in by_type.items():
        if f is not None:
            chosen[kind] = f
        elif FUN is not None:
            chosen[kind] = FUN
    # the type of a variable is that of the whole column, also within by=
    rest = [c for c in frame.columns if c not in at]
    kinds = {c: _kind(frame[c]) for c in rest if c not in groups}

    def grid(rows: pd.DataFrame, level: Dict[Any, Any]) -> pd.DataFrame:
        values: Dict[Any, List[Any]] = {}
        for c in rest:
            if c in level:
                values[c] = [level[c]]
                continue
            if rows[c].notna().any():
                values[c] = _apply(chosen[kinds[c]], rows[c], f"FUN_{kinds[c]}")
            else:
                values[c] = [np.nan]
        for name, given in at.items():
            values[name] = _given_values(name, given, rows[name])
        empty = [c for c, v in values.items() if len(v) == 0]
        if empty:
            raise MethodIncompatibility(
                f"datagrid: no value for {empty}.",
                recovery_hint="Give at least one value per variable.",
            )
        if grid_type == "dataframe":
            return _bind(values, frame)
        table = list(itertools.product(*values.values()))
        _check_size(len(table))
        return pd.DataFrame(
            {c: _column([r[j] for r in table], frame[c]) for j, c in enumerate(values)}
        )

    if not groups:
        return grid(frame, {})
    key: Any = groups[0] if len(groups) == 1 else groups
    pieces = []
    for level, rows in frame.groupby(key, sort=True, observed=True):
        level = level if isinstance(level, tuple) else (level,)
        pieces.append(grid(rows, dict(zip(groups, level))))
    return pd.concat(pieces, ignore_index=True)


def _check_size(n: int) -> None:
    if n > 5_000_000:
        raise MethodIncompatibility(
            f"datagrid: the grid would have {n:,} rows.",
            recovery_hint="Use grid_type='mean_or_mode' and name the few "
            "variables to vary.",
        )


def _bind(values: Dict[Any, List[Any]], frame: pd.DataFrame) -> pd.DataFrame:
    """Columns side by side; lengths are the longest, or one."""
    n = max(len(v) for v in values.values())
    uneven = {str(c): len(v) for c, v in values.items() if len(v) not in (1, n)}
    if uneven:
        raise MethodIncompatibility(
            f"datagrid: grid_type='dataframe' needs vectors of one length "
            f"({n}) or single values; got lengths {uneven}.",
            recovery_hint="Use grid_type='mean_or_mode' for all combinations.",
        )
    return pd.DataFrame(
        {
            c: _column(list(v) * n if len(v) == 1 else v, frame[c])
            for c, v in values.items()
        }
    )


def _counterfactual(frame: pd.DataFrame, at: Dict[str, Any]) -> pd.DataFrame:
    """The whole data set once per combination of the named values."""
    values = {name: _given_values(name, v, frame[name]) for name, v in at.items()}
    combos = list(itertools.product(*values.values()))
    _check_size(len(combos) * len(frame))
    rest = frame[[c for c in frame.columns if c not in at]]
    pieces = []
    for combo in combos:
        piece = rest.copy()
        piece.insert(0, "rowidcf", np.arange(len(frame)))
        for name, value in zip(values, combo):
            piece[name] = _column([value] * len(frame), frame[name])
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)
