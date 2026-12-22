"""The rows of a data frame that a fitted result was estimated on.

A function that takes ``(result, data)`` pairs the residuals the result
stored with columns it reads from ``data`` -- cluster keys, coordinates,
omitted regressors.  The two are the same observations only if the rows of
``data`` are the rows of the fit in the order of the fit.  A frame that was
sorted in between pairs every residual with another observation, and nothing
in the output looks wrong.  :func:`fit_rows` is the one place that decides.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["fit_rows"]


def _outcomes(result: Any, n: int) -> List[np.ndarray]:
    """The outcome of the fit, as far as the result stores it.

    ``fitted + residuals`` is the raw outcome of a linear model also when
    fixed effects were absorbed and the stored ``y`` is demeaned.
    """
    info = getattr(result, "data_info", None) or {}
    iv = info.get("iv")
    found: List[np.ndarray] = []
    stored = [info.get("y"), iv.get("y") if isinstance(iv, dict) else None]
    if info.get("residuals") is not None and info.get("fitted_values") is not None:
        parts = [np.asarray(info[k]) for k in ("residuals", "fitted_values")]
        if parts[0].shape == parts[1].shape:
            stored.append(parts[0] + parts[1])
    for y in stored:
        if y is None:
            continue
        try:
            values = np.asarray(y, dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        if len(values) == n and np.isfinite(values).all():
            found.append(values)
    return found


def _outcome_column(result: Any, data: pd.DataFrame) -> Optional[pd.Series]:
    """The outcome as a column of ``data``; None for a transformed one."""
    from ..postestimation._design import model_formula

    info = getattr(result, "data_info", None) or {}
    name = info.get("dependent_var")
    if not isinstance(name, str):
        name = (getattr(result, "model_info", None) or {}).get("dependent_var")
    if not isinstance(name, str):
        name = str(model_formula(result) or "").partition("~")[0].strip()
    if name not in data.columns:
        return None
    column = data[name]
    if not isinstance(column, pd.Series) or not pd.api.types.is_numeric_dtype(column):
        return None
    return column.astype(float)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    scale = float(np.max(np.abs(b), initial=0.0))
    return bool(np.allclose(a, b, rtol=1e-9, atol=1e-9 * scale))


def fit_rows(result: Any, data: pd.DataFrame, n: int, who: str) -> pd.DataFrame:
    """The ``n`` rows of ``data`` the fit used, in the order of the fit.

    The rows are taken by position when ``data`` has ``n`` of them, or by the
    labels the fit recorded (``data_info['sample_index']``), whichever
    reproduces the outcome of the fit.  So a frame that was sorted after the
    fit, or that still has the rows the fit dropped, is brought back into
    line.

    When neither can be checked (the outcome is a transformation, or not a
    column of ``data``) ``data`` is used by position if it has ``n`` rows.
    When no ``n`` rows can be found it is returned as it is: the caller
    reports the lengths.

    Raises
    ------
    MethodIncompatibility
        The outcome in ``data`` has the values of the fit in another order,
        and the index labels do not say which row is which.
    """
    kept = (getattr(result, "data_info", None) or {}).get("sample_index")
    choices: List[pd.DataFrame] = []
    if len(data) == n:
        choices.append(data)
    if kept is not None and len(kept) == n:
        labels = pd.Index(kept)
        same = len(data) == n and data.index.equals(labels)
        if not same and labels.is_unique and data.index.is_unique:
            rows = data.index.get_indexer(labels)
            if (rows >= 0).all():
                choices.append(data.iloc[rows])
    if not choices:
        return data
    outcomes = _outcomes(result, n)
    column = _outcome_column(result, data) if outcomes else None
    if column is None:
        return choices[0]
    shuffled = False
    unknown: List[pd.DataFrame] = []
    for rows_ in choices:
        values = _outcome_column(result, rows_)
        assert values is not None  # the same columns as data
        y = values.to_numpy()
        if any(_same(y, q) for q in outcomes):
            return rows_
        if any(_same(np.sort(y), np.sort(q)) for q in outcomes):
            shuffled = True
        else:
            unknown.append(rows_)
    if len(data) != n and shuffled:
        return data  # the labels name other rows: no n rows of the fit
    if shuffled:
        raise MethodIncompatibility(
            f"{who}: the rows of `data` are not in the order of the fit, so "
            "its columns would be paired with the residuals of other "
            "observations.",
            recovery_hint="Pass the frame the model was fitted on. One that "
            "was sorted afterwards can be used while it keeps the index "
            "labels it had at the fit.",
        )
    return unknown[0]
