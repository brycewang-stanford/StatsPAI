"""Input handling of :func:`statspai.mgarch`: the series, the regressors
of each equation, and the future regressors of a forecast."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._forecast_common import require_time_order

WHO = "mgarch"


def read_series(
    data: Any, y: Any
) -> Tuple[np.ndarray, List[str], Optional[pd.DataFrame], Optional[pd.Index]]:
    """The T x K matrix, its names, the frame the regressors are read from
    and the index."""
    frame = data if isinstance(data, pd.DataFrame) else None
    if y is not None:
        if frame is None:
            raise MethodIncompatibility(
                f"{WHO}: y= names columns of a DataFrame, but data is a "
                f"{type(data).__name__}.",
                recovery_hint="Pass data=df, or drop y= and pass the T x K array.",
            )
        cols = [y] if isinstance(y, str) else list(y)
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ColumnNotFound(
                f"{WHO}: column(s) {missing} not in data.",
                recovery_hint=f"Available columns: {list(map(str, frame.columns))}.",
            )
        block = frame[cols]
    elif frame is not None:
        block = frame.select_dtypes(include=[np.number])
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise MethodIncompatibility(
                f"{WHO}: data must be a DataFrame or a T x K array, got "
                f"{arr.ndim} dimension(s).",
                recovery_hint="One column per series; use sp.garch for one series.",
            )
        block = pd.DataFrame(arr, columns=[f"y{i + 1}" for i in range(arr.shape[1])])
    names = [str(c) for c in block.columns]
    if len(names) < 2:
        raise MethodIncompatibility(
            f"{WHO}: needs at least two series, got {names}.",
            recovery_hint="Use sp.garch for one series.",
        )
    if len(set(names)) != len(names):
        raise MethodIncompatibility(
            f"{WHO}: the series names {names} are not distinct.",
            recovery_hint="Rename or drop the repeated column.",
        )
    bad = [c for c in block.columns if not pd.api.types.is_numeric_dtype(block[c])]
    if bad:
        raise MethodIncompatibility(
            f"{WHO}: column(s) {bad} are not numeric.",
            recovery_hint="Convert them with pd.to_numeric first.",
        )
    index = frame.index if frame is not None else None
    if index is not None:
        require_time_order(index, fn=WHO)
    return block.to_numpy(dtype=float), names, frame, index


def _as_matrix(
    spec: Any, frame: Optional[pd.DataFrame], T: int, arg: str
) -> Tuple[np.ndarray, List[str]]:
    if spec is None:
        return np.empty((T, 0)), []
    if isinstance(spec, (pd.DataFrame, pd.Series)):
        block = spec.to_frame() if isinstance(spec, pd.Series) else spec
        arr = block.to_numpy(dtype=float)
        names = [
            f"x{i + 1}" if c is None or isinstance(c, int) else str(c)
            for i, c in enumerate(block.columns)
        ]
    elif isinstance(spec, str) or (
        isinstance(spec, (list, tuple))
        and len(spec) > 0
        and all(isinstance(c, str) for c in spec)
    ):
        cols = [spec] if isinstance(spec, str) else list(spec)
        if frame is None:
            raise MethodIncompatibility(
                f"{WHO}: {arg} names columns, but data is not a DataFrame.",
                recovery_hint=f"Pass data=df, or give {arg} as a T x m array.",
            )
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ColumnNotFound(
                f"{WHO}: {arg} column(s) {missing} not in data.",
                recovery_hint=f"Available columns: {list(map(str, frame.columns))}.",
            )
        text = [c for c in cols if not pd.api.types.is_numeric_dtype(frame[c])]
        if text:
            raise MethodIncompatibility(
                f"{WHO}: {arg} column(s) {text} are not numeric.",
                recovery_hint="Code a category as 0/1 columns "
                "(pd.get_dummies(..., drop_first=True)).",
            )
        arr, names = frame[cols].to_numpy(dtype=float), cols
    else:
        arr = np.asarray(spec, dtype=float)
        if arr.size == 0:
            return np.empty((T, 0)), []
        if arr.ndim == 1:
            arr = arr[:, None]
        names = [f"x{i + 1}" for i in range(arr.shape[-1])]
    if arr.ndim != 2 or arr.shape[0] != T:
        raise MethodIncompatibility(
            f"{WHO}: {arg} must have {T} rows, got shape {arr.shape}.",
            recovery_hint="Give one row per date of data.",
        )
    return arr, names


def read_regressors(
    spec: Any, series: Sequence[str], frame: Optional[pd.DataFrame], T: int, arg: str
) -> Tuple[List[np.ndarray], List[List[str]]]:
    """One regressor matrix and its names per equation; a dict maps series
    to regressors, anything else enters every equation."""
    if isinstance(spec, dict):
        unknown = [k for k in spec if str(k) not in series]
        if unknown:
            raise MethodIncompatibility(
                f"{WHO}: {arg} has keys {unknown} that are not series of the "
                f"model ({list(series)}).",
                recovery_hint="Use the names in y= as keys.",
            )
        by = {str(k): v for k, v in spec.items()}
        parts = [_as_matrix(by.get(s), frame, T, arg) for s in series]
    else:
        parts = [_as_matrix(spec, frame, T, arg)] * len(series)
    return [p[0] for p in parts], [list(p[1]) for p in parts]


def trim(
    Y: np.ndarray, X: List[np.ndarray], Z: List[np.ndarray]
) -> Tuple[slice, np.ndarray]:
    """The rows between the first and the last complete one; a gap inside
    is an error."""
    ok = np.isfinite(np.column_stack([Y] + X + Z)).all(axis=1)
    if not ok.any():
        raise DataInsufficient(
            f"{WHO}: no row has all the series and regressors.",
            recovery_hint="Check the columns for missing values.",
        )
    first = int(np.argmax(ok))
    last = ok.size - int(np.argmax(ok[::-1]))
    inside = np.flatnonzero(~ok[first:last]) + first
    if inside.size:
        raise MethodIncompatibility(
            f"{WHO}: {inside.size} row(s) inside the sample have missing or "
            f"infinite values (first at row {int(inside[0])}). The recursions "
            "need consecutive dates.",
            recovery_hint="Drop the dates on which any market is closed before "
            "computing returns, or fill the gap.",
        )
    return slice(first, last), ok


def check_design(
    Y: np.ndarray, series: Sequence[str], X: List[np.ndarray], n_min: int
) -> None:
    T, k = Y.shape
    if T < n_min:
        raise DataInsufficient(
            f"{WHO}: {T} complete dates for {k} series; at least {n_min} are "
            "needed.",
            recovery_hint="Use a longer sample or fewer series.",
        )
    sd = Y.std(axis=0)
    flat = [s for s, v, m in zip(series, sd, np.abs(Y).max(axis=0)) if v <= 1e-10 * m]
    if flat:
        raise DataInsufficient(
            f"{WHO}: series {flat} do not vary.",
            recovery_hint="Drop the constant series.",
        )
    w = np.linalg.eigvalsh(np.corrcoef(Y, rowvar=False))
    if w[0] <= 1e-10:
        raise IdentificationFailure(
            f"{WHO}: the series are linearly dependent (smallest eigenvalue of "
            f"their correlation matrix {w[0]:.2g}), so no conditional covariance "
            "matrix can be positive definite.",
            recovery_hint="Drop the series that is a combination of the others.",
        )
    for s, x in zip(series, X):
        if x.shape[1]:
            size = np.sqrt(np.sum(x * x, axis=0))
            xs = x / np.where(size > 0, size, 1.0)
            if np.linalg.svd(xs, compute_uv=False)[-1] <= 1e-9:
                raise IdentificationFailure(
                    f"{WHO}: the regressors of the mean of {s!r} (with the "
                    "constant) are collinear.",
                    recovery_hint="Drop the redundant column, or use mean=False "
                    "with a full set of dummies.",
                )


class FutureRegressors:
    """Linear index ``const_i + x' b_i`` at future dates, from what the
    user passes to a forecast method."""

    def __init__(
        self,
        const: np.ndarray,
        coefs: List[np.ndarray],
        names: List[List[str]],
        series: List[str],
        arg: str,
        exponential: bool = False,
    ) -> None:
        self.const, self.coefs, self.names = const, coefs, names
        self.series, self.arg, self.exponential = series, arg, exponential

    def __call__(self, future: Any, h: int) -> np.ndarray:
        k = len(self.series)
        out = np.tile(self.const, (h, 1)).astype(float)
        need = sorted({n for ns in self.names for n in ns})
        if not need:
            if future is not None:
                raise MethodIncompatibility(
                    f"forecast: the model has no regressors for {self.arg}=.",
                    recovery_hint=f"Drop {self.arg}=.",
                )
        elif future is None:
            raise MethodIncompatibility(
                f"forecast: the model has regressors {need}; their future "
                "values are needed.",
                recovery_hint=f"Pass {self.arg}= with {h} row(s).",
            )
        for i in range(k):
            if not self.names[i]:
                continue
            part = future.get(self.series[i]) if isinstance(future, dict) else future
            if isinstance(part, pd.DataFrame) and set(self.names[i]) <= set(
                map(str, part.columns)
            ):
                part = part.rename(columns=str)[self.names[i]]
            arr = np.asarray(part, dtype=float)
            if arr.ndim <= 1:
                arr = arr.reshape(h, -1) if arr.size == h * len(self.names[i]) else arr
            if arr.shape != (h, len(self.names[i])) or not np.all(np.isfinite(arr)):
                raise MethodIncompatibility(
                    f"forecast: {self.arg}= for {self.series[i]!r} must be "
                    f"{h} x {len(self.names[i])} finite numbers "
                    f"({self.names[i]}).",
                    recovery_hint="Give one row per forecast date.",
                )
            out[:, i] += arr @ self.coefs[i]
        return np.exp(out) if self.exponential else out


def option(value: Any, allowed: Sequence[Any], arg: str) -> None:
    if value not in allowed:
        raise MethodIncompatibility(
            f"{WHO}: {arg} must be one of {list(allowed)}, got {value!r}.",
            recovery_hint=f"Use {arg}={allowed[0]!r}.",
        )


def order(value: Any, arg: str, minimum: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise MethodIncompatibility(
            f"{WHO}: {arg} must be an integer >= {minimum}, got {value!r}.",
            recovery_hint=f"Use {arg}={max(minimum, 1)}.",
        )
    return int(value)


def refuse(model: str, given: Dict[str, Any]) -> None:
    """Options that do not apply to the model are an error, not ignored."""
    used = [k for k, v in given.items() if v]
    if used:
        raise MethodIncompatibility(
            f"{WHO}: {', '.join(u + '=' for u in used)} does not apply to "
            f"model={model!r}.",
            recovery_hint="Drop the option, or see the docstring for the models "
            "it belongs to.",
        )
