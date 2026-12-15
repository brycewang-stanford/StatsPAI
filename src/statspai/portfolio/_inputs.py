"""Moments, scenarios and constraints shared by the portfolio functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility


@dataclass
class Assets:
    """Names, moments and (when given) the return scenarios of the assets."""

    names: List[Any]
    mean: Optional[np.ndarray]
    cov: Optional[np.ndarray]
    returns: Optional[np.ndarray]
    index: Any = None


def return_matrix(data: Any, function: str) -> Tuple[np.ndarray, List[Any], Any]:
    """A finite ``T x n`` matrix, the asset names and the row index."""
    if isinstance(data, pd.Series):
        data = data.to_frame()
    if isinstance(data, pd.DataFrame):
        names, index = list(data.columns), data.index
        text = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
        if text:
            raise MethodIncompatibility(
                f"{function}: column(s) {text} are not numeric.",
                recovery_hint="Pass one column of returns per asset; set dates "
                "as the index.",
            )
        mat = data.to_numpy(dtype=float)
    else:
        mat = np.asarray(data, dtype=float)
        if mat.ndim == 1:
            mat = mat[:, None]
        if mat.ndim != 2:
            raise MethodIncompatibility(
                f"{function}: returns must be a table, one column per asset.",
                recovery_hint="Pass a DataFrame or a 2-D array.",
            )
        names, index = [f"asset{j + 1}" for j in range(mat.shape[1])], None
    bad = ~np.isfinite(mat)
    if bad.any():
        raise DataInsufficient(
            f"{function}: {int(bad.any(axis=1).sum())} row(s) hold missing or "
            "infinite returns.",
            recovery_hint="Drop them first, e.g. returns.dropna().",
            diagnostics={"n_bad_rows": int(bad.any(axis=1).sum())},
        )
    if mat.shape[0] < 2 or mat.shape[1] < 1:
        raise DataInsufficient(
            f"{function}: the return table has shape {mat.shape}.",
            recovery_hint="Pass at least two periods and one asset.",
        )
    return mat, names, index


def as_vector(v: Any, names: List[Any], label: str, function: str) -> np.ndarray:
    """One finite number per asset; a labelled Series or dict is aligned, a
    scalar repeated."""
    n = len(names)
    if isinstance(v, dict):
        v = pd.Series(v)
    if isinstance(v, pd.Series) and not v.index.equals(pd.RangeIndex(len(v))):
        missing = [a for a in names if a not in v.index]
        if missing or len(v) != n:
            raise MethodIncompatibility(
                f"{function}: {label} is labelled {list(v.index)} but the assets "
                f"are {names}.",
                recovery_hint=f"Give one value of {label} per asset, under the "
                "asset's name.",
            )
        v = v.loc[names]
    arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.size == 1 and n > 1 and np.ndim(v) == 0:
        arr = np.full(n, float(arr[0]))
    if arr.size != n or np.isnan(arr).any():
        raise MethodIncompatibility(
            f"{function}: {label} needs one number per asset ({n}), got "
            f"{arr.size} value(s)"
            + (" with missing ones." if np.isnan(arr).any() else "."),
            recovery_hint=f"Check the length of {label}.",
        )
    return arr


def read_assets(data: Any, mean: Any, cov: Any, function: str) -> Assets:
    """Combine the return table with given moments (which take precedence)."""
    returns: Optional[np.ndarray] = None
    index = None
    names: Optional[List[Any]] = None
    if data is not None:
        returns, names, index = return_matrix(data, function)
    S: Optional[np.ndarray] = None
    if cov is not None:
        S = np.asarray(cov, dtype=float)
        if S.ndim != 2 or S.shape[0] != S.shape[1] or not np.isfinite(S).all():
            raise MethodIncompatibility(
                f"{function}: cov must be a finite square matrix, got shape "
                f"{S.shape}.",
                recovery_hint="Pass the covariance matrix of the asset returns.",
            )
        scale = max(float(np.abs(S).max()), 1e-300)
        if float(np.abs(S - S.T).max()) > 1e-8 * scale:
            raise MethodIncompatibility(
                f"{function}: cov is not symmetric.",
                recovery_hint="Pass a covariance matrix, not a factor of one.",
            )
        if names is None:
            names = (
                list(cov.columns)
                if isinstance(cov, pd.DataFrame)
                else [f"asset{j + 1}" for j in range(S.shape[0])]
            )
            if not isinstance(cov, pd.DataFrame) and isinstance(mean, pd.Series):
                names = list(mean.index) if len(mean) == S.shape[0] else names
        elif isinstance(cov, pd.DataFrame) and set(cov.columns) == set(names):
            S = cov.loc[names, names].to_numpy(dtype=float)
        if S.shape[0] != len(names):
            raise MethodIncompatibility(
                f"{function}: cov is {S.shape[0]} x {S.shape[0]} but there are "
                f"{len(names)} assets.",
                recovery_hint="Use the same assets in data and cov.",
            )
        S = 0.5 * (S + S.T)
    if names is None:
        raise MethodIncompatibility(
            f"{function}: give data= (a table of returns) or cov= (and mean=).",
            recovery_hint="E.g. data=returns, or mean=mu, cov=Sigma.",
        )
    if S is None and returns is not None:
        S = np.atleast_2d(np.cov(returns, rowvar=False))
    mu: Optional[np.ndarray] = None
    if mean is not None:
        mu = as_vector(mean, names, "mean", function)
    elif returns is not None:
        mu = returns.mean(axis=0)
    return Assets(names, mu, S, returns, index)


@dataclass
class Constraints:
    """``A_eq w = b_eq`` and ``A_in w >= b_in`` (budget and bounds included)."""

    A_eq: np.ndarray
    b_eq: np.ndarray
    A_in: np.ndarray
    b_in: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    budget: float


def _rows(A: Any, b: Any, names: List[Any], label: str, function: str) -> Any:
    n = len(names)
    if (A is None) != (b is None):
        raise MethodIncompatibility(
            f"{function}: A_{label} and b_{label} go together.",
            recovery_hint="Give both the matrix and the right-hand side.",
        )
    if A is None:
        return np.zeros((0, n)), np.zeros(0)
    if isinstance(A, pd.DataFrame) and set(A.columns) == set(names):
        A = A.loc[:, names]
    M = np.atleast_2d(np.asarray(A, dtype=float))
    r = np.atleast_1d(np.asarray(b, dtype=float)).reshape(-1)
    if M.shape != (r.size, n) or not (np.isfinite(M).all() and np.isfinite(r).all()):
        raise MethodIncompatibility(
            f"{function}: A_{label} has shape {M.shape} and b_{label} {r.size} "
            f"value(s); {r.size} x {n} finite numbers are needed.",
            recovery_hint="One row per constraint, one column per asset.",
        )
    return M, r


def build_constraints(
    names: List[Any],
    function: str,
    *,
    shorts: bool,
    lower: Any,
    upper: Any,
    A_ub: Any,
    b_ub: Any,
    A_eq: Any,
    b_eq: Any,
    budget: float,
) -> Constraints:
    """Budget, box and linear constraints in one system."""
    n = len(names)
    budget = float(budget)
    if not (np.isfinite(budget) and budget > 0):
        raise MethodIncompatibility(
            f"{function}: budget={budget} must be a positive number.",
            recovery_hint="budget=1 makes the weights sum to one.",
        )
    if lower is None:
        lo = np.full(n, -np.inf if shorts else 0.0)
    else:
        lo = as_vector(lower, names, "lower", function)
        if not shorts:
            lo = np.maximum(lo, 0.0)
    hi = (
        np.full(n, np.inf)
        if upper is None
        else as_vector(upper, names, "upper", function)
    )
    if np.any(lo > hi):
        raise MethodIncompatibility(
            f"{function}: a lower bound exceeds its upper bound.",
            recovery_hint="Check lower= and upper=; shorts=False sets the lower "
            "bounds to at least zero.",
        )
    Ae, be = _rows(A_eq, b_eq, names, "eq", function)
    Au, bu = _rows(A_ub, b_ub, names, "ub", function)
    Ae = np.vstack([np.ones((1, n)), Ae])
    be = np.concatenate([[budget], be])
    eye = np.eye(n)
    low, up = np.isfinite(lo), np.isfinite(hi)
    Ai = np.vstack([eye[low], -eye[up], -Au])
    bi = np.concatenate([lo[low], -hi[up], -bu])
    return Constraints(Ae, be, Ai, bi, lo, hi, budget)
