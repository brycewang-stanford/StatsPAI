"""Shared pieces of the heterogeneous-slope panel estimators.

``sp.xtrc`` (Swamy random coefficients) and ``sp.xtmg`` (mean group, CCE)
both start from one regression per unit. This module builds the panel
design once (formula through patsy, rows sorted by unit and period) and
fits the unit regressions; the estimators combine the unit estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core.results import EconometricResults
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility


@dataclass
class PanelDesign:
    """A panel regression design sorted by unit, then period."""

    y: np.ndarray
    X: np.ndarray
    names: List[str]
    yname: str
    unit: np.ndarray  # integer unit code per row (0..N-1, sorted labels)
    period: np.ndarray  # integer period code per row (0..T-1, sorted labels)
    unit_labels: List[Any]
    period_labels: List[Any]
    index: pd.Index  # original row labels, in the sorted order
    groups: List[np.ndarray] = field(default_factory=list)  # row positions by unit


def panel_design(
    formula: str, data: Any, id: str, time: Optional[str], function: str
) -> PanelDesign:
    """Build the design of ``formula`` with rows sorted by ``id``/``time``."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{function}: data must be a pandas DataFrame, got {type(data).__name__}."
        )
    if not isinstance(formula, str) or "~" not in formula:
        raise MethodIncompatibility(
            f"{function}: formula must be a string like 'y ~ x1 + x2', got {formula!r}."
        )
    if not data.index.is_unique:
        raise MethodIncompatibility(
            f"{function}: data has repeated index labels; the residuals are "
            "returned indexed like data, so its index must be unique.",
            recovery_hint="Call data.reset_index(drop=True) first.",
        )
    cols: Dict[str, Any] = {"id": id}
    if time is not None:
        cols["time"] = time
    check_columns(data, cols, function=function)
    y_df, X_df = create_design_matrices(formula, data)
    keys = data.loc[y_df.index, [id] + ([time] if time is not None else [])]
    ok = keys.notna().all(axis=1).to_numpy()
    y_df, X_df, keys = y_df[ok], X_df[ok], keys[ok]
    unit_codes, unit_labels = pd.factorize(keys[id], sort=True)
    if time is not None:
        period_codes, period_labels = pd.factorize(keys[time], sort=True)
        dup = pd.Series(list(zip(unit_codes, period_codes))).duplicated()
        if dup.any():
            raise MethodIncompatibility(
                f"{function}: {int(dup.sum())} row(s) repeat a ({id}, {time}) "
                "pair; a panel has one row per unit and period.",
                recovery_hint=f"Aggregate or drop the duplicated ({id}, {time}) rows.",
            )
    else:
        period_codes = np.zeros(len(unit_codes), dtype=int)
        period_labels = pd.Index([0])
    order = np.lexsort((period_codes, unit_codes))
    y = np.asarray(y_df, dtype=float).ravel()[order]
    X = np.asarray(X_df, dtype=float)[order]
    unit = np.asarray(unit_codes)[order]
    period = np.asarray(period_codes)[order]
    starts = np.flatnonzero(np.r_[True, unit[1:] != unit[:-1]])
    stops = np.r_[starts[1:], len(unit)]
    groups = [np.arange(a, b) for a, b in zip(starts, stops)]
    return PanelDesign(
        y=y,
        X=X,
        names=[str(c) for c in X_df.columns],
        yname=str(y_df.columns[0]),
        unit=unit,
        period=period,
        unit_labels=list(unit_labels),
        period_labels=list(period_labels),
        index=y_df.index[order],
        groups=groups,
    )


def independent_columns(X: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Boolean mask of the columns kept left to right while the rank grows."""
    keep = np.zeros(X.shape[1], dtype=bool)
    scale = max(1.0, float(np.max(np.abs(X)))) if X.size else 1.0
    for j in range(X.shape[1]):
        trial = keep.copy()
        trial[j] = True
        sub = X[:, trial]
        if np.linalg.matrix_rank(sub, tol=tol * scale * max(sub.shape)) == trial.sum():
            keep = trial
    return keep


def unit_ols(
    y: np.ndarray, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """OLS of one unit: coefficients, covariance s^2 (X'X)^-1, residuals, df."""
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    df = X.shape[0] - X.shape[1]
    s2 = float(e @ e) / df
    return b, s2 * np.linalg.inv(XtX), e, df


def require_unit_rows(
    design: PanelDesign, k: int, function: str, what: str = "regressors"
) -> None:
    """Every unit needs more rows than coefficients."""
    short = [
        design.unit_labels[design.unit[g[0]]] for g in design.groups if len(g) <= k
    ]
    if short:
        raise DataInsufficient(
            f"{function}: {len(short)} unit(s) have no more periods than the "
            f"{k} {what} of their own regression (first: {short[:5]}).",
            recovery_hint="Drop the short units or use fewer regressors.",
            diagnostics={"short_units": short[:20], "n_coefficients": k},
        )


def build_result(
    *,
    beta: np.ndarray,
    cov: np.ndarray,
    names: List[str],
    design: PanelDesign,
    resid: np.ndarray,
    fitted: np.ndarray,
    model_info: Dict[str, Any],
    diagnostics: Dict[str, Any],
    alpha: float,
) -> EconometricResults:
    """Wrap combined unit estimates as a z-inference ``EconometricResults``."""
    resid_series = pd.Series(np.nan, index=design.index, dtype=float)
    resid_series[:] = resid
    model_info = dict(model_info)
    model_info.setdefault("alpha", alpha)
    model_info["vcov"] = pd.DataFrame(cov, index=names, columns=names)
    model_info["resid"] = resid_series
    model_info["n_units"] = len(design.groups)
    data_info: Dict[str, Any] = {
        "nobs": int(len(design.y)),
        "dependent_var": design.yname,
        "df_resid": int(len(design.y) - len(names)),
        "df_model": len([n for n in names if n != "Intercept"]),
        "var_cov": cov,
        "fitted_values": fitted,
        "residuals": resid,
        "inference": "z",
    }
    return EconometricResults(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(np.sqrt(np.clip(np.diag(cov), 0.0, None)), index=names),
        model_info=model_info,
        data_info=data_info,
        diagnostics=diagnostics,
    )


def pooltest(design: PanelDesign, unit_rss: float) -> Dict[str, Dict[str, float]]:
    """Chow-type F tests of common coefficients against unit regressions.

    ``"pooled"`` compares pooled OLS (all coefficients common) and
    ``"within"`` the fixed-effects model (common slopes, unit intercepts)
    with the ``N`` unit regressions, as ``plm::pooltest``. The design must
    have an ``Intercept`` column for the within test.
    """
    from scipy import stats

    X, y = design.X, design.y
    n, k = X.shape
    N = len(design.groups)
    df2 = float(n - N * k)
    out: Dict[str, Dict[str, float]] = {}
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss_pool = float(np.sum((y - X @ b) ** 2))
    df1 = float(k * (N - 1))
    F = ((rss_pool - unit_rss) / df1) / (unit_rss / df2)
    out["pooled"] = {
        "F": F,
        "df1": df1,
        "df2": df2,
        "p": float(stats.f.sf(F, df1, df2)),
    }
    if "Intercept" in design.names:
        slopes = [j for j, name in enumerate(design.names) if name != "Intercept"]
        yd = y.copy()
        Xd = X[:, slopes].copy()
        for g in design.groups:
            yd[g] -= yd[g].mean()
            Xd[g] -= Xd[g].mean(axis=0)
        bw, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
        rss_w = float(np.sum((yd - Xd @ bw) ** 2))
        df1 = float((k - 1) * (N - 1))
        F = ((rss_w - unit_rss) / df1) / (unit_rss / df2)
        out["within"] = {
            "F": F,
            "df1": df1,
            "df2": df2,
            "p": float(stats.f.sf(F, df1, df2)),
        }
    return out
