"""Shared pieces of the heterogeneous-slope panel estimators.

``sp.xtrc`` (Swamy random coefficients) and ``sp.xtmg`` (mean group, CCE)
both start from one regression per unit. This module builds the panel
design once (formula through patsy, rows sorted by unit and period) and
fits the unit regressions; the estimators combine the unit estimates.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from ..core import _collinear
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
    written: List[int] = field(default_factory=list)  # columns as the formula has them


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
    from ..regression.ols import _written_column_order

    written = _written_column_order(
        formula, getattr(X_df, "design_info", None), X_df.shape[1]
    )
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
        written=written,
    )


Rule = Literal["written", "largest"]


def _scan(
    X: np.ndarray, names: List[str], rule: Rule, order: List[int], intercept: bool
) -> Tuple[List[int], List[Dict[str, str]]]:
    if rule == "largest":
        return _collinear.largest_columns(X, names, intercept=intercept)
    return _collinear.independent_columns(X, names, order)


def keep_columns(design: PanelDesign, keep: List[int]) -> PanelDesign:
    """The design with the columns ``keep`` only."""
    new = {old: pos for pos, old in enumerate(keep)}
    return replace(
        design,
        X=design.X[:, keep],
        names=[design.names[j] for j in keep],
        written=[new[j] for j in design.written if j in new],
    )


def omit_dependent(
    design: PanelDesign, rule: Rule
) -> Tuple[PanelDesign, List[Dict[str, str]]]:
    """Leave out the columns that depend on the others in the whole sample.

    ``rule`` says which member of a dependent set goes: the one written last
    (``"written"``) or the one with the least variation (``"largest"``).
    """
    keep, omitted = _scan(design.X, design.names, rule, design.written, True)
    return (keep_columns(design, keep) if omitted else design), omitted


def within_units(design: PanelDesign, size: np.ndarray) -> np.ndarray:
    """The columns in deviations from their unit means.

    A column left with rounding noise (next to ``size``, its length in the
    data) is set to zero, so that a scan sees it as empty.
    """
    out: np.ndarray = design.X.copy()
    for g in design.groups:
        out[g] -= out[g].mean(axis=0)
    left = np.sqrt(np.einsum("ij,ij->j", out, out))
    out[:, left <= 1e-9 * size] = 0.0
    return out


def omit_unit_dependent(
    design: PanelDesign, rule: Rule, size: Optional[np.ndarray] = None
) -> Tuple[PanelDesign, List[Dict[str, str]]]:
    """Leave out the columns no unit regression can tell from the others.

    A unit regression has its own intercept, so a regressor constant within
    units, or equal to another one up to a unit constant, is not identified
    in any of them.
    """
    if "Intercept" not in design.names:
        return design, []
    if size is None:
        size = np.sqrt(np.einsum("ij,ij->j", design.X, design.X))
    slopes = [j for j, n in enumerate(design.names) if n != "Intercept"]
    pos = {j: p for p, j in enumerate(slopes)}
    Xw = within_units(design, size)[:, slopes]
    kept, omitted = _scan(
        Xw,
        [design.names[j] for j in slopes],
        rule,
        [pos[j] for j in design.written if j in pos],
        False,
    )
    if not omitted:
        return design, []
    for o in omitted:
        o["reason"] = (
            "no variation within units"
            if o["reason"] == "zero column"
            else f"{o['reason']} within every unit"
        )
    left = set(kept)
    keep = [j for j, n in enumerate(design.names) if j not in pos or pos[j] in left]
    return keep_columns(design, keep), omitted


def unit_columns(
    X: np.ndarray, names: List[str], groups: List[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Which columns each unit regression keeps, scanned left to right.

    Returns ``(keep, never)``: a row of ``keep`` per unit, and the columns
    that depend on the ones before them in every unit. A column left out
    because the unit has no rows left for it does not count as dependent.
    """
    N, k = len(groups), X.shape[1]
    keep = np.zeros((N, k), dtype=bool)
    never = np.ones(k, dtype=bool)
    for i, g in enumerate(groups):
        kept, _ = _collinear.independent_columns(X[g], names)
        keep[i, kept] = True
        never &= ~keep[i] & (len(kept) < len(g))
    return keep, never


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
    q, back = _collinear.scaled_qr(X)
    b = back @ (q.T @ y)
    e = y - X @ b
    df = X.shape[0] - X.shape[1]
    s2 = float(e @ e) / df
    return b, s2 * (back @ back.T), e, df


def well_conditioned_basis(design: PanelDesign, free: np.ndarray) -> np.ndarray:
    """``G`` such that the pooled ``X G`` is as far from collinear as it can be.

    Swamy's estimator inverts sums of coefficient covariances, which are
    numerically singular for regressors such as the powers of a calendar year.
    It does not depend on the coordinates of the coefficients, so it is
    computed in those of ``X G`` and mapped back with ``G``. Only the columns
    ``free`` are mixed: a coefficient that some unit cannot estimate has its
    own convention and is no more than rescaled.
    """
    X = design.X
    G = np.diag(1.0 / np.linalg.norm(X, axis=0))
    at = np.flatnonzero(free)
    if at.size:
        G[np.ix_(at, at)] = _collinear.scaled_qr(X[:, at])[1]
    return G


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


def pooltest(
    design: PanelDesign, unit_rss: float, unit_rank: Optional[int] = None
) -> Dict[str, Dict[str, float]]:
    """Chow-type F tests of common coefficients against unit regressions.

    ``"pooled"`` compares pooled OLS (all coefficients common) and
    ``"within"`` the fixed-effects model (common slopes, unit intercepts)
    with the ``N`` unit regressions, as ``plm::pooltest``. The design must
    have an ``Intercept`` column for the within test. ``unit_rank`` is the
    number of coefficients the unit regressions estimate together, ``N k``
    unless a regressor is collinear in some of them.
    """
    from scipy import stats

    X, y = design.X, design.y
    n, k = X.shape
    N = len(design.groups)
    rank = N * k if unit_rank is None else int(unit_rank)
    df2 = float(n - rank)
    out: Dict[str, Dict[str, float]] = {}
    b = _collinear.scaled_lstsq(X, y)
    rss_pool = float(np.sum((y - X @ b) ** 2))
    df1 = float(rank - k)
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
        bw = _collinear.scaled_lstsq(Xd, yd)
        rss_w = float(np.sum((yd - Xd @ bw) ** 2))
        df1 = float(rank - N - (k - 1))
        F = ((rss_w - unit_rss) / df1) / (unit_rss / df2)
        out["within"] = {
            "F": F,
            "df1": df1,
            "df2": df2,
            "p": float(stats.f.sf(F, df1, df2)),
        }
    return out
