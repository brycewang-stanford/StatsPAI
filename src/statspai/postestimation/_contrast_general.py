"""Operator contrasts, simple effects (``@``) and interaction contrasts (``#``).

The general path of :func:`statspai.contrast`: the predictive margins of
one factor (or of the cells of two factors) are combined with the weight
matrices of ``_contrast_ops`` and tested jointly, as Stata's ``margins
<op>.A``, ``margins <op>.A@B`` and ``margins <op>.A#<op>.B`` do (margins
averaged over the observed covariates, Stata's ``asobserved``).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import MethodIncompatibility
from ._contrast_ops import operator_weights

__all__ = ["general_contrast"]


def _levels(ctx: Any, variable: str) -> List[Any]:
    if ctx.design.is_factor(variable) and variable in ctx.design.factors:
        return sorted(ctx.design.factors[variable][0])
    return sorted(ctx.frame[variable].dropna().unique())


def _shares(ctx: Any, variable: str, levels: List[Any]) -> np.ndarray:
    col = ctx.frame[variable]
    return np.array(
        [float(ctx.mean((col == lev).to_numpy(dtype=float))) for lev in levels]
    )


def _cell(
    ctx: Any, setting: Dict[str, Any], mu_and_slope: Callable[..., Any]
) -> Tuple[float, np.ndarray]:
    eta, X = ctx.index_at(setting)
    mu, slope = mu_and_slope(ctx.link, eta)
    return float(ctx.mean(mu)), ctx.ext(ctx.mean(slope[:, None] * X), slope)


def _cov(ctx: Any, G: np.ndarray) -> np.ndarray:
    """Covariance of the contrasts with gradient rows ``G`` (polarisation
    through ``ctx.quad`` so that absorbed-effect fits work too)."""
    m = G.shape[0]
    d = np.array([ctx.quad(G[i]) for i in range(m)])
    V = np.diag(d)
    for i in range(m):
        for j in range(i + 1, m):
            V[i, j] = V[j, i] = 0.5 * (ctx.quad(G[i] + G[j]) - d[i] - d[j])
    return V


def _joint(c: np.ndarray, V: np.ndarray, df: float) -> Dict[str, Any]:
    """Wald test that all contrasts are zero (Stata's 'Joint' row)."""
    vals, vecs = np.linalg.eigh((V + V.T) / 2)
    tol = max(vals.max(), 0.0) * 1e-10 * len(vals)
    keep = vals > tol
    r = int(keep.sum())
    if r == 0:
        raise MethodIncompatibility(
            "contrast: the contrasts have no sampling variance, so no joint "
            "test can be formed.",
        )
    proj = vecs[:, keep].T @ c
    chi2 = float(proj @ (proj / vals[keep]))
    if np.isfinite(df):
        F = chi2 / r
        return {
            "stat": F,
            "df1": r,
            "df2": float(df),
            "pvalue": float(stats.f.sf(F, r, df)),
            "distribution": "F",
        }
    return {
        "stat": chi2,
        "df1": r,
        "df2": None,
        "pvalue": float(stats.chi2.sf(chi2, r)),
        "distribution": "chi2",
    }


def _rows(
    ctx: Any,
    c: np.ndarray,
    G: np.ndarray,
    labels: List[str],
    alpha: float,
    t_or_z: Callable[..., Any],
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    ppf, sf = t_or_z(ctx.df)
    crit = ppf(1 - alpha / 2)
    V = _cov(ctx, G) if ctx.want_vcov else np.full((len(c), len(c)), np.nan)
    out = []
    for i, lab in enumerate(labels):
        se = float(np.sqrt(max(V[i, i], 0.0))) if ctx.want_vcov else float("nan")
        z = float(c[i] / se) if se > 0 else 0.0
        out.append(
            {
                "contrast_label": lab,
                "contrast": float(c[i]),
                "se": se,
                "z": z,
                "pvalue": float(2 * sf(abs(z))),
                "ci_lower": float(c[i] - crit * se),
                "ci_upper": float(c[i] + crit * se),
            }
        )
    return out, V


def general_contrast(
    ctx: Any,
    variable: str,
    op: Any,
    reference: Any,
    within: Optional[str],
    interaction: Optional[Tuple[str, Any]],
    alpha: float,
    mu_and_slope: Callable[..., Any],
    t_or_z: Callable[..., Any],
) -> pd.DataFrame:
    """Contrasts of ``variable`` with operator ``op`` (see module doc)."""
    levels = _levels(ctx, variable)
    shares = _shares(ctx, variable, levels)
    W, labels = operator_weights(op, levels, shares, reference, variable)
    if W.shape[0] == 0:
        raise MethodIncompatibility(
            f"contrast: only one level of {variable!r} ({levels}) is available, "
            "so there is nothing to contrast.",
        )
    if within is not None and interaction is not None:
        raise MethodIncompatibility(
            "contrast: give within= or interaction=, not both.",
        )
    if within is None and interaction is None:
        cells = [_cell(ctx, {variable: lev}, mu_and_slope) for lev in levels]
        m = np.array([v for v, _ in cells])
        grads = np.vstack([g for _, g in cells])
        rows, V = _rows(ctx, W @ m, W @ grads, labels, alpha, t_or_z)
        out = pd.DataFrame(rows)
        if ctx.want_vcov:
            out.attrs["joint"] = _joint(W @ m, V, ctx.df)
        return out

    other = within if within is not None else interaction[0]  # type: ignore[index]
    if other == variable:
        raise MethodIncompatibility(
            f"contrast: {variable!r} cannot be contrasted within itself.",
        )
    if other not in ctx.frame.columns:
        raise MethodIncompatibility(
            f"contrast: {other!r} is not a column of data.",
        )
    o_levels = _levels(ctx, other)
    grid = {
        (a, b): _cell(ctx, {variable: a, other: b}, mu_and_slope)
        for a in levels
        for b in o_levels
    }
    if within is not None:
        all_rows: List[Dict[str, Any]] = []
        cs, gs = [], []
        per_level: Dict[Any, Dict[str, Any]] = {}
        for b in o_levels:
            m = np.array([grid[(a, b)][0] for a in levels])
            grads = np.vstack([grid[(a, b)][1] for a in levels])
            rows, V = _rows(ctx, W @ m, W @ grads, labels, alpha, t_or_z)
            for r in rows:
                r["within"] = b
            all_rows.extend(rows)
            cs.append(W @ m)
            gs.append(W @ grads)
            if ctx.want_vcov:
                per_level[b] = _joint(W @ m, V, ctx.df)
        out = pd.DataFrame(all_rows)
        out = out[["within"] + [c for c in out.columns if c != "within"]]
        out.attrs["within"] = within
        if ctx.want_vcov:
            c_all, G_all = np.concatenate(cs), np.vstack(gs)
            out.attrs["joint"] = _joint(c_all, _cov(ctx, G_all), ctx.df)
            out.attrs["joint_within"] = per_level
        return out

    o_op = interaction[1]  # type: ignore[index]
    W2, labels2 = operator_weights(
        o_op, o_levels, _shares(ctx, other, o_levels), None, other
    )
    if W2.shape[0] == 0:
        raise MethodIncompatibility(
            f"contrast: only one level of {other!r} is available, so there "
            "is no interaction to contrast.",
        )
    M = np.array([[grid[(a, b)][0] for b in o_levels] for a in levels])
    Gcube = np.array([[grid[(a, b)][1] for b in o_levels] for a in levels])
    c_list, g_list, lab_list = [], [], []
    for i, la in enumerate(labels):
        for j, lb in enumerate(labels2):
            c_list.append(float(W[i] @ M @ W2[j]))
            g_list.append(np.einsum("a,b,abk->k", W[i], W2[j], Gcube))
            lab_list.append(f"({la}) # ({lb})")
    c = np.array(c_list)
    G = np.vstack(g_list)
    rows, V = _rows(ctx, c, G, lab_list, alpha, t_or_z)
    out = pd.DataFrame(rows)
    out.attrs["interaction"] = other
    if ctx.want_vcov:
        out.attrs["joint"] = _joint(c, V, ctx.df)
    return out
