"""Wild cluster bootstrap inference for :func:`statspai.did.lp_did`.

The restricted (WCR) bootstrap-t with Rademacher weights that Stata ``lpdid``
runs through ``boottest``: the p-value tests a zero effect with the null
imposed, and the interval holds every null value the test does not reject.

Each LP-DiD regression has one coefficient of interest, so with the other
regressors partialled out the bootstrap score of cluster ``g`` is
``(A0 - b0 A1)[g] @ v`` for cluster weights ``v`` and null ``b0``. Both
matrices are formed once, and every further null value costs one pass over the
draws. That is what makes inverting the test at every horizon cheap.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..inference.wild_bootstrap import (
    _invert_bootstrap_test,
    _symmetric_boot_pvalue,
    _wild_weight_matrix,
)
from ._core import scaled_pinv as _scaled_pinv
from ._lp_did_core import _effect_dummies

__all__ = ["wild_lp_did"]


def wild_lp_did(
    sample: pd.DataFrame,
    *,
    y_col: str,
    x_cols: List[str],
    time_col: str,
    cluster_col: str,
    time_fe: bool,
    reweight: bool,
    n_boot: int,
    seed: Optional[int],
    alpha: float,
    se: float,
    absorb: Sequence[str] = (),
    weights: Optional[str] = None,
) -> Tuple[float, float, float]:
    """``(p-value, lower, upper)`` for the coefficient on ``x_cols[0]``.

    ``reweight`` applies the ``n_t / n0_t`` weights of the equally weighted
    ATT (no covariates), on the periods that hold both arms.
    """
    data = sample[[y_col] + x_cols].to_numpy(dtype=float)
    keep = np.isfinite(data).all(axis=1)
    data = data[keep]
    if absorb:
        data = np.column_stack([data, _effect_dummies(sample[keep], absorb)])
    y, d, Z = data[:, 0], data[:, 1], data[:, 2:]
    cluster = pd.factorize(sample[cluster_col].to_numpy()[keep])[0]
    period = (
        pd.factorize(sample[time_col].to_numpy()[keep])[0]
        if time_fe
        else np.zeros(len(y), dtype=int)
    )
    w = (
        np.ones(len(y))
        if weights is None
        else sample[weights].to_numpy(dtype=float)[keep]
    )
    if reweight:
        n1 = np.bincount(period, weights=w * d)
        n0 = np.bincount(period, weights=w * (1.0 - d))
        both = ((n1 > 0) & (n0 > 0))[period]
        w = (w * (n1 + n0)[period])[both] / n0[period][both]
        y, d, Z = y[both], d[both], Z[both]
        cluster, period = pd.factorize(cluster[both])[0], period[both]
    period, root_w = pd.factorize(period)[0], np.sqrt(w)
    other = np.column_stack([np.eye(period.max() + 1)[period], Z]) * root_w[:, None]
    y, d = y * root_w, d * root_w

    bread = _scaled_pinv(other, other)
    d = d - other @ (bread @ (other.T @ d))
    y = y - other @ (bread @ (other.T @ y))
    n_g = int(cluster.max()) + 1
    if n_g < 2:
        return np.nan, np.nan, np.nan

    def by_cluster(values: np.ndarray) -> np.ndarray:
        out = np.zeros((n_g,) + values.shape[1:])
        np.add.at(out, cluster, values)
        return out

    dd = by_cluster(d * d)
    total = float(dd.sum())
    if total <= 1e-12 * float(root_w @ root_w):
        return np.nan, np.nan, np.nan
    d_other = by_cluster(d[:, None] * other)

    def score_map(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cluster sums ``c`` of ``d u`` and the map from weights to scores."""
        c = by_cluster(d * u)
        u_other = by_cluster(u[:, None] * other)
        return c, np.diag(c) - d_other @ bread @ u_other.T - np.outer(dd / total, c)

    # The restricted residual at null b0 is y - b0 d: linear in b0.
    c0, a0 = score_map(y)
    c1, a1 = score_map(d)
    draws, _ = _wild_weight_matrix(
        n_g, n_boot, "rademacher", np.random.default_rng(seed)
    )
    n0, n1_ = draws @ c0, draws @ c1
    s0, s1 = draws @ a0.T, draws @ a1.T
    q00 = np.einsum("bg,bg->b", s0, s0)
    q01 = np.einsum("bg,bg->b", s0, s1)
    q11 = np.einsum("bg,bg->b", s1, s1)
    beta = float(c0.sum() / total)
    resid_scores = by_cluster(d * (y - beta * d))
    root_meat = float(np.sqrt(resid_scores @ resid_scores))
    if not root_meat > 0:
        return np.nan, np.nan, np.nan

    def p_at(b0: float) -> float:
        meat = q00 - 2.0 * b0 * q01 + b0 * b0 * q11
        # A draw without cluster variation has no statistic.
        floor = 1e-14 * (q00 + b0 * b0 * q11)
        valid = meat > floor
        t = np.zeros(len(meat))
        t[valid] = (n0 - b0 * n1_)[valid] / np.sqrt(meat[valid])
        return _symmetric_boot_pvalue(t, (beta - b0) * total / root_meat, draws)

    lo, hi = _invert_bootstrap_test(p_at, beta, se, alpha, grid_span=20.0)
    return p_at(0.0), lo, hi
