"""Observation weights for :func:`statspai.matching.nnmatch.nnmatch`.

The rules are those of the SSC ``nnmatch`` command of Abadie, Drukker, Herr
and Imbens (``nnmatch ... [pw = w]``, ``nnmatch.ado`` version 1.3.1):

* the metric's scale uses weighted moments (analytic-weight variances for
  the inverse-variance metric; for Mahalanobis the cross-products of the
  covariates centred at their weighted means);
* a unit's matched set is its nearest opposite-arm units, taken in order of
  distance until their weights add up to at least ``m``, plus every unit
  tied at the last distance taken;
* the missing potential outcome is the ``w``-weighted mean over the set;
* the matching weight of unit ``j`` is ``K_m(j) = sum_i w_i w_j / W_i``
  (``W_i`` the total weight of ``i``'s set) and
  ``K'_m(j) = sum_i w_i w_j^2 / W_i^2``;
* the robust conditional variance of unit ``i`` is the weighted variance
  (divisor ``sum w - 1``) of the outcome over its nearest same-arm units,
  itself included, taken until their weights reach ``h + w_i``.

With all weights equal to one every rule reduces to the unweighted one.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["weighted_metric_transform", "weighted_neighbour_sets"]

_CHUNK = 64


def weighted_metric_transform(X: np.ndarray, metric: str, w: np.ndarray) -> np.ndarray:
    """Columns rescaled so that the weighted metric is Euclidean on them."""
    if metric == "euclidean":
        return X.copy()
    n = X.shape[0]
    mean = (w[:, None] * X).sum(axis=0) / w.sum()
    C = X - mean
    if metric == "ivariance":
        # summarize [aw = w]: weights rescaled to sum to N, divisor N - 1
        var = (w[:, None] * C**2).sum(axis=0) / w.sum() * n / (n - 1.0)
        if np.any(var <= 0):
            raise MethodIncompatibility(
                "nnmatch(weights=): a matching covariate has zero weighted "
                "variance, so the inverse-variance metric is undefined.",
                recovery_hint="Drop the constant covariate.",
                diagnostics={"constant_columns": np.flatnonzero(var <= 0).tolist()},
            )
        out: np.ndarray = X / np.sqrt(var)
        return out
    # nnmatch, metric(maha): unweighted cross-products of the covariates
    # centred at their weighted means. Divided by N - 1 (nnmatch divides by
    # N, a common factor) so that unit weights give the sample covariance.
    S = C.T @ C / (n - 1.0)
    try:
        L = np.linalg.cholesky(np.linalg.inv(S))
    except np.linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "nnmatch(weights=): the covariance matrix of the matching "
            "covariates (centred at their weighted means) is singular, so "
            "the Mahalanobis metric is undefined.",
            recovery_hint=(
                "Drop collinear covariates, or use metric='ivariance' / 'euclidean'."
            ),
        ) from exc
    return X @ L


def counted_weights(w: np.ndarray, dtol: float) -> np.ndarray:
    """The weights that are added up to decide when a set is complete.

    ``dtol=0`` asks for the comparisons of ``nnmatch.ado``, which holds the
    weights in single precision.
    """
    if dtol > 0:
        return w
    return np.asarray(w, dtype=np.float32).astype(float)


def weighted_neighbour_sets(
    Xw_rows: np.ndarray,
    Xw_pool: np.ndarray,
    need: np.ndarray,
    w_pool: np.ndarray,
    dtol: float,
    *,
    exact_rows: Optional[np.ndarray] = None,
    exact_pool: Optional[np.ndarray] = None,
    caliper: Optional[float] = None,
) -> List[np.ndarray]:
    """For each row, the pool positions nearest to it whose weights first
    reach ``need[row]``, every unit within ``dtol`` of the last distance
    included. A row whose admissible units weigh less keeps all of them.
    Weights that miss the target by rounding only have reached it; with
    ``dtol=0`` the sum of :func:`counted_weights` is compared exactly.
    """
    slack = 1e-9 if dtol > 0 else 0.0
    w_reach = counted_weights(w_pool, dtol)
    out: List[np.ndarray] = []
    for start in range(0, Xw_rows.shape[0], _CHUNK):
        block = Xw_rows[start : start + _CHUNK]
        diff = block[:, None, :] - Xw_pool[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        if exact_rows is not None and exact_pool is not None:
            dist[exact_rows[start : start + _CHUNK][:, None] != exact_pool[None, :]] = (
                np.inf
            )
        if caliper is not None:
            dist[dist > caliper] = np.inf
        for r in range(block.shape[0]):
            d = dist[r]
            order = np.argsort(d, kind="stable")
            finite = np.isfinite(d[order])
            cum = np.cumsum(np.where(finite, w_reach[order], 0.0))
            target = float(need[start + r])
            hit = np.flatnonzero(finite & (cum >= target - slack * max(1.0, target)))
            if hit.size == 0:
                out.append(np.flatnonzero(np.isfinite(d)))
            else:
                out.append(np.flatnonzero(d <= d[order[hit[0]]] + dtol))
    return out
