"""
Cluster-robust covariance for models fitted by a marginal likelihood.

Stata ``vce(robust)`` / ``vce(cluster clustvar)`` after ``melogit``,
``meglm``, ``mepoisson``, ``meologit`` ...: with ``A`` the observed
information of the log-likelihood over *all* parameters (fixed effects,
covariance parameters on the estimation scale, dispersion, cutpoints) and
``s_c`` the scores summed within cluster ``c``,

    V = C / (C - 1) * A^{-1} (sum_c s_c s_c') A^{-1}.

Clusters are the highest-level groups by default.  Scores are five-point
differences of the per-cluster log-likelihoods, so any model able to
report those gets the same estimator.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = [
    "check_vce",
    "cluster_scores",
    "refuse_crossed_robust",
    "robust_covariance",
    "unit_clusters",
]

UnitLogLik = Callable[[np.ndarray], Optional[np.ndarray]]


def check_vce(vce: Any, cluster: Optional[str], func: str) -> Tuple[str, Optional[str]]:
    """Validate ``vce`` / ``cluster`` (``cluster=`` alone selects 'cluster')."""
    if cluster is not None and vce == "oim":
        vce = "cluster"
    if vce not in ("oim", "robust", "cluster"):
        raise MethodIncompatibility(
            f"{func}(): vce must be 'oim', 'robust' or 'cluster', got {vce!r}.",
            recovery_hint="Use vce='robust', or cluster='<column>'.",
            diagnostics={"vce": repr(vce)},
        )
    if vce == "cluster" and cluster is None:
        raise MethodIncompatibility(
            f"{func}(): vce='cluster' needs the cluster= column.",
            recovery_hint="Pass cluster='<column>', or vce='robust' for the "
            "highest grouping level.",
        )
    if vce == "robust" and cluster is not None:
        raise MethodIncompatibility(
            f"{func}(): vce='robust' clusters on the highest grouping level; "
            f"got cluster={cluster!r} as well.",
            recovery_hint="Pass vce='cluster' with cluster=.",
        )
    return str(vce), cluster


def refuse_crossed_robust(crossed: bool, vce: str, func: str) -> None:
    if crossed and vce == "robust":
        raise MethodIncompatibility(
            f"{func}(): vce='robust' clusters on the highest grouping level, "
            "and crossed factors have none.",
            recovery_hint="Pass cluster=<column> within which every crossed "
            "level lies, or vce='oim'.",
        )


def unit_clusters(
    unit_of_row: np.ndarray, values: Any, name: Any, func: str
) -> Tuple[np.ndarray, int]:
    """Cluster code of every independent unit, and the number of clusters.

    ``values`` is the cluster column in the same row order as
    ``unit_of_row``.  A unit split between clusters is refused: its
    likelihood does not factor over them.
    """
    codes = np.asarray(pd.factorize(np.asarray(values))[0], dtype=np.intp)
    n_units = int(unit_of_row.max()) + 1
    first = np.full(n_units, -1, dtype=np.intp)
    first[unit_of_row[::-1]] = codes[::-1]
    if np.any(first[unit_of_row] != codes):
        raise MethodIncompatibility(
            f"{func}(): the highest-level groups are not nested within the "
            f"clusters of {name!r}.",
            recovery_hint="Cluster on the highest grouping level or on a "
            "coarser column.",
            diagnostics={"cluster": name},
        )
    return first, int(codes.max()) + 1


def cluster_scores(
    unit_loglik: UnitLogLik,
    theta: np.ndarray,
    steps: np.ndarray,
    cluster_of_unit: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """``(n_clusters, k)`` scores by five-point central differences."""
    S = np.zeros((n_clusters, theta.size))

    def at(shift: float, j: int) -> np.ndarray:
        th = theta.copy()
        th[j] += shift
        ll = unit_loglik(th)
        if ll is None:
            raise MethodIncompatibility(
                "robust standard errors: the likelihood is not defined next to "
                "the estimates (a variance component on its boundary?).",
                recovery_hint="Use vce='oim', or drop the degenerate random effect.",
            )
        return np.bincount(cluster_of_unit, weights=ll, minlength=n_clusters)

    for j in range(theta.size):
        h = float(steps[j])
        S[:, j] = (8.0 * (at(h, j) - at(-h, j)) - (at(2 * h, j) - at(-2 * h, j))) / (
            12.0 * h
        )
    return S


def robust_covariance(
    A_inv: np.ndarray, scores: np.ndarray, func: str = "meglm"
) -> np.ndarray:
    """``C/(C-1) A^{-1} S'S A^{-1}`` (see the module docstring)."""
    c = scores.shape[0]
    if c < 2:
        raise MethodIncompatibility(
            f"{func}(): robust standard errors need two or more clusters, got {c}.",
            recovery_hint="Use vce='oim' or a finer cluster column.",
        )
    V = c / (c - 1.0) * A_inv @ (scores.T @ scores) @ A_inv
    return np.asarray(0.5 * (V + V.T))
