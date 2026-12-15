"""
Cluster-robust covariance of one-level GLMM fits.

``meglm`` with one grouping level has its own vectorised likelihoods; the
per-group contributions the sandwich needs come from the tree evaluator
(:mod:`._glmm_tree` with one level), which is the same quadrature rule.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import ConvergenceFailure
from ._glmm_nested import MarginalModel
from ._glmm_problem import FamilyKernel, TreeLikelihood
from ._glmm_robust import cluster_scores, robust_covariance, unit_clusters

__all__ = ["robust_single_level", "sandwich_from_model"]


def sandwich_from_model(
    model: MarginalModel,
    theta: np.ndarray,
    cov_full: np.ndarray,
    cluster_values: Any,
    cluster: str,
    loglik: float,
    func: str,
) -> Tuple[np.ndarray, int]:
    """Robust covariance after checking that ``model`` is the fitted one."""
    ll = model.unit_loglik(theta)
    total = np.nan if ll is None else float(np.sum(ll))
    if not abs(total - loglik) <= 1e-6 * max(abs(loglik), 1.0):
        raise ConvergenceFailure(
            f"{func}(): the per-cluster likelihood ({total!r}) does not add up to "
            f"the fitted one ({loglik!r}); robust standard errors are not "
            "reported.",
            recovery_hint="Use vce='oim' and report the case as a bug.",
        )
    codes, c = unit_clusters(model.lik.unit_of_row, cluster_values, cluster, func)
    S = cluster_scores(model.unit_loglik, theta, model.steps(1e-3), codes, c)
    return robust_covariance(cov_full, S, func), c


def robust_single_level(
    df: pd.DataFrame,
    group: str,
    cluster: str,
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    off: np.ndarray,
    slopes: List[str],
    cov_type: str,
    fam: Any,
    observed: bool,
    n_points: int,
    theta: np.ndarray,
    cov_full: np.ndarray,
    loglik: float,
    func: str = "meglm",
) -> Tuple[np.ndarray, int]:
    """Sandwich for a one-level ``meglm`` fit (rows as in ``df``)."""
    Z = df[["__intercept__"] + slopes].to_numpy(dtype=float)
    lik = TreeLikelihood(df, [group], [Z], n_points)
    o = lik.order

    def make_kernel(tail: np.ndarray) -> FamilyKernel:
        disp: Optional[float] = (
            fam.parse_dispersion(tail) if fam.n_disp_params else None
        )
        return FamilyKernel(fam, y[o], w[o], disp, observed)

    model = MarginalModel(
        lik=lik,
        X=X[o],
        off=off[o],
        qs=[Z.shape[1]],
        cov_types=[cov_type],
        make_kernel=make_kernel,
        n_extra=fam.n_disp_params,
    )
    return sandwich_from_model(
        model,
        theta,
        cov_full,
        df[cluster].to_numpy()[o],
        cluster,
        loglik,
        func,
    )
