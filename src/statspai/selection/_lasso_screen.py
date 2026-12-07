"""Lasso path with sequential strong-rule screening, for :func:`shrinkage`.

At each penalty of a decreasing grid the sequential strong rule keeps the
predictors whose correlation with the residual of the previous solution is
at least ``2 a_k - a_{k-1}`` (plus every predictor already in the model),
fits the lasso on those, and then checks the Karush-Kuhn-Tucker condition
``|z_j' r| / n <= a_k`` on every predictor left out. Violators are added and
the fit repeated, so the solution is the lasso solution on all predictors:
the screen only decides which coordinates the solver visits. The solver is
scikit-learn's ``lasso_path`` (coordinate descent, warm started, with the
Gram matrix of the kept predictors), the one the unscreened path uses.

scikit-learn is imported inside the function (this module is loaded with
:mod:`statspai.selection`).
"""

from __future__ import annotations

import numpy as np


def lasso_path_strong(
    Z: np.ndarray,
    yc: np.ndarray,
    alphas: np.ndarray,
    tol: float,
    max_iter: int = 100_000,
) -> np.ndarray:
    """Lasso coefficients at each of ``alphas`` (decreasing; scikit-learn's
    scaling ``(1/2n)||y - Zb||^2 + alpha ||b||_1``), shape
    ``(len(alphas), p)``."""
    from sklearn.linear_model import lasso_path

    n, p = Z.shape
    gram = Z.T @ Z
    zy = Z.T @ yc
    beta = np.zeros(p)
    out = np.zeros((len(alphas), p))
    grad = zy / n
    previous = float(np.abs(grad).max())
    for i, alpha in enumerate(alphas):
        keep = (np.abs(grad) >= 2.0 * alpha - previous) | (beta != 0.0)
        while True:
            idx = np.flatnonzero(keep)
            new = np.zeros(p)
            if idx.size:
                _, coef, _ = lasso_path(
                    Z[:, idx],
                    yc,
                    alphas=[alpha],
                    precompute=gram[np.ix_(idx, idx)],
                    Xy=zy[idx],
                    coef_init=beta[idx].copy(),
                    tol=tol,
                    max_iter=max_iter,
                )
                new[idx] = coef[:, 0]
            grad = (zy - gram[:, idx] @ new[idx]) / n
            violators = ~keep & (np.abs(grad) > alpha)
            if not violators.any():
                break
            keep |= violators
        beta = new
        previous = float(alpha)
        out[i] = beta
    return out
