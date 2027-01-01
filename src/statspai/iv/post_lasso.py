"""
The rigorous (data-driven) Lasso penalty of Belloni, Chen, Chernozhukov and
Hansen (2012) for a many-instrument first stage.

- :func:`bch_lambda`: the penalty level ``2 c sqrt(2 n log(2 p / alpha))``.
- :func:`bch_selected`: the instruments a Lasso with that penalty and
  per-coefficient loadings keeps.

The estimator itself is :func:`statspai.rlasso_iv`, which reproduces R
``hdm::rlassoIV``. The earlier ``bch_post_lasso_iv`` in this module differed
from ``hdm`` in the penalty and in what it selected; it was removed in 2.0.

References
----------
[@belloni2012sparse], [@belloni2014inference], [@chernozhukov2016hdm]
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq

# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════


def _residualize(M: np.ndarray, W: Optional[np.ndarray]) -> np.ndarray:
    if W is None or W.size == 0 or W.shape[1] == 0:
        return M
    b, *_ = _lstsq(W, M, rcond=None)
    return np.asarray(M - W @ b)


def _as_matrix(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def _grab(v: Any, data: Any, cols: bool = False) -> np.ndarray:
    if isinstance(v, str):
        return np.asarray(data[v].values.astype(float))
    if cols and isinstance(v, list) and all(isinstance(x, str) for x in v):
        return np.asarray(data[v].values.astype(float))
    return np.asarray(v, dtype=float)


def _names(v: Any, prefix: Any, n: Any) -> List[Any]:
    if isinstance(v, pd.DataFrame):
        return list(v.columns)
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return list(v)
    return [f"{prefix}{i}" for i in range(n)]


# ═══════════════════════════════════════════════════════════════════════
#  Rigorous λ
# ═══════════════════════════════════════════════════════════════════════


def bch_lambda(
    n: int,
    p: int,
    alpha: float = 0.05,
    c: float = 1.1,
) -> float:
    """
    BCH (2012) rigorous penalty level:  λ = 2 · c · √{2 n · log(2 p / α)}.

    Parameters
    ----------
    n : int
    p : int
        Number of candidate instruments.
    alpha : float, default 0.05
        Target confidence level (BCH recommend 0.05 / log(n)).
    c : float, default 1.1
        Slack constant (BCH 2012 recommend 1.1).

    Returns
    -------
    float
    """
    return float(2.0 * c * np.sqrt(2.0 * n * np.log(2.0 * p / alpha)))


# ═══════════════════════════════════════════════════════════════════════
#  Coordinate-descent Lasso with per-coefficient penalty loadings
# ═══════════════════════════════════════════════════════════════════════


def _lasso_with_loadings(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    psi: np.ndarray,
    tol: float = 1e-7,
    max_iter: int = 10_000,
) -> np.ndarray:
    """
    Solve    (1/n) ||y - X β||² + (λ/n) Σ_j ψ_j |β_j|
    via coordinate descent.

    ``psi`` implements BCH's per-coefficient penalty loadings.
    """
    n, p = X.shape
    beta = np.zeros(p)
    # Precompute column norms
    col_sq = (X**2).sum(axis=0)
    col_sq = np.where(col_sq > 0, col_sq, 1.0)
    r = y.copy()

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(p):
            if psi[j] <= 0 or col_sq[j] <= 0:
                continue  # pragma: no cover
            rj = r + X[:, j] * beta[j]
            rho = X[:, j] @ rj
            # the residual sum of squares is not halved, so its derivative is 2 rho
            thresh = 0.5 * lam * psi[j]
            if rho > thresh:
                new_b = (rho - thresh) / col_sq[j]
            elif rho < -thresh:
                new_b = (rho + thresh) / col_sq[j]
            else:
                new_b = 0.0
            delta = new_b - beta[j]
            if delta != 0.0:
                r = rj - X[:, j] * new_b
                beta[j] = new_b
                max_delta = max(max_delta, abs(delta) * np.sqrt(col_sq[j]))
        if max_delta < tol:
            break
    return beta


def _refine_loadings(
    X: np.ndarray,
    y: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Heteroskedastic per-coef loadings:  ψ_j = √{(1/n) Σ_i X_{ij}² ε̂_i²}."""
    r = y - X @ beta
    psi = np.sqrt((X**2 * (r**2)[:, None]).mean(axis=0))
    psi = np.where(psi > 0, psi, 1.0)
    return psi


# ═══════════════════════════════════════════════════════════════════════
#  BCH first-stage selection
# ═══════════════════════════════════════════════════════════════════════


def bch_selected(
    endog: np.ndarray,
    instruments: np.ndarray,
    exog: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    c: float = 1.1,
    max_refit: int = 15,
) -> Tuple[List[int], np.ndarray, float]:
    """
    BCH first-stage instrument selection.

    Parameters
    ----------
    endog : (n,) array — single endogenous regressor (partialled out of controls).
    instruments : (n, p) array of candidate instruments (partialled out of controls).
    exog : unused; kept for API symmetry.
    alpha, c : penalty-rule parameters.
    max_refit : refit iterations for penalty loadings.

    Returns
    -------
    (sel_indices, psi_final, lam)
    """
    n, p = instruments.shape
    lam = bch_lambda(n, p, alpha=alpha, c=c)

    # Initial loadings: homoskedastic version
    sigma_hat = float(np.std(endog, ddof=1))
    psi = sigma_hat * np.sqrt((instruments**2).mean(axis=0))
    psi = np.where(psi > 0, psi, 1.0)

    beta_prev = np.zeros(p)
    iters = 0
    for iters in range(1, max_refit + 1):
        beta_new = _lasso_with_loadings(instruments, endog, lam, psi)
        diff = np.max(np.abs(beta_new - beta_prev))
        beta_prev = beta_new
        psi = _refine_loadings(instruments, endog, beta_new)
        if diff < 1e-6:
            break

    sel = np.where(np.abs(beta_prev) > 1e-10)[0].tolist()
    return sel, psi, lam


__all__ = ["bch_lambda", "bch_selected"]
