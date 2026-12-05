"""
Cluster-robust (sandwich) covariance for ``sp.mixed(..., vce="robust")``.

Stata ``mixed, vce(robust)`` / ``vce(cluster c)`` replaces the inverse
observed information ``A^{-1}`` of the ML fit with

    V = c / (c - 1) * A^{-1} B A^{-1},     B = sum_c s_c s_c',

where ``s_c`` is the gradient of cluster ``c``'s log-likelihood
contribution with respect to all parameters (fixed effects and
covariance parameters) and ``c`` the number of clusters.  The sandwich
is invariant to a smooth reparameterisation of the covariance
parameters, so the fixed-effect block does not depend on the working
parameterisation used here (log-Cholesky, log residual variance), and
the covariance-parameter block is carried to the variance components by
the delta method like the model-based one.

Only ML: the REML criterion is not a sum over clusters (Stata refuses
the combination as well).

Each group's contribution is evaluated from its cross-products with
``M_j = sigma2 I_q + G Z_j'Z_j`` (no ``n_j x n_j`` matrix, no inverse of
``G``):

    log|V_j| = (n_j - q) log sigma2 + log|M_j|
    r_j' V_j^{-1} r_j = (r_j'r_j - r_j'Z_j M_j^{-1} G Z_j'r_j) / sigma2.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from ._core import _GroupBlock, _n_cov_params, _unpack_G

__all__ = ["lmm_sandwich"]


class _CrossProducts:
    """Per-group cross-products of ``(e, X, Z)``, stacked over groups.

    ``e = y - X beta0`` stands in for ``y`` and the fixed effects enter as
    the offset ``delta = beta - beta0``: the residual sum of squares is
    then not a difference of numbers of the size of ``y'y``, which would
    swamp a finite-difference derivative when ``y`` has a large mean.
    """

    def __init__(self, blocks: Sequence[_GroupBlock], beta0: np.ndarray) -> None:
        e = [b.y - b.X @ beta0 for b in blocks]
        self.n = np.array([b.n for b in blocks], dtype=float)
        self.ZtZ = np.stack([b.Z.T @ b.Z for b in blocks])
        self.ZtX = np.stack([b.Z.T @ b.X for b in blocks])
        self.Zty = np.stack([b.Z.T @ ej for b, ej in zip(blocks, e)])
        self.XtX = np.stack([b.X.T @ b.X for b in blocks])
        self.Xty = np.stack([b.X.T @ ej for b, ej in zip(blocks, e)])
        self.yty = np.array([float(ej @ ej) for ej in e])
        self.q = int(self.ZtZ.shape[1])

    def loglik(self, beta: np.ndarray, G: np.ndarray, sigma2: float) -> np.ndarray:
        """Each group's Gaussian log-likelihood at ``(beta0 + beta, G, sigma2)``."""
        q = self.q
        Ztr = self.Zty - self.ZtX @ beta
        rtr = (
            self.yty
            - 2.0 * (self.Xty @ beta)
            + np.einsum("i,jik,k->j", beta, self.XtX, beta)
        )
        M = sigma2 * np.eye(q)[None, :, :] + G[None, :, :] @ self.ZtZ
        sign, logdet_M = np.linalg.slogdet(M)
        sol = np.linalg.solve(M, (G @ Ztr.T).T[:, :, None])[:, :, 0]
        quad = (rtr - np.einsum("ji,ji->j", Ztr, sol)) / sigma2
        logdet_V = (self.n - q) * np.log(sigma2) + logdet_M
        ll = -0.5 * (logdet_V + quad + self.n * np.log(2.0 * np.pi))
        return np.where(sign > 0, ll, -np.inf)

    def beta_parts(self, G: np.ndarray, sigma2: float) -> Tuple[np.ndarray, np.ndarray]:
        """``sum_j X_j'V_j^{-1}X_j`` and each group's ``X_j'V_j^{-1}e_j``.

        Analytic: with ``M_j^{-1} G`` applied to ``Z_j'[X_j, e_j]``,
        ``X'V^{-1}W = (X'W - X'Z M^{-1} G Z'W) / sigma2``.
        """
        q = self.q
        M = sigma2 * np.eye(q)[None, :, :] + G[None, :, :] @ self.ZtZ
        ZtD = np.concatenate([self.ZtX, self.Zty[:, :, None]], axis=2)
        sol = np.linalg.solve(M, G[None, :, :] @ ZtD)
        XtZ = np.swapaxes(self.ZtX, 1, 2)
        XtD = np.concatenate([self.XtX, self.Xty[:, :, None]], axis=2)
        F = (XtD - XtZ @ sol) / sigma2
        p = self.XtX.shape[1]
        return F[:, :, :p].sum(axis=0), F[:, :, p]


def lmm_sandwich(
    blocks: Sequence[_GroupBlock],
    beta: np.ndarray,
    G: np.ndarray,
    sigma2: float,
    x_log: Optional[np.ndarray],
    cov_type: str,
    cluster_codes: Optional[np.ndarray] = None,
    theta_cov: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    """Cluster-robust covariance at the ML estimate.

    ``beta``, ``G`` and ``sigma2`` are the estimates; ``x_log`` the
    covariance parameters in the parameterisation of ``_unpack_G``
    followed by ``log sigma2`` (``None`` when ``G`` is on the boundary,
    where that parameterisation does not reach).  ``cluster_codes`` maps
    each group (in the order of ``blocks``) to an integer cluster code;
    ``None`` clusters on the groups.

    ``theta_cov`` is the inverse curvature of the profiled criterion in
    ``x_log`` (what ``sp.mixed`` already computes for the model-based
    variance-component standard errors); when ``None`` the curvature at
    fixed ``beta`` is used.

    Returns ``(V_beta, V_theta, n_clusters)``: the robust covariance of
    the fixed effects and of ``x_log``.  ``V_theta`` is ``None`` when
    ``x_log`` is ``None`` or its information is not positive definite.
    With a block-diagonal information the fixed-effect block does not
    depend on the covariance-parameter block, so it always exists.
    """
    from .glmm import _numerical_oim_cov

    beta0 = np.asarray(beta, dtype=float)
    cp = _CrossProducts(blocks, beta0)
    p = int(beta0.size)
    q = int(np.shape(G)[0])

    # ``A^{-1}`` is block diagonal as in Stata's model-based ``e(V)``: the
    # inverse of ``X'V^{-1}X`` for the fixed effects and, for the
    # covariance parameters, the inverse curvature of the profiled
    # criterion (``theta_cov``; the covariance-parameter block of the full
    # inverse Hessian).  With that ``A`` Stata's robust ``e(V)`` is
    # reproduced (fixed effects to 1e-7, variance components to 1e-4 at
    # Stata's own stopping point); with the observed cross block it is
    # not.  The fixed-effect block and scores are analytic: a
    # finite-difference Hessian in ``beta`` has rounding error
    # ``eps |ll| / h^2``, large next to ``X'V^{-1}X`` when ``y`` has a
    # large scale.
    XtVinvX, S_beta = cp.beta_parts(np.asarray(G, dtype=float), float(sigma2))
    A_inv_b = np.linalg.inv(XtVinvX)

    A_inv_t: Optional[np.ndarray] = None
    S_theta = np.zeros((len(blocks), 0))
    if x_log is not None:
        t0 = np.asarray(x_log, dtype=float)
        n_cov = _n_cov_params(q, cov_type)
        zero = np.zeros(p)

        def ll_vec(t: np.ndarray) -> np.ndarray:
            G_t = _unpack_G(t[:n_cov], q, cov_type)
            return cp.loglik(zero, G_t, float(np.exp(t[n_cov])))

        def nll(t: np.ndarray) -> float:
            val = float(np.sum(ll_vec(t)))
            return -val if np.isfinite(val) else 1e300

        A_inv_t = theta_cov if theta_cov is not None else _numerical_oim_cov(nll, t0)
        if A_inv_t is not None:
            # Five-point central differences in the (log-scale) working
            # parameters, exact to rounding here.
            S_theta = np.zeros((len(blocks), t0.size))
            for i in range(t0.size):
                h = 1e-4 * max(1.0, abs(t0[i]))
                e = np.zeros(t0.size)
                e[i] = h
                S_theta[:, i] = (
                    8.0 * (ll_vec(t0 + e) - ll_vec(t0 - e))
                    - (ll_vec(t0 + 2 * e) - ll_vec(t0 - 2 * e))
                ) / (12.0 * h)

    S = np.hstack([S_beta, S_theta])
    if cluster_codes is None:
        S_c = S
    else:
        codes = np.asarray(cluster_codes, dtype=np.intp)
        S_c = np.zeros((int(codes.max()) + 1, S.shape[1]))
        np.add.at(S_c, codes, S)
    n_clusters = int(S_c.shape[0])
    k = S.shape[1]
    A_inv = np.zeros((k, k))
    A_inv[:p, :p] = A_inv_b
    if A_inv_t is not None:
        A_inv[p:, p:] = A_inv_t
    V = A_inv @ (S_c.T @ S_c) @ A_inv * (n_clusters / (n_clusters - 1.0))
    V = 0.5 * (V + V.T)
    return V[:p, :p], (V[p:, p:] if A_inv_t is not None else None), n_clusters
