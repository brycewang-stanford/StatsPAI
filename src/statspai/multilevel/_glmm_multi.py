"""
Vectorised kernel for adaptive quadrature with several random effects.

The ``q > 1`` analogue of :mod:`._glmm_ri`: the Newton iterations for the
conditional modes of all groups run at once (batched ``q x q`` solves),
and the mode-curvature adaptive Gauss-Hermite rule (Stata
``intmethod(mcaghermite)``) is evaluated for every group with segment sums over
the rows.  For group ``j`` with mode ``u_j``, curvature ``H_j`` and
``L_j L_j' = H_j^{-1}``, the ``K ** q`` nodes are
``u_j + sqrt(2) L_j z_k`` and

    log L_j = logsumexp_k [ log f(y_j | u_jk) + log phi_q(u_jk; 0, G)
                            + |z_k|^2 + log w_k ] + (q/2) log 2 + log|L_j|.

Shared by :func:`.glmm.meglm` and :func:`._ordinal.meologit` through the
same two callables as the random-intercept kernel (``curv_score(eta)``
and ``loglik_vec(eta)``).
"""

from __future__ import annotations

import itertools
from typing import Callable, Tuple

import numpy as np
from scipy import special

__all__ = ["tensor_nodes", "multi_mode", "multi_aghq_loglik"]

_LOG_2PI = float(np.log(2.0 * np.pi))


def tensor_nodes(
    nodes: np.ndarray, log_weights: np.ndarray, q: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Tensor-product nodes ``(K**q, q)`` and their summed log weights."""
    idx = np.array(list(itertools.product(range(nodes.size), repeat=q)), dtype=np.intp)
    Zg = nodes[idx]
    lw = log_weights[idx].sum(axis=1)
    return np.asarray(Zg), np.asarray(lw)


def _segment_sum(values: np.ndarray, gidx: np.ndarray, n_groups: int) -> np.ndarray:
    """Sum the rows of ``values`` (n, ...) within groups."""
    flat = values.reshape(values.shape[0], -1)
    out = np.zeros((n_groups, flat.shape[1]))
    np.add.at(out, gidx, flat)
    return out.reshape((n_groups,) + values.shape[1:])


def multi_mode(
    eta_fixed: np.ndarray,
    Z: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    Ginv: np.ndarray,
    curv_score: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    u0: np.ndarray,
    loglik_vec: Callable[[np.ndarray], np.ndarray],
    max_inner: int = 50,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Conditional modes ``(n_groups, q)`` and curvatures ``(n_groups, q, q)``.

    Newton with the per-block path's damping (``|step| <= 5 max(|u|, 1)``
    per group) and one extra step after every group meets the criterion.
    A step that lowers a group's log integrand is halved until it does
    not: from a cold start, undamped Newton can cycle on groups whose
    responses sit in one tail (the observed weight vanishes there).
    """

    def integrand(uu: np.ndarray) -> np.ndarray:
        eta = eta_fixed + np.einsum("nq,nq->n", Z, uu[gidx])
        ll = _segment_sum(loglik_vec(eta[:, None])[:, 0], gidx, n_groups)
        return np.asarray(ll - 0.5 * np.einsum("ja,ab,jb->j", uu, Ginv, uu))

    u = u0.astype(float).copy()
    ZZ = Z[:, :, None] * Z[:, None, :]
    done = False
    converged = False
    H = np.zeros((n_groups,) + Ginv.shape)
    f_cur = integrand(u)
    for _ in range(max_inner):
        W, s = curv_score(eta_fixed + np.einsum("nq,nq->n", Z, u[gidx]))
        grad = _segment_sum(s[:, None] * Z, gidx, n_groups) - u @ Ginv.T
        H = _segment_sum(W[:, None, None] * ZZ, gidx, n_groups) + Ginv
        try:
            step = np.linalg.solve(H, grad[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        snorm = np.linalg.norm(step, axis=1)
        unorm = np.linalg.norm(u, axis=1) + 1e-12
        cap = 5.0 * np.maximum(unorm, 1.0)
        scale = np.where(snorm > cap, cap / np.maximum(snorm, 1e-300), 1.0)
        step = step * scale[:, None]
        snorm = snorm * scale
        u_new = u + step
        f_new = integrand(u_new)
        for _ in range(30):
            worse = ~(f_new >= f_cur - 1e-12 * np.abs(f_cur))
            if not np.any(worse):
                break
            step[worse] *= 0.5
            snorm[worse] *= 0.5
            u_new[worse] = u[worse] + step[worse]
            f_new[worse] = integrand(u_new)[worse]
        u, f_cur = u_new, f_new
        if done:
            converged = True
            break
        done = bool(np.all(snorm < tol * (1.0 + unorm)))
    W, _ = curv_score(eta_fixed + np.einsum("nq,nq->n", Z, u[gidx]))
    H = _segment_sum(W[:, None, None] * ZZ, gidx, n_groups) + Ginv
    return u, H, converged


def multi_aghq_loglik(
    eta_fixed: np.ndarray,
    Z: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    G: np.ndarray,
    curv_score: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    loglik_vec: Callable[[np.ndarray], np.ndarray],
    u_cache: np.ndarray,
    gh_nodes: np.ndarray,
    gh_log_weights: np.ndarray,
) -> float:
    """Marginal log-likelihood by ``K ** q`` adaptive quadrature.

    ``loglik_vec`` receives an ``(n, m)`` array of linear predictors (one
    column per node) and returns the per-observation log-likelihood of the
    same shape.  Updates ``u_cache`` in place.  Returns ``-inf`` when a
    curvature or ``G`` is not positive definite.
    """
    q = Z.shape[1]
    try:
        LG = np.linalg.cholesky(G)
        Ginv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        return -np.inf
    u, H, _ = multi_mode(
        eta_fixed, Z, gidx, n_groups, Ginv, curv_score, u_cache, loglik_vec
    )
    u_cache[:] = u
    # Stata orders a level's random effects slopes first, intercept last,
    # and factors the curvature in that order; the K**q tensor rule is not
    # rotation invariant, so the same order is used here.
    perm = np.r_[np.arange(1, q), 0]
    try:
        Hp = H[:, perm][:, :, perm]
        Hinv = np.linalg.inv(Hp)
        Lp = np.linalg.cholesky(0.5 * (Hinv + np.swapaxes(Hinv, 1, 2)))
    except np.linalg.LinAlgError:
        return -np.inf
    L = np.zeros_like(Lp)
    L[:, perm, :] = Lp  # rows back in the model's order
    Zg, lw = tensor_nodes(gh_nodes, gh_log_weights, q)
    # Nodes per group: (n_groups, m, q).
    U = u[:, None, :] + np.sqrt(2.0) * np.einsum("jab,mb->jma", L, Zg)
    eta = eta_fixed[:, None] + np.einsum("nq,nmq->nm", Z, U[gidx])
    ll = _segment_sum(loglik_vec(eta), gidx, n_groups)  # (n_groups, m)
    sol = np.linalg.solve(LG, U.reshape(-1, q).T).T.reshape(U.shape)
    log_prior = (
        -0.5 * q * _LOG_2PI
        - float(np.sum(np.log(np.diag(LG))))
        - 0.5 * np.sum(sol * sol, axis=2)
    )
    terms = ll + log_prior + np.sum(Zg * Zg, axis=1)[None, :] + lw[None, :]
    log_det_L = np.sum(np.log(np.diagonal(Lp, axis1=1, axis2=2)), axis=1)
    out = special.logsumexp(terms, axis=1) + 0.5 * q * np.log(2.0) + log_det_L
    if not np.all(np.isfinite(out)):
        return -np.inf
    return float(np.sum(out))
