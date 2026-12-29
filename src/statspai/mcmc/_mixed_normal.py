"""
Blocked Gibbs sampler of :func:`statspai.bayes_mixed` for Gaussian
outcomes with one error variance (Chib and Carlin 1999): the fixed effects
are drawn with the random effects integrated out.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import linalg

from ..core._linalg import lstsq as _lstsq
from ._chains import as_array
from ._core import rinvgamma, rinvwishart, rmvnorm_prec
from ._mixed_result import _re_names, _Running


def _sample_normal(
    rng: np.random.Generator,
    y: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    gidx: np.ndarray,
    n_groups: int,
    prior: Dict[str, Any],
    n_iter: int,
    burnin: int,
    thin: int,
    jitter: bool,
    start: Any = None,
    keep_burn: bool = False,
    store: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n, k = X.shape
    q = W.shape[1]
    b0, B0inv = prior["b0"], prior["B0inv"]
    a0, d0 = prior["a0"], prior["d0"]
    r0, R0 = prior["r0"], prior["R0"]
    # per-group sufficient statistics
    order = np.argsort(gidx, kind="stable")
    starts = np.searchsorted(gidx[order], np.arange(n_groups))

    def gsum(arr: np.ndarray) -> np.ndarray:
        return np.add.reduceat(arr[order], starts, axis=0)

    WtW = gsum(W[:, :, None] * W[:, None, :])  # N x q x q
    WtX = gsum(W[:, :, None] * X[:, None, :])  # N x q x k
    Wty = gsum(W * y[:, None])  # N x q
    XtX = X.T @ X
    Xty = X.T @ y
    B0inv_b0 = B0inv @ b0

    running = _Running((n_groups, q))
    if start is not None:
        # the state the first step uses: sigma2, D and, when continuing,
        # the running moments of the random effects
        s2, D = float(start[0]), as_array(start[1])
        if len(start) > 2:
            running.n, running.s1, running.s2 = (
                int(start[2]),
                as_array(start[3]),
                as_array(start[4]),
            )
    else:
        beta = _lstsq(X, y, rcond=None)[0]
        e = y - X @ beta
        s2 = float(e @ e / max(n - k, 1))
        D = np.eye(q) * max(s2, 1e-8)
        if jitter:
            s2 *= float(np.exp(rng.normal(scale=0.5)))
            D = D * float(np.exp(rng.normal(scale=0.5)))
    n_keep = (n_iter - burnin) // thin
    npar = k + 1 + q * (q + 1) // 2
    out = np.empty((n_keep, npar))
    burn = np.empty((burnin if keep_burn else 0, npar))
    _, pos = _re_names([""] * q)
    # beta is drawn first, with the random effects integrated out
    first = np.concatenate([np.full(k, np.nan), [s2], [D[i, j] for i, j in pos]])
    kept = 0
    for it in range(n_iter):
        Dinv = linalg.inv(D)
        M = s2 * Dinv[None, :, :] + WtW  # N x q x q
        rhs = np.concatenate([WtX, Wty[:, :, None]], axis=2)
        sol = np.linalg.solve(M, rhs)  # N x q x (k + 1)
        A, a = sol[:, :, :k], sol[:, :, k]
        # beta with the random effects integrated out
        XVX = (XtX - np.einsum("gqk,gql->kl", WtX, A)) / s2
        XVy = (Xty - np.einsum("gqk,gq->k", WtX, a)) / s2
        beta, _ = rmvnorm_prec(rng, B0inv_b0 + XVy, B0inv + XVX)
        # random effects
        mean_b = a - A @ beta
        chol = np.linalg.cholesky(M)
        z = rng.standard_normal((n_groups, q, 1))
        dev = np.linalg.solve(np.swapaxes(chol, 1, 2), z)[:, :, 0]
        b = mean_b + np.sqrt(s2) * dev
        # error variance
        resid = y - X @ beta - np.einsum("nq,nq->n", W, b[gidx])
        s2 = rinvgamma(rng, (a0 + n) / 2.0, (d0 + float(resid @ resid)) / 2.0)
        # covariance of the random effects
        D = rinvwishart(rng, r0 + n_groups, r0 * R0 + b.T @ b)
        if it >= burnin and (it - burnin) % thin == 0:
            out[kept, :k] = beta
            out[kept, k] = s2
            out[kept, k + 1 :] = [D[i, j] for i, j in pos]
            running.add(b)
            if store is not None:
                store[kept] = b
            kept += 1
        elif it < len(burn):
            burn[it, :k] = beta
            burn[it, k] = s2
            burn[it, k + 1 :] = [D[i, j] for i, j in pos]
    return {
        "out": out,
        "running": running,
        "accept": None,
        "first": first,
        "burn": burn,
        "state": (s2, D.copy(), running.n, running.s1.copy(), running.s2.copy()),
    }
