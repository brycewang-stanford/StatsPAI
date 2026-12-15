"""GHK probabilities of the multivariate probit and their derivatives.

With ``q = 2y - 1`` an observation's probability is ``P(w < l)``,
``l_m = q_m x_m'b_m`` and ``w ~ N(0, D R D)``, ``D = diag(q)``. The Cholesky
factor of ``D R D`` is ``D C D`` with ``C`` that of ``R``. The sequentially
conditioned form is

    a_k = (l_k - sum_{j<k} c_kj z_j) / c_kk,  z_k = Phi^{-1}(u_k Phi(a_k)),
    P = prod_k Phi(a_k),

averaged over points ``u`` in the unit cube: a Gauss rule for two or three
equations, Halton points (or the caller's draws) for more.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from scipy import special

__all__ = ["MvpProblem", "correlation", "joint_probability", "mvp_scores"]

_LOG_ROOT_2PI = 0.5 * np.log(2.0 * np.pi)


class MvpProblem(NamedTuple):
    """Designs, signs and integration points."""

    X: List[np.ndarray]
    q: np.ndarray  #: (n, M), +1 or -1
    points: np.ndarray  #: (1 or n, M - 1, R) in (0, 1)
    weights: np.ndarray  #: (R,), sum one
    pairs: List[Tuple[int, int]]  #: (row, column) of each correlation

    @property
    def sizes(self) -> np.ndarray:
        return np.cumsum([0] + [x.shape[1] for x in self.X])


def correlation(atrho: np.ndarray, pairs: List[Tuple[int, int]], M: int) -> np.ndarray:
    R = np.eye(M)
    for (a, b), v in zip(pairs, np.tanh(atrho)):
        R[a, b] = R[b, a] = v
    return R


def _cholesky_derivatives(
    R: np.ndarray, pairs: List[Tuple[int, int]]
) -> Tuple[np.ndarray, np.ndarray]:
    """``C`` and ``dC / d rho`` for each pair."""
    C = np.linalg.cholesky(R)
    inv = np.linalg.inv(C)
    out = np.empty((len(pairs), *C.shape))
    for s, (a, b) in enumerate(pairs):
        dR = np.zeros_like(R)
        dR[a, b] = dR[b, a] = 1.0
        mid = np.tril(inv @ dR @ inv.T)
        mid[np.diag_indices_from(mid)] *= 0.5
        out[s] = C @ mid
    return C, out


def _mills(a: np.ndarray, log_cdf: np.ndarray) -> np.ndarray:
    """``phi(a) / Phi(a)``, accurate in the lower tail."""
    return np.asarray(np.exp(-0.5 * a * a - _LOG_ROOT_2PI - log_cdf))


def _recursion(
    limits: np.ndarray, q: np.ndarray, C: np.ndarray, points: np.ndarray
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """``a_k``, ``log Phi(a_k)`` and ``z_k``, each ``(n, R)``, the first
    ``a`` and its log ``(n, 1)``."""
    M = limits.shape[1]
    a: List[np.ndarray] = []
    logs: List[np.ndarray] = []
    z: List[np.ndarray] = []
    for k in range(M):
        # the first one does not depend on the points
        num = limits[:, [k]]
        for j in range(k):
            num = num - (q[:, [k]] * q[:, [j]] * C[k, j]) * z[j]
        a.append(num / C[k, k])
        logs.append(special.log_ndtr(a[k]))
        if k < M - 1:
            u = np.clip(points[:, k, :] * np.exp(logs[k]), 1e-300, 1.0 - 1e-16)
            z.append(special.ndtri(u))
    return a, logs, z


def joint_probability(
    limits: np.ndarray,
    q: np.ndarray,
    R: np.ndarray,
    points: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """``P(w < limits)`` by observation."""
    C = np.linalg.cholesky(R)
    _, logs, _ = _recursion(limits, q, C, points)
    return np.asarray(np.exp(sum(logs[1:], logs[0])) @ weights)


def mvp_scores(
    theta: np.ndarray, problem: MvpProblem, scores: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Log-likelihood and scores per observation in ``(b_1, ..., atanh rho)``."""
    X, q, points, weights, pairs = problem
    n, M = q.shape
    cut = problem.sizes
    K = int(cut[-1])
    R = correlation(theta[K:], pairs, M)
    try:
        C, dC = _cholesky_derivatives(R, pairs)
    except np.linalg.LinAlgError:
        bad = np.full(n, -np.inf)
        return bad, np.full((n, K + len(pairs)), np.nan) if scores else None
    xb = np.column_stack([X[m] @ theta[cut[m] : cut[m + 1]] for m in range(M)])
    a, logs, z = _recursion(q * xb, q, C, points)
    log_p = sum(logs[1:], logs[0])
    top = log_p.max(axis=1, keepdims=True)
    part = np.exp(log_p - top) * weights
    total = part.sum(axis=1, keepdims=True)
    ll = np.asarray(top[:, 0] + np.log(total[:, 0]))
    if not scores:
        return ll, None
    weight = part / total
    ratio = [_mills(a[k], logs[k]) for k in range(M)]
    # d z_k / d a_k = u_k phi(a_k) / phi(z_k)
    slope = [
        points[:, k, :] * np.exp(0.5 * (z[k] ** 2 - a[k] ** 2)) for k in range(M - 1)
    ]

    def along(first: int, dnum: List[Optional[np.ndarray]]) -> np.ndarray:
        """Score along a direction that moves the numerators by ``dnum``."""
        dz: List[Optional[np.ndarray]] = [None] * M
        out = np.zeros(n)
        for k in range(first, M):
            move = dnum[k]
            for j in range(first, k):
                if dz[j] is not None:
                    back = -(q[:, [k]] * q[:, [j]] * C[k, j]) * dz[j]
                    move = back if move is None else move + back
            if move is None:
                continue
            da = move / C[k, k]
            out += (weight * ratio[k] * da).sum(axis=1)
            if k < M - 1:
                dz[k] = slope[k] * da
        return out

    S = np.empty((n, K + len(pairs)))
    for m in range(M):
        dnum: List[Optional[np.ndarray]] = [None] * M
        dnum[m] = q[:, [m]]
        S[:, cut[m] : cut[m + 1]] = along(m, dnum)[:, None] * X[m]
    for s in range(len(pairs)):
        dnum = [None] * M
        for k in range(1, M):
            if not np.any(dC[s, k]):
                continue
            # a_k C_kk = l_k - sum c_kj z_j, so dC_kk contributes -a_k dC_kk
            move = -a[k] * dC[s, k, k]
            for j in range(k):
                if dC[s, k, j] != 0.0:
                    move = move - (q[:, [k]] * q[:, [j]] * dC[s, k, j]) * z[j]
            dnum[k] = move
        S[:, K + s] = along(1, dnum) / np.cosh(theta[K + s]) ** 2
    return ll, S
