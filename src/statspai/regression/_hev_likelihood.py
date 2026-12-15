"""Likelihood of the heteroskedastic extreme-value (HEV) choice model.

Alternative ``j`` has utility ``V_j + theta_j e_j`` with independent standard
Gumbel errors. With ``w`` the chosen alternative's error,

    P_c = int  lambda(w)  prod_{k != c} Lambda(z_k)  dw,
    z_k = (V_c - V_k + theta_c w) / theta_k,

``lambda`` and ``Lambda`` the Gumbel density and distribution function.
The integrand is analytic on a strip around the real line and decays at both
ends, so the trapezoid rule converges exponentially fast; a step of
``0.25 * min(1, theta_k / theta_c)`` leaves rounding error only. The rule
therefore depends on the chosen alternative, and its cost grows with the
ratio of the scales: below :data:`MIN_RATIO` the model is taken to be at the
boundary (an alternative without error) and has no likelihood here. The
Gauss-Laguerre rule (``u = exp(-w)``) is what R ``mlogit(heterosc=TRUE)``
uses.
"""

from __future__ import annotations

from typing import Callable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

__all__ = [
    "MIN_RATIO",
    "HevProblem",
    "hev_derivatives",
    "hev_probabilities",
    "quadrature_rule",
]

#: smallest over largest scale that the accurate rule covers
MIN_RATIO = 0.02


class HevProblem(NamedTuple):
    """``free`` lists the alternatives whose scale is estimated."""

    X: np.ndarray
    present: np.ndarray
    chosen: np.ndarray
    free: List[int]
    laguerre: Optional[int] = None


def quadrature_rule(
    V: np.ndarray,
    present: np.ndarray,
    scale: np.ndarray,
    c: int,
    laguerre: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Nodes ``w`` and weights, the Gumbel density included, for the
    probabilities of alternative ``c``."""
    if laguerre is not None:
        u, wt = np.polynomial.laguerre.laggauss(int(laguerre))
        return -np.log(u), wt
    above = float(
        (np.where(present, V, -np.inf).max(axis=1) - V[:, c]).max(initial=0.0)
    )
    # beyond `top` the integrand is below exp(-38) of its maximum even for
    # the case where c is least likely
    top = 38.0 + min(above / float(scale[c]), 600.0)
    step = 0.25 * min(1.0, float(scale.min() / scale[c]))
    w = np.arange(-4.5, top + step, step)
    return w, step * np.exp(-w - np.exp(-w))


def _chunks(nodes: int, cells: int) -> Iterator[slice]:
    """Slices of the nodes that keep an array of ``cells`` rows below 16 MB."""
    size = max(1, 2_000_000 // max(1, cells))
    return (slice(i, i + size) for i in range(0, nodes, size))


def _scales(theta: np.ndarray, K: int, J: int, free: List[int]) -> np.ndarray:
    scale = np.ones(J)
    scale[free] = theta[K:]
    return scale


def hev_derivatives(
    theta: np.ndarray, problem: HevProblem
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Log-likelihood, scores per case and Hessian in ``(b, free scales)``."""
    X, present, chosen, free, laguerre = problem
    n, J, K = X.shape
    P = K + len(free)
    scale = _scales(theta, K, J, free)
    outside = -np.inf, np.zeros((n, P)), np.full((P, P), np.nan)
    if np.any(scale <= 0):
        return outside
    if laguerre is None and scale.min() < MIN_RATIO * scale.max():
        return outside
    ll, S, H = 0.0, np.zeros((n, P)), np.zeros((P, P))
    for c in np.unique(chosen):
        mine = chosen == c
        part = HevProblem(X[mine], present[mine], chosen[mine], free, laguerre)
        one = _one_alternative(theta, part, scale, int(c))
        if one is None:
            return outside
        ll += one[0]
        S[mine] = one[1]
        H += one[2]
    return ll, S, H


def _one_alternative(
    theta: np.ndarray, problem: HevProblem, scale: np.ndarray, c: int
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """:func:`hev_derivatives` over the cases that chose ``c``."""
    X, present, chosen, free, laguerre = problem
    n, J, K = X.shape
    P = K + len(free)
    V = X @ theta[:K]
    rows = np.arange(n)
    other = present.copy()
    other[rows, chosen] = False
    w, wt = quadrature_rule(V, present, scale, c, laguerre)
    own = scale[chosen]
    # z_k = base + w * slope, and the same split for its derivatives
    base = (V[rows, chosen][:, None] - V) / scale
    slope = own[:, None] / scale
    D0 = np.zeros((n, J, P))
    D1 = np.zeros((n, J, P))
    D0[:, :, :K] = (X[rows, chosen][:, None, :] - X) / scale[None, :, None]
    for pos, j in enumerate(free):
        D0[:, j, K + pos] -= base[:, j] / scale[j]
        D1[:, j, K + pos] -= slope[:, j] / scale[j]
        mine = chosen == j
        D1[mine, :, K + pos] += 1.0 / scale[None, :]
    # integrals of f e_j w^r and of f e_j e_k w^r; everything else is algebra
    prob = np.zeros(n)
    m = np.zeros((3, n, J))
    mm = np.zeros((3, n, J, J))
    for part in _chunks(len(w), n * J):
        t = w[part]
        with np.errstate(over="ignore"):
            e = np.exp(-(base[:, :, None] + slope[:, :, None] * t))
        e = np.where(other[:, :, None], e, 0.0)  # inf * 0 would be nan
        f = wt[part] * np.exp(-e.sum(axis=1))
        # f is zero where a term overflowed
        e = np.where(f[:, None, :] > 0.0, e, 0.0)
        prob += f.sum(axis=1)
        for r in range(3):
            fe = f[:, None, :] * e
            m[r] += fe.sum(axis=2)
            mm[r] += fe @ np.swapaxes(e, 1, 2)
            f = f * t
    if np.any(prob <= 0) or not np.all(np.isfinite(prob)):
        return None
    m /= prob[:, None]
    mm /= prob[:, None, None]
    S = np.einsum("nj,njp->np", m[0], D0) + np.einsum("nj,njp->np", m[1], D1)
    mixed = np.einsum("njk,njp,nkq->pq", mm[1], D0, D1, optimize=True)
    H = np.einsum("njk,njp,nkq->pq", mm[0], D0, D0, optimize=True)
    H += mixed + mixed.T
    H += np.einsum("njk,njp,nkq->pq", mm[2], D1, D1, optimize=True) - S.T @ S
    cross = np.einsum("nj,njp,njq->pq", m[1], D0, D1, optimize=True)
    H -= np.einsum("nj,njp,njq->pq", m[0], D0, D0, optimize=True) + cross + cross.T
    H -= np.einsum("nj,njp,njq->pq", m[2], D1, D1, optimize=True)
    # second derivatives of z_k: with respect to (theta_k, anything)
    for pos, j in enumerate(free):
        a = K + pos
        row = np.zeros(P)
        row -= np.einsum("n,np->p", m[0][:, j], D0[:, j]) / scale[j]
        row -= np.einsum("n,np->p", m[1][:, j], D1[:, j]) / scale[j]
        H[a] += row
        H[:, a] += row
    return float(np.log(prob).sum()), S, 0.5 * (H + H.T)


def hev_probabilities(
    V: np.ndarray, present: np.ndarray, scale: np.ndarray, laguerre: Optional[int]
) -> np.ndarray:
    """Choice probabilities of every alternative; zero where unavailable."""
    n, J = V.shape
    out = np.zeros((n, J))
    for c in range(J):
        here = present[:, c]
        if not here.any():
            continue
        w, wt = quadrature_rule(V[here], present[here], scale, c, laguerre)
        other = present[here].copy()
        other[:, c] = False
        base = (V[here, c][:, None] - V[here]) / scale
        slope = (scale[c] / scale)[None, :, None]
        total = np.zeros(int(here.sum()))
        for part in _chunks(len(w), base.size):
            with np.errstate(over="ignore"):
                e = np.exp(-(base[:, :, None] + slope * w[part]))
            total += np.exp(-np.where(other[:, :, None], e, 0.0).sum(axis=1)) @ wt[part]
        out[here, c] = total
    return out


def bind(problem: HevProblem) -> Callable[..., Tuple[float, np.ndarray, np.ndarray]]:
    """``theta -> derivatives`` for the Newton maximiser."""

    def derivatives(theta: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        return hev_derivatives(theta, problem)

    return derivatives
