"""Numerical kernels of :func:`statspai.hmm`: scaled forward-backward
recursions (Baum et al., 1970; Rabiner, 1989), the Viterbi path and the EM
iterations.

The emission densities come in as logarithms; each period is scaled by its
largest density, so the recursions neither overflow nor underflow. A missing
observation has density one in every state.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from numba import njit

from ..core._linalg import lstsq as _lstsq


@njit(cache=True)
def forward(
    logb: np.ndarray, P: np.ndarray, delta: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """``(loglik, filtered, scale, b)``: filtered state probabilities, the
    one-step density of each period and the rescaled emission densities."""
    n, k = logb.shape
    alpha = np.zeros((n, k))
    scale = np.zeros(n)
    b = np.zeros((n, k))
    total = 0.0
    for t in range(n):
        top = logb[t, 0]
        for j in range(1, k):
            if logb[t, j] > top:
                top = logb[t, j]
        s = 0.0
        for j in range(k):
            b[t, j] = np.exp(logb[t, j] - top)
            prior = delta[j]
            if t > 0:
                prior = 0.0
                for i in range(k):
                    prior += alpha[t - 1, i] * P[i, j]
            alpha[t, j] = prior * b[t, j]
            s += alpha[t, j]
        if not s > 0.0 or not np.isfinite(top):
            return -np.inf, alpha, scale, b
        for j in range(k):
            alpha[t, j] /= s
        scale[t] = s
        total += np.log(s) + top
    return total, alpha, scale, b


@njit(cache=True)
def backward(
    alpha: np.ndarray, scale: np.ndarray, b: np.ndarray, P: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed state probabilities and the expected transition counts."""
    n, k = alpha.shape
    gamma = np.zeros((n, k))
    xi = np.zeros((k, k))
    beta = np.ones(k)
    gamma[n - 1] = alpha[n - 1]
    for t in range(n - 2, -1, -1):
        new = np.zeros(k)
        for i in range(k):
            for j in range(k):
                w = P[i, j] * b[t + 1, j] * beta[j] / scale[t + 1]
                new[i] += w
                xi[i, j] += alpha[t, i] * w
        beta = new
        s = 0.0
        for i in range(k):
            gamma[t, i] = alpha[t, i] * beta[i]
            s += gamma[t, i]
        for i in range(k):
            gamma[t, i] /= s
    return gamma, xi


@njit(cache=True)
def viterbi(
    logb: np.ndarray, logP: np.ndarray, logdelta: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Most probable state path and its joint log probability with the data."""
    n, k = logb.shape
    back = np.zeros((n, k), dtype=np.int64)
    v = logdelta + logb[0]
    for t in range(1, n):
        new = np.empty(k)
        for j in range(k):
            best, arg = -np.inf, 0
            for i in range(k):
                w = v[i] + logP[i, j]
                if w > best:
                    best, arg = w, i
            new[j] = best + logb[t, j]
            back[t, j] = arg
        v = new
    path = np.zeros(n, dtype=np.int64)
    path[n - 1] = np.argmax(v)
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, float(np.max(v))


def stationary(P: np.ndarray) -> np.ndarray:
    """Stationary distribution of a transition matrix."""
    k = P.shape[0]
    A = np.vstack([np.eye(k) - P.T, np.ones(k)])
    d = _lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0]
    d = np.maximum(d, 0.0)
    return np.asarray(d / d.sum())


class Emission(NamedTuple):
    """State-dependent distribution: ``kind`` is ``"gaussian"`` or
    ``"poisson"``, ``common`` ties the standard deviations."""

    kind: str
    common: bool = False

    def log_density(self, y: np.ndarray, par: np.ndarray) -> np.ndarray:
        """``(n, k)`` log densities; zero where ``y`` is missing."""
        x = y[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == "gaussian":
                mu, sd = par
                out = -0.5 * ((x - mu) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)
            else:
                from scipy.special import gammaln, xlogy

                out = xlogy(x, par[0]) - par[0] - gammaln(x + 1.0)
        return np.ascontiguousarray(np.where(np.isfinite(x), out, 0.0))

    def update(self, y: np.ndarray, gamma: np.ndarray, floor: float) -> np.ndarray:
        """Weighted maximum-likelihood estimates given the state weights."""
        ok = np.isfinite(y)
        g, x = gamma[ok], y[ok]
        size = np.maximum(g.sum(axis=0), 1e-300)
        mean = g.T @ x / size
        if self.kind == "poisson":
            return np.asarray(mean[None, :])
        ss = (g * (x[:, None] - mean) ** 2).sum(axis=0)
        var = np.full(mean.size, ss.sum() / x.size) if self.common else ss / size
        return np.vstack([mean, np.sqrt(np.maximum(var, floor**2))])


class EMState(NamedTuple):
    """Parameters and log likelihood at an EM iterate."""

    par: np.ndarray
    P: np.ndarray
    delta: np.ndarray
    loglik: float
    iterations: int
    converged: bool


def run_em(
    y: np.ndarray,
    emission: Emission,
    start: Tuple[np.ndarray, np.ndarray, np.ndarray],
    floor: float,
    tied: bool,
    tol: float,
    maxiter: int,
) -> Optional[EMState]:
    """EM iterations from ``(par, P, delta)``.

    With ``tied`` the initial distribution is the stationary one of ``P``; the
    M-step for ``P`` then ignores that dependence (a generalised EM step that
    is followed by a direct search), so the increase is not checked."""
    par, P, delta = start
    old = -np.inf
    for it in range(1, maxiter + 1):
        logb = emission.log_density(y, par)
        ll, alpha, scale, b = forward(logb, P, delta)
        if not np.isfinite(ll):
            return None
        if abs(ll - old) < tol * (1.0 + abs(ll)):
            return EMState(par, P, delta, ll, it, True)
        old = ll
        gamma, xi = backward(alpha, scale, b, P)
        P = xi / np.maximum(xi.sum(axis=1, keepdims=True), 1e-300)
        dead = P.sum(axis=1) < 0.5
        P[dead] = 1.0 / P.shape[0]
        delta = stationary(P) if tied else gamma[0]
        par = emission.update(y, gamma, floor)
    return EMState(par, P, delta, old, maxiter, False)


def starting_values(
    y: np.ndarray,
    emission: Emission,
    k: int,
    n_starts: int,
    floor: float,
    rng: np.random.Generator,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Starts: the sample cut at its quantiles, then random cuts and
    persistences."""
    x = np.sort(y[np.isfinite(y)])
    out = []
    for r in range(n_starts):
        if r == 0:
            cuts = np.linspace(0, 1, k + 1)[1:-1]
            stay = 0.8
        else:
            cuts = np.sort(rng.uniform(0.05, 0.95, size=k - 1))
            stay = rng.uniform(0.3, 0.97)
        edges = np.r_[0, np.maximum((cuts * x.size).astype(int), 1), x.size]
        parts = [x[a : max(b, a + 1)] for a, b in zip(edges[:-1], edges[1:])]
        mean = np.array([p.mean() for p in parts])
        if emission.kind == "gaussian":
            sd = np.array([max(p.std(), 0.2 * x.std(), floor) for p in parts])
            if r % 2:  # states that differ in spread more than in level
                mean = x.mean() + 0.3 * (mean - x.mean())
                sd = x.std() * rng.uniform(0.3, 1.8, size=k)
            if emission.common:
                sd = np.full(k, sd.mean())
            par = np.vstack([mean, sd])
        else:
            par = np.maximum(mean, 0.05 * max(x.mean(), 1e-8))[None, :]
        P = np.full((k, k), (1 - stay) / max(k - 1, 1))
        np.fill_diagonal(P, stay)
        out.append((par, P, np.full(k, 1.0 / k)))
    return out
