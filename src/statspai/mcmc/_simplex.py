"""Gibbs sampler of regression weights on the simplex."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from ._core import rinvgamma


def _truncated_py(rng: Any, m: float, s: float, a: float, b: float) -> float:
    """``N(m, s^2)`` restricted to ``(a, b)`` by rejection."""
    lo, hi = (a - m) / s, (b - m) / s
    if lo > hi:
        return a
    flip = hi < 0.0
    if flip:
        lo, hi = -hi, -lo
    if lo <= 0.0:
        if hi - lo > 2.5:  # enough mass inside for plain normal draws
            while True:
                z = rng.standard_normal()
                if lo <= z <= hi:
                    break
        else:
            while True:
                z = lo + (hi - lo) * rng.random()
                if rng.random() < np.exp(-0.5 * z * z):
                    break
    elif lo * (hi - lo) < 2.0:
        while True:
            z = lo + (hi - lo) * rng.random()
            if rng.random() < np.exp(0.5 * (lo * lo - z * z)):
                break
    else:  # exponential envelope of the tail
        while True:
            z = lo + rng.standard_exponential() / lo
            if z <= hi and rng.random() < np.exp(-0.5 * (z - lo) ** 2):
                break
    if flip:
        z = -z
    return float(min(max(m + s * z, a), b))


def _pairs_py(
    rng: Any, w: np.ndarray, H: np.ndarray, c: np.ndarray, s2: float, sweeps: int
) -> None:
    """Move mass between random pairs of weights, each time from the exact
    conditional of ``exp(-(w'Hw - 2 c'w) / (2 s2))``."""
    k = w.size
    g = H @ w - c
    for _ in range(sweeps * k):
        i = int(rng.random() * k)
        j = int(rng.random() * (k - 1))
        if j >= i:
            j += 1
        q = H[i, i] + H[j, j] - 2.0 * H[i, j]
        a, b = -w[i], w[j]
        if b - a <= 0.0:
            continue
        if q <= 1e-300 or (b - a) ** 2 * q < 1e-12 * s2:
            d = a + (b - a) * rng.random()
        else:
            d = truncated(rng, -(g[i] - g[j]) / q, np.sqrt(s2 / q), a, b)
        w[i] += d
        w[j] -= d
        for r in range(k):
            g[r] += d * (H[r, i] - H[r, j])
    total = 0.0
    for r in range(k):
        w[r] = max(w[r], 0.0)
        total += w[r]
    for r in range(k):
        w[r] /= total


truncated = _truncated_py
_KERNEL: Dict[str, Any] = {}


def _pairs(*args: Any) -> None:
    if not _KERNEL:
        from numba import njit

        global truncated
        truncated = njit(cache=True)(_truncated_py)
        _KERNEL["pairs"] = njit(_pairs_py)
    _KERNEL["pairs"](*args)


class SimplexRegression:
    """``y = a + X w + e``, ``e ~ N(0, s2)``, ``w`` on the simplex, with a
    ridge term. The joint prior of ``(a, w, s2)`` is proportional to
    ``s2^(-nu/2 - 1) exp(-(nu s0^2 + ridge |w|^2) / (2 s2))``."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        ridge: float,
        nu: float,
        s0: float,
        sweeps: int,
    ) -> None:
        self.ym, self.xm = float(y.mean()), X.mean(axis=0)
        self.y, self.X = y - self.ym, X - self.xm
        self.k = X.shape[1]
        self.H = self.X.T @ self.X + ridge * np.eye(self.k)
        self.c = self.X.T @ self.y
        self.ridge, self.sweeps = ridge, sweeps
        self.df = nu + len(y) - 1.0
        self.ss0 = nu * s0**2

    def start(self, rng: np.random.Generator, jitter: bool) -> Tuple[np.ndarray, float]:
        w = rng.dirichlet(np.ones(self.k)) if jitter else np.full(self.k, 1 / self.k)
        return w, self._variance(rng, w)

    def _variance(self, rng: np.random.Generator, w: np.ndarray) -> float:
        e = self.y - self.X @ w
        return rinvgamma(
            rng, 0.5 * self.df, 0.5 * (self.ss0 + float(e @ e) + self.ridge * (w @ w))
        )

    def step(
        self, rng: np.random.Generator, st: Tuple[np.ndarray, float]
    ) -> Tuple[np.ndarray, float]:
        w = st[0].copy()
        if self.k > 1:
            _pairs(rng, w, self.H, self.c, st[1], self.sweeps)
        return w, self._variance(rng, w)


__all__ = ["SimplexRegression"]
