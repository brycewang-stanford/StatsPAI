"""Variable selection with a point mass at zero (Smith and Kohn 1996).

``beta_j = 0`` with probability ``1 - inclusion``; the included coefficients
share the g-prior ``N(0, g sigma^2 (Z_g'Z_g)^-1)``. Coefficients and variance
integrate out, so the indicators are drawn from their own posterior, one at a
time and with swaps that cross between correlated regressors.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import linalg

from ._core import rinvgamma


class PointMass:
    def __init__(
        self,
        ZtZ: np.ndarray,
        Zty: np.ndarray,
        yty: float,
        n: int,
        g: float,
        inclusion: float,
        a0: float,
        d0: float,
    ) -> None:
        self.ZtZ, self.Zty, self.yty = ZtZ, Zty, yty
        self.n, self.g, self.a0, self.d0 = n, g, a0, d0
        self.p = Zty.size
        self.logit = float(np.log(inclusion) - np.log1p(-inclusion))
        self.unit = np.sqrt(np.diag(ZtZ))
        self.cache: Dict[bytes, float] = {}

    def _chol(self, idx: np.ndarray) -> np.ndarray:
        """Cholesky factor of the correlation-scaled block; raises when the
        columns are collinear."""
        u = self.unit[idx]
        low = np.linalg.cholesky(self.ZtZ[np.ix_(idx, idx)] / np.outer(u, u))
        if low.diagonal().min() < 1e-6:
            raise np.linalg.LinAlgError
        return np.asarray(low)

    def rss(self, idx: np.ndarray) -> float:
        """``d0 + y'y - g / (1 + g) * explained``."""
        if idx.size == 0:
            return self.d0 + self.yty
        low = self._chol(idx)
        w = linalg.solve_triangular(low, self.Zty[idx] / self.unit[idx], lower=True)
        return float(self.d0 + self.yty - self.g / (1.0 + self.g) * (w @ w))

    def log_post(self, gam: np.ndarray) -> float:
        """Log posterior of the indicators up to a constant; models with
        collinear columns or no residual degree of freedom have none."""
        key = gam.tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        idx = np.flatnonzero(gam)
        val = -np.inf
        if idx.size < self.n - 1:
            try:
                val = (
                    self.logit * idx.size
                    - 0.5 * idx.size * np.log1p(self.g)
                    - 0.5 * (self.a0 + self.n - 1) * np.log(self.rss(idx))
                )
            except np.linalg.LinAlgError:
                pass
        if len(self.cache) > 200_000:
            self.cache.clear()
        self.cache[key] = float(val)
        return float(val)

    def sweep(
        self, rng: np.random.Generator, gam: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """One pass over the indicators and one swap; also returns the
        conditional inclusion probabilities, whose average estimates the
        inclusion probabilities with less noise than the indicators."""
        gam = gam.copy()
        prob = np.empty(self.p)
        cur = self.log_post(gam)
        for j in rng.permutation(self.p):
            flip = gam.copy()
            flip[j] = not flip[j]
            other = self.log_post(flip)
            move = 1.0 / (1.0 + np.exp(np.clip(cur - other, -700.0, 700.0)))
            prob[j] = 1.0 - move if gam[j] else move
            if rng.random() < move:
                gam, cur = flip, other
        on, off = np.flatnonzero(gam), np.flatnonzero(~gam)
        if on.size and off.size:
            flip = gam.copy()
            flip[rng.choice(on)] = False
            flip[rng.choice(off)] = True
            if np.log(rng.random()) < self.log_post(flip) - cur:
                gam = flip
        return gam, prob

    def coefficients(
        self, rng: np.random.Generator, gam: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """``sigma2 | gamma`` and ``beta | gamma, sigma2``."""
        idx = np.flatnonzero(gam)
        s2 = float(rinvgamma(rng, 0.5 * (self.a0 + self.n - 1), 0.5 * self.rss(idx)))
        beta = np.zeros(self.p)
        if idx.size:
            low = self._chol(idx)
            u = self.unit[idx]
            w = linalg.solve_triangular(low, self.Zty[idx] / u, lower=True)
            f = self.g / (1.0 + self.g)
            e = f * w + np.sqrt(s2 * f) * rng.standard_normal(idx.size)
            beta[idx] = linalg.solve_triangular(low.T, e, lower=False) / u
        return beta, s2
