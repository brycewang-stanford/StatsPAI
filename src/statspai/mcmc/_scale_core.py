"""
Sampler of the scale-usage model for rating data ([@rossi2001overcoming]),
used by ``sp.bayes_scale_usage``.

``y_i = mu + tau_i 1 + sigma_i z_i``, ``z_i ~ N(0, Sigma)``, and rating
``x_ij = d`` when ``c_{d-1} < y_ij <= c_d`` with the interior cut points
``c_d = a + b d + e d^2``. ``(tau_i, ln sigma_i) ~ N((0, l22), Lambda)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import linalg, special

from ._core import rinvwishart, rmvnorm_prec, rtruncnorm


def cutpoints(k: int, e: float) -> Optional[np.ndarray]:
    """``c_0 = -inf, c_1, ..., c_{k-1}, c_k = inf``. ``a`` and ``b`` are set
    by holding the sum and the sum of squares of the interior cut points at
    their values for ``c_d = d + 0.5``; ``None`` when ``e`` is so large that
    they are not increasing."""
    d = np.arange(1.0, k)
    if k > 3 or e == 0.0:
        c1, c2 = d - d.mean(), d**2 - (d**2).mean()
        v11, v12, v22 = c1 @ c1, c1 @ c2, c2 @ c2
        disc = (e * v12) ** 2 - v11 * (e * e * v22 - v11)
        if disc <= 0.0:
            return None
        b = (-e * v12 + np.sqrt(disc)) / v11
        a = d.mean() + 0.5 - b * d.mean() - e * (d**2).mean()
        c = a + b * d + e * d * d
    else:
        return None
    if np.any(np.diff(c) <= 1e-8):
        return None
    return np.asarray(np.r_[-np.inf, c, np.inf])


def curvature_range(k: int, limit: float) -> Tuple[float, float]:
    """The part of ``(-limit, limit)`` where the cut points increase."""
    if k <= 3:
        return 0.0, 0.0
    ends = []
    for sign in (-1.0, 1.0):
        if cutpoints(k, sign * limit) is not None:
            ends.append(sign * limit)
            continue
        lo, hi = 0.0, limit
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cutpoints(k, sign * mid) is not None else (lo, mid)
        ends.append(sign * lo)
    return ends[0], ends[1]


@dataclass
class ScalePrior:
    """``mu ~ N(mu0, A^-1)``, ``Sigma ~ IW(nu, V)``,
    ``Lambda ~ IW(l_nu, l_V)``, ``e`` uniform on ``e_range``."""

    mu0: np.ndarray
    A: np.ndarray
    nu: float
    V: np.ndarray
    l_nu: float
    l_V: np.ndarray
    e_range: Tuple[float, float]


@dataclass
class ScaleSampler:
    """State and transition of the scale-usage model."""

    x: np.ndarray  #: ratings 1..k, n x p
    k: int
    prior: ScalePrior
    y: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Sigma: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ls: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Lam: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    e: float = 0.0
    steps: Dict[str, float] = field(
        default_factory=lambda: {"ls": 0.5, "lam": 0.15, "e": 0.01, "scale": 0.05}
    )

    KEYS = ("y", "mu", "Sigma", "tau", "ls", "Lam")

    def start(self) -> None:
        x = self.x.astype(float)
        n, p = x.shape
        self.y = x.copy()
        row = x.mean(axis=1)
        self.mu = x.mean(axis=0)
        self.tau = 0.5 * (row - row.mean())
        self.ls = np.zeros(n)
        resid = x - self.mu - self.tau[:, None]
        self.Sigma = (self.prior.V + resid.T @ resid) / (self.prior.nu + n)
        self.Lam = np.diag([max(self.tau.var(), 0.25), 0.25])
        self.e = 0.0
        self.cut = cutpoints(self.k, 0.0)

    def get_state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {key: getattr(self, key).copy() for key in self.KEYS}
        out["e"], out["steps"] = self.e, dict(self.steps)
        return out

    def set_state(self, st: Dict[str, Any]) -> None:
        for key in self.KEYS:
            setattr(self, key, np.array(st[key], dtype=float))
        self.e, self.steps = float(st["e"]), dict(st["steps"])
        self.cut = cutpoints(self.k, self.e)

    # ------------------------------------------------------------------
    def _tune(self, key: str, prob: float, target: float, t: Optional[int]) -> None:
        if t is not None:
            rate = min(0.5, 4.0 / np.sqrt(t + 1.0))
            self.steps[key] *= float(np.exp(rate * (prob - target)))

    def sweep(self, rng: np.random.Generator, adapt: Optional[int] = None) -> None:
        n, p = self.x.shape
        assert self.cut is not None
        Q = linalg.inv(self.Sigma)
        Q = 0.5 * (Q + Q.T)
        sig = np.exp(self.ls)
        # latent ratings, one item at a time
        lo, hi = self.cut[self.x - 1], self.cut[self.x]
        z = (self.y - self.mu - self.tau[:, None]) / sig[:, None]
        for j in range(p):
            cond = z[:, j] - (z @ Q[:, j]) / Q[j, j]
            shift = self.mu[j] + self.tau
            self.y[:, j] = rtruncnorm(
                rng,
                shift + sig * cond,
                sig / np.sqrt(Q[j, j]),
                lo[:, j],
                hi[:, j],
            )
            z[:, j] = (self.y[:, j] - shift) / sig
        self._curvature(rng, Q, adapt)
        self._respondents(rng, Q, adapt)
        # item means
        w = np.exp(-2.0 * self.ls)
        dev = self.y - self.tau[:, None]
        self.mu, _ = rmvnorm_prec(
            rng,
            self.prior.A @ self.prior.mu0 + Q @ (dev.T @ w),
            self.prior.A + w.sum() * Q,
        )
        z = (dev - self.mu) / np.exp(self.ls)[:, None]
        self.Sigma = rinvwishart(rng, self.prior.nu + n, self.prior.V + z.T @ z)
        self._translate(rng)
        self._stretch(rng, adapt)
        for _ in range(3):
            self._spread(rng, adapt)

    def _curvature(
        self, rng: np.random.Generator, Q: np.ndarray, adapt: Optional[int]
    ) -> None:
        """Random walk on ``e``; the latent ratings move with their
        intervals (linearly inside, by a shift in the end categories)."""
        lo, hi = self.prior.e_range
        if hi <= lo:
            return
        new = self.e + self.steps["e"] * rng.standard_normal()
        prob = 0.0
        if lo < new < hi:
            cut = cutpoints(self.k, new)
            assert cut is not None and self.cut is not None
            old = self.cut
            x = self.x
            inner = (x > 1) & (x < self.k)
            width = np.ones(self.k + 1)
            width[2 : self.k] = np.diff(cut[1 : self.k]) / np.diff(old[1 : self.k])
            y = np.where(
                x == 1,
                self.y + (cut[1] - old[1]),
                self.y + (cut[self.k - 1] - old[self.k - 1]),
            )
            y[inner] = cut[x[inner] - 1] + width[x[inner]] * (
                self.y[inner] - old[x[inner] - 1]
            )
            s = np.exp(-self.ls)[:, None]
            base = self.mu + self.tau[:, None]
            z1, z0 = (y - base) * s, (self.y - base) * s
            lr = -0.5 * float(np.sum((z1 @ Q) * z1) - np.sum((z0 @ Q) * z0))
            lr += float(np.log(width[x[inner]]).sum())
            prob = float(np.exp(min(lr, 0.0)))
            if rng.random() < prob:
                self.y, self.cut, self.e = y, cut, float(new)
        self._tune("e", prob, 0.4, adapt)

    def _respondents(
        self, rng: np.random.Generator, Q: np.ndarray, adapt: Optional[int]
    ) -> None:
        """``ln sigma_i`` by Metropolis with ``tau_i`` integrated out, then
        ``tau_i`` from its normal conditional."""
        n, p = self.x.shape
        L = self.Lam
        l22 = L[1, 1]
        dev = self.y - self.mu
        q1 = Q.sum(axis=1)
        sQs, sQy = float(q1.sum()), dev @ q1
        yQy = np.sum((dev @ Q) * dev, axis=1)
        slope, cvar = L[0, 1] / l22, L[0, 0] - L[0, 1] ** 2 / l22

        def parts(ls: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            w = np.exp(-2.0 * ls)
            m = slope * (ls - l22)
            prec = w * sQs + 1.0 / cvar
            rhs = w * sQy + m / cvar
            val = (
                -p * ls
                - 0.5 * w * yQy
                - 0.5 * m**2 / cvar
                + 0.5 * rhs**2 / prec
                - 0.5 * np.log(prec)
                - 0.5 * (ls - l22) ** 2 / l22
            )
            return val, rhs, prec

        val, rhs, prec = parts(self.ls)
        rate = 0.0
        for _ in range(3):
            new = self.ls + self.steps["ls"] * rng.standard_normal(n)
            v1, r1, p1 = parts(new)
            prob = np.exp(np.minimum(v1 - val, 0.0))
            take = rng.random(n) < prob
            self.ls = np.where(take, new, self.ls)
            val, rhs, prec = (
                np.where(take, v1, val),
                np.where(take, r1, rhs),
                np.where(take, p1, prec),
            )
            rate += float(prob.mean()) / 3.0
        self._tune("ls", rate, 0.44, adapt)
        self.tau = rhs / prec + rng.standard_normal(n) / np.sqrt(prec)

    def _translate(self, rng: np.random.Generator) -> None:
        """Move a constant between ``mu`` and every ``tau_i`` (exact
        conditional draw)."""
        L = self.Lam
        slope = L[0, 1] / L[1, 1]
        cvar = L[0, 0] - L[0, 1] * slope
        one = self.prior.A.sum(axis=1)
        prec = float(one.sum()) + len(self.tau) / cvar
        rhs = float(one @ (self.prior.mu0 - self.mu))
        rhs += float((self.tau - slope * (self.ls - L[1, 1])).sum()) / cvar
        delta = rhs / prec + rng.standard_normal() / np.sqrt(prec)
        self.mu = self.mu + delta
        self.tau = self.tau - delta

    def _stretch(self, rng: np.random.Generator, adapt: Optional[int]) -> None:
        """Move a common factor between ``Sigma`` and every ``sigma_i``."""
        p = len(self.mu)
        t = self.steps["scale"] * rng.standard_normal()
        # ln sigma_i + t, Sigma * exp(-2 t): the likelihood is unchanged
        L = self.Lam
        slope = L[0, 1] / L[0, 0]
        cvar = L[1, 1] - L[0, 1] * slope
        r = self.ls - L[1, 1] - slope * self.tau
        lr = -0.5 * float(((r + t) ** 2 - r**2).sum()) / cvar
        trace = float(np.sum(self.prior.V * linalg.inv(self.Sigma)))
        lr += t * self.prior.nu * p - 0.5 * trace * (np.exp(2.0 * t) - 1.0)
        prob = float(np.exp(min(lr, 0.0)))
        if rng.random() < prob:
            self.ls = self.ls + t
            self.Sigma = self.Sigma * np.exp(-2.0 * t)
        self._tune("scale", prob, 0.44, adapt)

    def _log_lam(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        """Log density of ``Lambda`` in its log-Cholesky coordinates."""
        C = np.array([[np.exp(theta[0]), 0.0], [theta[1], np.exp(theta[2])]])
        L = C @ C.T
        n = len(self.tau)
        u0 = self.tau / C[0, 0]
        u1 = (self.ls - L[1, 1] - C[1, 0] * u0) / C[1, 1]
        logdet = 2.0 * (theta[0] + theta[2])
        inv = linalg.inv(L)
        val = -0.5 * float(u0 @ u0 + u1 @ u1) - 0.5 * n * logdet
        val -= 0.5 * (self.prior.l_nu + 3.0) * logdet
        val -= 0.5 * float(np.sum(self.prior.l_V * inv))
        # Jacobian of L = C C' in (log c11, c21, log c22)
        return val + 3.0 * theta[0] + 2.0 * theta[2], L

    def _spread(self, rng: np.random.Generator, adapt: Optional[int]) -> None:
        C = linalg.cholesky(self.Lam, lower=True)
        old = np.array([np.log(C[0, 0]), C[1, 0], np.log(C[1, 1])])
        step = self.steps["lam"] * rng.standard_normal(3)
        step[1] *= np.sqrt(self.Lam[1, 1])
        f0, _ = self._log_lam(old)
        # the scale of the second step depends on the state: correct for it
        new = old + step
        f1, L = self._log_lam(new)
        s0, s1 = np.sqrt(self.Lam[1, 1]), np.sqrt(L[1, 1])
        z0, z1 = step[1] / s0, step[1] / s1
        lr = f1 - f0 + np.log(s0 / s1)
        lr += 0.5 * (z0**2 - z1**2) / self.steps["lam"] ** 2
        prob = float(np.exp(min(lr, 0.0))) if np.isfinite(lr) else 0.0
        if rng.random() < prob:
            self.Lam = L
        self._tune("lam", prob, 0.3, adapt)


def category_probabilities(
    cut: np.ndarray, mean: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    """Probability of every rating for a normal latent rating."""
    z = (cut - np.asarray(mean)[..., None]) / np.asarray(sd)[..., None]
    return np.asarray(np.diff(special.ndtr(z), axis=-1))


__all__ = [
    "ScalePrior",
    "ScaleSampler",
    "category_probabilities",
    "curvature_range",
    "cutpoints",
]
