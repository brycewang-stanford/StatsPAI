"""Posterior kernel of the Bayesian GARCH model (``sp.bayes_garch``).

    y_t = x_t' b + e_t,   e_t = sqrt(h_t) z_t
    h_t = omega + sum_i alpha_i e_{t-i}^2 + sum_j beta_j h_{t-j}

The recursion starts from ``e_s^2 = h_s = mean(e^2)`` before the sample, as
:func:`statspai.garch` does with ``presample='stata'``, or from zero (R
``bayesGARCH``); ``skip`` leaves the first observations out of the
likelihood.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import special

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..mcmc._ts_common import MarginalModel

_K: Dict[str, Any] = {}


def _garch_path_py(
    e2: np.ndarray,
    omega: float,
    alpha: np.ndarray,
    beta: np.ndarray,
    h: np.ndarray,
    zero: bool,
) -> None:
    """Fill ``h`` with the conditional variances (squared scales); before
    the sample ``e^2`` and ``h`` are their sample mean, or zero."""
    T = e2.shape[0]
    m = 0.0
    if not zero:
        for t in range(T):
            m += e2[t]
        m /= T
    for t in range(T):
        v = omega
        for i in range(alpha.shape[0]):
            v += alpha[i] * (e2[t - 1 - i] if t - 1 - i >= 0 else m)
        for j in range(beta.shape[0]):
            v += beta[j] * (h[t - 1 - j] if t - 1 - j >= 0 else m)
        h[t] = v


def garch_path() -> Any:
    """The compiled recursion."""
    if not _K:
        from numba import njit  # type: ignore[import-untyped]

        _K["path"] = njit(cache=True)(_garch_path_py)
    return _K["path"]


class GarchModel(MarginalModel):
    """Kernel over ``(b, variance parameters, log(nu - lower))``.

    With the stationarity restriction the variance parameters are the log of
    the unconditional variance ``omega / (1 - P)`` and the log ratios of
    each coefficient to ``1 - P``, where ``P`` is the persistence: in these
    the posterior is close to normal, while ``omega`` and ``P`` themselves
    lie on a curved ridge. Without it they are plain logs.

    ``weights`` ties the ARCH coefficients to one parameter,
    ``alpha_i = arch * weights[i]``.
    """

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        xnames: Sequence[str],
        p: int,
        q: int,
        *,
        dist: str,
        skip: int,
        stationary: bool,
        zero: bool = False,
        weights: Optional[np.ndarray],
        mean_prior: Tuple[float, float],
        omega_prior: Optional[Tuple[float, float]],
        arch_prior: Optional[Tuple[float, float]],
        nu_prior: float,
        bounds: Dict[str, Tuple[float, float]],
    ) -> None:
        self.y, self.X = y, X
        self.p, self.q, self.k = p, q, X.shape[1]
        self.dist, self.skip, self.stationary = dist, skip, stationary
        self.zero = zero
        self.weights = weights
        self.mean_prior, self.nu_prior = mean_prior, nu_prior
        self.omega_prior, self.arch_prior = omega_prior, arch_prior
        self.n_arch = q if weights is None else 1
        arch = [f"alpha[{i + 1}]" for i in range(q)] if weights is None else ["arch"]
        if q == 0:
            self.n_arch, arch = 0, []
        self.names: List[str] = (
            list(xnames) + ["omega"] + arch + [f"beta[{j + 1}]" for j in range(p)]
        )
        self.nu_lower = 2.0 if dist == "t" else 0.0
        if dist != "normal":
            self.names.append("nu")
        self.at = self.k  # position of omega
        self.n_var = self.n_arch + p
        # persistence = load @ (arch parameters, beta)
        self.load = np.ones(self.n_var)
        if weights is not None and self.n_arch:
            self.load[0] = float(weights.sum())
        lo = np.full(len(self.names), -np.inf)
        hi = np.full(len(self.names), np.inf)
        lo[self.at :] = 0.0
        if dist != "normal":
            lo[-1] = self.nu_lower
        for key, (a, b) in bounds.items():
            at = self.names.index(key)
            lo[at], hi[at] = max(lo[at], a), min(hi[at], b)
        self.lo, self.hi, self.bounds = lo, hi, dict(bounds)
        sd = float(np.std(y)) or 1.0
        sx = np.std(X, axis=0) if self.k else np.empty(0)
        size = np.sqrt(np.mean(X**2, axis=0)) if self.k else np.empty(0)
        self.unit = sd / np.where(sx > 1e-8 * size, sx, size) if self.k else sx
        # the share of the prior mass kept by the stationarity condition is
        # known only for the uniform prior on the simplex
        self.proper = bool(
            omega_prior is not None
            and not bounds
            and (
                (arch_prior is None and stationary and weights is None)
                or (arch_prior is not None and not stationary)
            )
        )
        garch_path()

    # -- transforms --------------------------------------------------------
    def to_u(self, draws: np.ndarray) -> np.ndarray:
        u = np.array(np.atleast_2d(draws), dtype=float)
        u[:, : self.k] /= self.unit
        low = np.zeros(u.shape[1] - self.k)
        if self.dist != "normal":
            low[-1] = self.nu_lower
        rest = 1.0 - u[:, self.at + 1 : self.at + 1 + self.n_var] @ self.load
        u[:, self.k :] = np.log(u[:, self.k :] - low)
        if self.stationary:
            u[:, self.at : self.at + 1 + self.n_var] -= np.log(rest)[:, None]
        return u

    def from_u(self, u: np.ndarray) -> np.ndarray:
        d = np.array(np.atleast_2d(u), dtype=float)
        d[:, : self.k] *= self.unit
        d[:, self.k :] = np.exp(d[:, self.k :])
        if self.stationary:
            v = slice(self.at, self.at + 1 + self.n_var)
            rest = 1.0 + d[:, self.at + 1 : self.at + 1 + self.n_var] @ self.load
            d[:, v] /= rest[:, None]
        if self.dist != "normal":
            d[:, -1] += self.nu_lower
        return d

    # -- densities ---------------------------------------------------------
    def split(
        self, th: np.ndarray
    ) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
        """``(b, omega, alpha, beta, nu)`` of one parameter vector."""
        a = self.at + 1
        alpha = th[a : a + self.n_arch]
        if self.weights is not None and self.n_arch:
            alpha = alpha[0] * self.weights
        beta = th[a + self.n_arch : a + self.n_arch + self.p]
        nu = float(th[-1]) if self.dist != "normal" else np.inf
        return (
            th[: self.k],
            float(th[self.at]),
            np.ascontiguousarray(alpha, dtype=float),
            np.ascontiguousarray(beta, dtype=float),
            nu,
        )

    def path(self, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Residuals and conditional variances (squared scales for
        ``dist='t_scale'``)."""
        b, omega, alpha, beta, _ = self.split(th)
        e = self.y - self.X @ b if self.k else self.y
        h = np.empty(e.size)
        garch_path()(np.ascontiguousarray(e * e), omega, alpha, beta, h, self.zero)
        return e, h

    def log_likelihood(self, th: np.ndarray) -> float:
        """Log-likelihood of the observations after the first ``skip``."""
        nu = self.split(th)[4]
        e, h = self.path(th)
        e, h = e[self.skip :], h[self.skip :]
        n = e.size
        s = float(np.log(h).sum())
        if self.dist == "normal":
            return float(-0.5 * (n * np.log(2.0 * np.pi) + s + (e * e / h).sum()))
        m = nu - 2.0 if self.dist == "t" else nu
        const = (
            special.gammaln(0.5 * (nu + 1.0))
            - special.gammaln(0.5 * nu)
            - 0.5 * np.log(np.pi * m)
        )
        tail = float(np.log1p(e * e / (h * m)).sum())
        return float(n * const - 0.5 * s - 0.5 * (nu + 1.0) * tail)

    def log_prior(self, th: np.ndarray) -> float:
        """Log prior density of the parameters as reported."""
        if np.any(th < self.lo) or np.any(th > self.hi) or np.any(th[self.at :] <= 0):
            return -float("inf")
        a = self.at + 1
        own = th[a : a + self.n_var]
        if self.stationary and float(own @ self.load) >= 1.0:
            return -float("inf")
        m, v = self.mean_prior
        val = float(
            -0.5 * ((th[: self.k] - m) ** 2 / v + np.log(2.0 * np.pi * v)).sum()
        )
        if self.omega_prior is not None:
            val += _half_normal(th[self.at : a], self.omega_prior)
        if self.arch_prior is not None:
            val += _half_normal(own, self.arch_prior)
        elif self.stationary:
            val += float(special.gammaln(self.n_var + 1.0))
        if self.dist != "normal":
            val += float(
                np.log(self.nu_prior) - self.nu_prior * (th[-1] - self.nu_lower)
            )
        return val

    def log_posterior(self, th: np.ndarray) -> float:
        """Log prior plus log-likelihood on the reported scale."""
        pr = self.log_prior(th)
        if not np.isfinite(pr):
            return -float("inf")
        with np.errstate(all="ignore"):
            val = pr + self.log_likelihood(th)
        return float(val) if np.isfinite(val) else -np.inf

    def log_kernel(self, u: np.ndarray) -> float:
        u = np.asarray(u, dtype=float)
        if np.any(np.abs(u[self.k :]) > 300.0):
            return -float("inf")
        th = self.from_u(u[None, :])[0]
        jac = float(np.log(th[self.at : self.at + 1 + self.n_var]).sum())
        if self.stationary:
            rest = 1.0 - float(th[self.at + 1 : self.at + 1 + self.n_var] @ self.load)
            if rest <= 0.0:
                return -float("inf")
            jac += np.log(rest)
        if self.dist != "normal":
            jac += float(u[-1])
        jac += float(np.log(self.unit).sum())
        return self.log_posterior(th) + jac

    def start(self) -> np.ndarray:
        b = _lstsq(self.X, self.y, rcond=None)[0] if self.k else np.empty(0)
        e = self.y - self.X @ b if self.k else self.y
        v = float(np.mean(e * e))
        arch = 0.1 if self.p else 0.3
        share = arch + (0.8 if self.p else 0.0) if self.q else 0.8
        parts = [b, [max(v * (1.0 - share), 1e-3 * v)]]
        if self.n_arch:
            parts.append(np.full(self.n_arch, arch / self.n_arch))
        if self.p:
            parts.append(np.full(self.p, 0.8 / self.p))
        if self.dist != "normal":
            parts.append([8.0 if self.dist == "t" else 5.0])
        th = np.concatenate([np.asarray(q, dtype=float) for q in parts])
        inside = np.isfinite(self.lo) & np.isfinite(self.hi)
        out = (th <= self.lo) | (th >= self.hi)
        mid = 0.5 * (self.lo + np.where(inside, self.hi, 0.0))
        th = np.where(out & inside, mid, th)
        return np.asarray(self.to_u(th[None, :])[0])


def _half_normal(x: np.ndarray, prior: Tuple[float, float]) -> float:
    """Log density of independent ``N(m, v)`` truncated to ``x > 0``."""
    m, v = prior
    sd = np.sqrt(v)
    return float(
        (stats.norm.logpdf(x, m, sd) - stats.norm.logsf(0.0, loc=m, scale=sd)).sum()
    )


__all__ = ["GarchModel", "garch_path"]
