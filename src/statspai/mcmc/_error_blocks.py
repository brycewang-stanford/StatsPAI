"""
Parameters of the error covariance of the Gaussian regressions.

Each block holds the parameters of one departure from independent,
equal-variance errors: a variance function, autoregressive or
moving-average errors, and the degrees of freedom of Student-t errors. A
block maps its reported parameters to an unconstrained vector, knows its
normalised prior there, and transforms residuals so that they are
independent with a common variance.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from scipy import linalg, special

from ..exceptions import MethodIncompatibility
from ._priors import Prior


class VarianceBlock:
    """``Var(e_i) = sigma2 * exp(z_i' gamma)`` or ``sigma2 (1 + z_i' a)^2``."""

    def __init__(self, Z: np.ndarray, znames: List[str], link: str, prior: Any) -> None:
        self.Z, self.link = Z, link
        self.dim = Z.shape[1]
        #: one prior per column
        self.priors: List[Prior] = (
            list(prior) if isinstance(prior, (list, tuple)) else [prior] * self.dim
        )
        tag = "lnsigma2" if link == "exp" else "scale"
        self.names = [f"{tag}:{z}" for z in znames]

    def log_g(self, theta: np.ndarray, Z: Optional[np.ndarray] = None) -> np.ndarray:
        """Log of the standard deviation multiplier of every row; one
        column per row of ``theta`` when that is a matrix."""
        idx = (self.Z if Z is None else Z) @ theta.T
        if self.link == "exp":
            return np.asarray(0.5 * idx)
        with np.errstate(divide="ignore"):
            return np.asarray(np.log(np.abs(1.0 + idx)))

    def to_u(self, theta: np.ndarray) -> np.ndarray:
        return theta

    def from_u(self, u: np.ndarray) -> np.ndarray:
        return u

    def log_jac(self, u: np.ndarray) -> float:
        return 0.0

    def log_prior(self, theta: np.ndarray) -> float:
        return float(sum(p.logpdf(v) for p, v in zip(self.priors, theta)))


# --------------------------------------------------------------------------
# AR and MA errors
# --------------------------------------------------------------------------


def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """Coefficients of a stationary AR(p) from its partial
    autocorrelations (Durbin-Levinson)."""
    phi: np.ndarray = np.zeros(0)
    for rk in r:
        phi = np.append(phi - rk * phi[::-1], rk)
    return phi


def ar_to_pacf(phi: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pacf_to_ar`; nan when the polynomial is not
    stationary."""
    phi = np.array(phi, dtype=float)
    out = np.empty(phi.size)
    for k in range(phi.size - 1, -1, -1):
        rk = phi[k]
        out[k] = rk
        if not abs(rk) < 1.0:
            return np.full(out.size, np.nan)
        phi = (phi[:k] + rk * phi[:k][::-1]) / (1.0 - rk * rk)
    return out


def _log_jac_pacf(r: np.ndarray) -> float:
    """``log |d phi / d r|``: the Levinson step from order m multiplies the
    volume by ``(1 - r)^ceil(m/2) (1 + r)^floor(m/2)``."""
    val = 0.0
    for m, rk in enumerate(r):
        val += (m + 1) // 2 * np.log1p(-rk) + m // 2 * np.log1p(rk)
    return float(val)


def log_stationary_volume(p: int) -> float:
    """Log volume of the stationarity region of an AR(p)."""
    val = 0.0
    for m in range(p):
        a, b = (m + 1) // 2, m // 2
        val += (a + b + 1) * np.log(2.0) + special.betaln(a + 1.0, b + 1.0)
    return float(val)


class ARMABlock:
    """AR(p) errors ``u_t = sum phi_j u_{t-j} + e_t`` or MA(q) errors
    ``u_t = e_t + sum theta_j e_{t-j}``, restricted to the stationary or
    invertible region. ``prior`` None is uniform over that region."""

    def __init__(
        self, order: int, kind: str, prior: Optional[Prior], start: str = "stationary"
    ) -> None:
        self.dim, self.kind, self.prior, self.start = order, kind, prior, start
        self.names = [f"{kind}{j}" for j in range(1, order + 1)]
        self._log_mass: Optional[float] = None

    @property
    def lost(self) -> int:
        """Rows conditioned on."""
        return self.dim if self.kind == "ar" and self.start == "conditional" else 0

    # u = atanh(partial autocorrelations); the MA polynomial 1 + theta(L) is
    # invertible when -theta is a stationary AR
    def _phi(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(theta if self.kind == "ar" else -theta)

    def to_u(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(theta)
        u = np.arctanh(np.array([ar_to_pacf(self._phi(t)) for t in th]))
        return np.asarray(u if np.ndim(theta) == 2 else u[0])

    def from_u(self, u: np.ndarray) -> np.ndarray:
        uu = np.tanh(np.atleast_2d(u))
        th = np.array([self._phi(pacf_to_ar(r)) for r in uu])
        return np.asarray(th if np.ndim(u) == 2 else th[0])

    def log_jac(self, u: np.ndarray) -> float:
        a = np.abs(u)
        # log(1 - tanh(u)^2), accurate for large |u|
        log_sech2 = 2.0 * (np.log(2.0) - a - np.log1p(np.exp(-2.0 * a)))
        r = np.clip(np.tanh(u), -1.0 + 1e-16, 1.0 - 1e-16)
        return _log_jac_pacf(r) + float(log_sech2.sum())

    def log_prior(self, theta: np.ndarray) -> float:
        if self.prior is None:
            return -log_stationary_volume(self.dim)
        return float(np.sum(self.prior.logpdf(theta))) - self.log_mass()

    def log_mass(self) -> float:
        """Log prior probability of the stationary region: Gauss-Legendre
        in the partial autocorrelations up to order three, a fixed-seed
        simulation of 2^17 draws beyond."""
        if self._log_mass is None:
            assert self.prior is not None
            if self.dim <= 3:
                m = {1: 200, 2: 80, 3: 40}[self.dim]
                x, w = np.polynomial.legendre.leggauss(m)
                axes = [a.ravel() for a in np.meshgrid(*[x] * self.dim, indexing="ij")]
                wts = np.prod(
                    [a.ravel() for a in np.meshgrid(*[w] * self.dim, indexing="ij")],
                    axis=0,
                )
                total = 0.0
                for r, wt in zip(np.column_stack(axes), wts):
                    th = self._phi(pacf_to_ar(r))
                    lp = float(np.sum(self.prior.logpdf(th))) + _log_jac_pacf(r)
                    total += float(wt * np.exp(lp))
                self._log_mass = float(np.log(total))
            else:
                rng = np.random.default_rng(20261214)
                sims = self.prior.rvs(rng, (2**17, self.dim))
                ok = [np.isfinite(ar_to_pacf(self._phi(s))[0]) for s in sims]
                self._log_mass = float(np.log(np.mean(ok)))
        return self._log_mass

    def whiten(self, theta: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, float]:
        """``L^{-1} M`` for the error correlation factor ``L L'`` (unit
        innovation variance), and ``log |L|``. Rows are in time order.
        With ``start='conditional'`` the first p rows are dropped and the
        determinant is one."""
        M2 = M[:, None] if M.ndim == 1 else M
        n, p = M2.shape[0], self.dim
        if self.kind == "ma":
            full = np.append(1.0, theta)
            band = np.zeros((p + 1, n))
            for j in range(p + 1):
                band[j, : n - j] = float(full[j:] @ full[: full.size - j])
            cb = linalg.cholesky_banded(band, lower=True, check_finite=False)
            out = linalg.solve_banded((p, 0), cb, M2, check_finite=False)
            logdet = float(np.log(cb[0]).sum())
        else:
            rest = M2[p:].copy()
            for j in range(p):
                rest -= theta[j] * M2[p - 1 - j : n - 1 - j]
            if self.start == "conditional":
                out, logdet = rest, 0.0
            elif p == 1:
                h = 1.0 - float(theta[0]) ** 2
                out = np.vstack([np.sqrt(h) * M2[:1], rest])
                logdet = -0.5 * float(np.log(h))
            else:
                chol = linalg.cholesky(linalg.toeplitz(ar_autocov(theta)), lower=True)
                top = linalg.solve_triangular(chol, M2[:p], lower=True)
                out = np.vstack([top, rest])
                logdet = float(np.log(np.diag(chol)).sum())
        return (out[:, 0] if M.ndim == 1 else out), logdet

    def simulate(
        self, rng: np.random.Generator, theta: np.ndarray, n: int
    ) -> np.ndarray:
        """A stationary path with unit innovation variance."""
        from scipy import signal

        p = self.dim
        e = rng.standard_normal(n + p)
        if self.kind == "ma":
            return np.asarray(signal.lfilter(np.append(1.0, theta), [1.0], e)[p:])
        chol = linalg.cholesky(linalg.toeplitz(ar_autocov(theta)), lower=True)
        past = chol @ e[:p]
        a = np.append(1.0, -theta)
        zi = signal.lfiltic([1.0], a, past[::-1])
        tail, _ = signal.lfilter([1.0], a, e[p:n], zi=zi)
        return np.asarray(np.concatenate([past, tail])[:n])


def ar_autocov(phi: np.ndarray) -> np.ndarray:
    """Autocovariances 0..p-1 of an AR(p) with unit innovation variance."""
    p = phi.size
    A = np.eye(p + 1)
    for i in range(p + 1):
        for j in range(1, p + 1):
            A[i, abs(i - j)] -= phi[j - 1]
    rhs = np.zeros(p + 1)
    rhs[0] = 1.0
    return np.asarray(np.linalg.solve(A, rhs)[:p])


class DofBlock:
    """Degrees of freedom of Student-t errors, sampled on the log scale."""

    dim = 1
    names = ["dof"]

    def __init__(self, prior: Prior) -> None:
        self.prior = prior.truncated(0.0, np.inf)

    def to_u(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(np.log(theta))

    def from_u(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(u))

    def log_jac(self, u: np.ndarray) -> float:
        return float(np.sum(u))

    def log_prior(self, theta: np.ndarray) -> float:
        return float(np.sum(self.prior.logpdf(theta)))


def check_order(value: Any, name: str) -> int:
    """A lag order given by the user."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
        raise MethodIncompatibility(
            f"sp.bayes_regress: {name} must be a non-negative integer; got {value!r}.",
            recovery_hint=f"Pass {name}=1 for first-order errors.",
        )
    return int(value)
