"""Posteriors of the Bayesian VECM (``sp.bayes_vecm``).

``dY = L beta alpha' + Z Gamma + U`` with ``L`` the lagged levels (and a
restricted constant or trend), ``Z`` the short-run regressors and the rows
of ``U`` ~ ``N(0, Sigma)``.

* :class:`LinearBeta`: ``beta`` normalised by fixed elements, the rest
  ``theta`` with a flat, normal or truncated prior; ``p(alpha, Gamma,
  Sigma) ~ |Sigma|^{-(K+1)/2}``. Everything but ``theta`` integrates out:
  ``p(theta | y) ~ p(theta) |b'W0b|^{l0} |b'W1b|^{-l1}``.
* :func:`kls_sweep`: a uniform (or informative) prior on the cointegrating
  space, ``beta`` semi-orthogonal, and the Gibbs sampler that moves between
  the parameterisations ``alpha beta'`` and ``A B'``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..mcmc._core import rinvwishart
from ..mcmc._ts_common import MarginalModel


def _sym(a: np.ndarray) -> np.ndarray:
    out: np.ndarray = 0.5 * (a + a.T)
    return out


def sqrt_sym(a: np.ndarray) -> np.ndarray:
    """Symmetric square root of a positive definite matrix."""
    vals, vecs = np.linalg.eigh(_sym(a))
    out: np.ndarray = (vecs * np.sqrt(np.clip(vals, 0.0, None))) @ vecs.T
    return out


def _logdet(b: np.ndarray, a: np.ndarray) -> float:
    return float(np.linalg.slogdet(b.T @ a @ b)[1])


class LinearBeta(MarginalModel):
    """Posterior kernel of the free elements of ``beta``."""

    def __init__(
        self,
        dY: np.ndarray,
        L: np.ndarray,
        Z: np.ndarray,
        pattern: np.ndarray,
        names: Sequence[str],
        prior: Dict[str, Tuple[float, float]],
        bounds: Dict[str, Tuple[float, float]],
        start: np.ndarray,
        scale: np.ndarray,
    ) -> None:
        self.dY, self.L, self.Z = dY, L, Z
        self.pattern = pattern
        self.free = np.argwhere(np.isnan(pattern.T))[:, ::-1]  # by relation
        self.names: List[str] = list(names)
        T, K = dY.shape
        self.r = pattern.shape[1]
        if Z.shape[1]:
            self.ZZi = np.linalg.inv(Z.T @ Z)
            R0 = dY - Z @ (self.ZZi @ (Z.T @ dY))
            R1 = L - Z @ (self.ZZi @ (Z.T @ L))
        else:
            self.ZZi, R0, R1 = np.empty((0, 0)), dY, L
        self.S00, self.W0, self.S10 = _sym(R0.T @ R0), _sym(R1.T @ R1), R1.T @ R0
        self.W1 = _sym(self.W0 - self.S10 @ np.linalg.solve(self.S00, self.S10.T))
        self.l1 = 0.5 * (T - Z.shape[1] - self.r)
        self.l0 = self.l1 - 0.5 * K
        k = len(self.names)
        self.m, self.prec = np.zeros(k), np.zeros(k)
        self.lo, self.hi = np.full(k, -np.inf), np.full(k, np.inf)
        for nm, (a, v) in prior.items():
            self.m[self.names.index(nm)], self.prec[self.names.index(nm)] = a, 1 / v
        for nm, (a, b) in bounds.items():
            self.lo[self.names.index(nm)], self.hi[self.names.index(nm)] = a, b
        self.proper = False
        self.centre, self.scale = start, scale

    def beta(self, th: np.ndarray) -> np.ndarray:
        """The full matrix with the free elements ``th`` in place."""
        b = self.pattern.copy()
        b[self.free[:, 0], self.free[:, 1]] = th
        return b

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray((np.atleast_2d(draws) - self.centre) / self.scale)

    def from_u(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(self.centre + np.atleast_2d(u) * self.scale)

    def log_posterior(self, th: np.ndarray) -> float:
        """Log kernel of ``p(theta | y)``."""
        if np.any(th < self.lo) or np.any(th > self.hi):
            return -float("inf")
        b = self.beta(th)
        s0, d0 = np.linalg.slogdet(b.T @ self.W0 @ b)
        s1, d1 = np.linalg.slogdet(b.T @ self.W1 @ b)
        if s0 <= 0 or s1 <= 0:
            return -float("inf")
        return float(
            self.l0 * d0 - self.l1 * d1 - 0.5 * (self.prec * (th - self.m) ** 2).sum()
        )

    def log_kernel(self, u: np.ndarray) -> float:
        th = self.centre + np.asarray(u, dtype=float) * self.scale
        return self.log_posterior(th)

    def start(self) -> np.ndarray:
        th = np.where(self.prec > 0, self.m, self.centre)
        best = th if self.log_posterior(th) > self.log_posterior(self.centre) else None
        th = self.centre.copy() if best is None else best
        mid = np.where(
            np.isfinite(self.lo) & np.isfinite(self.hi), 0.5 * (self.lo + self.hi), th
        )
        th = np.where((th <= self.lo) | (th >= self.hi), mid, th)
        return np.asarray(self.to_u(th[None, :])[0])

    def rest(
        self, rng: np.random.Generator, th: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact draw of ``(beta, alpha, Gamma, Sigma)`` given ``theta``."""
        b = self.beta(th)
        V = np.linalg.inv(_sym(b.T @ self.W0 @ b))
        mean = V @ b.T @ self.S10  # r x K
        S = _sym(self.S00 - mean.T @ (b.T @ self.W0 @ b) @ mean)
        Sigma = rinvwishart(rng, 2.0 * self.l1, S)
        C = np.linalg.cholesky(Sigma)
        K = C.shape[0]
        alpha = (
            mean + np.linalg.cholesky(V) @ rng.standard_normal((self.r, K)) @ C.T
        ).T
        kz = self.Z.shape[1]
        Gamma = np.empty((kz, K))
        if kz:
            fit = self.ZZi @ self.Z.T @ (self.dY - self.L @ b @ alpha.T)
            Gamma = (
                fit + np.linalg.cholesky(self.ZZi) @ rng.standard_normal((kz, K)) @ C.T
            )
        return b, alpha, Gamma, Sigma


def kls_sweep(
    rng: np.random.Generator,
    dY: np.ndarray,
    L: np.ndarray,
    Z: np.ndarray,
    beta: np.ndarray,
    Sigma: np.ndarray,
    prior: Dict[str, Any],
    cross: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One sweep of the sampler for ``beta`` semi-orthogonal.

    Prior: ``beta`` has the matrix angular central Gaussian density with
    parameter ``P`` (uniform for ``P = I``); ``alpha | beta, Sigma``:
    ``vec(alpha) ~ N(0, nu (beta' P^{-1} beta)^{-1} (x) Sigma)``; the
    elements of ``Gamma`` are ``N(0, v)`` (flat when ``g_prec`` is 0);
    ``Sigma ~ IW(df, S0)``. Returns ``beta, alpha, Gamma, Sigma``.
    """
    c = cross if cross is not None else cross_products(dY, L, Z)
    P_inv, nu_inv = prior["P_inv"], 1.0 / prior["nu"]
    K, r, kz, k1 = dY.shape[1], beta.shape[1], Z.shape[1], L.shape[1]
    Sinv = np.linalg.inv(Sigma)
    # (alpha, Gamma)' | beta, Sigma
    XX = np.empty((r + kz, r + kz))
    XX[:r, :r] = beta.T @ c["LL"] @ beta
    XX[:r, r:] = beta.T @ c["LZ"]
    XX[r:, :r] = XX[:r, r:].T
    XX[r:, r:] = c["ZZ"]
    XY = np.vstack([beta.T @ c["LY"], c["ZY"]])
    shrink = np.zeros((r + kz, r + kz))
    shrink[:r, :r] = nu_inv * (beta.T @ P_inv @ beta)
    prec = np.kron(Sinv, XX + shrink)
    if kz and prior["g_prec"] > 0:
        at = np.concatenate([np.arange(r, r + kz) + j * (r + kz) for j in range(K)])
        prec[at, at] += prior["g_prec"]
    rhs = (XY @ Sinv).ravel(order="F")
    chol = np.linalg.cholesky(_sym(prec))
    half = np.linalg.solve(chol, rhs) + rng.standard_normal(rhs.size)
    C = np.linalg.solve(chol.T, half).reshape((r + kz, K), order="F")
    alpha, Gamma = C[:r].T, C[r:]
    # B | A, Gamma, Sigma with A = alpha (alpha'alpha)^{-1/2}
    A = alpha @ np.linalg.inv(sqrt_sym(alpha.T @ alpha))
    ASi = A.T @ Sinv
    ASA = _sym(ASi @ A)
    prec = np.kron(ASA, c["LL"] + nu_inv * P_inv)
    LR = c["LY"] - (c["LZ"] @ Gamma if kz else 0.0)
    rhs = (LR @ ASi.T).ravel(order="F")
    chol = np.linalg.cholesky(_sym(prec))
    half = np.linalg.solve(chol, rhs) + rng.standard_normal(rhs.size)
    B = np.linalg.solve(chol.T, half).reshape((k1, r), order="F")
    if k1 != K:
        # (alpha, beta) -> (A, B) has the Jacobian |alpha'alpha|^{(K-k1)/2},
        # which turns the prior of B into a normal times
        # |B'P^{-1}B|^{(K-k1)/2}; the factor is met by a Metropolis step.
        old = beta @ sqrt_sym(alpha.T @ alpha)
        ratio = 0.5 * (K - k1) * (_logdet(B, P_inv) - _logdet(old, P_inv))
        if np.log(rng.random()) >= ratio:
            B = old
    root = sqrt_sym(B.T @ B)
    beta, alpha = B @ np.linalg.inv(root), A @ root
    # Sigma | the rest; the prior of alpha depends on Sigma
    U = dY - L @ beta @ alpha.T - (Z @ Gamma if kz else 0.0)
    S = prior["S0"] + U.T @ U + nu_inv * alpha @ (beta.T @ P_inv @ beta) @ alpha.T
    Sigma = rinvwishart(rng, prior["df"] + dY.shape[0] + r, _sym(S))
    return beta, alpha, Gamma, Sigma


def cross_products(
    dY: np.ndarray, L: np.ndarray, Z: np.ndarray
) -> Dict[str, np.ndarray]:
    """Moment matrices used by every sweep."""
    return {
        "LL": L.T @ L,
        "LZ": L.T @ Z,
        "ZZ": Z.T @ Z,
        "LY": L.T @ dY,
        "ZY": Z.T @ dY,
    }


__all__ = ["LinearBeta", "kls_sweep", "cross_products", "sqrt_sym"]
