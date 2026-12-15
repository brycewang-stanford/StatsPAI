"""Likelihoods of vector ARMA processes: residual recursion, conditional and
exact Gaussian likelihood, missing values.

Every specification of :func:`statspai.varma` (plain, seasonal, Kronecker
indices, scalar components) is mapped to its reduced form::

    z_t = c + sum_l A_l z_{t-l} + a_t + sum_l M_l a_{t-l},   Var(a_t) = Sigma

and only that form is evaluated here. Given ``A`` and ``M`` the innovations are
linear in the data, in the pre-sample values and in the missing values, so one
recursion gives them all. The exact likelihood integrates the pre-sample
values out of their stationary distribution, and missing values out of the
likelihood of the complete series; both are Gaussian integrals with closed
forms (Reinsel 1993; Luetkepohl 2005, ch. 12). No state covariance is
propagated, and all operations are analytic, so derivatives come from complex
steps.
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
from numba import njit

LOG2PI = float(np.log(2.0 * np.pi))


class Reduced(NamedTuple):
    """Reduced form: constant, AR and MA matrices at their lags."""

    c: np.ndarray  # (k,)
    ar: np.ndarray  # (n_ar, k, k)
    ar_lags: np.ndarray  # (n_ar,) int
    ma: np.ndarray  # (n_ma, k, k), plus sign
    ma_lags: np.ndarray  # (n_ma,) int

    @property
    def max_ar(self) -> int:
        return int(self.ar_lags.max()) if self.ar_lags.size else 0

    @property
    def max_ma(self) -> int:
        return int(self.ma_lags.max()) if self.ma_lags.size else 0


@njit(cache=True)
def _recurse(
    f: np.ndarray, ma: np.ndarray, ma_lags: np.ndarray, first: int
) -> np.ndarray:
    """``a_t = f_t - sum_l M_l a_{t-l}`` for ``t >= first``; ``f`` is
    ``(N, T, k)`` and the rows before ``first`` are taken as ``a`` itself."""
    out = f.copy()
    N, T, k = f.shape
    for n in range(N):
        for t in range(first, T):
            for g in range(ma_lags.shape[0]):
                s = t - ma_lags[g]
                if s < 0:
                    continue
                for i in range(k):
                    acc = out[n, t, i]
                    for j in range(k):
                        acc -= ma[g, i, j] * out[n, s, j]
                    out[n, t, i] = acc
    return out


def _forcing(z: np.ndarray, ar: np.ndarray, ar_lags: np.ndarray) -> np.ndarray:
    """``z_t - sum_l A_l z_{t-l}``, lags before the first row counted as 0."""
    out = np.array(z, dtype=np.result_type(z, ar))
    T = z.shape[1]
    for g, lag in enumerate(ar_lags):
        if lag < T:
            out[:, lag:] = out[:, lag:] - z[:, : T - lag] @ ar[g].T
    return out


def innovations(
    red: Reduced, z: np.ndarray, m: int, a_start: Optional[np.ndarray]
) -> np.ndarray:
    """Innovations of ``z`` (``T x k``).

    ``a_start`` (``m x k``) holds the innovations of the first ``m`` rows;
    ``None`` computes them by the recursion itself, the lags that precede the
    sample counted as zero.
    """
    f = _forcing(z[None], red.ar, red.ar_lags) - red.c
    first = 0
    if a_start is not None:
        f[:, :m] = a_start
        first = m
    return np.asarray(_recurse(f, _like(red.ma, f), red.ma_lags, first)[0])


def _like(M: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(M, dtype=ref.dtype)


def tangents(
    red: Reduced,
    z: np.ndarray,
    a: np.ndarray,
    dc: np.ndarray,
    dar: np.ndarray,
    dma: np.ndarray,
    m: int,
    fixed_start: bool,
) -> np.ndarray:
    """``d a_t / d phi_j``, shape ``(n_par, T, k)``, from the derivatives of
    the reduced form (``dc``: ``(n_par, k)``; ``dar``, ``dma``: ``(n_par,
    n_lags, k, k)``)."""
    n_par = dc.shape[0]
    T, k = z.shape
    f = np.empty((n_par, T, k))
    f[:] = -dc[:, None, :]
    for g, lag in enumerate(red.ar_lags):
        if lag < T:
            f[:, lag:] -= np.einsum("pij,tj->pti", dar[:, g], z[: T - lag])
    for g, lag in enumerate(red.ma_lags):
        if lag < T:
            f[:, lag:] -= np.einsum("pij,tj->pti", dma[:, g], a[: T - lag])
    first = 0
    if fixed_start:
        f[:, :m] = 0.0
        first = m
    return np.asarray(_recurse(f, _like(red.ma, f), red.ma_lags, first))


def companion(mats: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Companion matrix of ``x_t = sum_l C_l x_{t-l}``."""
    if not lags.size:
        return np.zeros((1, 1))
    k = mats.shape[1]
    p = int(lags.max())
    F = np.zeros((k * p, k * p), dtype=mats.dtype)
    for g, lag in enumerate(lags):
        F[:k, (lag - 1) * k : lag * k] += mats[g]
    if p > 1:
        F[k:, :-k] = np.eye(k * (p - 1))
    return F


def spectral_radius(mats: np.ndarray, lags: np.ndarray) -> float:
    """Largest modulus of the companion eigenvalues."""
    return float(np.max(np.abs(np.linalg.eigvals(companion(mats, lags)))))


def ar_radius(red: Reduced) -> float:
    """Below one when the autoregression is stationary."""
    return spectral_radius(red.ar, red.ar_lags)


def ma_radius(red: Reduced) -> float:
    """Below one when the moving average is invertible, i.e. the recursion
    ``a_t = u_t - sum_l M_l a_{t-l}`` dies out."""
    return spectral_radius(-red.ma, red.ma_lags)


def presample_cov(red: Reduced, sigma: np.ndarray) -> np.ndarray:
    """Stationary covariance of ``(z_0, ..., z_{1-P}, a_0, ..., a_{1-Q})``
    in deviations from the mean, by doubling of the Lyapunov sum."""
    k = sigma.shape[0]
    P, Q = red.max_ar, red.max_ma
    n = k * (P + Q)
    dtype = np.result_type(red.ar, red.ma, sigma)
    F = np.zeros((n, n), dtype=dtype)
    G = np.zeros((n, k), dtype=dtype)
    if P:
        for g, lag in enumerate(red.ar_lags):
            F[:k, (lag - 1) * k : lag * k] += red.ar[g]
        for g, lag in enumerate(red.ma_lags):
            F[:k, k * P + (lag - 1) * k : k * P + lag * k] += red.ma[g]
        if P > 1:
            F[k : k * P, : k * (P - 1)] = np.eye(k * (P - 1))
        G[:k] = np.eye(k)
    if Q:
        G[k * P : k * P + k] = np.eye(k)
        if Q > 1:
            F[k * P + k :, k * P : k * (P + Q - 1)] = np.eye(k * (Q - 1))
    V = G @ sigma @ G.T
    for _ in range(60):
        V = V + F @ V @ F.T
        F = F @ F
        if np.max(np.abs(F)) < 1e-18:
            break
    return np.asarray((V + V.T) / 2.0)


class Gaussian(NamedTuple):
    """One evaluation of the full Gaussian likelihood."""

    loglik: Any
    start: np.ndarray  # posterior mean of the pre-sample vector
    missing: np.ndarray  # posterior mean of the missing values
    cov: np.ndarray  # posterior covariance of (pre-sample, missing)
    resid: np.ndarray  # innovations given the posterior means


class Layout(NamedTuple):
    """What does not depend on the parameters: the data with missing values
    set to zero, where they are, and how the likelihood is conditioned."""

    z: np.ndarray  # (T, k), zeros at the missing positions
    miss_t: np.ndarray
    miss_j: np.ndarray
    exact: bool
    m: int  # first row of the likelihood
    a_start: Optional[np.ndarray]


def _designs(red: Reduced, lay: Layout) -> Tuple[np.ndarray, int]:
    """Innovations that a unit of each unknown adds: ``(N, T, k)``, the
    pre-sample values first, then the missing ones."""
    T, k = lay.z.shape
    P = red.max_ar if lay.exact else 0
    Q = red.max_ma if lay.exact else 0
    n_pre, n_miss = k * (P + Q), lay.miss_t.size
    R = max(P, Q)
    dtype = np.result_type(red.ar, red.ma, float)
    x = np.zeros((n_pre + n_miss, R + T, k), dtype=dtype)
    for j in range(k * P):
        x[j, R - 1 - j // k, j % k] = 1.0
    idx = np.arange(n_miss)
    x[n_pre + idx, R + lay.miss_t, lay.miss_j] = 1.0
    f = _forcing(x, red.ar, red.ar_lags)
    f[:, :R] = 0.0
    for j in range(k * Q):
        f[k * P + j, R - 1 - j // k, j % k] = 1.0
    if not lay.exact and lay.a_start is not None:
        f[:, : lay.m] = 0.0
    D = _recurse(f, _like(red.ma, f), red.ma_lags, R)
    return D[:, R:], n_pre


def _logdet(M: np.ndarray) -> Any:
    sign, value = np.linalg.slogdet(M)
    if np.iscomplexobj(M):
        return value + np.log(sign)
    return value if sign > 0 else np.nan


def gaussian(red: Reduced, sigma: np.ndarray, lay: Layout) -> Gaussian:
    """Gaussian log likelihood of the observed values.

    ``lay.exact``: the pre-sample values are integrated out of the stationary
    distribution (what a Kalman filter started there evaluates). Otherwise
    the likelihood conditions on the first ``lay.m`` rows. Missing values are
    integrated out in both cases.
    """
    T, k = lay.z.shape
    dtype = np.result_type(red.c, red.ar, red.ma, sigma)
    if lay.exact:
        eye = np.eye(k, dtype=dtype)
        total = red.ar.sum(axis=0) if red.ar_lags.size else np.zeros((k, k))
        mean = np.linalg.solve(eye - total, red.c.astype(dtype))
        z = lay.z - mean
        # positions set to zero stay a constant that the GLS step absorbs
        f = _forcing(z[None], red.ar, red.ar_lags)
        a0 = _recurse(f, _like(red.ma, f), red.ma_lags, 0)[0]
        m = 0
    else:
        a0 = innovations(red, lay.z, lay.m, lay.a_start)
        m = lay.m
    D, n_pre = _designs(red, lay)
    n_all = D.shape[0]
    E = np.concatenate([a0[None].astype(D.dtype), D])[:, m:]
    n_row = E.shape[1]
    sinv = np.linalg.inv(sigma)
    flat = E.reshape(n_all + 1, -1)
    W = (E @ sinv.T).reshape(n_all + 1, -1) @ flat.T
    w00, wu, Wuu = W[0, 0], W[1:, 0], W[1:, 1:]
    ll = (n_row * k - (n_all - n_pre)) * LOG2PI + n_row * _logdet(sigma)
    mean_u = np.zeros(n_all, dtype=W.dtype)
    cov_u = np.zeros((n_all, n_all), dtype=W.dtype)
    if n_pre:
        V = presample_cov(red, sigma)
        K = np.eye(n_pre, dtype=W.dtype) + V @ Wuu[:n_pre, :n_pre]
        S = np.linalg.solve(K, V)  # posterior covariance of the pre-sample
        ll = ll + _logdet(K)
        w00 = w00 - wu[:n_pre] @ S @ wu[:n_pre]
        cov_u[:n_pre, :n_pre] = S
        mean_u[:n_pre] = -S @ wu[:n_pre]
    if n_all > n_pre:
        wm, Wmm = wu[n_pre:], Wuu[n_pre:, n_pre:]
        if n_pre:
            cross = S @ Wuu[:n_pre, n_pre:]
            wm = wm - cross.T @ wu[:n_pre]
            Wmm = Wmm - Wuu[n_pre:, :n_pre] @ cross
        Cm = np.linalg.inv(Wmm)
        est = -Cm @ wm
        w00 = w00 + wm @ est
        ll = ll + _logdet(Wmm)
        mean_u[n_pre:] = est
        cov_u[n_pre:, n_pre:] = Cm
        if n_pre:
            mean_u[:n_pre] = mean_u[:n_pre] - cross @ est
            cov_u[:n_pre, :n_pre] += cross @ Cm @ cross.T
            cov_u[:n_pre, n_pre:] = -cross @ Cm
            cov_u[n_pre:, :n_pre] = cov_u[:n_pre, n_pre:].T
    resid = a0 + np.tensordot(mean_u, D, axes=1) if n_all else a0
    return Gaussian(
        -0.5 * (ll + w00), mean_u[:n_pre], mean_u[n_pre:], cov_u, np.asarray(resid)
    )


def concentrated(a: np.ndarray, k: int) -> Tuple[float, np.ndarray]:
    """Log likelihood with ``Sigma = a'a / n`` put in, and that ``Sigma``."""
    n = a.shape[0]
    S = a.T @ a / n
    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf, S
    return float(-0.5 * n * (k * LOG2PI + logdet + k)), S


def psi_weights(red: Reduced, periods: int) -> np.ndarray:
    """``Psi_0 = I, ..., Psi_periods`` of ``z_t = mu + sum Psi_s a_{t-s}``."""
    k = red.c.shape[0]
    psi = np.zeros((periods + 1, k, k))
    psi[0] = np.eye(k)
    for s in range(1, periods + 1):
        for g, lag in enumerate(red.ma_lags):
            if lag == s:
                psi[s] += red.ma[g]
        for g, lag in enumerate(red.ar_lags):
            if lag <= s:
                psi[s] += red.ar[g] @ psi[s - lag]
    return psi


def pi_weights(red: Reduced, periods: int) -> np.ndarray:
    """``Pi_1, ..., Pi_periods`` of ``z_t = c* + sum Pi_s z_{t-s} + a_t``."""
    k = red.c.shape[0]
    pi = np.zeros((periods + 1, k, k))
    pi[0] = -np.eye(k)
    for s in range(1, periods + 1):
        for g, lag in enumerate(red.ar_lags):
            if lag == s:
                pi[s] += red.ar[g]
        for g, lag in enumerate(red.ma_lags):
            if lag <= s:
                pi[s] -= red.ma[g] @ pi[s - lag]
    return pi[1:]


def invertible_factor(
    ma: np.ndarray, lags: np.ndarray, sigma: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Invertible moving average of lags ``1 .. q`` with the autocovariances
    of the given one: the stationary innovations form of its state space."""
    from scipy.linalg import LinAlgError, solve_discrete_are

    k, q = sigma.shape[0], int(lags.max())
    H = np.zeros((k, k * q))
    for g, lag in enumerate(lags):
        H[:, (lag - 1) * k : lag * k] = ma[g]
    F, G = np.zeros((k * q, k * q)), np.zeros((k * q, k))
    G[:k] = np.eye(k)
    if q > 1:
        F[k:, :-k] = np.eye(k * (q - 1))
    try:
        P = solve_discrete_are(F.T, H.T, G @ sigma @ G.T, sigma, s=G @ sigma)
    except (LinAlgError, ValueError):
        return None
    new = H @ P @ H.T + sigma
    K = np.linalg.solve(new, (F @ P @ H.T + G @ sigma).T).T
    out = np.zeros((q, k, k))
    power = K
    for j in range(q):
        out[j] = H @ power
        power = F @ power
    return out, (new + new.T) / 2.0


def describe(red: Reduced) -> Dict[str, float]:
    """Moduli of the largest AR and MA companion roots."""
    return {
        "max_ar_root": ar_radius(red),
        "max_ma_root": ma_radius(red),
    }
