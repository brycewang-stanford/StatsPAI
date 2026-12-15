"""Recursions and likelihood kernels of :func:`statspai.mgarch`.

Every kernel maps residuals ``e`` (T x k) and parameter arrays to the
path of conditional covariance matrices ``H`` (T x k x k) or to a piece
of it; :func:`ll_terms` turns ``(e, H)`` into per-date log-likelihood
terms. The loops are compiled by numba on first use (numba is a core
dependency, imported here inside :func:`kernel` so that ``import
statspai`` stays light) and run as plain Python when it is missing.

Pre-sample values
-----------------
Squares, cross products and covariances dated before the sample equal the
average cross product of the residuals at the current parameters, ``S =
sum_t e_t e_t' / T`` (the rule Stata documents for ``mgarch``). With
``presample='rugarch'`` the first ``max(p, q)`` covariance matrices are
``S`` itself, and the correlation recursions start from their target; the
lagged outer product of the first DCC date is a matrix of ones, as in
``rmgarch::dccfit``, and of zeros for the copula model, as in
``rmgarch::cgarchfit`` (both recovered from their output).

The correlation recursions need more with ``presample='stata'``. Stata's
manual does not say how ``mgarch dcc`` and ``mgarch vcc`` start them; the
rules below were recovered by evaluating Stata 18's log likelihood at fixed parameters
(``from() iterate(0)``) and reproduce it to 1e-9:

* DCC: the lagged outer product of the first date is a matrix of ones,
  and ``Q_0 = [(1 - a - b) R + a sum_t z_t z_t'] / (1 - b)``. The sum is
  not divided by ``T``, so ``Q_0`` is large and the first correlations
  stay near the sample correlation of ``z`` for about ``log(T) / (1 - b)``
  dates.
* VCC: the correlation before the sample, and the local correlation
  ``Psi_t`` of the first ``k + 2`` dates, are the sample correlation of
  ``z``; afterwards ``Psi_t`` is the (centred) correlation of the last
  ``k + 1`` standardised residuals.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np

_COMPILED: Dict[str, Any] = {}


def kernel(fun: Callable[..., Any]) -> Callable[..., Any]:
    """``fun`` compiled by numba (cached on disk), or ``fun`` itself."""
    name = fun.__name__
    if name not in _COMPILED:
        try:
            from numba import njit  # type: ignore[import-untyped]

            _COMPILED[name] = njit(cache=True)(fun)
        except ImportError:  # pragma: no cover - numba is a core dependency
            _COMPILED[name] = fun
    out: Callable[..., Any] = _COMPILED[name]
    return out


def _quad_terms_loop(e: np.ndarray, H: np.ndarray) -> tuple:
    """``log det H_t`` and ``e_t' H_t^{-1} e_t`` for every date, by
    Cholesky; NaN at a date whose matrix is not positive definite."""
    T, k = e.shape
    logdet = np.empty(T)
    quad = np.empty(T)
    L = np.zeros((k, k))
    u = np.zeros(k)
    for t in range(T):
        ok = True
        ld = 0.0
        qd = 0.0
        for i in range(k):
            for j in range(i + 1):
                s = H[t, i, j]
                for m in range(j):
                    s -= L[i, m] * L[j, m]
                if i == j:
                    # relative to the variance: a covariance matrix of
                    # rank k - 1 leaves a pivot of rounding error
                    if not s > 1e-14 * abs(H[t, i, i]):
                        ok = False
                        break
                    L[i, i] = np.sqrt(s)
                else:
                    L[i, j] = s / L[j, j]
            if not ok:
                break
            v = e[t, i]
            for m in range(i):
                v -= L[i, m] * u[m]
            u[i] = v / L[i, i]
            ld += 2.0 * np.log(L[i, i])
            qd += u[i] * u[i]
        logdet[t] = ld if ok else np.nan
        quad[t] = qd if ok else np.nan
    return logdet, quad


def _variance_loop(
    e: np.ndarray,
    W: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    s0: np.ndarray,
    r0: int,
) -> np.ndarray:
    """Univariate recursions ``h_it = W_ti + sum_j alpha_ji e_{i,t-j}^2 +
    sum_j beta_ji h_{i,t-j}`` side by side; ``W`` is T x k (a constant, or
    ``exp(z_t' g)`` with variance regressors), ``s0`` the pre-sample
    squares and variances. The first ``r0`` variances are ``s0``
    themselves (``presample='rugarch'``)."""
    T, k = e.shape
    q = alpha.shape[0]
    p = beta.shape[0]
    h = np.empty((T, k))
    for i in range(k):
        for t in range(T):
            if t < r0:
                h[t, i] = s0[i]
                continue
            v = W[t, i]
            for j in range(q):
                s = t - 1 - j
                v += alpha[j, i] * (e[s, i] * e[s, i] if s >= 0 else s0[i])
            for j in range(p):
                s = t - 1 - j
                v += beta[j, i] * (h[s, i] if s >= 0 else s0[i])
            h[t, i] = v
    return h


def _dcc_loop(
    z: np.ndarray,
    target: np.ndarray,
    a: float,
    b: float,
    zz0: np.ndarray,
    Q0: np.ndarray,
) -> tuple:
    """``Q_t = (1 - a - b) target + a z_{t-1} z_{t-1}' + b Q_{t-1}`` and
    the correlations ``R_t`` it implies. ``zz0`` and ``Q0`` are the
    pre-sample outer product and ``Q``. Returns ``R`` (T x k x k) and the
    last ``Q`` advanced one date beyond the sample."""
    T, k = z.shape
    R = np.empty((T, k, k))
    Q = np.empty((k, k))
    prev = Q0.copy()
    for t in range(T + 1):
        for i in range(k):
            for j in range(k):
                zz = z[t - 1, i] * z[t - 1, j] if t > 0 else zz0[i, j]
                Q[i, j] = (1.0 - a - b) * target[i, j] + a * zz + b * prev[i, j]
        if t < T:
            for i in range(k):
                for j in range(k):
                    if i == j:
                        R[t, i, i] = 1.0
                    else:
                        R[t, i, j] = Q[i, j] / np.sqrt(Q[i, i] * Q[j, j])
            for i in range(k):
                for j in range(k):
                    prev[i, j] = Q[i, j]
    return R, Q


def _local_corr_loop(
    z: np.ndarray, window: int, first: int, start: np.ndarray
) -> np.ndarray:
    """Local correlations ``Psi_t`` of the ``window`` dates before ``t``,
    centred on their own means; ``start`` at the first ``first`` dates.
    Has ``T + 1`` entries: the last one enters the forecast."""
    T, k = z.shape
    Psi = np.empty((T + 1, k, k))
    m = np.empty(k)
    for t in range(T + 1):
        if t < first:
            Psi[t] = start
            continue
        for i in range(k):
            s = 0.0
            for u in range(t - window, t):
                s += z[u, i]
            m[i] = s / window
        for i in range(k):
            for j in range(i + 1):
                s = 0.0
                for u in range(t - window, t):
                    s += (z[u, i] - m[i]) * (z[u, j] - m[j])
                Psi[t, i, j] = s
        for i in range(k):
            for j in range(i):
                r = Psi[t, i, j] / np.sqrt(Psi[t, i, i] * Psi[t, j, j])
                Psi[t, i, j] = r
                Psi[t, j, i] = r
        for i in range(k):
            Psi[t, i, i] = 1.0
    return Psi


def _vcc_loop(
    Psi: np.ndarray, target: np.ndarray, a: float, b: float, R0: np.ndarray
) -> np.ndarray:
    """``R_t = (1 - a - b) target + a Psi_t + b R_{t-1}``, one entry per
    entry of ``Psi``."""
    n, k, _ = Psi.shape
    R = np.empty((n, k, k))
    for t in range(n):
        for i in range(k):
            for j in range(k):
                prev = R[t - 1, i, j] if t > 0 else R0[i, j]
                R[t, i, j] = (1.0 - a - b) * target[i, j] + a * Psi[t, i, j] + b * prev
    return R


def _dvech_loop(
    e: np.ndarray,
    S: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    H0: np.ndarray,
    r0: int,
) -> np.ndarray:
    """Diagonal VECH: ``H_t = S + sum_j A_j o e_{t-j} e_{t-j}' + sum_j B_j
    o H_{t-j}`` (elementwise products), T + 1 dates."""
    T, k = e.shape
    q = A.shape[0]
    p = B.shape[0]
    H = np.empty((T + 1, k, k))
    for t in range(T + 1):
        if t < r0:
            H[t] = H0
            continue
        for i in range(k):
            for j in range(i + 1):
                v = S[i, j]
                for m in range(q):
                    s = t - 1 - m
                    v += A[m, i, j] * (e[s, i] * e[s, j] if s >= 0 else H0[i, j])
                for m in range(p):
                    s = t - 1 - m
                    v += B[m, i, j] * (H[s, i, j] if s >= 0 else H0[i, j])
                H[t, i, j] = v
                H[t, j, i] = v
    return H


def _bekk_loop(
    e: np.ndarray,
    CC: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    H0: np.ndarray,
    r0: int,
) -> np.ndarray:
    """BEKK: ``H_t = CC + sum_j A_j' e_{t-j} e_{t-j}' A_j + sum_j B_j'
    H_{t-j} B_j``, T + 1 dates."""
    T, k = e.shape
    q = A.shape[0]
    p = B.shape[0]
    H = np.empty((T + 1, k, k))
    W = np.empty((k, k))
    for t in range(T + 1):
        if t < r0:
            H[t] = H0
            continue
        for i in range(k):
            for j in range(k):
                H[t, i, j] = CC[i, j]
        for r in range(q + p):
            # G' M G with M the lagged outer product or covariance
            lag = r if r < q else r - q
            s = t - 1 - lag
            for m in range(k):
                for j in range(k):
                    v = 0.0
                    for n in range(k):
                        if s < 0:
                            x = H0[m, n]
                        elif r < q:
                            x = e[s, m] * e[s, n]
                        else:
                            x = H[s, m, n]
                        v += x * (A[lag, n, j] if r < q else B[lag, n, j])
                    W[m, j] = v
            for i in range(k):
                for j in range(i + 1):
                    v = 0.0
                    for m in range(k):
                        v += (A[lag, m, i] if r < q else B[lag, m, i]) * W[m, j]
                    H[t, i, j] += v
                    if i != j:
                        H[t, j, i] = H[t, i, j]
    return H


def _ewma_loop(x: np.ndarray, lam: float, H1: np.ndarray) -> np.ndarray:
    """``H_t = (1 - lam) x_{t-1} x_{t-1}' + lam H_{t-1}`` from ``H_1``,
    T + 1 dates."""
    T, k = x.shape
    H = np.empty((T + 1, k, k))
    H[0] = H1
    for t in range(1, T + 1):
        for i in range(k):
            for j in range(k):
                H[t, i, j] = (1.0 - lam) * x[t - 1, i] * x[t - 1, j] + lam * H[
                    t - 1, i, j
                ]
    return H
