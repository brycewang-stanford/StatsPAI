"""Compiled solver of the multinomial and the grouped multinomial lasso.

Minimises, over ``K`` intercepts and a ``p x K`` coefficient matrix,

``-loglik / n + sum_j l1_j Pen(B_j.) + sum_j l2_j ||B_j.||^2 / 2``

where ``Pen`` is the sum of absolute values (ungrouped) or the Euclidean norm
of the row (grouped). Every step minimises the penalised second-order
expansion with the full multinomial Hessian (not one class at a time), with a
line search.

numba is imported here, not at ``import statspai``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ._lasso_cd import njit


@njit(cache=True)
def _probabilities(eta: np.ndarray, P: np.ndarray) -> None:
    n, K = eta.shape
    for i in range(n):
        top = eta[i, 0]
        for k in range(1, K):
            if eta[i, k] > top:
                top = eta[i, k]
        s = 0.0
        for k in range(K):
            P[i, k] = np.exp(eta[i, k] - top)
            s += P[i, k]
        for k in range(K):
            P[i, k] /= s


@njit(cache=True)
def _move(
    Z: np.ndarray, P: np.ndarray, S: np.ndarray, j: int, k: int, delta: float
) -> None:
    """Effect on the working score of ``B[j, k] += delta`` (``j = -1`` is the
    intercept)."""
    n, K = P.shape
    for i in range(n):
        v = delta * P[i, k]
        if j >= 0:
            v *= Z[i, j]
        if v != 0.0:
            for m in range(K):
                S[i, m] += v * P[i, m]
            S[i, k] -= v


@njit(cache=True)
def _inner(
    Z: np.ndarray,
    P: np.ndarray,
    S: np.ndarray,
    a: np.ndarray,
    B: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    grouped: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
) -> int:
    """Coordinate (or block) descent on the second-order expansion."""
    n, K = P.shape
    p = B.shape[0]
    h = np.zeros((p, K))
    h0 = np.zeros(K)
    for i in range(n):
        for k in range(K):
            w = P[i, k] * (1.0 - P[i, k]) / n
            h0[k] += w
            for j in range(p):
                h[j, k] += w * Z[i, j] * Z[i, j]
    g = np.zeros(K)
    full = True
    for it in range(max_iter):
        dmax = 0.0
        if intercept:
            for k in range(K):
                if h0[k] <= 0.0:
                    continue
                s = 0.0
                for i in range(n):
                    s += S[i, k]
                delta = s / n / h0[k]
                a[k] += delta
                _move(Z, P, S, -1, k, delta)
                dmax = max(dmax, h0[k] * delta * delta)
        for j in range(p):
            if not full:
                live = False
                for k in range(K):
                    if B[j, k] != 0.0:
                        live = True
                if not live:
                    continue
            if grouped:
                top = 0.0
                for k in range(K):
                    top = max(top, h[j, k])
                if top <= 0.0:
                    continue
                L = 2.0 * top  # bounds the largest eigenvalue of the block
                norm = 0.0
                for k in range(K):
                    s = 0.0
                    for i in range(n):
                        s += Z[i, j] * S[i, k]
                    g[k] = s / n + L * B[j, k]
                    norm += g[k] * g[k]
                norm = np.sqrt(norm)
                shrink = max(1.0 - l1[j] / norm, 0.0) if norm > 0.0 else 0.0
                for k in range(K):
                    delta = shrink * g[k] / (L + l2[j]) - B[j, k]
                    if delta != 0.0:
                        B[j, k] += delta
                        if shrink == 0.0:
                            B[j, k] = 0.0
                        _move(Z, P, S, j, k, delta)
                        dmax = max(dmax, L * delta * delta)
                continue
            for k in range(K):
                old = B[j, k]
                if h[j, k] <= 0.0 or (not full and old == 0.0):
                    continue
                s = 0.0
                for i in range(n):
                    s += Z[i, j] * S[i, k]
                z = s / n + h[j, k] * old
                if z > l1[j]:
                    new = (z - l1[j]) / (h[j, k] + l2[j])
                elif z < -l1[j]:
                    new = (z + l1[j]) / (h[j, k] + l2[j])
                else:
                    new = 0.0
                delta = new - old
                if delta != 0.0:
                    B[j, k] = new
                    _move(Z, P, S, j, k, delta)
                    dmax = max(dmax, h[j, k] * delta * delta)
        if dmax < tol:
            if full:
                return it + 1
            full = True
        else:
            full = False
    return -1


def log_likelihood(eta: np.ndarray, y: np.ndarray) -> float:
    """Multinomial log likelihood of class codes ``y``, over ``n``."""
    top = eta.max(axis=1)
    norm = top + np.log(np.exp(eta - top[:, None]).sum(axis=1))
    return float(np.mean(eta[np.arange(len(y)), y] - norm))


def penalty(B: np.ndarray, l1: np.ndarray, l2: np.ndarray, grouped: bool) -> float:
    size = np.sqrt((B**2).sum(axis=1)) if grouped else np.abs(B).sum(axis=1)
    live = size > 0
    return float(l1[live] @ size[live] + 0.5 * l2 @ (B**2).sum(axis=1))


def centre_rows(B: np.ndarray, alpha: float, grouped: bool) -> np.ndarray:
    """Adding a constant to the coefficients of a predictor in every class
    leaves the probabilities alone; take it so that the penalty is smallest
    (Friedman, Hastie and Tibshirani 2010, section 4.1): the mean for the
    ridge and the grouped penalty, the median for the lasso."""
    K = B.shape[1]
    if grouped or alpha <= 0.0:
        return np.asarray(B - B.mean(axis=1, keepdims=True))
    if alpha >= 1.0:
        return np.asarray(B - np.median(B, axis=1)[:, None])
    b = np.sort(B, axis=1)
    edge = np.concatenate(
        [np.full((len(B), 1), -np.inf), b, np.full((len(B), 1), np.inf)], axis=1
    )
    below = np.arange(K + 1)
    root = B.mean(axis=1)[:, None] - alpha * (2 * below - K) / (K * (1.0 - alpha))
    t = np.clip(root, edge[:, :-1], edge[:, 1:])
    cost = np.abs(b[:, None, :] - t[:, :, None])
    total = (alpha * cost + 0.5 * (1.0 - alpha) * cost**2).sum(axis=2)
    best = t[np.arange(len(B)), total.argmin(axis=1)]
    return np.asarray(B - best[:, None])


def _active_newton(
    Z: np.ndarray,
    Y: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    B: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    grouped: bool,
    intercept: bool,
    tol: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Newton's method on the non-zero coefficients, where the penalty is
    smooth. ``None`` unless it ends at a point that meets the optimality
    conditions of the whole problem."""
    n, K = Y.shape
    on = np.repeat((B != 0).any(axis=1)[:, None], K, axis=1) if grouped else B != 0
    on = on | ((l1 == 0.0) & (np.abs(Z).max(axis=0) > 0.0))[:, None]
    rows, cls = np.nonzero(on)
    if len(rows) + K > 1200:
        return None
    sign = np.sign(B[rows, cls])
    if not grouped and (sign[l1[rows] > 0] == 0).any():
        return None
    block = [np.flatnonzero(rows == j) for j in np.unique(rows)] if K > 1 else []
    whole = [g for g in block if len(g) == K]
    P, eta = np.empty((n, K)), a + Z @ B
    value = -log_likelihood(eta, y) + penalty(B, l1, l2, grouped)
    m = K if intercept else 0
    ZA = Z[:, rows]
    for _ in range(30):
        _probabilities(eta, P)
        S = Y - P
        grad = np.empty(m + len(rows))
        H = np.empty((len(grad), len(grad)))
        PA = P[:, cls]
        U = ZA * PA
        H[m:, m:] = -(U.T @ U) / n
        for k in range(K):
            at = np.flatnonzero(cls == k)
            H[np.ix_(m + at, m + at)] += (ZA[:, at] * P[:, [k]]).T @ ZA[:, at] / n
        b = B[rows, cls]
        grad[m:] = (ZA * S[:, cls]).sum(axis=0) / n - l2[rows] * b
        H[np.arange(m, len(grad)), np.arange(m, len(grad))] += l2[rows]
        if intercept:
            H[:m, :m] = np.diag(P.mean(axis=0)) - P.T @ P / n + 1.0 / K
            cross = -(P.T @ U) / n
            cross[cls, np.arange(len(rows))] += U.mean(axis=0)
            H[:m, m:], H[m:, :m] = cross, cross.T
            grad[:m] = S.mean(axis=0)
        if grouped:
            for g in block:
                pen = l1[rows[g[0]]]
                if pen > 0.0:
                    v = b[g]
                    r = float(np.sqrt(v @ v))
                    grad[m + g] -= pen * v / r
                    H[np.ix_(m + g, m + g)] += (
                        pen / r * (np.eye(len(g)) - np.outer(v, v) / r**2)
                    )
        else:
            grad[m:] -= l1[rows] * sign
        for g in whole:  # the direction that moves all classes alike
            H[np.ix_(m + g, m + g)] += float(np.mean(np.diag(H)[m + g])) / K
        try:
            delta = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return None
        da, dB = np.zeros(K), np.zeros_like(B)
        da[:m], dB[rows, cls] = delta[:m], delta[m:]
        step = da + Z @ dB
        step -= (P * step).sum(axis=1, keepdims=True)
        size = float(np.sqrt(np.mean((P * step**2).sum(axis=1))))
        t = 1.0
        while True:
            a2, B2 = a + t * da, B + t * dB
            if not grouped and (np.sign(B2[rows, cls]) * sign < 0).any():
                return None  # a coefficient crosses zero
            eta = a2 + Z @ B2
            val = -log_likelihood(eta, y) + penalty(B2, l1, l2, grouped)
            if np.isfinite(val) and val <= value + 1e-13 * (abs(value) + 1.0):
                break
            t /= 2.0
            if t < 1e-6:
                return None
        a, B, value = a2, B2, val
        if t == 1.0 and size < tol:
            break
    else:
        return None
    _probabilities(eta, P)
    G = np.abs(Z.T @ (Y - P)) / n
    slack = l1 * (1.0 + 1e-9) + 1e-13
    if grouped:
        out = ~on[:, 0]
        ok = (np.sqrt((G[out] ** 2).sum(axis=1)) <= slack[out]).all()
    else:
        ok = (G <= slack[:, None])[~on].all()
    return (a, B) if ok else None


def solve(
    Z: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    B: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    alpha: float,
    grouped: bool,
    intercept: bool,
    tol: float,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Minimiser from the start ``(a, B)``; ``Z`` holds the standardised
    predictors in Fortran order, ``tol`` bounds the last Newton step in units
    of the linear index.

    Coordinate descent finds which coefficients are non-zero; from there
    Newton's method on those alone finishes the fit. Coordinate descent by
    itself needs thousands of sweeps once the classes are nearly separated."""
    n, K = len(y), len(a)
    a, B = a.copy(), B.copy()
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0
    P = np.empty((n, K))
    eta = a + Z @ B
    value = -log_likelihood(eta, y) + penalty(B, l1, l2, grouped)
    inner_tol, sweeps = 1e-8, 25
    for _ in range(200):
        _probabilities(eta, P)
        S = Y - P
        a1, B1 = a.copy(), B.copy()
        _inner(Z, P, S, a1, B1, l1, l2, grouped, intercept, inner_tol, sweeps)
        step = (a1 - a) + Z @ (B1 - B)
        step -= (P * step).sum(axis=1, keepdims=True)  # shifts do not matter
        size = float(np.sqrt(np.mean((P * step**2).sum(axis=1))))
        t = 1.0
        while True:
            a2, B2 = a + t * (a1 - a), B + t * (B1 - B)
            eta = a2 + Z @ B2
            val = -log_likelihood(eta, y) + penalty(B2, l1, l2, grouped)
            if np.isfinite(val) and val <= value + 1e-13 * (abs(value) + 1.0):
                break
            t /= 2.0
            if t < 1e-10:
                return a, B, size < 1e-6
        a, B, value = a2, (B1 if t == 1.0 else B2), val
        B = centre_rows(B, alpha, grouped)
        done = _active_newton(Z, Y, y, a, B, l1, l2, grouped, intercept, tol)
        if done is not None:
            return done[0], centre_rows(done[1], alpha, grouped), True
        if size < tol and t == 1.0:
            return a, B, True
        eta = a + Z @ B
        inner_tol = max(min(inner_tol, size**2 * 1e-3), tol**2 * 1e-2)
        sweeps = min(sweeps * 2, max_iter)
    return a, B, False
