"""Gaussian and t copulas: log density, analytic score in the correlation
matrix, and the parametrisation that keeps the matrix positive definite."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
from scipy.special import gammaln, ndtri, stdtrit


def scores_normal(U: np.ndarray) -> np.ndarray:
    return np.asarray(ndtri(U))


def scores_t(U: np.ndarray, df: float) -> np.ndarray:
    # the lower tail is the accurate one
    flip = U > 0.5
    z = stdtrit(df, np.where(flip, 1.0 - U, U))
    return np.asarray(np.where(flip, -z, z))


def _quad(Z: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    L = np.linalg.cholesky(R)
    half = np.linalg.solve(L, Z.T)
    return (half**2).sum(axis=0), float(2.0 * np.log(np.diag(L)).sum()), L


def logpdf(U: np.ndarray, R: np.ndarray, df: float) -> np.ndarray:
    """Log density; ``df = inf`` is the Gaussian copula."""
    d = U.shape[1]
    if np.isinf(df):
        Z = scores_normal(U)
        q, logdet, _ = _quad(Z, R)
        return np.asarray(-0.5 * logdet - 0.5 * q + 0.5 * (Z**2).sum(axis=1))
    Z = scores_t(U, df)
    q, logdet, _ = _quad(Z, R)
    const = (
        gammaln((df + d) / 2.0)
        + (d - 1) * gammaln(df / 2.0)
        - d * gammaln((df + 1.0) / 2.0)
    )
    return np.asarray(
        const
        - 0.5 * logdet
        - 0.5 * (df + d) * np.log1p(q / df)
        + 0.5 * (df + 1.0) * np.log1p(Z**2 / df).sum(axis=1)
    )


def corr_gradient(Z: np.ndarray, R: np.ndarray, df: float) -> np.ndarray:
    """Derivative of the summed log density in the (free, symmetric) entries
    of ``R``: entry ``ij`` is the derivative when ``R_ij = R_ji`` move."""
    n, d = Z.shape
    Ri = np.linalg.inv(R)
    Y = Z @ Ri
    if np.isinf(df):
        M = Y.T @ Y
    else:
        q = (Y * Z).sum(axis=1)
        M = (Y * ((df + d) / (df + q))[:, None]).T @ Y
    return np.asarray(M - n * Ri)


def pack(R: np.ndarray) -> np.ndarray:
    """Correlation matrix -> unconstrained vector (tanh of canonical partial
    correlations)."""
    d = R.shape[0]
    L = np.linalg.cholesky(R)
    out = []
    for i in range(1, d):
        rest = 1.0
        for j in range(i):
            z = L[i, j] / np.sqrt(max(rest, 1e-300))
            out.append(np.arctanh(np.clip(z, -1 + 1e-12, 1 - 1e-12)))
            rest -= L[i, j] ** 2
    return np.asarray(out)


def unpack(v: np.ndarray, d: int) -> np.ndarray:
    L = np.zeros((d, d))
    L[0, 0] = 1.0
    z = np.tanh(v)
    pos = 0
    for i in range(1, d):
        rest = 1.0
        for j in range(i):
            L[i, j] = z[pos] * np.sqrt(rest)
            rest -= L[i, j] ** 2
            pos += 1
        L[i, i] = np.sqrt(max(rest, 1e-300))
    R = L @ L.T
    np.fill_diagonal(R, 1.0)
    return np.asarray(R)


def exchangeable(r: float, d: int) -> np.ndarray:
    R = np.full((d, d), float(r))
    np.fill_diagonal(R, 1.0)
    return R


def nearest_correlation(R: np.ndarray) -> Tuple[np.ndarray, bool]:
    """``R`` itself, or with its negative eigenvalues cut and the diagonal
    rescaled to one (Rousseeuw and Molenberghs 1993) when it is indefinite."""
    vals, vecs = np.linalg.eigh(R)
    if vals[0] > 1e-8:
        return R, False
    low = vals[vals > 0].min() * 0.1 if np.any(vals > 1e-6) else 1e-3
    A = (vecs * np.maximum(vals, min(low, 1e-2))) @ vecs.T
    s = np.sqrt(np.diag(A))
    return np.asarray(A / np.outer(s, s)), True


def cdf(U: np.ndarray, R: np.ndarray, df: float, seed: int) -> np.ndarray:
    """Distribution function (numerical integration; random points for more
    than two dimensions)."""
    from scipy.stats import multivariate_normal, multivariate_t

    V = np.clip(U, 0.0, 1.0)
    out = np.empty(V.shape[0])
    for i, u in enumerate(V):
        if np.any(u <= 0.0):
            out[i] = 0.0
            continue
        keep = u < 1.0
        if keep.sum() == 0:
            out[i] = 1.0
        elif keep.sum() == 1:
            out[i] = float(u[keep][0])
        elif np.isinf(df):
            sub = R[np.ix_(keep, keep)]
            out[i] = float(
                multivariate_normal.cdf(
                    ndtri(u[keep]), cov=sub, abseps=1e-9, releps=1e-9, maxpts=200_000
                )
            )
        else:
            sub = R[np.ix_(keep, keep)]
            if keep.sum() == 2:
                out[i] = _t2_cdf(u[keep], float(sub[0, 1]), df)
            else:
                out[i] = float(
                    multivariate_t.cdf(
                        stdtrit(df, u[keep]),
                        shape=sub,
                        df=df,
                        maxpts=50_000,
                        random_state=np.random.default_rng(seed),
                    )
                )
    return out


def _t2_cdf(u: np.ndarray, r: float, df: float) -> float:
    """Bivariate t copula by one-dimensional quadrature of the conditional
    distribution of the second coordinate."""
    from scipy.integrate import quad
    from scipy.special import stdtr

    y = float(stdtrit(df, u[1]))

    def inner(v: float) -> float:
        x = stdtrit(df, v)
        s = np.sqrt((df + x * x) * (1.0 - r * r) / (df + 1.0))
        return float(stdtr(df + 1.0, (y - r * x) / s))

    val = quad(inner, 0.0, float(u[0]), epsabs=1e-12, epsrel=1e-11, limit=200)[0]
    return float(val)


def sample(R: np.ndarray, df: float, n: int, rng: np.random.Generator) -> np.ndarray:
    from scipy.special import ndtr, stdtr

    L = np.linalg.cholesky(R)
    Z = rng.standard_normal((n, R.shape[0])) @ L.T
    if np.isinf(df):
        return np.asarray(ndtr(Z))
    W = np.sqrt(df / rng.chisquare(df, size=n))
    return np.asarray(stdtr(df, Z * W[:, None]))


def t_tail(r: Any, df: float) -> Any:
    """Tail-dependence coefficient of a t copula (both tails)."""
    from scipy.special import stdtr

    r = np.asarray(r, dtype=float)
    if np.isinf(df):
        return np.where(r >= 1.0, 1.0, 0.0)
    with np.errstate(divide="ignore"):
        arg = -np.sqrt((df + 1.0) * (1.0 - r) / (1.0 + r))
    return 2.0 * stdtr(df + 1.0, arg)
