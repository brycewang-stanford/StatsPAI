"""Global search for the Klein-Spady single-index likelihood.

The leave-one-out likelihood of a binary outcome has many local maxima, some
of them in cones a few degrees wide. Local searches from a handful of
starting values miss the highest one. The search here is in three steps.

1. *Profile over directions.* Only the direction of the coefficients and the
   ratio of the bandwidth to the spread of the index matter, so the criterion
   is evaluated on directions spread evenly over the half sphere and, for each
   direction, on a grid of bandwidths. A kernel sum on a grid of 512 points
   (linear binning and a fast Fourier transform) costs O(n) per value and is
   accurate to about 1e-4 of the criterion. With heavy tails the standard
   deviation says little about the bulk of the index, and bandwidths are
   measured by the quartiles instead.
2. *Refinement.* The best directions of every bandwidth level are improved by
   random steps of shrinking size. Keeping candidates at every level matters:
   the narrow maxima at small bandwidths would lose their places otherwise.
3. *Local searches* with the exact criterion, by quasi-Newton steps in
   ``c = (1, theta) / h``. In these ``k`` coordinates no coefficient is
   normalised, so no direction is far away.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from scipy import fft
from scipy.optimize import minimize
from scipy.stats import qmc

from .._deferred import norm

__all__ = ["screen_klein_spady"]

_GRID = 512
_BLOCK = 64
_LEVELS = 2.0 * np.sqrt(0.5) ** np.arange(14)  # bandwidths, in spreads of the index
_PER_LEVEL = 12
_CHILDREN = 8
_ROUNDS = 8
_POLISHED = 24
_FAILED = 1e3  # above any value of the criterion, which is at most 27.6


def _spread(V: np.ndarray) -> np.ndarray:
    """Scale of each column: its standard deviation, or with heavy tails
    1.48 times the interquartile range (never below 1/64 of the former)."""
    sd = V.std(axis=0)
    low, high = np.quantile(V, [0.25, 0.75], axis=0)
    return np.asarray(np.clip((high - low) * 2.0 / 1.349, sd / 64.0, sd))


def _binned(X: np.ndarray, y: np.ndarray, D: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Minus the mean leave-one-out log likelihood with the gaussian kernel.

    ``D`` holds one direction per row and ``H`` its bandwidths in spreads of
    the index; the result has the shape of ``H``.
    """
    V = X @ D.T
    V = (V / _spread(V)).T
    B, n = V.shape
    order = np.argsort(V, axis=1, kind="stable")
    V, Y = np.take_along_axis(V, order, axis=1), y[order]
    # the limit of a small bandwidth: the outcome of the nearest neighbour
    gap, inf = np.diff(V, axis=1), np.full((B, 1), np.inf)
    lower = np.hstack([inf, gap]) < np.hstack([gap, inf])
    near = np.where(
        lower, np.hstack([Y[:, :1], Y[:, :-1]]), np.hstack([Y[:, 1:], Y[:, -1:]])
    )
    step = (V[:, -1:] - V[:, :1]) / (_GRID - 1)
    pos = (V - V[:, :1]) / step
    cell = np.minimum(pos.astype(np.int64), _GRID - 2)
    w = pos - cell
    at = cell + (np.arange(B) * _GRID)[:, None]
    flat, up, yy = at.ravel(), w.ravel(), Y.ravel()
    sums = [
        np.bincount(flat, (1.0 - up) * m, B * _GRID)
        + np.bincount(flat + 1, up * m, B * _GRID)
        for m in (np.ones(yy.size), yy)
    ]
    F = fft.rfft(np.stack(sums).reshape(2, B, _GRID), 2 * _GRID)
    lags = np.arange(_GRID + 1)[None, :] * step
    out = np.empty(H.shape)
    for j in range(H.shape[1]):
        k = np.exp(-0.5 * (lags / H[:, j : j + 1]) ** 2)
        smooth = fft.irfft(F * fft.dct(k, type=1, axis=1)[None], 2 * _GRID)
        smooth = smooth[:, :, :_GRID].reshape(2, -1)
        total = smooth[:, at] * (1.0 - w) + smooth[:, at + 1] * w
        own = (1.0 - w) ** 2 + w**2 + 2.0 * w * (1.0 - w) * k[:, 1:2]
        weight = total[0] - own
        alone = ~(weight > 1e-7)  # below the rounding error of the transform
        G = (total[1] - own * Y) / np.where(alone, 1.0, weight)
        P = np.where(alone, near == Y, np.where(Y > 0, G, 1.0 - G))
        out[:, j] = -np.log(np.clip(P, 1e-12, 1.0)).mean(axis=1)
    return out


def _directions(k: int, m: int) -> np.ndarray:
    """Points spread over the unit half sphere in ``k`` dimensions."""
    u = qmc.Sobol(k, seed=20240101).random(m)
    d = norm.ppf(np.clip(u, 1e-9, 1.0 - 1e-9))
    return np.asarray(d / np.linalg.norm(d, axis=1)[:, None])


def _apart(
    P: np.ndarray, order: np.ndarray, angle: float, limit: int, logh: np.ndarray
) -> List[int]:
    """The first ``limit`` entries of ``order`` that differ in direction by
    ``angle`` or in log bandwidth by a half."""
    kept: List[int] = []
    for i in order:
        if len(kept) == limit:
            break
        same = np.abs(P[kept] @ P[i]) >= np.cos(angle) if kept else np.zeros(0, bool)
        if not np.any(same & (np.abs(logh[kept] - logh[i]) <= 0.5)):
            kept.append(int(i))
    return kept


def screen_klein_spady(
    e: Any, h: Optional[float], starts: List[np.ndarray], n_best: int
) -> List[Tuple[float, np.ndarray, float]]:
    """The lowest points found, as ``(criterion, theta, log h)``.

    Parameters
    ----------
    e : _Index
        Gaussian engine on standardised regressors.
    h : float, optional
        A given bandwidth, in the units of the index with a first coefficient
        of one.
    starts : list of ndarray
        Coefficients to include in the screen.
    n_best : int
        Points returned by a screen. Beyond 4 the screen is repeated with
        twice the directions and local searches, four times, and so on. The
        points of the smaller screens are kept, so that a larger ``n_best``
        never ends higher.
    """
    out: List[Tuple[float, np.ndarray, float]] = []
    for i in range(1 + int(np.ceil(np.log2(max(n_best, 4) / 4.0)))):
        out += _screen(e, h, starts, n_best, 2**i)
    return out


def _screen(
    e: Any, h: Optional[float], starts: List[np.ndarray], n_best: int, effort: int
) -> List[Tuple[float, np.ndarray, float]]:
    """One screen, with ``effort`` times the usual number of directions."""
    k, n = e.k, e.n
    # a local generator: the answer is a function of the data alone
    rng = np.random.default_rng(20240101)
    first = np.array([np.append(1.0, t) for t in starts])
    first /= np.linalg.norm(first, axis=1)[:, None]
    m = effort * (256 if k == 2 else 1024 if k == 3 else 2048)
    D = np.vstack([first, _directions(k, m)])

    def width(Q: np.ndarray) -> np.ndarray:
        """The given bandwidth in spreads of the index."""
        lead = np.maximum(np.abs(Q[:, 0]), 1e-6)
        return np.asarray(float(h or 0.0) * lead / _spread(e.X @ Q.T))

    def score(Q: np.ndarray, H: np.ndarray) -> np.ndarray:
        parts = [
            _binned(e.X, e.y, Q[i : i + _BLOCK], H[i : i + _BLOCK])
            for i in range(0, len(Q), _BLOCK)
        ]
        return np.vstack(parts)

    H = width(D)[:, None] if h is not None else np.tile(_LEVELS, (len(D), 1))
    V = score(D, H)
    step = 2.0 * m ** (-1.0 / (k - 1))
    rows, cols = [], []
    for j in range(V.shape[1]):
        limit = _PER_LEVEL if h is None else 4 * _PER_LEVEL
        order = np.argsort(V[:, j], kind="stable")[: 8 * limit]
        got = _apart(D, order, step / 2.0, limit, np.zeros(len(D)))
        rows += got
        cols += [j] * len(got)
    P, lh, best = D[rows], np.log(H[rows, cols]), V[rows, cols]
    each = np.arange(len(P))
    for r in range(_ROUNDS):
        jump = rng.normal(size=(len(P), _CHILDREN, k)) * step / np.sqrt(k - 1.0)
        Q = (P[:, None, :] + jump).reshape(-1, k)
        Q /= np.linalg.norm(Q, axis=1)[:, None]
        if h is None:
            wide = rng.normal(size=(len(P), _CHILDREN)) * 0.35 * 0.7**r
            lq = (lh[:, None] + wide).ravel()
        else:
            lq = np.log(width(Q))
        A = score(Q, np.exp(lq)[:, None]).reshape(len(P), _CHILDREN)
        w = A.argmin(axis=1)
        better, child = A[each, w] < best, each * _CHILDREN + w
        P = np.where(better[:, None], Q[child], P)
        lh = np.where(better, lq[child], lh)
        best = np.where(better, A[each, w], best)
        step *= 0.65

    def exact(p: np.ndarray) -> Tuple[float, np.ndarray]:
        c = p if h is None else np.append(1.0, p) / h
        lead = c[0] if abs(c[0]) > 1e-12 else 1e-12
        theta = c[1:] / lead
        v, g = e.criterion(theta, -float(np.log(abs(lead))))
        if not np.isfinite(v):
            return _FAILED, np.zeros(p.size)
        if h is not None:
            return v, g[:-1]
        return v, np.append(-(theta @ g[:-1]) - g[-1], g[:-1]) / lead

    # the exact criterion costs O(n^2), and is smoother in large samples
    most = max(effort * _POLISHED, n_best)
    count = int(np.clip(most * (500.0 / n) ** 2, n_best, most))
    found = []
    order = np.argsort(best, kind="stable")
    for i in _apart(P, order, 0.03, count, lh):
        if h is None:
            p = P[i] / (np.exp(lh[i]) * float(_spread(e.X @ P[i])))
        else:
            p = P[i, 1:] / (P[i, 0] if abs(P[i, 0]) > 1e-6 else 1e-6)
        s = minimize(exact, p, jac=True, method="L-BFGS-B", options={"maxiter": 15})
        if not s.fun < _FAILED:
            continue
        c = s.x if h is None else np.append(1.0, s.x) / h
        lead = c[0] if abs(c[0]) > 1e-12 else 1e-12
        found.append((float(s.fun), c[1:] / lead, -float(np.log(abs(lead)))))
    found.sort(key=lambda z: z[0])
    out: List[Tuple[float, np.ndarray, float]] = []
    for z in found:  # several searches can end in the same valley, or at zero
        if all(abs(z[0] - q[0]) > 1e-6 * abs(q[0]) + 1e-9 for q in out):
            out.append(z)
    return out[:n_best]
