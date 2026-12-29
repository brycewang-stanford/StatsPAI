"""Algorithms behind :func:`robust_cov`: each returns a location and a scatter
matrix."""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import IdentificationFailure
from . import _robust_rho as rf

_EXACT = 20_000  # number of elemental subsets up to which all are tried
_CUT = 0.975


def _consistency(p: int, share: float) -> float:
    """Factor that makes the covariance of the innermost ``share`` of a normal
    sample consistent (Croux and Haesbroeck 1999)."""
    from scipy.stats import chi2

    if share >= 1.0:
        return 1.0
    return float(share / chi2.cdf(chi2.ppf(share, p), p + 2))


# Pison, Van Aelst and Willems (2002): the simulated factor at sample size n
# is 1 - exp(a) / n^b. One and two variables have their own (a, b); for more,
# the factor at n = q p^2 is 1 + eta / p^kappa for q = 2, 3.
_SMALL: Dict[str, Dict[float, Dict[Any, Tuple[float, float]]]] = {
    "raw": {
        0.5: {
            1: (0.262024211897, 0.604756680631),
            2: (0.673292623522, 0.691365864962),
            "q2": (-1.427645716878, 1.262633369321),
            "q3": (-1.061411159817, 1.289079914404),
        },
        0.875: {
            1: (-0.351584646687, 1.016465675025),
            2: (0.446537815637, 1.066907829960),
            "q2": (-0.455179464071, 1.111925412788),
            "q3": (-0.294241208321, 1.096493291498),
        },
    },
    "reweighted": {
        0.5: {
            1: (1.110981434129, 1.518289027039),
            2: (3.111017129075, 1.914010567214),
            "q2": (-1.028425727170, 1.676598830780),
            "q3": (-0.268002734490, 1.359685628910),
        },
        0.875: {
            1: (-0.660467767726, 0.889395958319),
            2: (0.794735505812, 1.100819303501),
            "q2": (-0.544482443573, 1.259944832223),
            "q3": (-0.343791072184, 1.251590042572),
        },
    },
}


def _small_sample(kind: str, p: int, n: int, alpha: float) -> float:
    """Reciprocal of the expected finite-sample shrinkage."""

    def at(level: float) -> float:
        table = _SMALL[kind][level]
        if p <= 2:
            a, b = table[p]
        else:
            (e2, k2), (e3, k3) = table["q2"], table["q3"]
            y2, y3 = np.log(-e2 / p**k2), np.log(-e3 / p**k3)
            b = (y2 - y3) / np.log(1.5)
            a = y2 + b * np.log(2.0 * p * p)
        return float(1.0 - np.exp(a) / n**b)

    if alpha <= 0.875:
        low, high = at(0.5), at(0.875)
        value = low + (high - low) / 0.375 * (alpha - 0.5)
    else:
        high = at(0.875)
        value = high + (1.0 - high) / 0.125 * (alpha - 0.875)
    return 1.0 / value


def coverage_size(alpha: float, n: int, p: int) -> int:
    """``h`` between ``(n + p + 1) // 2`` (``alpha = 0.5``) and ``n``."""
    low = (n + p + 1) // 2
    return int(np.floor(2 * low - n + 2 * (n - low) * alpha))


# ---------------------------------------------------------------------------
# Shared linear algebra
# ---------------------------------------------------------------------------


def _d2(X: np.ndarray, m: np.ndarray, V: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(V)
    half = np.linalg.solve(L, (X - m).T)
    return np.asarray((half**2).sum(axis=0))


def _subset_moments(X: np.ndarray, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Means and covariances (divisor ``h``) of many subsets at once."""
    S = X[rows]
    m = S.mean(axis=1)
    C = S - m[:, None, :]
    return m, np.einsum("bhi,bhj->bij", C, C) / rows.shape[1]


def _batch_d2(X: np.ndarray, m: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Squared distances, one row per (centre, covariance) pair."""
    inv = np.linalg.inv(V)
    out = np.empty((m.shape[0], X.shape[0]))
    for b in range(m.shape[0]):
        D = X - m[b]
        out[b] = np.einsum("ni,ij,nj->n", D, inv[b], D)
    return out


def _elemental(
    X: np.ndarray, size: int, n_resample: int, rng: np.random.Generator
) -> Tuple[np.ndarray, str]:
    n = X.shape[0]
    if comb(n, size) <= max(_EXACT, 1):
        rows = np.array(list(combinations(range(n), size)), dtype=np.intp)
        return rows, "all elemental subsets"
    rows = np.array(
        [rng.choice(n, size=size, replace=False) for _ in range(n_resample)],
        dtype=np.intp,
    )
    return rows, "random elemental subsets"


def _usable(X: np.ndarray, rows: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Subsets whose covariance matrix is not (nearly) singular."""
    scale = np.maximum(X.var(axis=0), 1e-300)
    R = V / np.sqrt(np.outer(scale, scale))
    with np.errstate(all="ignore"):
        det = np.linalg.det(R)
    return np.asarray(np.isfinite(det) & (det > 1e-18))


# ---------------------------------------------------------------------------
# MCD
# ---------------------------------------------------------------------------


def _logdet(V: np.ndarray) -> np.ndarray:
    sign, val = np.linalg.slogdet(V)
    return np.asarray(np.where(sign > 0, val, -np.inf))


def _concentrate(
    X: np.ndarray, m: np.ndarray, V: np.ndarray, h: int, steps: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C-steps: refit on the ``h`` closest rows."""
    last = np.full(m.shape[0], np.inf)
    rows = np.zeros((m.shape[0], h), dtype=np.intp)
    for _ in range(steps):
        good = np.isfinite(_logdet(V))
        if not good.all():
            break
        rows = np.argpartition(_batch_d2(X, m, V), h - 1, axis=1)[:, :h]
        m, V = _subset_moments(X, rows)
        obj = _logdet(V)
        if np.all(last - obj <= 1e-13 * np.maximum(1.0, np.abs(obj))):
            last = obj
            break
        last = obj
    return m, V, last, rows


def _mcd_raw(
    X: np.ndarray, h: int, n_resample: int, rng: np.random.Generator, fn: str
) -> Tuple[np.ndarray, float, str]:
    """Rows of the ``h``-subset with the smallest covariance determinant."""
    n, p = X.shape
    if h >= n:
        return (
            np.arange(n),
            float(_logdet(_subset_moments(X, np.arange(n)[None])[1])[0]),
            ("all rows"),
        )
    if p == 1:  # the h-subset is a run of consecutive order statistics
        order = np.argsort(X[:, 0], kind="stable")
        x = X[order, 0] - np.median(X[:, 0])
        c1 = np.concatenate([[0.0], np.cumsum(x)])
        c2 = np.concatenate([[0.0], np.cumsum(x * x)])
        ss = (c2[h:] - c2[:-h]) - (c1[h:] - c1[:-h]) ** 2 / h
        j = int(np.argmin(ss))
        return order[j : j + h], float(np.log(max(ss[j] / h, 1e-300))), "exact"
    if comb(n, h) <= 5_000:
        best_rows, best_obj = None, np.inf
        every = np.array(list(combinations(range(n), h)), dtype=np.intp)
        obj = _logdet(_subset_moments(X, every)[1])
        j = int(np.argmin(obj))
        return every[j], float(obj[j]), "exact"
    starts, how = _elemental(X, p + 1, n_resample, rng)
    keep_m: List[np.ndarray] = []
    keep_V: List[np.ndarray] = []
    keep_o: List[np.ndarray] = []
    for block in np.array_split(starts, max(len(starts) // 1000, 1)):
        m, V = _subset_moments(X, block)
        ok = _usable(X, block, V)
        if not ok.any():
            continue
        m, V, obj, _ = _concentrate(X, m[ok], V[ok], h, 2)
        order = np.argsort(obj)[:10]
        keep_m.append(m[order])
        keep_V.append(V[order])
        keep_o.append(obj[order])
    if not keep_o:
        raise _singular(fn)
    o = np.concatenate(keep_o)
    _, order = np.unique(np.round(o, 10), return_index=True)
    order = order[:20]
    m, V = np.vstack(keep_m)[order], np.concatenate(keep_V)[order]
    best_rows, best_obj = None, np.inf
    for b in range(m.shape[0]):
        _, _, obj, rows = _concentrate(X, m[b : b + 1], V[b : b + 1], h, 500)
        if obj[0] < best_obj:
            best_rows, best_obj = rows[0], float(obj[0])
    if best_rows is None or not np.isfinite(best_obj):
        raise _singular(fn)
    return np.sort(best_rows), best_obj, how


def _singular(fn: str) -> IdentificationFailure:
    return IdentificationFailure(
        f"{fn}: at least half of the rows lie on a common hyperplane, so their "
        "covariance matrix is singular.",
        recovery_hint="Drop a variable that is (for most rows) a linear function "
        "of the others, or a mostly constant one.",
    )


def _reweight(
    X: np.ndarray,
    m: np.ndarray,
    V: np.ndarray,
    small: Optional[float],
    by_share: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classical moments of the rows within the 97.5% ellipsoid of ``(m, V)``,
    made consistent at the normal. ``by_share`` takes the factor of the share
    of rows kept instead of that of 97.5%."""
    from scipy.stats import chi2

    p = X.shape[1]
    keep = _d2(X, m, V) <= chi2.ppf(_CUT, p)
    Y = X[keep]
    W = np.atleast_2d(np.cov(Y, rowvar=False))
    if not keep.all():
        share = float(keep.mean()) if by_share else _CUT
        W = W * _consistency(p, share) * (1.0 if small is None else small)
    return Y.mean(axis=0), W, keep.astype(float)


# ---------------------------------------------------------------------------
# MVE
# ---------------------------------------------------------------------------


def _enclosing_ellipsoid(
    X: np.ndarray, tol: float = 1e-10
) -> Tuple[np.ndarray, np.ndarray]:
    """Smallest ellipsoid ``(x - c)' V^-1 (x - c) <= 1`` around the rows.

    The dual is a D-optimal design: weights ``u`` on the rows that maximise
    the determinant of ``sum u q q'``, ``q = (x, 1)``. Vertex exchange steps
    (Khachiyan, with away steps) find the support, Newton steps on it the
    weights.
    """
    n, p = X.shape
    Q = np.column_stack([X, np.ones(n)])
    d = p + 1
    # start from the rows with the largest Mahalanobis distances, a choice that
    # does not depend on the coordinate system
    dist = _d2(X, X.mean(axis=0), np.cov(X.T, bias=True).reshape(p, p))
    ends = np.sort(np.argsort(-dist, kind="stable")[: min(3 * d, n)])
    u = np.zeros(n)
    u[ends] = 1.0 / ends.size
    if _matrix_rank(Q[ends]) < d:
        u = np.full(n, 1.0 / n)
    for _ in range(60):
        M = np.linalg.inv((Q * u[:, None]).T @ Q)
        g = np.einsum("ni,ni->n", Q @ M, Q)
        for _ in range(200):
            up = int(np.argmax(g))
            down = int(np.argmin(np.where(u > 0, g, np.inf)))
            if g[up] - d <= tol * d and d - g[down] <= tol * d:
                break
            j = up if g[up] - d >= d - g[down] else down
            step = (g[j] - d) / (d * (g[j] - 1.0))
            step = max(step, -u[j] / (1.0 - u[j]))
            u = (1.0 - step) * u
            u[j] = max(u[j] + step, 0.0)
            q = M @ Q[j]
            r = step / (1.0 - step)
            f = r / (1.0 + r * g[j])
            g = (g - f * (Q @ q) ** 2) / (1.0 - step)
            M = (M - f * np.outer(q, q)) / (1.0 - step)
        if g.max() - d <= tol * d and d - g[u > 0].min() <= tol * d:
            break
        u = _newton_weights(Q, u, d)
    c = u @ X
    D = X - c
    V = p * (D * u[:, None]).T @ D
    # make sure every row is inside to the last digit
    return c, V * float(_d2(X, c, V).max())


def _newton_weights(Q: np.ndarray, u: np.ndarray, d: int) -> np.ndarray:
    """Newton steps for the design weights with the current support."""
    u = np.where(u > 1e-3 / d, u, 0.0)
    u = u / u.sum()
    for _ in range(30):
        on = np.flatnonzero(u > 0)
        q = Q[on]
        try:
            G = q @ np.linalg.solve((q * u[on, None]).T @ q, q.T)
        except np.linalg.LinAlgError:
            break
        grad = np.diag(G) - d
        k = on.size
        K = np.zeros((k + 1, k + 1))
        K[:k, :k] = G**2
        K[:k, k] = K[k, :k] = 1.0
        step = np.linalg.lstsq(K, np.append(grad, 0.0), rcond=1e-12)[0][:k]
        neg = step < 0
        t = min(1.0, float(np.min(-u[on][neg] / step[neg]))) if neg.any() else 1.0
        new = u.copy()
        new[on] = np.maximum(u[on] + t * step, 0.0)
        new[new < 1e-14] = 0.0
        u = new / new.sum()
        if t == 1.0 and float(np.abs(step).max()) < 1e-13:
            break
    return u


def _mve_raw(
    X: np.ndarray, h: int, n_resample: int, rng: np.random.Generator, fn: str
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, str]:
    """Smallest ellipsoid found that covers ``h`` rows; ``log sqrt(det)``."""
    p = X.shape[1]
    starts, how = _elemental(X, p + 1, n_resample, rng)
    cand: List[Tuple[float, np.ndarray]] = []
    for block in np.array_split(starts, max(len(starts) // 1000, 1)):
        m, V = _subset_moments(X, block)
        ok = _usable(X, block, V)
        if not ok.any():
            continue
        m, V = m[ok], V[ok]
        D = _batch_d2(X, m, V)
        rows = np.argpartition(D, h - 1, axis=1)[:, :h]
        r2 = np.take_along_axis(D, rows, axis=1).max(axis=1)
        vol = 0.5 * _logdet(V) + 0.5 * p * np.log(r2)
        for b in np.argsort(vol)[:10]:
            cand.append((float(vol[b]), np.sort(rows[b])))
    if not cand:
        raise _singular(fn)
    cand.sort(key=lambda item: item[0])
    seen = set()
    best: Any = None
    for _, rows in cand:
        key = rows.tobytes()
        if key in seen:
            continue
        seen.add(key)
        last = np.inf
        for _ in range(100):
            c, V = _enclosing_ellipsoid(X[rows], tol=1e-4)
            vol = 0.5 * float(_logdet(V[None])[0])
            if vol >= last - 1e-9:
                break
            last = vol
            if best is None or vol < best[0]:
                best = (vol, rows)
            rows = np.sort(np.argpartition(_d2(X, c, V), h - 1)[:h])
        if len(seen) >= (20 if h * p <= 500 else 5):
            break
    rows = best[1]
    for _ in range(100):  # settle the best one to full precision
        c, V = _enclosing_ellipsoid(X[rows])
        new = np.sort(np.argpartition(_d2(X, c, V), h - 1)[:h])
        if np.array_equal(new, rows):
            break
        a, B = _enclosing_ellipsoid(X[new])
        if _logdet(B[None])[0] >= _logdet(V[None])[0] - 1e-12:
            break
        rows = new
    return c, V, 0.5 * float(_logdet(V[None])[0]), rows, how


# ---------------------------------------------------------------------------
# OGK
# ---------------------------------------------------------------------------


def tau_scale(x: np.ndarray, c1: float = 4.5, c2: float = 3.0) -> Tuple[float, float]:
    """Location and scale of Maronna and Zamar (2002): a weighted mean and a
    truncated second moment around it, consistent at the normal."""
    from scipy.stats import norm

    med = float(np.median(x))
    s0 = float(np.median(np.abs(x - med)))
    if not s0 > 0:
        return med, 0.0
    u = (x - med) / (s0 * c1)
    w = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)
    mu = float(w @ x / w.sum())
    r = np.minimum(((x - mu) / s0) ** 2, c2**2)
    b = c2 * float(norm.ppf(0.75))
    # E min(Z^2, b^2) for a standard normal Z
    e = 2 * ((1 - b * b) * norm.cdf(b) - b * norm.pdf(b) + b * b) - 1
    return mu, s0 * float(np.sqrt(r.mean() / e))


def _ogk(
    X: np.ndarray, n_iter: int, fn: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthogonalised Gnanadesikan-Kettenring estimate and the squared
    distances in its principal axes."""
    n, p = X.shape
    Y = X
    maps: List[np.ndarray] = []
    for _ in range(n_iter):
        s = np.array([tau_scale(Y[:, j])[1] for j in range(p)])
        if not np.all(s > 0):
            raise _singular(fn)
        Y = Y / s
        U = np.eye(p)
        for i in range(p):
            for j in range(i):
                a = tau_scale(Y[:, i] + Y[:, j])[1]
                b = tau_scale(Y[:, i] - Y[:, j])[1]
                U[i, j] = U[j, i] = 0.25 * (a * a - b * b)
        _, E = np.linalg.eigh(U)
        Y = Y @ E
        maps.append(s[:, None] * E)
    ms = np.array([tau_scale(Y[:, j]) for j in range(p)])
    if not np.all(ms[:, 1] > 0):
        raise _singular(fn)
    d2 = (((Y - ms[:, 0]) / ms[:, 1]) ** 2).sum(axis=1)
    m, V = ms[:, 0], np.diag(ms[:, 1] ** 2)
    for A in maps[::-1]:
        m, V = A @ m, A @ V @ A.T
    return m, V, d2


# ---------------------------------------------------------------------------
# S, MM, M
# ---------------------------------------------------------------------------


def _s_scale(d: np.ndarray, c: float, b: float, s: float, tol: float = 1e-14) -> float:
    """Solution of ``mean rho(d / s) = b``: a few fixed-point steps, then
    Newton on ``log s``."""
    for it in range(200):
        r = float(rf.biweight_rho(d / s, c).mean()) / b
        new = s * float(np.sqrt(r))
        if it > 1:
            u = d / s
            slope = float((rf.biweight_weight(u, c) * u * u).mean()) / b
            if slope > 0:
                new = s * float(np.exp(np.clip((r - 1.0) / slope, -0.5, 0.5)))
        if abs(new - s) <= tol * s:
            return new
        s = new
    from scipy.optimize import brentq

    return float(
        brentq(
            lambda t: rf.biweight_rho(d / t, c).mean() - b, 0.1 * s, 10 * s, xtol=1e-14
        )
    )


def _unit(V: np.ndarray) -> np.ndarray:
    """``V`` scaled to determinant one."""
    p = V.shape[0]
    return np.asarray(V * float(np.exp(-_logdet(V[None])[0] / p)))


def _s_iterate(
    X: np.ndarray, m: np.ndarray, V: np.ndarray, c: float, b: float, steps: int
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    tol = 1e-14 if steps > 2 else 1e-4
    V = _unit(V)
    d = np.sqrt(_d2(X, m, V))
    s = _s_scale(d, c, b, float(np.median(d)) / np.sqrt(X.shape[1]) + 1e-300, tol)
    for _ in range(steps):
        w = rf.biweight_weight(d / s, c)
        new_m = w @ X / w.sum()
        D = X - new_m
        new_V = (D * w[:, None]).T @ D
        if not np.isfinite(_logdet(new_V[None])[0]):
            break
        new_V = _unit(new_V)
        d = np.sqrt(_d2(X, new_m, new_V))
        new_s = _s_scale(d, c, b, s, tol)
        moved = float(np.abs(new_V - V).max() + np.abs(new_m - m).max() / s)
        m, V, s = new_m, new_V, new_s
        if moved < 1e-12:
            return m, V, s, True
    return m, V, s, steps < 50


def _s_estimate(
    X: np.ndarray, breakdown: float, n_resample: int, rng: np.random.Generator, fn: str
) -> Tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Biweight S-estimator by fast resampling: centre, unit-determinant
    shape, scale, tuning constant."""
    n, p = X.shape
    c, b = rf.biweight_s_constants(p, breakdown)
    starts, _ = _elemental(X, p + 1, n_resample, rng)
    if len(starts) > n_resample:
        starts = starts[rng.choice(len(starts), size=n_resample, replace=False)]
    m, V = _subset_moments(X, starts)
    ok = _usable(X, starts, V)
    if not ok.any():
        raise _singular(fn)
    m, V = m[ok], V[ok]
    # two C-steps bring the starts towards the bulk of the data
    m, V, _, _ = _concentrate(X, m, V, (n + p + 1) // 2, 2)
    runs = []
    for k in range(m.shape[0]):
        if not np.isfinite(_logdet(V[k : k + 1])[0]):
            continue
        a, B, s, _ = _s_iterate(X, m[k], V[k], c, b, 2)
        runs.append((s, a, B))
    if not runs:
        raise _singular(fn)
    runs.sort(key=lambda r: r[0])
    best: Any = None
    for s, a, B in runs[:5]:
        a, B, s, conv = _s_iterate(X, a, B, c, b, 2000)
        if best is None or s < best[2]:
            best = (a, B, s, conv)
    return best[0], best[1], best[2], c, bool(best[3])


def _mm_steps(
    X: np.ndarray, m: np.ndarray, V: np.ndarray, s: float, c: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """M-steps for location and shape with the scale held at ``s``."""
    for _ in range(2000):
        w = rf.biweight_weight(np.sqrt(_d2(X, m, V)) / s, c)
        new_m = w @ X / w.sum()
        D = X - new_m
        new_V = _unit((D * w[:, None]).T @ D)
        moved = float(np.abs(new_V - V).max() + np.abs(new_m - m).max() / s)
        m, V = new_m, new_V
        if moved < 1e-12:
            return m, V, w, True
    return m, V, w, False


def _tbiweight(
    X: np.ndarray, m: np.ndarray, V: np.ndarray, breakdown: float, reject: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Rocke's constrained M-estimator with the translated biweight; each step
    sets the middle distance, the ``h``-th smallest with ``h = (n + p + 1) //
    2``, to the ``h / (n + 1)`` quantile of the chi distribution."""
    from scipy.stats import chi

    n, p = X.shape
    c, M = rf.tbiweight_constants(p, breakdown, reject)
    h = (n + p + 1) // 2
    centre = float(chi.ppf(h / (n + 1.0), p))
    conv = False
    for _ in range(2000):
        d = np.sqrt(_d2(X, m, V))
        d = d * centre / float(np.partition(d, h - 1)[h - 1])
        w = rf.tbiweight_weight(d, c, M)
        new_m = w @ X / w.sum()
        D = X - new_m
        new_V = p * (D * w[:, None]).T @ D / float(w @ d**2)
        moved = float(np.abs(new_V - V).max() / np.abs(V).max()) + float(
            np.abs(new_m - m).max() / np.sqrt(np.diag(V).max())
        )
        m, V = new_m, new_V
        if moved < 1e-12:
            conv = True
            break
    return m, V, w, conv


def _t_scatter(
    X: np.ndarray, df: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Maximum likelihood for the multivariate t with known ``df``."""
    n, p = X.shape
    m, V = X.mean(axis=0), np.atleast_2d(np.cov(X, rowvar=False, ddof=0))
    for _ in range(20_000):
        w = (df + p) / (df + _d2(X, m, V))
        new_m = w @ X / w.sum()
        D = X - new_m
        # dividing by sum(w) has the same fixed point and converges faster
        new_V = (D * w[:, None]).T @ D / w.sum()
        moved = float(np.abs(new_V - V).max() / np.abs(V).max()) + float(
            np.abs(new_m - m).max() / np.sqrt(np.diag(V).max())
        )
        m, V = new_m, new_V
        if moved < 1e-13:
            return m, V, w, True
    return m, V, w, False


# ---------------------------------------------------------------------------
# Stahel-Donoho
# ---------------------------------------------------------------------------


def _directions(
    X: np.ndarray, n_resample: int, rng: np.random.Generator
) -> Tuple[np.ndarray, str]:
    """Normals of the hyperplanes through ``p`` rows."""
    n, p = X.shape
    rows, how = _elemental(X, p, n_resample, rng)
    P = X[rows]
    D = P[:, 1:, :] - P[:, :1, :]
    # the null direction of the p - 1 differences
    _, sv, Vt = np.linalg.svd(D, full_matrices=True)
    # rows that are equal up to rounding leave no direction
    spread = float(np.ptp(X, axis=0).max())
    full = sv[:, -1] > 1e-10 * np.maximum(sv[:, 0], spread) if p > 1 else True
    return np.asarray(Vt[:, -1, :][full] if p > 1 else np.ones((1, 1))), how


def _sde(
    X: np.ndarray, n_resample: int, rng: np.random.Generator, fn: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stahel-Donoho: mean and covariance with the same weights, a function of
    the worst univariate outlyingness (Maronna and Yohai 1995)."""
    from scipy.stats import chi2

    p = X.shape[1]
    A, _ = _directions(X, n_resample, rng)
    out = np.zeros(X.shape[0])
    for block in np.array_split(A, max(len(A) // 500, 1)):
        Z = X @ block.T
        med = np.median(Z, axis=0)
        mad = np.median(np.abs(Z - med), axis=0)
        ok = mad > 1e-12 * np.maximum(np.abs(Z).max(axis=0), 1e-300)
        if not ok.all():
            raise _singular(fn)
        out = np.maximum(
            out, np.max(np.abs(Z - med) / (1.4826022185056018 * mad), axis=1)
        )
    c = min(float(np.sqrt(chi2.ppf(0.5, p))), 4.0)
    w = np.where(out <= c, 1.0, (c / np.maximum(out, c)) ** 2)
    m = w @ X / w.sum()
    D = X - m
    V = (D * w[:, None]).T @ D / w.sum()
    # consistent at the normal through the median distance
    V = V * float(np.median(_d2(X, m, V)) / chi2.ppf(0.5, p))
    return m, V, w, out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
