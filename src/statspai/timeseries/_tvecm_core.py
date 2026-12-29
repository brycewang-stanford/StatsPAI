"""Search kernels of the threshold error-correction model (``sp.tvecm``,
``sp.tvecm_test``).

``Y`` holds the differences, ``w`` the lagged equilibrium error, ``Z`` the
constant and the lagged differences. Observations are sorted by ``w``; the
cross products of the lower and the upper regime at every candidate cut
are cumulative sums from either end, so a search costs one batch of small
linear solves. What is reported is refitted by least squares.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core._linalg import lstsq as _lstsq


def differences(
    levels: np.ndarray, lags: int, constant: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(Y, L, Z)``: differences at ``t``, levels at ``t-1`` and the
    constant with ``lags`` lagged differences."""
    d = np.diff(levels, axis=0)
    n = d.shape[0]
    Y = d[lags:]
    L = levels[lags : lags + Y.shape[0]]
    blocks: List[np.ndarray] = [np.ones((Y.shape[0], 1))] if constant else []
    blocks += [d[lags - j : n - j] for j in range(1, lags + 1)]
    Z = np.hstack(blocks) if blocks else np.empty((Y.shape[0], 0))
    return Y, L, Z


def _partial(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    if Z.shape[1] == 0:
        return A
    q, _ = np.linalg.qr(Z)
    return np.asarray(A - q @ (q.T @ A))


def linear_beta(
    Y: np.ndarray, L: np.ndarray, Z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood cointegrating vector for rank one, normalised on
    the first series (``w = y1 - b' y2``), and the standard errors of
    ``b``."""
    R0, R1 = _partial(Y, Z), _partial(L, Z)
    T = Y.shape[0]
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    C = np.linalg.cholesky(S11)
    Ci = np.linalg.inv(C)
    M = Ci @ S01.T @ np.linalg.solve(S00, S01) @ Ci.T
    _, vec = np.linalg.eigh((M + M.T) / 2.0)
    v = Ci.T @ vec[:, -1]
    v = v / v[0]
    alpha = S01 @ v / float(v @ S11 @ v)
    omega = S00 - np.outer(alpha, alpha) * float(v @ S11 @ v)
    info = float(alpha @ np.linalg.solve(omega, alpha))
    cov = np.linalg.inv(S11[1:, 1:]) / (T * info)
    return -v[1:], np.sqrt(np.diag(cov))


def candidate_indices(
    w_sorted: np.ndarray, trim: float, min_obs: int, n_grid: Optional[int]
) -> np.ndarray:
    """Sizes of the lower regime to try: at least ``trim`` of the sample
    on each side, the last element of a run of ties, thinned to ``n_grid``
    evenly spaced ranks when there are more."""
    n = w_sorted.size
    low = max(int(np.ceil(trim * n - 1e-9)), min_obs, 1)
    i: np.ndarray = np.arange(low, n - low + 1)
    i = i[i < n]
    i = i[w_sorted[i - 1] < w_sorted[i]]
    if n_grid is not None and i.size > n_grid:
        i = i[np.unique(np.round(np.linspace(0, i.size - 1, n_grid)).astype(int))]
    return np.asarray(i, dtype=int)


def _cum(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.cumsum(np.einsum("ti,tj->tij", A, B), axis=0)


class Sorted:
    """Cumulative cross products for one cointegrating vector."""

    def __init__(
        self, Y: np.ndarray, w: np.ndarray, Z: np.ndarray, common: str
    ) -> None:
        self.order = np.argsort(w, kind="stable")
        self.w = w[self.order]
        self.Y = Y[self.order]
        self.Z = Z[self.order]
        self.T, self.k = Y.shape
        self.common = common
        # scaled columns: the search is free of units
        sy = self.Y.std(axis=0)
        self.sy = np.where(sy > 0, sy, 1.0)
        self.Ys = self.Y / self.sy
        sw = float(np.sqrt(np.mean(self.w**2)))
        self.ws = self.w / (sw if sw > 0 else 1.0)
        sz = np.sqrt(np.mean(self.Z**2, axis=0))
        self.Zs = self.Z / np.where(sz > 0, sz, 1.0)
        if common == "all":
            X = np.column_stack([self.ws, self.Zs])
            self.X = X
            self.xx, self.xy = _cum(X, X), _cum(X, self.Ys)
            self.yy = _cum(self.Ys, self.Ys)
            self.xx_r = _cum(X[::-1], X[::-1])
            self.xy_r = _cum(X[::-1], self.Ys[::-1])
            self.yy_r = _cum(self.Ys[::-1], self.Ys[::-1])
        else:
            W = self.ws[:, None]
            self.Yt = _partial(self.Ys, self.Zs)
            if self.Zs.shape[1]:
                q, _ = np.linalg.qr(self.Zs)
            else:
                q = np.zeros((self.T, 1))
            self.za = np.cumsum(q * W, axis=0)
            self.za_r = np.cumsum((q * W)[::-1], axis=0)
            self.aa = np.cumsum(self.ws**2)
            self.aa_r = np.cumsum(self.ws[::-1] ** 2)
            self.ay = np.cumsum(W * self.Yt, axis=0)
            self.ay_r = np.cumsum((W * self.Yt)[::-1], axis=0)
            self.syy = self.Yt.T @ self.Yt

    # -- residual cross products -------------------------------------
    @staticmethod
    def _schur(xx: np.ndarray, xy: np.ndarray, yy: np.ndarray) -> np.ndarray:
        return np.asarray(yy - np.swapaxes(xy, 1, 2) @ np.linalg.solve(xx, xy))

    def low(self, i: np.ndarray) -> np.ndarray:
        return self._schur(self.xx[i - 1], self.xy[i - 1], self.yy[i - 1])

    def high(self, i: np.ndarray) -> np.ndarray:
        m = self.T - i
        return self._schur(self.xx_r[m - 1], self.xy_r[m - 1], self.yy_r[m - 1])

    def middle(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return self._schur(
            self.xx[j - 1] - self.xx[i - 1],
            self.xy[j - 1] - self.xy[i - 1],
            self.yy[j - 1] - self.yy[i - 1],
        )

    def ect_gain(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Reduction of the residual cross products from ``w 1(low)`` and
        ``w 1(high)`` given the common regressors."""
        m = self.T - j
        za, zb = self.za[i - 1], self.za_r[m - 1]
        aa = self.aa[i - 1] - np.sum(za * za, axis=1)
        bb = self.aa_r[m - 1] - np.sum(zb * zb, axis=1)
        ab = -np.sum(za * zb, axis=1)
        ya, yb = self.ay[i - 1], self.ay_r[m - 1]
        det = aa * bb - ab * ab
        det = np.where(det > 1e-12 * aa * bb, det, np.nan)
        out = (
            (bb / det)[:, None, None] * (ya[:, :, None] * ya[:, None, :])
            + (aa / det)[:, None, None] * (yb[:, :, None] * yb[:, None, :])
            - (ab / det)[:, None, None]
            * (ya[:, :, None] * yb[:, None, :] + yb[:, :, None] * ya[:, None, :])
        )
        return np.asarray(out)

    def residual(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Residual cross products with cuts ``i <= j`` (two regimes when
        they are equal)."""
        if self.common == "ect":
            return np.asarray(self.syy - self.ect_gain(i, j))
        S: np.ndarray = self.low(i) + self.high(j)
        two = j > i
        if np.any(two):
            S = S.copy()
            S[two] = S[two] + self.middle(i[two], j[two])
        return S

    def criterion(self, S: np.ndarray, kind: str) -> np.ndarray:
        if kind == "ssr":
            return np.asarray(np.einsum("mii,i->m", S, self.sy**2))
        sign, ld = np.linalg.slogdet(S / self.T)
        out = np.where(sign > 0, ld, np.inf) + 2.0 * np.log(self.sy).sum()
        return np.where(np.isfinite(out), out, np.inf)


def search(
    s: Sorted, n_thresholds: int, trim: float, min_obs: int, n_grid: int, kind: str
) -> Optional[Dict[str, Any]]:
    """Best cut(s) for one cointegrating vector."""
    full = candidate_indices(s.w, trim, min_obs, None)
    thin = candidate_indices(s.w, trim, min_obs, n_grid)
    if full.size == 0:
        return None
    gap = max(int(np.ceil(trim * s.T - 1e-9)), min_obs)

    def value(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return s.criterion(s.residual(i, j), kind)

    if n_thresholds == 1:
        cuts = full if full.size <= 4 * n_grid else thin
        v = value(cuts, cuts)
        b = int(np.nanargmin(v))
        if cuts is thin:  # every observed value around the best grid point
            lo, hi = thin[max(b - 1, 0)], thin[min(b + 1, thin.size - 1)]
            cuts = full[(full >= lo) & (full <= hi)]
            v = value(cuts, cuts)
            b = int(np.nanargmin(v))
        return {"cuts": [int(cuts[b])], "value": float(v[b])}
    ii, jj = np.meshgrid(thin, thin, indexing="ij")
    keep = jj - ii >= gap
    i, j = ii[keep], jj[keep]
    if i.size == 0:
        return None
    best_v, best = np.inf, (0, 0)
    for part in np.array_split(np.arange(i.size), max(1, i.size // 20000)):
        v = value(i[part], j[part])
        b = int(np.nanargmin(v))
        if v[b] < best_v:
            best_v, best = float(v[b]), (int(i[part][b]), int(j[part][b]))
    a, c = best
    for _ in range(50):  # each threshold in turn over all observed values
        cand = full[c - full >= gap]
        v = value(cand, np.full(cand.size, c))
        a_new = int(cand[int(np.nanargmin(v))])
        cand = full[full - a_new >= gap]
        v = value(np.full(cand.size, a_new), cand)
        c_new = int(cand[int(np.nanargmin(v))])
        val = float(np.nanmin(v))
        if (a_new, c_new) == (a, c):
            break
        a, c = a_new, c_new
        best_v = min(best_v, val)
    return {"cuts": [a, c], "value": best_v}


def ols(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    B = _lstsq(X, Y, rcond=None)[0]
    return B, Y - X @ B


def difference_names(names: List[str], lags: int, constant: bool) -> List[str]:
    """``_cons``, ``LD.a``, ``LD.b``, ``L2D.a`` ... (Stata's operators)."""
    out = ["_cons"] if constant else []
    for j in range(1, lags + 1):
        op = "LD" if j == 1 else f"L{j}D"
        out += [f"{op}.{v}" for v in names]
    return out
