"""Local regression engine of ``sp.loess``.

The estimate at a point is linear in the outcome; :meth:`Loess.operator`
returns those weights, either from a local fit at each point (*direct*) or,
with one regressor, by cubic blending of the values and slopes of local
fits at the vertices of a k-d tree (*interpolate*,
[@cleveland1991computational]).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

__all__ = ["Loess", "trimmed_scale", "tree_vertices"]

_BLOCK = 1_500_000


def trimmed_scale(x: np.ndarray) -> np.ndarray:
    """Standard deviation of each column without its 10% smallest and 10%
    largest values (R's ``normalize``)."""
    n = x.shape[0]
    k = -(-n // 10)  # a tenth of the rows, rounded up
    s = np.sort(x, axis=0)[k : n - k]
    return np.asarray(np.std(s, axis=0, ddof=1))


def tree_vertices(x: np.ndarray, most: int) -> np.ndarray:
    """Cut points of the k-d tree of one variable, ends included.

    A cell of more than ``most`` observations is cut at the observation in
    its middle, or at the nearest place where neighbours differ; the ends
    lie half a percent of the range outside the data."""
    s = np.sort(x)
    margin = 0.005 * max(s[-1] - s[0], 1e-10 * max(abs(s[0]), abs(s[-1])) + 1e-30)
    ends = (float(s[0] - margin), float(s[-1] + margin))
    cuts: List[float] = []
    cells = [(0, s.size - 1, ends[0], ends[1])]
    while cells:
        lo, hi, a, b = cells.pop()
        if hi - lo + 1 <= most:
            continue
        m = (lo + hi + 2) // 2 - 1
        for off in _offsets(hi - lo + 1):
            if lo <= m + off < hi and s[m + off] != s[m + off + 1]:
                m += off
                break
        t = float(s[m])
        if t <= a or t >= b:
            continue
        cuts.append(t)
        cells += [(lo, m, a, t), (m + 1, hi, t, b)]
    return np.array([ends[0], *sorted(cuts), ends[1]])


def _offsets(size: int) -> List[int]:
    out = [0]
    for k in range(1, size):
        out += [k, -k]
    return out


class Loess:
    """Local polynomial of degree 0, 1 or 2 with nearest-neighbour tricube
    weights in (scaled) ``x``, an ``(n, p)`` matrix."""

    def __init__(
        self,
        x: np.ndarray,
        prior: np.ndarray,
        span: float,
        degree: int,
        vertices: Optional[np.ndarray] = None,
    ) -> None:
        self.x, self.prior, self.degree = x, prior, degree
        self.n, self.p = x.shape
        self.vertices = vertices
        self.q = min(self.n, int(np.floor(self.n * span + 1e-5)))
        # with span > 1 the farthest observation is moved out
        self.stretch = max(1.0, span) ** 0.5
        self.cols = 1 + (self.p if degree >= 1 else 0)
        if degree == 2:
            self.cols += self.p * (self.p + 1) // 2

    def _design(self, z: np.ndarray) -> np.ndarray:
        cols = [np.ones(z.shape[:-1])]
        if self.degree >= 1:
            cols += [z[..., j] for j in range(self.p)]
        if self.degree == 2:
            cols += [
                z[..., j] * z[..., k] for j in range(self.p) for k in range(j, self.p)
            ]
        return np.stack(cols, axis=-1)

    def local(
        self, x0: np.ndarray, robust: Optional[np.ndarray], slopes: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Rows ``L`` with ``fit(x0) = L y`` and, for one regressor, the rows
        of its slope. A row is missing where the fit is not identified."""
        m = x0.shape[0]
        L = np.empty((m, self.n))
        S = np.empty((m, self.n)) if slopes else None
        w = self.prior if robust is None else self.prior * robust
        step = max(1, _BLOCK // (self.n * self.cols))
        for i in range(0, m, step):
            sl = slice(i, i + step)
            z = self.x[None, :, :] - x0[sl, None, :]
            d = np.sqrt(np.sum(z * z, axis=2))
            h = np.partition(d, self.q - 1, axis=1)[:, self.q - 1] * self.stretch
            h = np.where(h > 0, h, np.nan)
            with np.errstate(invalid="ignore"):
                r = d / h[:, None]
                k = np.where(r < 0.999, (1.0 - r**3) ** 3, 0.0)
            k = np.where(r <= 0.001, 1.0, k) * w
            k = np.where(np.isfinite(h)[:, None], k, (d == 0.0) * w)
            unit = np.where(np.isfinite(h), h, 1.0)
            Z = self._design(z / unit[:, None, None])
            rows = self._rows(k, Z, 2 if slopes else 1)
            L[sl] = k * np.einsum("mnp,mp->mn", Z, rows[:, 0])
            if S is not None:
                S[sl] = k * np.einsum("mnp,mp->mn", Z, rows[:, 1]) / unit[:, None]
        return L, S

    def _rows(self, k: np.ndarray, Z: np.ndarray, want: int) -> np.ndarray:
        """First ``want`` rows of ``(Z'KZ)^-`` (pseudo-inverse where the
        local design is collinear, as at tied values), by the SVD of
        ``K^1/2 Z`` with columns scaled to length one."""
        A = np.sqrt(k)[:, :, None] * Z
        size = np.sqrt(np.sum(A * A, axis=1))
        size = np.where(size > 0, size, 1.0)
        _, s, Vt = np.linalg.svd(A / size[:, None, :], full_matrices=False)
        keep = s > 1e-7 * s[:, :1]
        inv = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0) ** 2
        rows = np.einsum("mkp,mk,mkq->mpq", Vt, inv, Vt)[:, :want]
        rows = rows / size[:, :want, None] / size[:, None, :]
        if want > rows.shape[1]:  # local mean: no slope
            rows = np.concatenate([rows, np.zeros_like(rows[:, :1])], axis=1)
        return np.asarray(np.where(s[:, :1, None] > 0, rows, np.nan))

    def _blend(self, t: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Cell of each point and its cubic Hermite weights on the values
        and slopes at the two ends; missing outside the tree."""
        v = self.vertices
        assert v is not None
        j = np.clip(np.searchsorted(v, t, side="left") - 1, 0, v.size - 2)
        h = v[j + 1] - v[j]
        u = np.where((t < v[0]) | (t > v[-1]), np.nan, (t - v[j]) / h)
        return j, [
            (1.0 - u) ** 2 * (1.0 + 2.0 * u),
            u**2 * (3.0 - 2.0 * u),
            u * (1.0 - u) ** 2 * h,
            -(u**2) * (1.0 - u) * h,
        ]

    def operator(self, x0: np.ndarray, robust: Optional[np.ndarray]) -> np.ndarray:
        """``(m, n)`` matrix that maps the outcome to the surface at ``x0``."""
        if self.vertices is None:
            return self.local(x0, robust)[0]
        L, S = self.local(self.vertices[:, None], robust, slopes=True)
        assert S is not None
        j, c = self._blend(x0[:, 0])
        out = c[0][:, None] * L[j] + c[1][:, None] * L[j + 1]
        out += c[2][:, None] * S[j] + c[3][:, None] * S[j + 1]
        return np.asarray(out)

    def surface(
        self, x0: np.ndarray, y: np.ndarray, robust: Optional[np.ndarray]
    ) -> np.ndarray:
        """``operator(x0) @ y`` without holding the matrix."""
        if self.vertices is None:
            step = max(1, _BLOCK // self.n)
            parts = [
                self.local(x0[i : i + step], robust)[0] @ y
                for i in range(0, x0.shape[0], step)
            ]
            return np.concatenate(parts) if parts else np.zeros(0)
        L, S = self.local(self.vertices[:, None], robust, slopes=True)
        assert S is not None
        j, c = self._blend(x0[:, 0])
        val, slope = L @ y, S @ y
        return np.asarray(
            c[0] * val[j] + c[1] * val[j + 1] + c[2] * slope[j] + c[3] * slope[j + 1]
        )
