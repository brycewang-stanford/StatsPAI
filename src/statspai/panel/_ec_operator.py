"""The error-components covariance of an unbalanced (or balanced) panel.

``V = s2_e (I + r_u Z Z' + r_l D D')`` with ``Z`` the unit and ``D`` the
period indicators, ``r_u = s2_u / s2_e`` and ``r_l = s2_l / s2_e``. Nothing
here forms an ``n x n`` matrix: the unit part is inverted in closed form
(``I - g_i 11'`` within a unit) and the period part by a ``T x T`` problem
(Woodbury), so the cost is ``O(n + N T + T^3)``. When there are more
periods than units the two roles are swapped.

:class:`ErrorComponents` gives ``V^-1 M`` and ``V^-1/2 M`` (both up to
``s2_e``) and the log determinant; :class:`TwoWayWithin` the projection off
the unit and the period indicators on an unbalanced panel (Wansbeek and
Kapteyn 1989). Both are used by :mod:`._re_iterated`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["ErrorComponents", "TwoWayWithin", "group_sum"]


def group_sum(M: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Sum of the rows of ``M`` within each group, one row per group."""
    if M.ndim == 1:
        return np.bincount(codes, weights=M, minlength=n_groups)
    if M.shape[1] == 0:
        return np.zeros((n_groups, 0))
    return np.column_stack(
        [np.bincount(codes, weights=col, minlength=n_groups) for col in M.T]
    )


class ErrorComponents:
    """``V / s2_e = I + r_u Z Z' + r_l D D'`` for given variance ratios."""

    def __init__(
        self,
        unit: np.ndarray,
        period: np.ndarray,
        r_u: float,
        r_l: float = 0.0,
    ) -> None:
        self.n = len(unit)
        N, T = int(unit.max()) + 1, int(period.max()) + 1
        # closed form on the first factor, dense on the second: let the
        # second be the one with fewer levels
        self._swapped = T > N
        if not self._swapped:
            a, b, ra, rb, A, B = unit, period, r_u, r_l, N, T
        else:
            a, b, ra, rb, A, B = period, unit, r_l, r_u, T, N
        self._a, self._b, self._A, self._B = a, b, A, B
        self._ra, self._rb = float(ra), float(rb)
        na = np.bincount(a, minlength=A).astype(float)
        self._na = na
        self._g = self._ra / (1.0 + self._ra * na)
        self._theta = 1.0 - 1.0 / np.sqrt(1.0 + self._ra * na)
        self.logdet = float(np.sum(np.log1p(self._ra * na)))
        self._K = self._W = None
        counts = np.zeros((A, B))
        np.add.at(counts, (a, b), 1.0)
        # D' V1^-1 D
        inner = np.diag(counts.sum(axis=0)) - counts.T @ (self._g[:, None] * counts)
        self._counts, self._inner = counts, inner
        if self._rb > 0.0:
            lam, U = np.linalg.eigh(self._rb * inner)
            lam = np.clip(lam, 0.0, None)
            self.logdet += float(np.sum(np.log1p(lam)))
            self._W = (U / (1.0 + lam)) @ U.T
            small = lam < 1e-8
            safe = np.where(small, 1.0, lam)
            weight = np.where(
                small, 0.5 - 0.375 * lam, (1.0 - 1.0 / np.sqrt(1.0 + safe)) / safe
            )
            self._K = (U * weight) @ U.T

    def _v1_solve(self, M: np.ndarray) -> np.ndarray:
        s = group_sum(M, self._a, self._A)
        g = self._g if M.ndim == 1 else self._g[:, None]
        return np.asarray(M - (g * s)[self._a], dtype=float)

    def _v1_half(self, M: np.ndarray) -> np.ndarray:
        s = group_sum(M, self._a, self._A)
        w = self._theta / self._na
        return np.asarray(
            M - ((w if M.ndim == 1 else w[:, None]) * s)[self._a], dtype=float
        )

    def solve(self, M: np.ndarray) -> np.ndarray:
        """``s2_e V^-1 M``."""
        out = self._v1_solve(M)
        if self._W is not None:
            c = self._rb * (self._W @ group_sum(out, self._b, self._B))
            out = out - self._v1_solve(c[self._b])
        return out

    def half(self, M: np.ndarray) -> np.ndarray:
        """``R M`` with ``R'R = s2_e V^-1``: the GLS transformation.

        ``R`` is the symmetric root in the one-way model and, because the
        two projections commute there, on a balanced panel (it is then the
        textbook quasi-demeaning).
        """
        out = self._v1_half(M)
        if self._K is not None:
            c = self._rb * (self._K @ group_sum(self._v1_half(out), self._b, self._B))
            out = out - self._v1_half(c[self._b])
        return out

    def traces(self) -> Tuple[float, float]:
        """``s2_e tr(Z'V^-1 Z)`` and ``s2_e tr(D'V^-1 D)``."""
        shrink = 1.0 / (1.0 + self._ra * self._na)
        tr_a = float(np.sum(self._na * shrink))
        tr_b = float(np.trace(self._inner))
        if self._W is not None:
            cross = shrink[:, None] * self._counts
            tr_a -= self._rb * float(np.sum((cross @ self._W) * cross))
            tr_b = float(np.sum(self._W * self._inner))
        return (tr_b, tr_a) if self._swapped else (tr_a, tr_b)


class TwoWayWithin:
    """Residuals from the projection on the unit and period indicators."""

    def __init__(self, unit: np.ndarray, period: np.ndarray) -> None:
        N, T = int(unit.max()) + 1, int(period.max()) + 1
        if T <= N:
            self._a, self._b, A, B = unit, period, N, T
        else:
            self._a, self._b, A, B = period, unit, T, N
        self._A, self._B = A, B
        self._na = np.bincount(self._a, minlength=A).astype(float)
        counts = np.zeros((A, B))
        np.add.at(counts, (self._a, self._b), 1.0)
        S = np.diag(counts.sum(axis=0)) - counts.T @ (counts / self._na[:, None])
        # one zero eigenvalue per connected set of units and periods
        lam, U = np.linalg.eigh(S)
        keep = lam > 1e-10 * max(float(lam[-1]), 1.0)
        self._pinv = (U[:, keep] / lam[keep]) @ U[:, keep].T
        self.rank = A + int(keep.sum())

    def _demean_a(self, M: np.ndarray) -> np.ndarray:
        mean = group_sum(M, self._a, self._A) / (
            self._na if M.ndim == 1 else self._na[:, None]
        )
        return np.asarray(M - mean[self._a], dtype=float)

    def __call__(self, M: np.ndarray) -> np.ndarray:
        out = self._demean_a(M)
        effect = self._pinv @ group_sum(out, self._b, self._B)
        return np.asarray(out - self._demean_a(effect[self._b]), dtype=float)

    def effects(self, r: np.ndarray) -> tuple:
        """Least-squares unit and period effects of ``r`` (constant kept in
        the factor listed first), as ``(first, second, swapped)``."""
        second = self._pinv @ group_sum(self._demean_a(r), self._b, self._B)
        first = group_sum(r - second[self._b], self._a, self._A) / self._na
        return first, second
