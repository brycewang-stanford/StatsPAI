"""The penalised least-squares engine of ``sp.smooth_spline``.

Minimise ``sum_i w_i (y_i - f(x_i))^2 + lam * int f''(u)^2 du`` over cubic
splines, with ``x`` rescaled to ``u`` in [0, 1] and the weights to add up to
the number of observations. In a cubic B-spline basis ``B`` with penalty
``Omega`` the fit is ``B (B'WB + lam Omega)^-1 B'W y``. One simultaneous
diagonalisation of ``(B'WB, Omega)`` gives the fit, the leverages and every
selection criterion at any ``lam`` in ``O(n K)``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import qr, solve_triangular, svd

__all__ = ["PenalisedSpline", "default_knot_count"]


def default_knot_count(n: int) -> int:
    """Number of knots of R ``smooth.spline`` for ``n`` distinct values: all
    of them below 50, then log-linear between (50, 50), (200, 100), (800,
    140) and (3200, 200), and ``200 + (n - 3200)^0.2`` beyond."""
    if n < 50:
        return n
    points = ((50, 50), (200, 100), (800, 140), (3200, 200))
    for (a, ka), (b, kb) in zip(points, points[1:]):
        if n < b:
            step = (np.log2(kb) - np.log2(ka)) * (n - a) / (b - a)
            return int(2.0 ** (np.log2(ka) + step))
    return int(200.0 + (n - 3200.0) ** 0.2)


class PenalisedSpline:
    """Smoothing spline of ``y`` at the distinct increasing ``x``.

    ``third`` is the integral of ``s^2`` over [0, 1] used in the penalty.
    R ``smooth.spline`` has 0.333 there, which moves its effective degrees
    of freedom by about 1e-4; the argument exists to check that.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        nknots: int,
        third: float = 1.0 / 3.0,
    ) -> None:
        self.lo, self.range = float(x[0]), float(x[-1] - x[0])
        self.u = (x - self.lo) / self.range
        self.y, self.w = y, w
        idx = np.linspace(1.0, x.size, nknots) + 1e-9
        inner = self.u[idx.astype(int) - 1]
        self.t = np.concatenate([np.zeros(3), inner, np.ones(3)])
        self.K = nknots + 2
        B = BSpline.design_matrix(self.u, self.t, 3).toarray()
        C = self._penalty_root(third)
        j = slice(2, self.K - 3)  # the inner basis functions, as R has it
        top = np.sqrt(w)[:, None] * B
        #: ``tr(B'WB) / tr(Omega)``, the ``r`` of the ``spar`` scale
        self.ratio = float(np.sum(top[:, j] ** 2) / np.sum(C[:, j] ** 2))
        # B'WB and Omega on one basis V: V'B'WB V = diag(theta) and
        # V' Omega V = diag(rest) / ratio with theta + rest = 1. By QR of the
        # stacked roots, since forming Omega squares the 1 / gap^1.5 in it.
        Q, R = qr(
            np.vstack([top, np.sqrt(self.ratio) * C]),
            mode="economic",
            check_finite=False,
        )
        _, sv, Vt = svd(Q[: x.size], full_matrices=x.size < self.K)
        self.theta = np.zeros(self.K)
        self.theta[: sv.size] = np.minimum(sv, 1.0) ** 2
        self.rest = np.sum((Q[x.size :] @ Vt.T) ** 2, axis=0)
        # straight lines are not penalised
        self.theta[:2], self.rest[:2] = 1.0, 0.0
        self.V = solve_triangular(R, Vt.T)
        self.U = np.asarray(B @ self.V)
        # directions that vanish at the data (more basis functions than
        # points): the penalty alone sets them, to zero, also as lam -> 0
        self.U[:, sv.size :] = 0.0
        self.b = self.U.T @ (w * y)

    def _penalty_root(self, third: float) -> np.ndarray:
        """``C`` with ``C'C = int B_i'' B_j''``. The second derivatives are
        linear between knots, ``left + slope s`` with ``s`` from 0 to 1, and
        ``int (left + slope s)^2 = (left + slope / 2)^2 + (third - 1/4)
        slope^2``."""
        knots = np.unique(self.t)
        a, b = knots[:-1], knots[1:]
        D = BSpline(self.t, np.eye(self.K), 3).derivative(2)
        mid = D(0.5 * (a + b))
        slope = 2.0 * (mid - D(a))
        h = np.sqrt(b - a)[:, None]
        return np.vstack([h * mid, np.sqrt(third - 0.25) * h * slope])

    # -- as a function of lam ------------------------------------------------
    def inverse(self, lam: float) -> np.ndarray:
        """Eigenvalues of ``(B'WB + lam Omega)^-1`` in the basis ``V``."""
        d = self.theta + lam / self.ratio * self.rest
        return np.asarray(1.0 / np.maximum(d, 1e-300))

    def df(self, lam: float) -> float:
        return float(np.sum(self.theta * self.inverse(lam)))

    def fit(self, lam: float) -> Tuple[np.ndarray, np.ndarray]:
        """Fitted values and leverages (diagonal of the smoother matrix) at
        the distinct ``x``."""
        s = self.inverse(lam)
        return self.U @ (s * self.b), self.w * ((self.U**2) @ s)

    def coef(self, lam: float) -> np.ndarray:
        return np.asarray(self.V @ (self.inverse(lam) * self.b))

    def scores(
        self, lam: float, y: np.ndarray, w: np.ndarray, group: np.ndarray
    ) -> Dict[str, float]:
        """GCV and leave-one-out scores over the observations ``y`` with
        weights ``w`` at the distinct values ``x[group]``."""
        f, lev = self.fit(lam)
        e = y - f[group]
        n = y.size
        df = float(lev.sum())
        gcv = float(np.sum(w * e * e)) / n / (1.0 - df / n) ** 2 if df < n else np.inf
        # an observation holds the share w / W of the leverage of its value
        own = lev[group] * w / self.w[group]
        with np.errstate(divide="ignore", invalid="ignore"):
            cv = float(np.sum(w * (e / (1.0 - own)) ** 2) / np.sum(w))
        return {
            "gcv": float(gcv),
            "cv": cv if np.isfinite(cv) and np.all(own < 1.0 - 1e-9) else np.inf,
        }

    # -- evaluation ----------------------------------------------------------
    def evaluate(
        self, x0: np.ndarray, lam: float, deriv: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Value (or derivative) at ``x0`` and the rows that map the
        eigen-coefficients to it; linear beyond the data."""
        u = (x0 - self.lo) / self.range
        inside = np.clip(u, 0.0, 1.0)
        basis = BSpline(self.t, np.eye(self.K), 3, extrapolate=True)
        rows = basis(inside, nu=deriv) if deriv <= 3 else np.zeros((u.size, self.K))
        out = np.flatnonzero(u != inside)
        if out.size:
            if deriv == 0:
                step = (u[out] - inside[out])[:, None]
                rows[out] = rows[out] + step * basis(inside[out], nu=1)
            elif deriv >= 2:
                rows[out] = 0.0
        rows = np.asarray(rows) / self.range**deriv @ self.V
        return rows @ (self.inverse(lam) * self.b), rows
