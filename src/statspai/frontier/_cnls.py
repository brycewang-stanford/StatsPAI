"""Convex nonparametric least squares: fits a concave or convex function.

With one hyperplane ``f_h(x) = a_h + b_h'x`` per observation, a concave
monotone ``f`` satisfies ``f_h(x_i) >= f_i(x_i)`` for all ``i, h`` and ``b_h
>= 0``. In the fitted values ``p_h = f_h(x_h)`` and the slopes::

    minimise  sum_i w_i (p_i - y_i)^2
    s.t.      p_h + b_h'(x_i - x_h) - p_i >= 0,   b_h >= 0

(signs reversed for a convex function, with ``a_h = p_h - b_h'x_h`` zero or
of one sign for constant, decreasing or increasing returns). The program is
solved by a primal-dual interior-point method whose Newton systems have
``n (1 + m)`` unknowns; constraints enter only through sums over ``i`` and
``h``, so nothing of size ``n^2 (1 + m)`` is stored.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import linalg

from ..exceptions import ConvergenceFailure

__all__ = ["cnls_qp"]


class _Cone:
    """The constraint map ``G z >= 0`` and its transposes."""

    def __init__(self, X: np.ndarray, sign: float, rts: str) -> None:
        self.n, self.m = X.shape
        self.sign = sign
        # D[h, i] = x_i - x_h
        self.D = X[None, :, :] - X[:, None, :]
        self.X = X
        # intercept a_h = p_h - b_h'x_h: >= 0 (decreasing returns of a
        # concave f), <= 0 (increasing), free, or zero (constant)
        self.a_sign = 0.0
        if rts in ("drs", "irs"):
            self.a_sign = 1.0 if rts == ("drs" if sign > 0 else "irs") else -1.0
        self.off = ~np.eye(self.n, dtype=bool)

    def split(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return z[: self.n], z[self.n :].reshape(self.n, self.m)

    def apply(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, b = self.split(z)
        A = self.sign * (p[:, None] + np.einsum("him,hm->hi", self.D, b) - p[None, :])
        c = self.a_sign * (p - np.einsum("hm,hm->h", self.X, b))
        return A, b, c

    def adjoint(self, L: np.ndarray, lb: np.ndarray, lc: np.ndarray) -> np.ndarray:
        L = np.where(self.off, L, 0.0)
        gp = self.sign * (L.sum(axis=1) - L.sum(axis=0)) + self.a_sign * lc
        gb = self.sign * np.einsum("hi,him->hm", L, self.D) + lb
        gb -= self.a_sign * lc[:, None] * self.X
        return np.concatenate([gp, gb.ravel()])

    def normal(self, T: np.ndarray, tb: np.ndarray, tc: np.ndarray) -> np.ndarray:
        """``G' diag(t) G``."""
        n, m = self.n, self.m
        T = np.where(self.off, T, 0.0)
        H = np.zeros((n * (1 + m), n * (1 + m)))
        H[:n, :n] = np.diag(T.sum(axis=1) + T.sum(axis=0)) - T - T.T
        TD = T[:, :, None] * self.D  # h, i, m
        own = TD.sum(axis=1)  # d p_h d b_h
        for j in range(m):
            cols = n + np.arange(n) * m + j
            H[np.arange(n), cols] += own[:, j]
            H[np.ix_(np.arange(n), cols)] -= TD[:, :, j].T
            for q in range(m):
                H[cols, n + np.arange(n) * m + q] += np.einsum(
                    "hi,hi->h", TD[:, :, j], self.D[:, :, q]
                )
            H[cols, cols] += tb[:, j]
        if self.a_sign != 0:
            idx = np.arange(n)
            H[idx, idx] += tc
            for j in range(m):
                cj = n + idx * m + j
                H[idx, cj] -= tc * self.X[:, j]
                for q in range(m):
                    H[cj, n + idx * m + q] += tc * self.X[:, j] * self.X[:, q]
        low = H[:n, n:]
        H[n:, :n] = low.T
        return H


def cnls_qp(
    y: np.ndarray,
    X: np.ndarray,
    concave: bool = True,
    rts: str = "vrs",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-14,
    maxiter: int = 200,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fitted values ``p`` (n) and slopes ``b`` (n x m) of the convex regression.

    Rows with the same regressors share one fitted value, which is an equality
    and leaves the cone without an interior point. Such rows enter once, with
    the sum of their weights and their weighted mean. Under ``rts="crs"`` the
    same holds for proportional rows, since ``f(sx) = s f(x)``.
    """
    n = len(y)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    size: np.ndarray = np.ones(n)
    if rts == "crs":
        size = (X / np.maximum(np.abs(X).mean(axis=0), 1e-300)).sum(axis=1)
        size = np.where(size > 0, size, 1.0)
    D = X / size[:, None]
    scale = np.maximum(np.abs(D).max(axis=0), 1e-300)
    _, first, group = np.unique(
        np.round(D / scale, 11), axis=0, return_index=True, return_inverse=True
    )
    group = np.asarray(group).ravel()
    if len(first) == n and rts != "crs":
        return _interior_point(y, X, concave, rts, w, tol, maxiter)
    wd = w * size**2
    W = np.bincount(group, weights=wd)
    mean = np.bincount(group, weights=wd * y / size) / W
    p, b, it = _interior_point(mean, D[first], concave, rts, W, tol, maxiter)
    return p[group] * size, b[group], it


def _interior_point(
    y: np.ndarray,
    X: np.ndarray,
    concave: bool,
    rts: str,
    weights: np.ndarray,
    tol: float,
    maxiter: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fitted values ``p`` (n) and slopes ``b`` (n x m).

    Columns of ``X`` and ``y`` are scaled internally. ``rts="crs"`` fixes the
    intercepts at zero by substituting ``p_h = b_h'x_h``.
    """
    n, m = X.shape
    sx = np.maximum(np.abs(X).mean(axis=0), 1e-300)
    sy = float(np.maximum(np.abs(y).mean(), 1e-300))
    Xs, ys = X / sx, y / sy
    w = weights / weights.mean()
    cone = _Cone(Xs, 1.0 if concave else -1.0, "vrs" if rts == "crs" else rts)
    N = n * (1 + m)
    crs = rts == "crs"
    # crs: z = P b with p_h = x_h'b_h
    P = None
    if crs:
        P = np.zeros((N, n * m))
        P[n:, :] = np.eye(n * m)
        for j in range(m):
            P[np.arange(n), np.arange(n) * m + j] = Xs[:, j]
    Q = np.zeros(N)
    Q[:n] = 2.0 * w
    q = np.zeros(N)
    q[:n] = -2.0 * w * ys

    # start: one common hyperplane, slightly bent to be strictly inside
    b0 = np.full((n, m), 1.0 / m)
    level = float(np.mean(ys))
    p0 = Xs @ np.full(m, 1.0 / m) * level
    z = np.concatenate([p0, (b0 * level).ravel()])
    u = z if P is None else z[n:].copy()
    use_c = cone.a_sign != 0
    count = n * (n - 1) + n * m + (n if use_c else 0)
    sA = np.ones((n, n))
    sb = np.ones((n, m))
    sc = np.ones(n)
    lA, lb, lc = sA.copy(), sb.copy(), sc.copy()
    if not use_c:
        lc[:] = 0.0
    off = cone.off
    it, size, last = 0, np.inf, np.inf
    for it in range(1, maxiter + 1):
        z = u if P is None else P @ u
        gA, gb, gc = cone.apply(z)
        grad = Q * z + q - cone.adjoint(lA, lb, lc)
        rA, rb, rc = sA - gA, sb - gb, sc - gc
        rA = np.where(off, rA, 0.0)
        if not use_c:
            rc = np.zeros(n)
        mu = (
            float(np.sum(sA[off] * lA[off]))
            + float(np.sum(sb * lb))
            + (float(sc @ lc) if use_c else 0.0)
        ) / count
        rd = grad if P is None else P.T @ grad
        size = max(
            float(np.abs(rd).max()),
            float(np.abs(rA).max()),
            float(np.abs(rb).max()),
            float(np.abs(rc).max()),
        )
        if mu * count < tol * n and size < 1e-7:
            break
        if mu * count < 100 * tol * n and size > 0.5 * last:
            break  # the dual residual is at its rounding floor
        last = size
        tA = np.where(off, lA / sA, 0.0)
        tb = lb / sb
        tc = lc / sc if use_c else np.zeros(n)
        H = cone.normal(tA, tb, tc)
        H[np.arange(N), np.arange(N)] += Q
        if P is not None:
            H = P.T @ H @ P
        # unit diagonal: the barrier weights span many orders of magnitude
        root = np.sqrt(np.maximum(np.diag(H), 1e-300))
        H /= root[:, None]
        H /= root[None, :]
        factor = None
        for ridge in (1e-15, 1e-12, 1e-9):
            H[np.diag_indices_from(H)] = 1.0 + ridge
            try:
                factor = linalg.cho_factor(H, check_finite=False)
                break
            except linalg.LinAlgError:
                continue
        if factor is None:
            break

        def newton(cA: np.ndarray, cb: np.ndarray, cc: np.ndarray):  # type: ignore
            """Step for complementarity targets ``c`` (``l ds + s dl = c``)."""
            vA = np.where(off, (cA + lA * rA) / sA, 0.0)
            vb = (cb + lb * rb) / sb
            vc = (cc + lc * rc) / sc if use_c else np.zeros(n)
            rhs = -grad + cone.adjoint(vA, vb, vc)
            if P is not None:
                rhs = P.T @ rhs
            rhs = rhs / root
            du = linalg.cho_solve(factor, rhs, check_finite=False)
            # one step of iterative refinement
            du += linalg.cho_solve(factor, rhs - H @ du, check_finite=False)
            du = du / root
            dz = du if P is None else P @ du
            hA, hb, hc = cone.apply(dz)
            dsA = np.where(off, hA - rA, 0.0)
            dsb, dsc = hb - rb, hc - rc
            dlA = np.where(off, (cA - lA * dsA) / sA, 0.0)
            dlb = (cb - lb * dsb) / sb
            dlc = (cc - lc * dsc) / sc if use_c else np.zeros(n)
            return du, dsA, dsb, dsc, dlA, dlb, dlc

        def longest(*pairs: Tuple[np.ndarray, np.ndarray]) -> float:
            best = 1.0
            for v, dv in pairs:
                neg = dv < 0
                if np.any(neg):
                    best = min(best, float(np.min(-v[neg] / dv[neg])))
            return best

        step = newton(-sA * lA, -sb * lb, -sc * lc)
        pairs_s = [(sA, step[1]), (sb, step[2])] + ([(sc, step[3])] if use_c else [])
        pairs_l = [(lA, step[4]), (lb, step[5])] + ([(lc, step[6])] if use_c else [])
        ap, ad = longest(*pairs_s), longest(*pairs_l)
        mu_aff = (
            float(np.sum(((sA + ap * step[1]) * (lA + ad * step[4]))[off]))
            + float(np.sum((sb + ap * step[2]) * (lb + ad * step[5])))
            + (
                float(np.sum((sc + ap * step[3]) * (lc + ad * step[6])))
                if use_c
                else 0.0
            )
        ) / count
        target = (mu_aff / mu) ** 3 * mu
        step = newton(
            target - sA * lA - step[1] * step[4],
            target - sb * lb - step[2] * step[5],
            target - sc * lc - step[3] * step[6],
        )
        pairs_s = [(sA, step[1]), (sb, step[2])] + ([(sc, step[3])] if use_c else [])
        pairs_l = [(lA, step[4]), (lb, step[5])] + ([(lc, step[6])] if use_c else [])
        frac = 0.995
        al = min(1.0, frac * longest(*pairs_s), frac * longest(*pairs_l))
        u = u + al * step[0]
        sA = np.where(off, sA + al * step[1], 1.0)
        sb, lb = sb + al * step[2], lb + al * step[5]
        lA = np.where(off, lA + al * step[4], 1.0)
        if use_c:
            sc, lc = sc + al * step[3], lc + al * step[6]
        if al < 1e-10:
            break
    z = u if P is None else P @ u
    gA, gb, gc = cone.apply(z)
    worst = max(
        -float(gA[off].min()) if n > 1 else 0.0,
        -float(gb.min()),
        -float(gc.min()) if use_c else 0.0,
    )
    if worst > 1e-6 or mu * count > 1e-5 * n or size > 1e-4:
        raise ConvergenceFailure(
            "The convex regression did not converge "
            f"(constraint violation {worst:.1e}, gap {mu * count:.1e}).",
            recovery_hint="Look for extreme observations and rescale " "the inputs.",
            diagnostics={"iterations": it},
        )
    p, b = cone.split(z)
    return p * sy, b * sy / sx, it
