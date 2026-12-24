"""Exact minimax linear weights under a curvature bound (one side at a time).

With ``u_j >= 0`` the distances of the support points from the cutoff, ``n_j``
their counts and ``v`` the variance, the weights of ``sp.rd_optimized`` on one
side solve, for a multiplier ``rho`` shared by the two sides,

    minimise  (v / 2) sum n_j g_j^2 + rho * int_0^inf |G(t)| dt,
    G(t) = sum n_j g_j (u_j - t)_+ ,   sum n_j g_j = 1,  sum n_j g_j u_j = 0.

``G`` is linear between support points, so the integral is an explicit
function of its values there and nothing is discretised.

First-order conditions: ``f_j = v g_j`` are the values at the ``u_j`` of a
function with ``|f''| <= rho`` whose curvature has the sign of ``-G``. Weights
vanish beyond some support point ``u_L``. For a given ``L`` the objective is
continuously differentiable and Newton's method applies; its Hessian is a
diagonal plus one rank-one term per sign change of ``G``, so a step costs
``O(n)``. ``L`` is right when the function can be continued beyond ``u_L``
with ``f(u_j) = 0`` and ``|f''| <= rho`` (:func:`_extends_by_zero`). The
problem is convex, so a point that passes both checks is the optimum.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = ["SideSolver"]


def _extends_by_zero(f: float, slope: float, gaps: np.ndarray, rho: float) -> bool:
    """Can a function with ``|f''| <= rho`` vanish at every later support point?

    ``f`` and ``slope`` are its value and derivative at the last support point
    with weight and ``gaps`` the distances between the following ones. The set
    of attainable slopes at each point is an interval, propagated here.
    """
    lo = hi = slope
    for w in gaps:
        # -(f + s w) must be a first moment of a curvature bounded by rho
        half = rho * w * w / 2.0
        lo, hi = max(lo, (-half - f) / w), min(hi, (half - f) / w)
        if lo > hi:
            return False
        up = np.sqrt(max(w * w / 2.0 - (f + lo * w) / rho, 0.0))
        dn = np.sqrt(max(w * w / 2.0 + (f + hi * w) / rho, 0.0))
        lo, hi = hi - rho * (2.0 * dn - w), lo + rho * (2.0 * up - w)
        f = 0.0
        if lo <= 0.0 <= hi:
            return True
    return True


class SideSolver:
    """Optimal weights on one side as a function of the multiplier ``rho``."""

    def __init__(self, u: np.ndarray, n: np.ndarray, var: float) -> None:
        self.u, self.n, self.var = u, n.astype(float), float(var)
        self.last: Optional[int] = None  # number of support points with weight
        self.weights: Optional[np.ndarray] = None
        self.converged = True

    def solve(self, rho: float) -> Tuple[np.ndarray, float]:
        """Weights per unit at each support point and ``int |G|``."""
        size = self.u.size
        L = self.last if self.last is not None else self._first_guess(rho)
        L = min(max(L, 2), size)
        g, area, tail_ok, newton_ok = self._fixed(rho, L)
        # Newton is only guaranteed where G has no flat zero stretch, that is
        # for a support that is not too large: step back if it fails, then
        # forward until the function can be continued by zero.
        back = 1
        while not newton_ok and L > 2:
            L = max(2, L - back)
            back *= 2
            g, area, tail_ok, newton_ok = self._fixed(rho, L)
        while not tail_ok and L < size:
            more = self._fixed(rho, L + 1)
            if not more[3]:
                # The last weights are at rounding level: the extra support
                # point is worth nothing if the objective does not fall.
                gain = self._objective(rho, g, area) - self._objective(
                    rho, more[0], more[1]
                )
                tail_ok = gain <= 1e-12 * self._objective(rho, g, area)
                break
            L += 1
            g, area, tail_ok, newton_ok = more
        self.last = L
        self.converged = newton_ok and tail_ok
        out = np.zeros(size)
        out[:L] = g
        return out, area

    def _objective(self, rho: float, g: np.ndarray, area: float) -> float:
        n = self.n[: g.size]
        return float(0.5 * self.var * (n @ (g * g)) + rho * area)

    def _first_guess(self, rho: float) -> int:
        """Support size from the same problem on a few equal-width bins."""
        size = self.u.size
        if size <= 40:
            return 2
        bins = max(20, size // 6)
        edges = np.linspace(0.0, self.u[-1], bins + 1)
        code = np.clip(np.searchsorted(edges, self.u, side="right") - 1, 0, bins - 1)
        code = np.unique(code, return_inverse=True)[1]
        count = np.bincount(code, weights=self.n)
        centre = np.bincount(code, weights=self.n * self.u) / count
        coarse = SideSolver(centre, count, self.var)
        g, _ = coarse.solve(rho)
        reach = centre[g != 0].max() - 2.0 * (edges[1] - edges[0])
        return int(np.searchsorted(self.u, reach))

    def _fixed(self, rho: float, L: int) -> Tuple[np.ndarray, float, bool, bool]:
        """Newton's method with weights on the first ``L`` support points."""
        u, n = self.u[:L], self.n[:L]
        m = n * self.var
        shift = 1 if u[0] > 0 else 0  # a knot at the cutoff
        t = np.concatenate([[0.0], u]) if shift else u
        width = np.diff(t)
        C = np.column_stack([n, n * u])
        rhs = np.array([1.0, 0.0])

        # start from the last solution, else from the least-variance weights;
        # the Newton step restores the constraints
        g = np.zeros(L)
        if self.weights is not None:
            keep = min(L, self.weights.size)
            g[:keep] = self.weights[:keep]
        g += C @ np.linalg.solve(C.T @ (C / m[:, None]), rhs - C.T @ g) / m

        def curve(g: np.ndarray) -> np.ndarray:
            """``G`` at the knots."""
            ng = n * g
            beyond = np.concatenate([np.cumsum(ng[::-1])[::-1], [0.0]])
            beyond = beyond[1 - shift :] if shift else beyond[1:]
            # G falls by (mass beyond the knot) * width over each gap
            drop = beyond[: width.size] * width
            G = np.concatenate([np.cumsum(drop[::-1])[::-1], [0.0]])
            G[0] = 0.0  # the slope constraint
            return np.asarray(G)

        def integral(G: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
            A, B = np.abs(G[:-1]), np.abs(G[1:])
            flip = G[:-1] * G[1:] < 0
            S = np.where(flip, A + B, 1.0)
            part = np.where(flip, (A * A + B * B) / (2.0 * S), (A + B) / 2.0)
            return float(part @ width), flip, S

        def value(g: np.ndarray) -> float:
            return float(0.5 * (m @ (g * g)) + rho * integral(curve(g))[0])

        now = value(g)
        ok = False
        slope = 0.0
        for _ in range(50):
            G = curve(g)
            _, flip, S = integral(G)
            A, B = np.abs(G[:-1]), np.abs(G[1:])
            sa, sb = np.sign(G[:-1]), np.sign(G[1:])
            both = sa + sb
            sign = np.where(both > 0, 1.0, np.where(both < 0, -1.0, 0.0))
            da = np.where(
                flip, sa * (A * A + 2 * A * B - B * B) / (2 * S * S), sign / 2
            )
            db = np.where(
                flip, sb * (B * B + 2 * A * B - A * A) / (2 * S * S), sign / 2
            )
            c = np.zeros(t.size)
            c[:-1] += width * da
            c[1:] += width * db
            # h(u_j) = sum_i c_i (u_j - t_i)_+ by its slope between knots
            steps = np.cumsum(c)[:-1] * width
            h = np.concatenate([[0.0], np.cumsum(steps)])[shift:]
            grad = m * g + rho * n * h
            cols = [C]
            for k in np.flatnonzero(flip):
                lo = np.maximum(u - t[k], 0.0)
                hi = np.maximum(u - t[k + 1], 0.0)
                v = B[k] * sa[k] * lo - A[k] * sb[k] * hi
                cols.append(
                    (np.sqrt(2.0 * rho * width[k] / S[k]) / S[k] * n * v)[:, None]
                )
            W = np.column_stack(cols)
            r = W.shape[1] - 2
            # [H C; C' 0] with H = diag(m) + V V', reduced to a small system
            W_m = W / m[:, None]
            K = W.T @ W_m
            K[2:, 2:] += np.eye(r)
            miss = np.concatenate([rhs - C.T @ g, np.zeros(r)])
            lam = np.linalg.solve(K, -(W_m.T @ grad) - miss)
            step = -(grad / m + W_m @ lam)
            size = float(np.abs(step).max())
            # derivative of f at u_L; the last c is half the last gap
            slope = -(rho * float(c.sum()) + float(lam[1]))
            if size <= 1e-13 * float(np.abs(g).max()):
                g = g + step
                ok = True
                break
            a = 1.0
            while a > 1e-10:
                trial = value(g + a * step)
                if trial <= now + 1e-14 * abs(now):
                    break
                a /= 2.0
            g = g + a * step
            now = value(g)
            if a <= 1e-10:
                break
            if size <= 1e-11 * float(np.abs(g).max()) and a == 1.0:
                ok = True
                break
        if ok:
            self.weights = g
        area = integral(curve(g))[0]
        gaps = np.diff(self.u[L - 1 :])
        tail = _extends_by_zero(self.var * float(g[-1]), slope, gaps, rho)
        return g, area, tail, ok
