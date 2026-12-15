"""Multivariate local polynomial fits with mixed kernels, and their
cross-validation criteria with analytic gradients.

The fit at ``x0`` is weighted least squares of ``y`` on the monomials of
total degree ``<= p`` in ``x - x0`` (continuous variables only), with
product kernel weights over all variables (Li and Racine 2007
[@li2007nonparametric], chapters 2 and 4).
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Iterator, List, Optional, Tuple

import numpy as np

from ._np_mixed import ProductKernel, spread

__all__ = ["LocalPolynomial", "gradient_criterion", "monomials"]

#: a local design with a larger 1-norm condition number is not identified
_COND_MAX = 1e12
_CHUNK = 12_000_000


def monomials(q: int, degree: int, additive: bool = False) -> List[Tuple[int, ...]]:
    """Index tuples of the monomials in ``q`` variables of total degree up
    to ``degree``: ``()``, ``(0,)``, ..., ``(0, 0)``, ``(0, 1)``, ...;
    ``additive`` leaves out the cross products."""
    out: List[Tuple[int, ...]] = []
    for d in range(degree + 1):
        out.extend(
            t
            for t in combinations_with_replacement(range(q), d)
            if not additive or len(set(t)) <= 1
        )
    return out if q else [()]


class LocalPolynomial:
    """Local polynomial smoother of ``y`` on the rows ``(x, c)``."""

    def __init__(
        self,
        kernel: ProductKernel,
        x: np.ndarray,
        c: np.ndarray,
        y: np.ndarray,
        degree: int,
        positions: Optional[List[np.ndarray]] = None,
        additive: bool = False,
    ) -> None:
        self.kernel = kernel
        self.x, self.c, self.y = x, c, y
        self.n, self.q = x.shape
        self.degree = degree if self.q else 0
        self.terms = monomials(self.q, self.degree, additive)
        #: numeric codes of the categories, when the categorical variables
        #: also enter the local design linearly (Stata ``npregress kernel``)
        self.positions = positions if positions and self.degree > 0 else None
        self.p = len(self.terms) + (len(self.positions) if self.positions else 0)
        scale = spread(x)
        self.scale = np.where(scale > 0, scale, 1.0)

    # -- pieces ----------------------------------------------------------
    def _chunks(self, m: int) -> Iterator[slice]:
        step = max(1, int(_CHUNK // (max(self.n, 1) * (self.p + self.kernel.size + 2))))
        for start in range(0, m, step):
            yield slice(start, min(m, start + step))

    def _units(self, bw: np.ndarray) -> np.ndarray:
        """Units of the local design: the bandwidth, or the spread of the
        variable when the bandwidth is larger (keeps ``X'WX`` scaled)."""
        return np.asarray(np.minimum(bw[: self.q], self.scale))

    def _design(self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray) -> np.ndarray:
        """Local design ``(m, n, p)`` in units of :meth:`_units`."""
        unit = self._units(bw)
        Z = np.ones((x0.shape[0], self.n, self.p))
        for k, term in enumerate(self.terms):
            if len(term) == 1:
                s = term[0]
                Z[:, :, k] = (self.x[None, :, s] - x0[:, None, s]) / unit[s]
        for k, term in enumerate(self.terms):
            if len(term) > 1:
                Z[:, :, k] = Z[:, :, 1 + term[0]]
                for s in term[1:]:
                    Z[:, :, k] *= Z[:, :, 1 + s]
        for j, pos in enumerate(self.positions or []):
            width = float(np.ptp(pos)) or 1.0
            Z[:, :, len(self.terms) + j] = (
                pos[self.c[:, j]][None, :] - pos[c0[:, j]][:, None]
            ) / width
        return Z

    @staticmethod
    def _invert(A: np.ndarray) -> np.ndarray:
        """Inverses of a stack of matrices; NaN where not identified."""
        m, p, _ = A.shape
        if p == 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / A
            inv[~np.isfinite(inv)] = np.nan
            return np.asarray(inv)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.full_like(A, np.nan)
            for i in range(m):
                try:
                    inv[i] = np.linalg.inv(A[i])
                except np.linalg.LinAlgError:
                    continue
        cond = np.abs(A).sum(axis=1).max(axis=1) * np.abs(inv).sum(axis=1).max(axis=1)
        bad = ~(cond < _COND_MAX)
        inv[bad] = np.nan
        return np.asarray(inv)

    def _solve(
        self, W: np.ndarray, Z: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(beta, A^-1)`` of the local fits with weights ``W``."""
        if self.p == 1:
            s = W.sum(axis=1)
            # weights that underflowed or cancelled carry no information
            small = np.abs(s) <= 1e-300
            s = np.where(small, np.nan, s)
            inv = (1.0 / s)[:, None, None]
            return (W @ y / s)[:, None], inv
        WZ = W[:, :, None] * Z
        A = np.matmul(WZ.transpose(0, 2, 1), Z)
        b = np.einsum("mnp,n->mp", WZ, y, optimize=True)
        inv = self._invert(A)
        return np.einsum("mpq,mq->mp", inv, b), inv

    # -- estimates -------------------------------------------------------
    def fit(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        bw: np.ndarray,
        deriv: bool = False,
        own: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fitted values at ``(x0, c0)`` and, with ``deriv``, the first
        derivatives in the continuous variables. ``own`` gives, for points
        that are observations, their row: that row is then left out."""
        m = x0.shape[0]
        g = np.full(m, np.nan)
        d = np.full((m, self.q), np.nan) if deriv else None
        for sl in self._chunks(m):
            W = self.kernel.weights(x0[sl], c0[sl], self.x, self.c, bw)
            if own is not None:
                W[np.arange(W.shape[0]), own[sl]] = 0.0
            if self.p == 1:
                s = W.sum(axis=1)
                s = np.where(np.abs(s) <= 1e-300, np.nan, s)
                g[sl] = W @ self.y / s
                for j in range(self.q if d is not None else 0):
                    dW = self._dweight_dx0(x0[sl], c0[sl], bw, j, W)
                    assert d is not None
                    d[sl, j] = (dW @ self.y - g[sl] * dW.sum(axis=1)) / s
                continue
            beta, _ = self._solve(W, self._design(x0[sl], c0[sl], bw), self.y)
            g[sl] = beta[:, 0]
            if d is not None:
                d[sl] = beta[:, 1 : 1 + self.q] / self._units(bw)
        return g, d

    def smoother(
        self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray, deriv: bool = False
    ) -> List[np.ndarray]:
        """Rows ``L`` of the linear smoother, ``g(x0) = L y``; with
        ``deriv`` also one matrix per continuous variable for its slope.

        With ``degree = 0`` the slopes are the derivatives of the local
        constant estimator, otherwise the local slopes.
        """
        if deriv and self.degree == 0 and self.q:
            return self._smoother_constant(x0, c0, bw)
        W = self.kernel.weights(x0, c0, self.x, self.c, bw)
        Z = self._design(x0, c0, bw)
        _, inv = self._solve(W, Z, self.y)
        out = [np.einsum("mp,mnp->mn", inv[:, 0, :], Z, optimize=True) * W]
        if deriv:
            unit = self._units(bw)
            for s in range(self.q):
                row = np.einsum("mp,mnp->mn", inv[:, 1 + s, :], Z, optimize=True)
                out.append(row * W / unit[s])
        return out

    def influence(
        self,
        x0: np.ndarray,
        c0: np.ndarray,
        bw: np.ndarray,
        deriv: bool = False,
        loo: bool = True,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """For the fit and, with ``deriv``, each slope: the values at the
        points and the matrix of influences of every observation on them.

        The influence of observation ``j`` on the local fit at ``x0`` is
        what leaving it out changes, ``l_j r_j / (1 - h_j)`` with ``r_j`` its
        residual from that local fit and ``h_j`` its leverage in it;
        ``loo=False`` drops the factor (the first-order influence)."""
        W = self.kernel.weights(x0, c0, self.x, self.c, bw)
        y = self.y[None, :]
        out = []
        if self.p == 1:
            s = W.sum(axis=1, keepdims=True)
            s = np.where(np.abs(s) <= 1e-300, np.nan, s)
            L = W / s
            g = L @ self.y
            r = y - g[:, None]
            scale = _leverage_factor(L) if loo else 1.0
            out.append((g, L * r * scale))
            for j in range(self.q if deriv else 0):
                dW = self._dweight_dx0(x0, c0, bw, j, W) / s
                ds = dW.sum(axis=1, keepdims=True)
                d = dW @ self.y - g * ds[:, 0]
                out.append((d, (dW * r - ds * L * r - d[:, None] * L) * scale))
            return out
        Z = self._design(x0, c0, bw)
        beta, inv = self._solve(W, Z, self.y)
        rows = np.matmul(inv, Z.transpose(0, 2, 1))  # (m, p, n)
        r = (y - np.einsum("mnp,mp->mn", Z, beta, optimize=True)) * W
        if loo:
            h = np.einsum("mnp,mpn->mn", Z, rows, optimize=True) * W
            r = r * _leverage_factor(h)
        out.append((beta[:, 0], rows[:, 0, :] * r))
        if deriv:
            unit = self._units(bw)
            for s_ in range(self.q):
                out.append(
                    (beta[:, 1 + s_] / unit[s_], rows[:, 1 + s_, :] * r / unit[s_])
                )
        return out

    def _smoother_constant(
        self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray
    ) -> List[np.ndarray]:
        W = self.kernel.weights(x0, c0, self.x, self.c, bw)
        s = W.sum(axis=1, keepdims=True)
        s = np.where(np.abs(s) <= 1e-300, np.nan, s)
        L = W / s
        out = [L]
        for j in range(self.q):
            dW = self._dweight_dx0(x0, c0, bw, j, W)
            out.append(dW / s - L * (dW.sum(axis=1, keepdims=True) / s))
        return out

    def _dweight_dx0(
        self, x0: np.ndarray, c0: np.ndarray, bw: np.ndarray, j: int, W: np.ndarray
    ) -> np.ndarray:
        """Derivative of the weights in the ``j``-th coordinate of ``x0``."""
        u = (self.x[None, :, j] - x0[:, None, j]) / bw[j]
        ck = self.kernel.ck
        if ck.name == "gaussian" and ck.order == 2:
            return np.asarray(W * u / bw[j])
        out = -ck.deriv(u) / bw[j]
        for k in range(self.q):
            if k != j:
                out = out * ck((self.x[None, :, k] - x0[:, None, k]) / bw[k])
        for k, dk in enumerate(self.kernel.dk):
            out = (
                out
                * dk.table(float(bw[self.q + k]))[
                    c0[:, k][:, None], self.c[:, k][None, :]
                ]
            )
        return np.asarray(out)

    def fit_at_data(self, bw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fitted values and leverages ``H_ii`` at the observations."""
        g = np.full(self.n, np.nan)
        lev = np.full(self.n, np.nan)
        k0 = self.kernel.at_zero(bw, self.c)
        for sl in self._chunks(self.n):
            W = self.kernel.weights(self.x[sl], self.c[sl], self.x, self.c, bw)
            Z = self._design(self.x[sl], self.c[sl], bw)
            beta, inv = self._solve(W, Z, self.y)
            g[sl] = beta[:, 0]
            lev[sl] = k0[sl] * inv[:, 0, 0]
        return g, lev

    # -- criteria --------------------------------------------------------
    def criterion(
        self, bw: np.ndarray, method: str, grad: bool = True
    ) -> Tuple[float, np.ndarray]:
        """``method='cv'``: mean squared leave-one-out error. ``'aicc'``:
        ``log s2 + (1 + tr H / n) / (1 - (tr H + 2) / n)`` ([@hurvich1998smoothing]).
        Returns the value and its gradient in ``(log h, lam)``; ``inf`` and
        zeros where some local fit is not identified."""
        k = self.kernel.size
        zero = np.zeros(k)
        n = self.n
        sse, trace = 0.0, 0.0
        d_sse, d_trace = np.zeros(k), np.zeros(k)
        loo = method == "cv"
        for sl in self._chunks(n):
            x0, c0 = self.x[sl], self.c[sl]
            rows = np.arange(x0.shape[0])
            cols = rows + sl.start
            if grad:
                W, dW = self.kernel.weights_and_slopes(x0, c0, self.x, self.c, bw)
            else:
                W, dW = self.kernel.weights(x0, c0, self.x, self.c, bw), []
            wii = W[rows, cols].copy()
            if loo:
                W[rows, cols] = 0.0
            Z = self._design(x0, c0, bw)
            beta, inv = self._solve(W, Z, self.y)
            if not np.all(np.isfinite(beta[:, 0])):
                return float("inf"), zero
            e = self.y[sl] - beta[:, 0]
            sse += float(e @ e)
            if not loo:
                lev = wii * inv[:, 0, 0]
                trace += float(lev.sum())
            if not grad:
                continue
            # c_ij = (A_i^-1 z_ij)_0 ; local residual r_ij = y_j - z_ij' b_i
            C = np.einsum("mp,mnp->mn", inv[:, 0, :], Z, optimize=True)
            R = self.y[None, :] - np.einsum("mnp,mp->mn", Z, beta, optimize=True)
            if loo:
                CR = C * R
                for s in range(k):
                    dW[s][rows, cols] = 0.0
                    d_sse[s] -= 2.0 * float(e @ np.einsum("mn,mn->m", dW[s], CR))
            else:
                CR = C * R
                C2 = C * C
                for s in range(k):
                    d_sse[s] -= 2.0 * float(e @ np.einsum("mn,mn->m", dW[s], CR))
                    d_trace[s] += float(
                        dW[s][rows, cols] @ inv[:, 0, 0]
                        - wii @ np.einsum("mn,mn->m", dW[s], C2)
                    )
        if loo:
            return sse / n, d_sse / n
        s2 = sse / n
        if not s2 > 0 or trace + 2.0 >= n:
            return float("inf"), zero
        num, den = 1.0 + trace / n, 1.0 - (trace + 2.0) / n
        value = float(np.log(s2) + num / den)
        dv = d_sse / sse + d_trace * (1.0 / den + num / den**2) / n
        return value, dv


def _leverage_factor(h: np.ndarray) -> np.ndarray:
    """``1 / (1 - h)``; 0 for an observation that alone identifies the fit
    (its residual is zero by construction)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 / (1.0 - h)
    return np.where(1.0 - h > 1e-8, f, np.where(np.isfinite(h), 0.0, np.nan))


def gradient_criterion(
    linear: LocalPolynomial, cubic: LocalPolynomial, bw: np.ndarray
) -> float:
    """Gradient-based cross-validation ([@henderson2015gradient]):
    ``(1/n) sum_i |b_{-i}(x_i) - b3(x_i)|^2`` with ``b_{-i}`` the
    leave-one-out local linear slopes and ``b3`` the slopes of a local cubic
    fit without cross products, both at the bandwidth ``bw``."""
    rows = np.arange(linear.n)
    _, b1 = linear.fit(linear.x, linear.c, bw, deriv=True, own=rows)
    _, b3 = cubic.fit(cubic.x, cubic.c, bw, deriv=True)
    assert b1 is not None and b3 is not None
    diff = b1 - b3
    if not np.all(np.isfinite(diff)):
        return float("inf")
    return float(np.mean(np.sum(diff * diff, axis=1)))
