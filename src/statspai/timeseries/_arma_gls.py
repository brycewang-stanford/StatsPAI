"""Regression with ARMA errors by exact maximum likelihood, the linear
coefficients concentrated out.

Given the ARMA coefficients, the innovations algorithm whitens the series and
every regressor in one pass; the regression coefficients are then a
least-squares fit and the innovation variance its mean squared residual. The
search runs over the ARMA coefficients alone (and whatever other parameters
the regressors depend on, such as the denominators of transfer functions),
in partial-autocorrelation coordinates, so it stays in the stationary and
invertible region. ``sp.arimax`` and ``sp.arima_bootstrap`` share this code.

The likelihood is the one ``_arma_core.arma_loglike`` evaluates
(Brockwell and Davis, 1991, section 5.2; bib key ``brockwell1991time``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from numba import njit

from ..core._linalg import lstsq as _lstsq
from ._arma_core import expand

_BAD = 1.0e10
#: the search stays this far inside the region (in partial autocorrelations)
_PACF_MAX = 1.0 - 1.0e-10


class Orders(NamedTuple):
    """Orders of a multiplicative seasonal ARMA model."""

    p: int
    q: int
    P: int = 0
    Q: int = 0
    s: int = 0

    @property
    def n_coef(self) -> int:
        return self.p + self.q + self.P + self.Q

    @property
    def blocks(self) -> List[Tuple[int, bool]]:
        """Length and kind (moving average?) of each lag polynomial, in the
        order ar, ma, seasonal ar, seasonal ma."""
        return [(self.p, False), (self.q, True), (self.P, False), (self.Q, True)]


@njit(cache=True)
def _stationary_covariances(
    phi: np.ndarray, theta: np.ndarray
) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Autocovariances of the ARMA process (unit innovation variance), the
    covariances of ``phi(B) x`` with ``x`` and those of the MA part."""
    p, q = phi.shape[0], theta.shape[0]
    m = max(p, q)
    th = np.ones(q + 1)
    th[1:] = theta
    psi = np.zeros(q + 1)
    psi[0] = 1.0
    for j in range(1, q + 1):
        acc = th[j]
        for k in range(1, min(j, p) + 1):
            acc += phi[k - 1] * psi[j - k]
        psi[j] = acc
    b = np.zeros(m + 2)
    c = np.zeros(q + 1)
    for h in range(q + 1):
        for j in range(h, q + 1):
            b[h] += th[j] * psi[j - h]
        for r in range(q - h + 1):
            c[h] += th[r] * th[r + h]
    gam = np.zeros(m + 1)
    A = np.zeros((p + 1, p + 1))
    rhs = np.zeros(p + 1)
    for k in range(p + 1):
        A[k, k] += 1.0
        for j in range(1, p + 1):
            A[k, abs(k - j)] -= phi[j - 1]
        rhs[k] = b[k] if k <= q else 0.0
    if not abs(np.linalg.det(A)) > 1e-300:
        return False, gam, b, c
    g0 = np.linalg.solve(A, rhs)
    for k in range(min(p, m) + 1):
        gam[k] = g0[k]
    for k in range(p + 1, m + 1):
        acc = b[k] if k <= q else 0.0
        for j in range(1, p + 1):
            acc += phi[j - 1] * gam[k - j]
        gam[k] = acc
    return bool(gam[0] > 0.0), gam, b, c


@njit(cache=True)
def whiten(
    M: np.ndarray, phi: np.ndarray, theta: np.ndarray
) -> Tuple[bool, np.ndarray, float]:
    """Standardised one-step innovations of every column of ``M``.

    Returns ``(ok, E, slog)``: ``E = L^{-1} M`` with ``L L'`` the covariance
    of ``n`` consecutive values of the process at unit innovation variance,
    and ``slog = log det(L L')``.
    """
    n, k_col = M.shape
    p, q = phi.shape[0], theta.shape[0]
    m = max(p, q)
    E = np.zeros((n, k_col))
    if m == 0:
        return True, M.copy(), 0.0
    ok, gam, b, c = _stationary_covariances(phi, theta)
    if not ok:
        return False, E, 0.0
    L = max(m - 1, q)
    coef = np.zeros((n, L + 1))
    v = np.zeros(n)
    v[0] = gam[0]
    E[0] = M[0]
    slog = np.log(v[0])
    settled = False  # v has reached its limit and the coefficients repeat
    for nn in range(1, n):
        lo = 0 if nn < m else max(0, nn - q)
        if settled:
            v[nn] = v[nn - 1]
            for j in range(L + 1):
                coef[nn, j] = coef[nn - 1, j]
        else:
            for k in range(lo, nn):
                h = nn - k
                if nn < m:
                    kap = gam[h]
                elif k < m:
                    kap = b[h] if h <= q else 0.0
                else:
                    kap = c[h] if h <= q else 0.0
                acc = kap
                jlo = max(lo, k - q) if k >= m else lo
                for j in range(jlo, k):
                    acc -= coef[k, k - j] * coef[nn, nn - j] * v[j]
                coef[nn, nn - k] = acc / v[k]
            vn = gam[0] if nn < m else c[0]
            for j in range(lo, nn):
                vn -= coef[nn, nn - j] * coef[nn, nn - j] * v[j]
            if not vn > 0.0 or not np.isfinite(vn):
                return False, E, 0.0
            v[nn] = vn
            if nn >= m + q + 1:
                # every coefficient of the last q rows unchanged
                gap = 0.0
                for r in range(nn - q, nn + 1):
                    if v[r] != v[nn]:
                        gap = 1.0
                        break
                    for j in range(1, q + 1):
                        if coef[r, j] != coef[nn, j]:
                            gap = 1.0
                settled = gap == 0.0
        for col in range(k_col):
            pred = 0.0
            if nn >= m:
                for r in range(p):
                    pred += phi[r] * M[nn - 1 - r, col]
            for j in range(1, nn - lo + 1):
                pred += coef[nn, j] * E[nn - j, col]
            E[nn, col] = M[nn, col] - pred
        slog += np.log(v[nn])
    for nn in range(n):
        for col in range(k_col):
            E[nn, col] /= np.sqrt(v[nn])
    return bool(np.isfinite(slog)), E, float(slog)


@njit(cache=True)
def pacf_to_ar(r: np.ndarray) -> np.ndarray:
    """Coefficients of the stationary autoregression with partial
    autocorrelations ``r`` (Durbin-Levinson)."""
    k = r.shape[0]
    a = np.zeros(k)
    for i in range(k):
        prev = a.copy()
        a[i] = r[i]
        for j in range(i):
            a[j] = prev[j] - r[i] * prev[i - 1 - j]
    return a


def ar_to_pacf(a: np.ndarray) -> Optional[np.ndarray]:
    """Inverse of :func:`pacf_to_ar`; None outside the stationary region."""
    cur = np.asarray(a, dtype=float).copy()
    k = cur.size
    r = np.zeros(k)
    for i in range(k - 1, -1, -1):
        r[i] = cur[i]
        if abs(r[i]) >= 1.0:
            return None
        if i:
            cur = (cur[:i] + r[i] * cur[:i][::-1]) / (1.0 - r[i] ** 2)
    return r


def to_region(u: np.ndarray) -> np.ndarray:
    """Unconstrained numbers to coefficients of a stationary autoregression."""
    return np.asarray(pacf_to_ar(np.clip(np.tanh(u), -_PACF_MAX, _PACF_MAX)))


def from_region(a: np.ndarray, shrink: float = 0.98) -> np.ndarray:
    """Inverse of :func:`to_region`; coefficients on or outside the boundary
    are first pulled inside."""
    a = np.asarray(a, dtype=float)
    for _ in range(200):
        r = ar_to_pacf(a)
        if r is not None and np.all(np.abs(r) < 1.0 - 1e-6):
            return np.asarray(np.arctanh(r))
        a = a * shrink ** np.arange(1, a.size + 1)
    return np.zeros(a.size)


@dataclass
class ArmaFit:
    """A maximum of the likelihood."""

    arma: np.ndarray  #: ar, ma, seasonal ar, seasonal ma coefficients
    extra: np.ndarray  #: the other nonlinear parameters
    beta: np.ndarray  #: regression coefficients
    sigma2: float
    loglik: float
    converged: bool
    innovations: np.ndarray  #: standardised by the one-step variance factor


class ArmaRegression:
    """Exact likelihood of ``w = X b + u`` with ``u`` a seasonal ARMA process.

    Parameters
    ----------
    w : numpy.ndarray
        The (differenced) series.
    orders : Orders
    design : callable, optional
        ``design(arma, extra) -> X`` (n x k), the regressors at the given
        nonlinear parameters; None without regressors.
    extra_blocks : sequence of int
        Lengths of further lag polynomials (denominators of transfer
        functions), each kept in the stable region.
    """

    def __init__(
        self,
        w: np.ndarray,
        orders: Orders,
        design: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        extra_blocks: Sequence[int] = (),
    ) -> None:
        self.w = np.ascontiguousarray(np.asarray(w, dtype=float))
        self.orders = orders
        self.design = design
        self.extra_blocks = list(extra_blocks)
        self.n = self.w.shape[0]

    # -- coordinates ------------------------------------------------------
    def split(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Unconstrained vector to ``(arma, extra)`` coefficients."""
        arma, extra, pos = [], [], 0
        for size, moving in self.orders.blocks:
            a = to_region(u[pos : pos + size]) if size else np.empty(0)
            arma.append(-a if moving else a)
            pos += size
        for size in self.extra_blocks:
            extra.append(to_region(u[pos : pos + size]) if size else np.empty(0))
            pos += size
        return (
            np.concatenate(arma) if arma else np.empty(0),
            np.concatenate(extra) if extra else np.empty(0),
        )

    def join(self, arma: np.ndarray, extra: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`split`."""
        out, pos = [], 0
        for size, moving in self.orders.blocks:
            a = np.asarray(arma[pos : pos + size], dtype=float)
            if size:
                out.append(from_region(-a if moving else a))
            pos += size
        pos = 0
        for size in self.extra_blocks:
            if size:
                out.append(from_region(extra[pos : pos + size]))
            pos += size
        return np.concatenate(out) if out else np.empty(0)

    # -- likelihood -------------------------------------------------------
    def loglik(
        self,
        arma: np.ndarray,
        extra: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """``(loglik, sigma2, beta, innovations)`` with the variance, and the
        regression coefficients unless given, concentrated out."""
        none = (-np.inf, np.nan, np.empty(0), np.empty(0))
        phi, theta = expand(
            np.ascontiguousarray(np.asarray(arma, dtype=float)), *self.orders
        )
        X = None if self.design is None else self.design(arma, extra)
        cols = self.w[:, None]
        if X is not None and X.shape[1]:
            if not np.isfinite(X).all():
                return none
            if beta is None:
                cols = np.column_stack([self.w, X])
            else:
                cols = (self.w - X @ beta)[:, None]
        try:
            ok, E, slog = whiten(np.ascontiguousarray(cols), phi, theta)
        except np.linalg.LinAlgError:
            return none
        if not ok:
            return none
        e = E[:, 0]
        if beta is None:
            beta = np.empty(0)
            if E.shape[1] > 1:
                beta = np.linalg.lstsq(E[:, 1:], e, rcond=1e-12)[0]
                e = e - E[:, 1:] @ beta
        rss = float(e @ e)
        if not np.isfinite(rss) or not rss > 0.0:
            return none
        sig = rss / self.n
        ll = -0.5 * (self.n * (np.log(2.0 * np.pi * sig) + 1.0) + slog)
        return float(ll), sig, beta, e

    def _objective(self, u: np.ndarray) -> float:
        arma, extra = self.split(u)
        ll = self.loglik(arma, extra)[0]
        return -ll / self.n if np.isfinite(ll) else _BAD

    # -- search -----------------------------------------------------------
    def maximise(
        self, starts: Sequence[np.ndarray], thorough: bool = True, maxiter: int = 500
    ) -> ArmaFit:
        """Best of the quasi-Newton searches from ``starts`` (unconstrained
        coordinates). ``thorough`` adds a simplex search from the winner and
        polishes again."""
        from scipy import optimize

        k = self.orders.n_coef + sum(self.extra_blocks)
        if k == 0:
            return self._result(np.empty(0), True)

        def run(u0: np.ndarray, method: str = "L-BFGS-B") -> Tuple[np.ndarray, float]:
            if method == "L-BFGS-B":
                opt = {"maxiter": maxiter, "gtol": 1e-9, "ftol": 1e-15, "maxcor": 12}
                res = optimize.minimize(
                    self._objective, u0, method=method, jac="2-point", options=opt
                )
            else:
                opt = {"maxiter": 200 * k, "xatol": 1e-6, "fatol": 1e-12}
                res = optimize.minimize(self._objective, u0, method=method, options=opt)
            return np.asarray(res.x, dtype=float), float(res.fun)

        best: Optional[Tuple[np.ndarray, float]] = None
        for u0 in starts:
            u0 = np.clip(np.asarray(u0, dtype=float), -8.0, 8.0)
            if not self._objective(u0) < _BAD:
                continue
            cand = run(u0)
            if best is None or cand[1] < best[1] - 1e-13:
                best = cand
        if best is None:
            best = run(np.zeros(k))
        if thorough:
            for _ in range(2):
                cand = run(run(best[0], "Nelder-Mead")[0])
                if cand[1] >= best[1] - 1e-11:
                    if cand[1] < best[1]:
                        best = cand
                    break
                best = cand
        return self._result(best[0], self._is_maximum(best[0]))

    def _is_maximum(self, u: np.ndarray) -> bool:
        """Whether the likelihood is flat at ``u``: the gradient is nearly zero,
        or a Newton step along any coordinate would raise the log likelihood
        by less than 1e-6 (a sharply determined coefficient has a visible
        gradient a tiny fraction of a standard error from the maximum)."""
        from ._arima_helpers import near_stationary_point

        f0 = self._objective(u)
        if not f0 < _BAD:
            return False
        if near_stationary_point(self._objective, u):
            return True
        for i in range(u.size):
            h = 1e-5 * max(1.0, abs(u[i]))
            e = np.zeros_like(u)
            e[i] = h
            up, down = self._objective(u + e), self._objective(u - e)
            if max(up, down) >= _BAD:
                return False
            slope, bend = (up - down) / (2 * h), (up - 2 * f0 + down) / h**2
            if abs(slope) < 1e-5:
                continue
            if not bend > 0.0 or self.n * slope**2 / (2 * bend) > 1e-6:
                return False
        return True

    def _result(self, u: np.ndarray, ok: bool) -> ArmaFit:
        arma, extra = self.split(u)
        ll, sig, beta, e = self.loglik(arma, extra)
        return ArmaFit(arma, extra, beta, sig, ll, ok, e)

    # -- curvature --------------------------------------------------------
    def covariance(self, fit: ArmaFit) -> np.ndarray:
        """Inverse of the observed information of ``(arma, extra, beta)``,
        the innovation variance concentrated out (which leaves this block of
        the inverse information unchanged): a numerical Hessian with steps
        of a tenth of a rough standard error, Richardson-extrapolated."""
        k_a, k_e = fit.arma.size, fit.extra.size
        theta = np.concatenate([fit.arma, fit.extra, fit.beta])
        k = theta.size

        def f(t: np.ndarray) -> float:
            return self.loglik(t[:k_a], t[k_a : k_a + k_e], t[k_a + k_e :])[0]

        f0 = f(theta)
        step = np.full(k, np.nan)
        for i in range(k):
            h = 1e-4 * max(abs(theta[i]), 1e-2)
            for _ in range(60):
                # a step that moves the log likelihood by about 0.005
                t = theta.copy()
                t[i] += h
                up = f(t)
                t[i] -= 2 * h
                drop = f0 - 0.5 * (up + f(t))
                if not np.isfinite(drop) or drop > 0.02:
                    h /= 2.5
                elif drop < 0.002:
                    h *= 2.0
                else:
                    break
            step[i] = h

        def hessian(scale: float) -> np.ndarray:
            H = np.empty((k, k))
            h = step * scale
            single = np.empty((k, 2))
            for i in range(k):
                for s, sign in enumerate((1.0, -1.0)):
                    t = theta.copy()
                    t[i] += sign * h[i]
                    single[i, s] = f(t)
                H[i, i] = (single[i, 0] - 2 * f0 + single[i, 1]) / h[i] ** 2
            for i in range(k):
                for j in range(i):
                    tot = 0.0
                    for si, sj in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                        t = theta.copy()
                        t[i] += si * h[i]
                        t[j] += sj * h[j]
                        tot += si * sj * f(t)
                    H[i, j] = H[j, i] = tot / (4 * h[i] * h[j])
            return H

        levels = [hessian(2.0), hessian(1.0), hessian(0.5)]
        a, b = ((4.0 * levels[i + 1] - levels[i]) / 3.0 for i in range(2))
        H = (16.0 * b - a) / 15.0
        if not np.isfinite(H).all():  # the wide step leaves the valid region
            H = b
        if not np.isfinite(H).all():
            return np.full((k, k), np.nan)
        d = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
        try:
            return np.asarray(
                -np.linalg.inv(H * d[:, None] * d[None, :]) * d[:, None] * d[None, :]
            )
        except np.linalg.LinAlgError:
            return np.full((k, k), np.nan)


def lag_filter(x: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """``num(B) / den(B) x`` with ``den`` the coefficients ``d`` of ``1 - d_1 B
    - ...`` and zero values before the first observation."""
    from scipy.signal import lfilter

    return np.asarray(
        lfilter(np.atleast_1d(num), np.r_[1.0, -np.atleast_1d(den)], x, axis=0)
    )


def hannan_rissanen_start(
    w: np.ndarray, orders: Orders, X: Optional[np.ndarray] = None
) -> np.ndarray:
    """Rough ARMA coefficients: residuals of a long autoregression stand in for
    the innovations in a least-squares regression on lags (the lags of the
    expanded polynomials are left out)."""
    n = w.shape[0]
    u = w
    if X is not None and X.shape[1]:
        u = w - X @ _lstsq(X, w, rcond=None)[0]
    lags_ar = list(range(1, orders.p + 1)) + [
        orders.s * j for j in range(1, orders.P + 1)
    ]
    lags_ma = list(range(1, orders.q + 1)) + [
        orders.s * j for j in range(1, orders.Q + 1)
    ]
    top = max(lags_ar + lags_ma + [0])
    long = min(max(int(np.ceil(np.log(n) ** 1.5)), top + 1), n // 4)
    zero = np.zeros(orders.n_coef)
    if long < 1 or n - long - top <= len(lags_ar) + len(lags_ma) + 1:
        return zero
    Z = np.column_stack([u[long - j : n - j] for j in range(1, long + 1)])
    e = np.zeros(n)
    e[long:] = u[long:] - Z @ _lstsq(Z, u[long:], rcond=None)[0]
    t0 = long + top
    cols = [u[t0 - j : n - j] for j in lags_ar] + [e[t0 - j : n - j] for j in lags_ma]
    if not cols:
        return zero
    b = _lstsq(np.column_stack(cols), u[t0:], rcond=None)[0]
    a, m = b[: len(lags_ar)], b[len(lags_ar) :]
    return np.concatenate([a[: orders.p], m[: orders.q], a[orders.p :], m[orders.q :]])
