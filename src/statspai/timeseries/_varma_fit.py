"""Maximisation of the VARMA likelihoods."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, TypeAlias

import numpy as np

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, DataInsufficient, NumericalInstability
from . import _varma_core as core
from ._varma_spec import Spec

Array: TypeAlias = np.ndarray
H_STEP = 1e-30  # complex step


def long_ar_residuals(z: Array, max_order: int) -> Array:
    """Residuals of a VAR whose order minimises the AIC up to ``max_order``
    (a common sample); the rows before the first lag are zero."""
    T, k = z.shape
    max_order = max(1, min(max_order, (T - 1) // (2 * k + 2)))
    best = (np.inf, 1)
    Y = z[max_order:]
    for p in range(1, max_order + 1):
        X = np.column_stack(
            [np.ones(T - max_order)]
            + [z[max_order - j : T - j] for j in range(1, p + 1)]
        )
        e = Y - X @ _lstsq(X, Y, rcond=None)[0]
        _, ld = np.linalg.slogdet(e.T @ e / len(e))
        best = min(best, (float(ld + 2.0 * p * k * k / len(e)), p))
    p = best[1]
    X = np.column_stack([np.ones(T - p)] + [z[p - j : T - j] for j in range(1, p + 1)])
    out = np.zeros_like(z)
    out[p:] = z[p:] - X @ _lstsq(X, z[p:], rcond=None)[0]
    return out


def shrink(spec: Spec, theta: Array, kinds: Tuple[str, ...], factor: float) -> Array:
    """Multiply the lag-``l`` matrices of the given blocks by ``factor**l``:
    the companion roots are multiplied by ``factor``."""
    out = theta.copy()
    for i, c in enumerate(spec.coefs):
        if c.kind in kinds:
            lag = c.lag * spec.s if c.kind in ("sar", "sma") else c.lag
            out[i] *= factor**lag
    return out


class Restriction:
    """``theta = theta0 + N phi``."""

    def __init__(self, theta0: Array, N: Array) -> None:
        self.theta0, self.N = theta0, N

    def full(self, phi: Array) -> Array:
        return np.asarray(self.theta0 + self.N @ phi)

    def free(self, theta: Array) -> Array:
        return np.asarray(self.N.T @ (theta - self.theta0))


def starting_values(spec: Spec, z: Array, res: Restriction, stationary: bool) -> Array:
    """Hannan-Rissanen estimate, pulled inside the invertible (and, for the
    exact likelihood, the stationary) region."""
    e = long_ar_residuals(z, spec.p + spec.q + spec.P + spec.Q + 9)
    phi = None
    for skip in range(min(12, z.shape[0] // 4), -1, -4):
        phi = spec.linear_start(z[skip:], e[skip:], res.theta0, res.N)
        if phi is not None:
            break
    if phi is None:
        raise DataInsufficient(
            f"sp.varma: {z.shape[0]} observations do not determine "
            f"{res.N.shape[1]} coefficients (or the lagged series are "
            "collinear).",
            recovery_hint="Lower the orders or use a longer series.",
        )
    theta = res.full(phi)
    blocks = [(("ma", "sma"), "ma")] + ([(("ar", "sar"), "ar")] if stationary else [])
    for kinds, which in blocks:
        for _ in range(60):
            red = spec.reduced(theta)
            radius = core.ma_radius(red) if which == "ma" else core.ar_radius(red)
            if radius < 0.97:
                break
            theta = shrink(spec, theta, kinds, min(0.95 / radius, 0.97))
    return res.free(theta)


def numerical_hessian(
    grad: Callable[[Array], Array], x: Array, scale: Array
) -> Tuple[Array, bool]:
    """Central differences of a gradient that is exact to rounding; the step
    is 1e-4 of a standard error. The flag is ``False`` when a step left the
    parameter space."""
    n = x.size
    H = np.zeros((n, n))
    for i in range(n):
        h = 1e-4 * scale[i]
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        H[i] = (grad(up) - grad(down)) / (2.0 * h)
    if not np.all(np.isfinite(H)):
        return H, False
    return (H + H.T) / 2.0, True


def scaled_inverse(A: Array) -> Array:
    """Pseudo-inverse of an information matrix after scaling its diagonal to
    one, so that the units of the series do not matter."""
    d = np.sqrt(np.clip(np.diag(A), 1e-300, None))
    return np.asarray(np.linalg.pinv(A / np.outer(d, d), rcond=1e-13) / np.outer(d, d))


def _maximise(
    value: Callable[[Array], float],
    grad: Callable[[Array], Array],
    scoring: Callable[[Array], Array],
    x: Array,
    maxiter: int,
    tol: float,
    newton: bool = False,
) -> Tuple[Array, Dict[str, Any]]:
    """Scoring with a step search, then Newton steps on the observed
    information. ``scoring`` returns a positive-definite approximation."""
    f = value(x)
    n_iter = 0
    ok = False
    decrement = np.inf
    for n_iter in range(1, maxiter + 1):
        g = grad(x)
        A = scoring(x)
        V = scaled_inverse(A)
        se = np.sqrt(np.clip(np.diag(V), 1e-300, None))
        if newton:
            H, fine = numerical_hessian(grad, x, se)
            if fine and np.linalg.eigvalsh(-H * np.outer(se, se)).min() > 1e-10:
                V = scaled_inverse(-H)
        step = V @ g
        decrement = float(g @ step)
        if decrement < tol:
            ok = True
            break
        newton = newton or decrement < 1e-2 or n_iter > 12
        size, improved = 1.0, False
        for _ in range(40):
            trial = value(x + size * step)
            if np.isfinite(trial) and trial >= f + 1e-4 * size * decrement:
                improved = True
                break
            size *= 0.5
        if not improved:
            # no ascent at the resolution of the arithmetic
            ok = decrement < 1e-7
            break
        x, f = x + size * step, trial
    return x, {
        "converged": ok,
        "iterations": n_iter,
        "newton_decrement": decrement,
    }


# ------------------------------------------------------- conditional likelihood
class Conditional:
    """Concentrated conditional likelihood of the rows ``m, ..., T - 1``."""

    def __init__(
        self, spec: Spec, z: Array, res: Restriction, a_start: Optional[Array]
    ) -> None:
        self.spec, self.z, self.res, self.a_start = spec, z, res, a_start
        self.m = spec.max_lag
        self.n = z.shape[0] - self.m

    def innovations(self, phi: Array) -> Tuple[core.Reduced, Array]:
        red = self.spec.reduced(self.res.full(phi))
        return red, core.innovations(red, self.z, self.m, self.a_start)

    def value(self, phi: Array) -> float:
        red = self.spec.reduced(self.res.full(phi))
        if red.ma_lags.size and core.ma_radius(red) >= 1.0:
            return -np.inf
        a = core.innovations(red, self.z, self.m, self.a_start)
        if not np.all(np.isfinite(a)):
            return -np.inf
        return core.concentrated(a[self.m :], self.z.shape[1])[0]

    def tangent(self, phi: Array) -> Tuple[Array, Array, Array]:
        red, a = self.innovations(phi)
        dc, dar, dma = self.spec.jacobian(self.res.full(phi), self.res.N)
        da = core.tangents(
            red, self.z, a, dc, dar, dma, self.m, self.a_start is not None
        )
        a, da = a[self.m :], da[:, self.m :]
        sinv = np.linalg.inv(a.T @ a / self.n)
        return a, da, sinv

    def grad(self, phi: Array) -> Array:
        a, da, sinv = self.tangent(phi)
        return np.asarray(-np.einsum("pti,ti->p", da, a @ sinv))

    def information(self, phi: Array) -> Array:
        _, da, sinv = self.tangent(phi)
        flat = da.reshape(da.shape[0], -1)
        return np.asarray(flat @ (da @ sinv).reshape(da.shape[0], -1).T)

    def maximise(
        self, phi: Array, maxiter: int, tol: float
    ) -> Tuple[Array, Dict[str, Any]]:
        if not np.isfinite(self.value(phi)):
            raise ConvergenceFailure(
                "sp.varma: the likelihood is not finite at the starting values.",
                recovery_hint="Pass start= or lower the orders.",
            )
        return _maximise(self.value, self.grad, self.information, phi, maxiter, tol)


# ---------------------------------- full Gaussian likelihood, Sigma a parameter
class Full:
    """Likelihood in ``(phi, vech Sigma)``: exact, or conditional with
    missing values."""

    def __init__(self, spec: Spec, lay: core.Layout, res: Restriction) -> None:
        self.spec, self.lay, self.res = spec, lay, res
        self.k = lay.z.shape[1]
        self.n_free = res.N.shape[1]
        self.tri = np.tril_indices(self.k)
        # The exact likelihood is smooth across the unit circle (a root and
        # its reciprocal give the same value), so a maximum on the circle is
        # a stationary point: let the search step over it, as far as the
        # recursion stays accurate.
        self.ma_limit = 1.0 + 8.0 / lay.z.shape[0] if lay.exact else 1.0

    def split(self, x: Array) -> Tuple[core.Reduced, Array]:
        red = self.spec.reduced(self.res.theta0 + self.res.N @ x[: self.n_free])
        S = np.zeros((self.k, self.k), dtype=x.dtype)
        S[self.tri] = x[self.n_free :]
        S = S + S.T - np.diag(np.diag(S))
        return red, S

    def feasible(self, x: Array) -> bool:
        red, S = self.split(x)
        if np.linalg.eigvalsh(S).min() <= 0:
            return False
        if red.ma_lags.size and core.ma_radius(red) >= self.ma_limit:
            return False
        if not self.lay.exact or not red.ar_lags.size:
            return True
        return core.ar_radius(red) < 1.0 - 1e-9

    def value(self, x: Array) -> float:
        if not self.feasible(x):
            return -np.inf
        ll = core.gaussian(*self.split(x), self.lay).loglik
        return float(ll) if np.isfinite(ll) else -np.inf

    def grad(self, x: Array) -> Array:
        g = np.empty(x.size)
        for j in range(x.size):
            xc = x.astype(complex)
            xc[j] += 1j * H_STEP
            g[j] = core.gaussian(*self.split(xc), self.lay).loglik.imag / H_STEP
        return g

    def scoring_at(self, phi: Array, sigma: Array, z: Array) -> Array:
        """Information of the conditional problem on completed data."""
        a_start = np.zeros((self.spec.max_lag, self.k))
        cond = Conditional(self.spec, z, self.res, a_start)
        _, da, _ = cond.tangent(phi)
        n = self.n_free
        out = np.zeros((n + self.tri[0].size,) * 2)
        sinv = np.linalg.inv(sigma)
        out[:n, :n] = da.reshape(n, -1) @ (da @ sinv).reshape(n, -1).T
        D = []
        for i, j in zip(*self.tri):
            E = np.zeros((self.k, self.k))
            E[i, j] = E[j, i] = 1.0
            D.append(sinv @ E)
        half = 0.5 * cond.n
        for a, Da in enumerate(D):
            for b, Db in enumerate(D):
                out[n + a, n + b] = half * np.trace(Da @ Db)
        return out

    def maximise(
        self, x: Array, filled: Array, maxiter: int, tol: float
    ) -> Tuple[Array, Dict[str, Any]]:
        if not np.isfinite(self.value(x)):
            raise ConvergenceFailure(
                "sp.varma: the likelihood is not finite at the starting values.",
                recovery_hint="Pass start= or lower the orders.",
            )

        def scoring(x: Array) -> Array:
            _, S = self.split(x)
            return self.scoring_at(x[: self.n_free], S, filled)

        for attempt in range(12):
            x, info = _maximise(
                self.value, self.grad, scoring, x, maxiter, tol, newton=attempt > 0
            )
            red, _ = self.split(x)
            radius = core.ma_radius(red)
            if radius <= 1.0 + 1e-6:
                break
            # landed on a non-invertible twin: go to the invertible one
            other = self.invertible_twin(x, radius)
            if other is None or not np.isfinite(self.value(other)):
                break
            x = other
        return x, info

    def invertible_twin(self, x: Array, radius: float) -> Optional[Array]:
        """The parameters with the same autocovariances and an invertible
        moving average; a start towards it when the model is restricted."""
        theta = self.res.full(x[: self.n_free])
        red, S = self.split(x)
        plain = self.spec.form == "varma" and not self.spec.Q + self.spec.P
        if plain and self.n_free == theta.size:
            found = core.invertible_factor(red.ma, red.ma_lags, S)
            if found is not None:
                ma, S = found
                for i, c in enumerate(self.spec.coefs):
                    if c.kind == "ma":
                        theta[i] = ma[c.lag - 1, c.eq, c.var]
                return np.asarray(np.concatenate([theta, S[self.tri]]))
        theta = shrink(self.spec, theta, ("ma", "sma"), radius**-2.0)
        return np.asarray(np.concatenate([self.res.free(theta), x[self.n_free :]]))


def covariance(
    grad: Callable[[Array], Array], info: Array, x: Array, warn: Callable[[str], None]
) -> Array:
    """Inverse observed information, with a step scaled by ``info``."""
    scale = np.sqrt(np.clip(np.diag(scaled_inverse(info)), 1e-300, None))
    H, ok = numerical_hessian(grad, x, scale)
    if not ok:
        raise NumericalInstability(
            "sp.varma: the information matrix could not be evaluated.",
            recovery_hint="Use vce='eim' with method='conditional', or lower "
            "the orders.",
        )
    w = np.linalg.eigvalsh(-H * np.outer(scale, scale))
    if w.min() <= 1e-8 * max(w.max(), 1.0):
        warn(
            "sp.varma: the observed information matrix is singular or not "
            "positive definite; AR and MA factors may nearly cancel and the "
            "standard errors are unreliable. Lower the orders or look at "
            "sp.eccm / sp.kronecker_index."
        )
    return scaled_inverse(-H)
