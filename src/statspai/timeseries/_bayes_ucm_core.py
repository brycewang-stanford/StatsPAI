"""State space of ``sp.bayes_ucm``: the likelihood with the states
integrated out, the prior of the parameters and the draws of the states."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility
from ..mcmc._ts_common import MarginalModel

_K: Dict[str, Any] = {}
TRENDS = ("rwalk", "rwdrift", "smooth", "lltrend")


def _filter_py(
    y: np.ndarray,
    Z: np.ndarray,
    F: np.ndarray,
    c: np.ndarray,
    Q: np.ndarray,
    H: float,
    a0: np.ndarray,
    P0: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kalman filter of ``y_t = Z'a_t + N(0, H)``, ``a_t = c + F a_{t-1} +
    N(0, Q)`` with ``a_0 ~ N(a0, P0)``; missing ``y_t`` are skipped.

    Returns the log-likelihood and what the smoother needs: one-step
    predictions and variances of the states, the errors and their variances.
    """
    T, m = y.shape[0], Z.shape[0]
    ap = np.empty((T, m))
    Pp = np.empty((T, m, m))
    err = np.empty(T)
    S = np.empty(T)
    a = a0.copy()
    P = P0.copy()
    ll = 0.0
    for t in range(T):
        a = c + F @ a
        P = F @ P @ F.T + Q
        ap[t], Pp[t] = a, P
        PZ = P @ Z
        s = Z @ PZ + H
        if np.isnan(y[t]):
            err[t], S[t] = 0.0, np.inf
            continue
        e = y[t] - Z @ a
        err[t], S[t] = e, s
        ll -= 0.5 * (np.log(2.0 * np.pi * s) + e * e / s)
        a = a + PZ * (e / s)
        P = P - np.outer(PZ, PZ) / s
    return ll, ap, Pp, err, S


def _smooth_py(
    Z: np.ndarray,
    F: np.ndarray,
    ap: np.ndarray,
    Pp: np.ndarray,
    err: np.ndarray,
    S: np.ndarray,
) -> np.ndarray:
    """Smoothed means of the states."""
    T, m = ap.shape
    out = np.empty((T, m))
    r = np.zeros(m)
    for t in range(T - 1, -1, -1):
        r = F.T @ r if t < T - 1 else r
        if np.isfinite(S[t]):
            # r_{t-1} = Z v / S + (I - Z K') r
            PZ = Pp[t] @ Z
            r = r + Z * ((err[t] - PZ @ r) / S[t])
        out[t] = ap[t] + Pp[t] @ r
    return out


def _tridiag_draw_py(
    rng: Any, y: np.ndarray, r: np.ndarray, q: np.ndarray, m0: float, v0: float
) -> np.ndarray:
    """Random-walk trend ``tau`` given ``y_t ~ N(tau_t, r_t)`` and innovation
    variances ``q_t``, ``tau_0 ~ N(m0, v0)``."""
    T = y.shape[0]
    d = np.empty(T)
    b = np.empty(T)
    x = np.empty(T)
    for t in range(T):
        pv = 1.0 / (q[t] + v0) if t == 0 else 1.0 / q[t]
        d[t] = 1.0 / r[t] + pv + (1.0 / q[t + 1] if t < T - 1 else 0.0)
        b[t] = y[t] / r[t] + (m0 * pv if t == 0 else 0.0)
    for t in range(1, T):
        w = -1.0 / q[t] / d[t - 1]
        d[t] -= w * (-1.0 / q[t])
        b[t] -= w * b[t - 1]
    x[T - 1] = b[T - 1] / d[T - 1] + rng.standard_normal() / np.sqrt(d[T - 1])
    for t in range(T - 2, -1, -1):
        x[t] = (b[t] + x[t + 1] / q[t + 1]) / d[t] + rng.standard_normal() / np.sqrt(
            d[t]
        )
    return x


def kernels() -> Dict[str, Any]:
    """Compiled filter, smoother and trend draw."""
    if not _K:
        from numba import njit  # type: ignore[import-untyped]

        g = globals()
        for name in ("filter", "smooth", "tridiag_draw"):
            _K[name] = njit(cache=True)(g[f"_{name}_py"])
    return _K


class VariancePrior:
    """Prior of a variance: ``('invgamma', a, b)``, ``('uniform', lo, hi)`` on
    the variance or ``('halfnormal', s)`` on the standard deviation."""

    def __init__(self, spec: Any, fn: str, name: str) -> None:
        try:
            self.kind = str(spec[0]).lower()
            self.args = tuple(float(v) for v in spec[1:])
        except (TypeError, ValueError, IndexError) as exc:
            raise self._error(fn, name, spec) from exc
        want = {"invgamma": 2, "uniform": 2, "halfnormal": 1}
        ok = want.get(self.kind) == len(self.args)
        if ok and self.kind == "uniform":
            ok = 0.0 <= self.args[0] < self.args[1]
        elif ok:
            ok = min(self.args) > 0
        if not ok:
            raise self._error(fn, name, spec)

    @staticmethod
    def _error(fn: str, name: str, spec: Any) -> MethodIncompatibility:
        return MethodIncompatibility(
            f"{fn}: the prior of the {name} variance, {spec!r}, is not valid.",
            recovery_hint="Use ('invgamma', shape, scale), ('uniform', low, high) "
            "on the variance, or ('halfnormal', scale) on the standard deviation.",
        )

    def logpdf(self, v: float) -> float:
        from scipy.special import gammaln

        if self.kind == "invgamma":
            a, b = self.args
            return float(a * np.log(b) - gammaln(a) - (a + 1) * np.log(v) - b / v)
        if self.kind == "uniform":
            lo, hi = self.args
            return float(-np.log(hi - lo)) if lo <= v <= hi else -np.inf
        s = self.args[0]
        return float(
            0.5 * np.log(2 / np.pi) - np.log(s) - 0.5 * v / s**2 - 0.5 * np.log(4 * v)
        )

    def start(self) -> float:
        if self.kind == "invgamma":
            return self.args[1] / (self.args[0] + 1.0)
        if self.kind == "uniform":
            return 0.5 * sum(self.args)
        return 0.25 * self.args[0] ** 2

    def __str__(self) -> str:
        inner = ", ".join(f"{a:g}" for a in self.args)
        if self.kind == "halfnormal":
            return f"sd ~ N+(0, {self.args[0]:g}^2)"
        return f"variance ~ {'IG' if self.kind == 'invgamma' else 'U'}({inner})"


class UcmModel(MarginalModel):
    """``y = trend + cycle + irregular`` with constant variances."""

    def __init__(
        self,
        y: np.ndarray,
        trend: str,
        cycle: Optional[str],
        irregular: bool,
        priors: Dict[str, VariancePrior],
        phi_prior: Tuple[np.ndarray, np.ndarray],
        drift_prior: Tuple[float, float],
        initial: Tuple[np.ndarray, np.ndarray],
        cycle_initial: str,
    ) -> None:
        self.y, self.trend, self.irregular = y, trend, irregular
        self.order = {None: 0, "ar1": 1, "ar2": 2}[cycle]
        self.parts = [*(["irregular"] if irregular else [])]
        self.parts += ["trend"] if trend != "lltrend" else ["trend", "slope"]
        self.parts += ["cycle"] if self.order else []
        self.priors, self.phi_prior, self.drift_prior = priors, phi_prior, drift_prior
        self.initial, self.cycle_initial = initial, cycle_initial
        self.names = [f"sigma_{p}" for p in self.parts]
        self.names += [f"phi[{j + 1}]" for j in range(self.order)]
        self.drift = trend == "rwdrift"
        if self.drift:
            self.names.append("drift")
        self.nv = len(self.parts)
        self.kt = 1 if trend in ("rwalk", "rwdrift") else 2
        self.ms = self.kt + self.order
        self.k = kernels()

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(draws, dtype=float)).copy()
        d[:, : self.nv] = 2.0 * np.log(d[:, : self.nv])
        if self.order == 1:
            d[:, self.nv] = np.arctanh(d[:, self.nv])
        elif self.order == 2:
            p2 = d[:, self.nv + 1].copy()
            d[:, self.nv] = np.arctanh(d[:, self.nv] / (1.0 - p2))
            d[:, self.nv + 1] = np.arctanh(p2)
        return d

    def from_u(self, u: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(u, dtype=float)).copy()
        d[:, : self.nv] = np.exp(0.5 * d[:, : self.nv])
        if self.order == 1:
            d[:, self.nv] = np.tanh(d[:, self.nv])
        elif self.order == 2:
            p2 = np.tanh(d[:, self.nv + 1])
            d[:, self.nv] = np.tanh(d[:, self.nv]) * (1.0 - p2)
            d[:, self.nv + 1] = p2
        return d

    def system(self, th: np.ndarray) -> Tuple[Any, ...]:
        """``Z, F, c, Q, H, a0, P0`` at the parameters ``th``."""
        var = dict(zip(self.parts, th[: self.nv] ** 2))
        phi = th[self.nv : self.nv + self.order]
        m, kt = self.ms, self.kt
        Z, F, Q = np.zeros(m), np.zeros((m, m)), np.zeros((m, m))
        c, a0, P0 = np.zeros(m), np.zeros(m), np.zeros((m, m))
        Z[0] = 1.0
        Q[0, 0] = var["trend"]
        if self.trend == "smooth":  # (tau_t, tau_{t-1})
            F[0, 0], F[0, 1], F[1, 0] = 2.0, -1.0, 1.0
        elif self.trend == "lltrend":  # (tau_t, slope_t)
            F[0, 0] = F[0, 1] = F[1, 1] = 1.0
            Q[1, 1] = var["slope"]
        else:
            F[0, 0] = 1.0
            if self.drift:
                c[0] = th[-1]
        a0[:kt] = self.initial[0]
        P0[np.arange(kt), np.arange(kt)] = self.initial[1]
        if self.order:
            Z[kt] = 1.0
            F[kt, kt : kt + self.order] = phi
            Q[kt, kt] = var["cycle"]
            if self.order == 2:
                F[kt + 1, kt] = 1.0
            if self.cycle_initial == "stationary":
                P0[kt:, kt:] = _stationary(phi, var["cycle"])
        return Z, F, c, Q, float(var.get("irregular", 0.0)), a0, P0

    def log_prior(self, th: np.ndarray) -> float:
        """Log prior density of the variances, ``phi`` and the drift."""
        out = 0.0
        for p, sd in zip(self.parts, th[: self.nv]):
            out += self.priors[p].logpdf(sd * sd)
        if self.order:
            e = th[self.nv : self.nv + self.order] - self.phi_prior[0]
            # normal truncated to the stationary region (constant left out)
            v = self.phi_prior[1]
            out += float(-0.5 * np.sum(e * e / v + np.log(2 * np.pi * v)))
        if self.drift:
            a, b = self.drift_prior
            out += float(-0.5 * ((th[-1] - a) ** 2 / b + np.log(2 * np.pi * b)))
        return out

    def log_likelihood(self, th: np.ndarray) -> float:
        return float(self.k["filter"](self.y, *self.system(th))[0])

    def log_kernel(self, u: np.ndarray) -> float:
        u = np.asarray(u, dtype=float)
        if np.abs(u[: self.nv]).max() > 60 or not np.isfinite(u).all():
            return -float("inf")
        th = self.from_u(u[None, :])[0]
        lp = self.log_prior(th)
        if not np.isfinite(lp):
            return -float("inf")
        jac = float(u[: self.nv].sum())  # d sigma^2 / d u
        if self.order:
            r = np.tanh(u[self.nv : self.nv + self.order])
            if np.abs(r).max() >= 1.0 - 1e-12:
                return -float("inf")
            jac += float(np.sum(np.log1p(-r * r)))
            if self.order == 2:
                jac += float(np.log1p(-r[1]))
        ll = self.log_likelihood(th)
        return lp + jac + ll if np.isfinite(ll) else -np.inf

    def start(self) -> np.ndarray:
        th = [np.sqrt(self.priors[p].start()) for p in self.parts]
        if self.order == 1:
            th.append(float(np.clip(self.phi_prior[0][0], -0.9, 0.9)))
        elif self.order == 2:
            p1, p2 = self.phi_prior[0]
            ok = abs(p2) < 0.95 and abs(p1) < 0.95 * (1.0 - p2)
            th += [float(p1), float(p2)] if ok else [0.5, 0.0]
        if self.drift:
            th.append(float(self.drift_prior[0]))
        return np.asarray(self.to_u(np.array(th)[None, :])[0])

    def draw_states(
        self, rng: np.random.Generator, th: np.ndarray, horizon: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """One draw of the states given the data and ``th``, and the path of
        the series over the next ``horizon`` dates.

        Simulation smoother: draw states and data from the model, smooth the
        difference between the data and the simulated data.
        """
        Z, F, c, Q, H, a0, P0 = self.system(th)
        T, m = self.y.size, self.ms
        q = np.sqrt(np.diag(Q))
        chol = _psd_root(P0)
        a = a0 + chol @ rng.standard_normal(m)
        sim = np.empty((T, m))
        eta = rng.standard_normal((T, m)) * q
        for t in range(T):
            a = c + F @ a + eta[t]
            sim[t] = a
        ysim = sim @ Z + np.sqrt(H) * rng.standard_normal(T)
        zero = np.zeros(m)
        _, ap, Pp, err, S = self.k["filter"](
            self.y - ysim, Z, F, zero, Q, H, zero, P0
        )  # fmt: skip
        out = sim + self.k["smooth"](Z, F, ap, Pp, err, S)
        ahead = np.empty(horizon)
        a = out[-1]
        for h in range(horizon):
            a = c + F @ a + q * rng.standard_normal(m)
            ahead[h] = Z @ a + np.sqrt(H) * rng.standard_normal()
        return out, ahead


def _stationary(phi: np.ndarray, v: float) -> np.ndarray:
    """Covariance of ``(c_t, c_{t-1})`` of a stationary autoregression."""
    if phi.size == 1:
        return np.array([[v / (1.0 - phi[0] ** 2)]])
    p1, p2 = phi
    g0 = v * (1 - p2) / ((1 + p2) * ((1 - p2) ** 2 - p1**2))
    g1 = g0 * p1 / (1 - p2)
    return np.array([[g0, g1], [g1, g0]])


def _psd_root(P: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (P + P.T))
    out: np.ndarray = vecs * np.sqrt(np.clip(vals, 0.0, None))
    return out


class TrendVolatility:
    """Gibbs sweep of the local level model in which both log variances are
    random walks: ``h_t = h_{t-1} + omega z_t`` with ``omega ~ N(0, V)``."""

    def __init__(
        self,
        y: np.ndarray,
        initial: Tuple[float, float],
        log_initial: np.ndarray,
        log_initial_var: float,
        scale_var: float,
    ) -> None:
        from ._bayes_kernels import kernels as volatility

        self.y, self.initial = y, initial
        self.m0, self.v0, self.V = log_initial, log_initial_var, scale_var
        self.k, self.vk = kernels(), volatility()

    def sweep(
        self, rng: np.random.Generator, h: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """Draw the trend, then update ``h`` (T x 2: irregular, trend) and
        the scales ``w`` in place."""
        m0, v0 = self.initial
        tau = self.k["tridiag_draw"](
            rng, self.y, np.exp(h[:, 0]), np.exp(h[:, 1]), m0, v0
        )
        t0v = 1.0 / (1.0 / v0 + np.exp(-h[0, 1]))
        tau0 = t0v * (m0 / v0 + tau[0] * np.exp(-h[0, 1])) + np.sqrt(
            t0v
        ) * rng.standard_normal()  # fmt: skip
        resid = (self.y - tau, np.diff(tau, prepend=tau0))
        for j in range(2):
            h[:, j], w[j] = self.path(rng, resid[j] ** 2, h[:, j].copy(), w[j], j)
        return np.asarray(tau)

    def path(
        self, rng: np.random.Generator, r2: np.ndarray, h: np.ndarray, w: float, j: int
    ) -> Tuple[np.ndarray, float]:
        """One log-variance path and its scale, interweaving the two
        parameterisations."""
        T, s2 = h.size, w * w
        m0, v0 = float(self.m0[j]), self.v0
        size = int(rng.choice([8, 20, 60]))
        self.vk["logvol_blocks"](rng, r2, 0.0, h, 0.0, 1.0, s2, m0, v0 + s2, size)
        pv = 1.0 / (1.0 / v0 + 1.0 / s2)
        h0 = pv * (m0 / v0 + h[0] / s2) + np.sqrt(pv) * rng.standard_normal()
        ss = float(np.sum(np.diff(h, prepend=h0) ** 2))
        new = 0.5 * ss / rng.gamma(0.5 * (T - 1))
        if np.log(rng.random()) < -0.5 * (new - s2) / self.V:
            s2 = new
        sd = float(np.sqrt(s2))
        z = (h - h0) / sd
        m, sd, _ = self.vk["logvol_scale"](
            rng, r2, 0.0, z, m0, v0, self.V, h0, sd, 0.0, 0.0,
            float(np.log(r2.mean() + 1e-300)),
        )  # fmt: skip
        return m + sd * z, max(abs(float(sd)), 1e-12)


def state_names(mdl: UcmModel) -> List[Tuple[str, int]]:
    """Reported components and their position in the state vector."""
    out = [("trend", 0)]
    if mdl.trend == "lltrend":
        out.append(("slope", 1))
    if mdl.order:
        out.append(("cycle", mdl.kt))
    return out


__all__ = ["UcmModel", "TrendVolatility", "VariancePrior", "state_names", "TRENDS"]
