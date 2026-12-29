"""Spatial panels with serially correlated errors and random effects (ML).

Balanced panel of ``N`` units and ``T`` periods::

    y_t = rho W y_t + X_t b + u_t
    u_t = c + e_t,   e_t = lambda W_e e_t + v_t,   v_t = psi v_{t-1} + a_t

``c ~ N(0, sigma_u^2)`` and ``a_t ~ N(0, sigma_e^2)``; every component can be
left out. With ``phi = sigma_u^2 / sigma_e^2``, ``S = (B'B)^-1``, ``B = I -
lambda W_e`` and ``V`` the AR(1) covariance with unit innovation variance,
the errors have covariance ``sigma_e^2 (phi J_T (x) G + V (x) S)`` where

* ``G = I``: unit effects without spatial correlation (Anselin, Baltagi);
* ``G = S``: unit effects share the spatial process (Kapoor, Kelejian, Prucha);
* ``G = (B_u'B_u)^-1``, ``B_u = I - lambda_u W_e``: a process of their own
  (Baltagi, Egger, Pfaffermayr).

Multiplying each unit's series by the AR(1) filter ``C`` (``C V C' = I``)
turns ``V`` into the identity and the unit effect into ``C 1 = d g``. One
direction (``g``) then has covariance ``M = phi d^2 G + S`` and the other
``T - 1`` have ``S``, so nothing larger than ``N x N`` is factorised. ``b``
and ``sigma_e^2`` are profiled out; the score in the other parameters is
analytic.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
from scipy import linalg
from scipy.optimize import minimize

from ...core._linalg import matrix_rank as _matrix_rank
from ...exceptions import AssumptionWarning, ConvergenceFailure, NumericalInstability

__all__ = ["fit_serial_panel"]


class _Model:
    """Profile likelihood on ``(N, T)`` arrays."""

    def __init__(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        W: np.ndarray,
        We: np.ndarray,
        lag: bool,
        err: bool,
        serial: bool,
        re: str,
    ) -> None:
        self.N, self.T = Y.shape
        self.k = X.shape[2]
        self.W, self.We = W, We
        self.re = re
        self.omega = np.linalg.eigvals(W)
        self.omega_e = np.linalg.eigvals(We)
        # columns of Z: X, y, W y
        self.Z = np.concatenate([X, Y[:, :, None], (W @ Y)[:, :, None]], axis=2)
        self.names: List[str] = []
        bounds: List[Tuple[float, float]] = []
        if lag:
            self.names.append("rho")
            bounds.append(_interval(self.omega))
        if err:
            self.names.append("lambda")
            bounds.append(_interval(self.omega_e))
        if serial:
            self.names.append("psi")
            bounds.append((-1.0, 1.0))
        if re != "none":
            self.names.append("phi")
            bounds.append((0.0, np.inf))
            if re == "general":
                self.names.append("lambda_u")
                bounds.append(_interval(self.omega_e))
        self.bounds = bounds

    def unpack(self, th: np.ndarray) -> Dict[str, float]:
        out = {"rho": 0.0, "lambda": 0.0, "psi": 0.0, "phi": 0.0, "lambda_u": 0.0}
        out.update(zip(self.names, (float(v) for v in th)))
        return out

    def moments(
        self, th: np.ndarray, deriv: bool = True
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], float, Dict[str, float]]:
        """``Z' Omega^-1 Z``, its derivatives, ``log|Omega|`` and derivatives."""
        p = self.unpack(th)
        N, T = self.N, self.T
        lam, psi, phi = p["lambda"], p["psi"], p["phi"]
        We = self.We
        B = np.eye(N) - lam * We
        K = B.T @ B
        c = np.sqrt(1.0 - psi**2)
        Z = self.Z
        Zs = np.empty_like(Z)
        Zs[:, 0] = c * Z[:, 0]
        Zs[:, 1:] = Z[:, 1:] - psi * Z[:, :-1]
        one = np.full(T, 1.0 - psi)
        one[0] = c
        d2 = float(one @ one)
        BZ = np.einsum("ij,jtk->itk", B, Zs)
        C = np.einsum("itk,itl->kl", BZ, BZ)
        logdet_b = float(np.sum(np.log(1.0 - lam * self.omega_e)).real)
        logdet = -N * np.log(1.0 - psi**2) - 2.0 * T * logdet_b
        dC: Dict[str, np.ndarray] = {}
        dlog: Dict[str, float] = {}
        KZs = np.einsum("ij,jtk->itk", K, Zs) if deriv else None
        if deriv:
            if "lambda" in self.names:
                WB = We.T @ B
                dK = -(WB + WB.T)
                WZ = np.einsum("ij,jtk->itk", We, Zs)
                h = np.einsum("itk,itl->kl", WZ, BZ)
                dC["lambda"] = -(h + h.T)
                tr = float(np.sum(self.omega_e / (1.0 - lam * self.omega_e)).real)
                dlog["lambda"] = 2.0 * T * tr
            if "psi" in self.names:
                dZ = np.empty_like(Z)
                dZ[:, 0] = -psi / c * Z[:, 0]
                dZ[:, 1:] = -Z[:, :-1]
                h = np.einsum("itk,itl->kl", dZ, cast(np.ndarray, KZs))
                dC["psi"] = h + h.T
                dlog["psi"] = 2.0 * N * psi / (1.0 - psi**2)
        if self.re == "none":
            return C, dC, logdet, dlog
        # ----- the direction of the unit effects: covariance M instead of S
        S = linalg.cho_solve(linalg.cho_factor(K), np.eye(N))
        if self.re == "independent":
            G = np.eye(N)
        elif self.re == "kkp":
            G = S
        else:
            Bu = np.eye(N) - p["lambda_u"] * We
            G = linalg.cho_solve(linalg.cho_factor(Bu.T @ Bu), np.eye(N))
        M = phi * d2 * G + S
        cf = linalg.cho_factor(M, lower=True)
        Minv = linalg.cho_solve(cf, np.eye(N))
        g = one / np.sqrt(d2)
        zb = np.einsum("itk,t->ik", Zs, g)
        Kz, Mz = K @ zb, Minv @ zb
        C = C - zb.T @ Kz + zb.T @ Mz
        logdet += 2.0 * float(np.sum(np.log(np.diag(cf[0])))) + 2.0 * logdet_b
        if not deriv:
            return C, dC, logdet, dlog

        def through_m(dM: np.ndarray) -> Tuple[np.ndarray, float]:
            return -Mz.T @ dM @ Mz, float(np.sum(Minv * dM))

        if "lambda" in self.names:
            dS = -S @ dK @ S
            dM = (1.0 + phi * d2) * dS if self.re == "kkp" else dS
            q, t = through_m(dM)
            dC["lambda"] = dC["lambda"] - zb.T @ dK @ zb + q
            dlog["lambda"] += t - float(np.sum(K * dS))
        dg = np.full(T, -1.0)
        dg[0] = -psi / c
        if "psi" in self.names:
            dd2 = -2.0 * psi - 2.0 * (T - 1) * (1.0 - psi)
            gp = dg / np.sqrt(d2) - 0.5 * g * dd2 / d2
            dzb = np.einsum("itk,t->ik", dZ, g) + np.einsum("itk,t->ik", Zs, gp)
            h = dzb.T @ (Mz - Kz)
            q, t = through_m(phi * dd2 * G)
            dC["psi"] = dC["psi"] + h + h.T + q
            dlog["psi"] += t
        dC["phi"], dlog["phi"] = through_m(d2 * G)
        if self.re == "general":
            WB = We.T @ Bu
            dG = G @ (WB + WB.T) @ G
            dC["lambda_u"], dlog["lambda_u"] = through_m(phi * d2 * dG)
        return C, dC, logdet, dlog

    def _log_a(self, rho: float) -> Tuple[float, float]:
        a = 1.0 - rho * self.omega
        return float(np.sum(np.log(a)).real), float(np.sum(self.omega / a).real)

    def profile(self, th: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, float]:
        """Profile log-likelihood, its gradient, ``b`` and ``sigma_e^2``."""
        C, dC, logdet, dlog = self.moments(th)
        k, NT = self.k, self.N * self.T
        rho = self.unpack(th)["rho"]
        Cxx = C[:k, :k]
        rhs = C[:k, k] - rho * C[:k, k + 1]
        if not np.all(np.diag(Cxx) > 0):
            raise np.linalg.LinAlgError("X' Omega^-1 X is not positive definite")
        scale = 1.0 / np.sqrt(np.diag(Cxx))
        cf = linalg.cho_factor(Cxx * scale[:, None] * scale[None, :])
        b = scale * linalg.cho_solve(cf, scale * rhs)
        w = np.concatenate([-b, [1.0, -rho]])  # e = Z w
        Cw = C @ w
        s2 = float(w @ Cw) / NT
        la, dla = self._log_a(rho)
        ll = -0.5 * NT * (np.log(2 * np.pi * s2) + 1.0) - 0.5 * logdet + self.T * la
        grad = [
            (
                float(Cw[k + 1]) / s2 - self.T * dla
                if nm == "rho"
                else -0.5 * dlog[nm] - 0.5 * float(w @ dC[nm] @ w) / s2
            )
            for nm in self.names
        ]
        return float(ll), np.asarray(grad), b, s2

    def full_gradient(self, par: np.ndarray) -> np.ndarray:
        """Score in ``(b, theta, sigma_e^2)``."""
        k, NT = self.k, self.N * self.T
        b, th, s2 = par[:k], par[k:-1], float(par[-1])
        C, dC, _, dlog = self.moments(th)
        rho = self.unpack(th)["rho"]
        w = np.concatenate([-b, [1.0, -rho]])
        Cw = C @ w
        _, dla = self._log_a(rho)
        mid = [
            (
                float(Cw[k + 1]) / s2 - self.T * dla
                if nm == "rho"
                else -0.5 * dlog[nm] - 0.5 * float(w @ dC[nm] @ w) / s2
            )
            for nm in self.names
        ]
        last = -0.5 * NT / s2 + 0.5 * float(w @ Cw) / s2**2
        return np.concatenate([Cw[:k] / s2, mid, [last]])


def _interval(omega: np.ndarray) -> Tuple[float, float]:
    real = omega.real[np.abs(omega.imag) < 1e-10]
    low, high = float(real.min()), float(real.max())
    if not (low < 0 < high):
        raise NumericalInstability(
            "spatial_panel: W has no negative or no positive real eigenvalue, so "
            "the admissible interval of the spatial parameter is unbounded.",
            recovery_hint="Use contiguity or distance weights with a zero diagonal.",
        )
    return 1.0 / low, 1.0 / high


def _maximise(mod: _Model) -> Tuple[np.ndarray, List[str]]:
    """Multi-start quasi-Newton, then Newton steps on the analytic score.

    ``phi`` is searched as ``phi / (1 + phi)``. Returns the estimate and the
    names of parameters on their boundary.
    """
    names = mod.names
    if not names:
        return np.zeros(0), []
    pos = names.index("phi") if "phi" in names else -1
    box = []
    for nm, (a, b) in zip(names, mod.bounds):
        if nm == "phi":
            box.append((0.0, 1.0 - 1e-6))
        else:
            pad = 1e-6 * (b - a)
            box.append((a + pad, b - pad))

    def to_theta(q: np.ndarray) -> np.ndarray:
        th = np.array(q, dtype=float)
        if pos >= 0:
            th[pos] = q[pos] / (1.0 - q[pos])
        return th

    def objective(q: np.ndarray) -> Tuple[float, np.ndarray]:
        try:
            ll, grad, _, _ = mod.profile(to_theta(q))
        except (np.linalg.LinAlgError, ValueError):
            return 1e15, np.zeros(q.size)
        if not np.isfinite(ll):
            return 1e15, np.zeros(q.size)
        if pos >= 0:
            grad = grad.copy()
            grad[pos] /= (1.0 - q[pos]) ** 2
        return -ll, -grad

    grid = {
        "rho": (0.0, 0.4),
        "lambda": (0.0, 0.5),
        "lambda_u": (0.0,),
        "psi": (0.0, 0.6, 0.95),
        "phi": (0.1, 0.8),
    }
    mesh = np.array(np.meshgrid(*[grid[nm] for nm in names])).reshape(len(names), -1).T
    for j, (a, b) in enumerate(box):
        mesh[:, j] = np.clip(mesh[:, j], a + 0.05 * (b - a), b - 1e-3 * (b - a))
    start = np.array([objective(q)[0] for q in mesh])
    best = None
    for i in np.argsort(start)[:4]:
        res = minimize(
            objective,
            mesh[i],
            jac=True,
            method="L-BFGS-B",
            bounds=box,
            options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-9},
        )
        if best is None or res.fun < best.fun - 1e-9:
            best = res
    if best is None or not np.isfinite(best.fun) or best.fun >= 1e14:
        raise ConvergenceFailure(
            "spatial_panel: the likelihood could not be evaluated.",
            recovery_hint="Check W, and that the regressors are not collinear.",
        )
    q = np.array(best.x)
    edge = [
        nm
        for nm, v, (a, b) in zip(names, q, box)
        if v <= a + 1e-7 * (b - a) or (nm != "phi" and v >= b - 1e-5 * (b - a))
    ]
    if "phi" in edge:
        q[pos] = 0.0
    th = to_theta(q)
    free = np.array([nm not in edge for nm in names])
    for _ in range(20):
        _, grad, _, _ = mod.profile(th)
        if not free.any():
            break
        H = _jacobian(lambda v: mod.profile(v)[1], th, mod.bounds)[np.ix_(free, free)]
        try:
            step = np.linalg.solve(H, grad[free])
        except np.linalg.LinAlgError:
            break
        new = th.copy()
        new[free] -= step
        inside = all(a < v < b for v, (a, b), f in zip(new, mod.bounds, free) if f)
        if not inside or np.max(np.linalg.eigvalsh(0.5 * (H + H.T))) >= 0:
            break
        # close to the optimum the likelihood itself is flat to rounding
        if mod.profile(new)[0] < mod.profile(th)[0] - 1e-7:
            break
        th = new
        if np.max(np.abs(step) / np.maximum(1.0, np.abs(th[free]))) < 1e-11:
            break
    return th, edge


def _jacobian(
    f: Any, x: np.ndarray, bounds: Optional[List[Tuple[float, float]]] = None
) -> np.ndarray:
    """Central differences with one Richardson step, kept inside ``bounds``."""
    m = x.size
    J = np.zeros((np.atleast_1d(f(x)).size, m))
    for j in range(m):
        h = 1e-4 * max(abs(x[j]), 1e-2)
        if bounds is not None and j < len(bounds):
            lo, hi = bounds[j]
            h = min(h, 0.2 * max(min(x[j] - lo, hi - x[j]), 1e-12))
            if x[j] <= lo:
                # forward difference on the boundary (variance ratio of zero)
                h = 1e-6
                a = x.copy()
                a[j] += h
                b = x.copy()
                b[j] += 2 * h
                J[:, j] = (4 * f(a) - 3 * f(x) - f(b)) / (2 * h)
                continue

        def diff(step: float) -> np.ndarray:
            a, b = x.copy(), x.copy()
            a[j] += step
            b[j] -= step
            return np.asarray((f(a) - f(b)) / (2 * step))

        J[:, j] = (4 * diff(h / 2) - diff(h)) / 3
    return J


def fit_serial_panel(
    Y: np.ndarray,
    X_mats: List[np.ndarray],
    names: List[str],
    Wd: np.ndarray,
    We: np.ndarray,
    model: str,
    serial: bool,
    re: str,
    vce: str = "oim",
) -> Dict[str, Any]:
    """Fit on ``(N, T)`` arrays; ``re`` in ``none | independent | kkp | general``."""
    N, T = Y.shape
    cols = [np.ones((N, T)), *X_mats]
    labels = ["const", *names]
    if model == "sdm":
        cols += [Wd @ x for x in X_mats]
        labels += [f"W_{v}" for v in names]
    X = np.stack(cols, axis=2)
    k = X.shape[2]
    flat = X.reshape(N * T, k)
    norm = np.sqrt(np.sum(flat**2, axis=0))
    if np.any(norm == 0) or _matrix_rank(flat / np.maximum(norm, 1e-300)) < k:
        raise NumericalInstability(
            f"spatial_panel: the regressors {labels[1:]} are collinear with each "
            "other or with the constant.",
            recovery_hint="Drop the redundant regressors.",
        )
    mod = _Model(
        Y,
        X,
        Wd,
        We,
        lag=model in ("sar", "sdm", "sac"),
        err=model in ("sem", "sac"),
        serial=serial,
        re=re,
    )
    th, edge = _maximise(mod)
    ll, _, b, s2 = mod.profile(th)
    if edge:
        zero = [nm for nm in edge if nm == "phi"]
        rest = [nm for nm in edge if nm != "phi"]
        msg = []
        if zero:
            msg.append(
                "the variance of the unit effects is estimated as zero; the fit "
                "equals the pooled model and sigma_u has no standard error"
            )
        if rest:
            msg.append(f"{rest} at the boundary of the admissible interval")
        warnings.warn(
            "spatial_panel: " + "; ".join(msg) + ".", AssumptionWarning, stacklevel=4
        )
    q = len(mod.names)
    par = np.concatenate([b, th, [s2]])
    dead = [nm for nm in edge]
    if "phi" in edge and re == "general":
        dead.append("lambda_u")  # not identified without unit effects
    keep = np.array(
        [True] * k + [nm not in dead for nm in mod.names] + [True], dtype=bool
    )
    V = np.full((par.size, par.size), np.nan)
    bnds = [(-np.inf, np.inf)] * k + mod.bounds + [(0.0, np.inf)]
    # columns of b and sigma2 are differenced with the same analytic score;
    # it is linear in b, so no truncation error arises there
    H = _jacobian(mod.full_gradient, par, bnds)
    H = 0.5 * (H + H.T)[np.ix_(keep, keep)]
    try:
        linalg.cho_factor(-H)
        V[np.ix_(keep, keep)] = np.linalg.inv(-H)
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            "spatial_panel: the observed information is not positive definite at "
            "the estimates.",
            recovery_hint="Drop a component of the error structure (serial=, "
            "effects=, model=); the panel may be too short to separate them.",
            diagnostics={"estimates": dict(zip(mod.names, th.tolist()))},
        ) from exc
    if vce == "gls":
        C, *_ = mod.moments(th, deriv=False)
        V[:k, :] = V[:, :k] = np.nan
        V[:k, :k] = s2 * np.linalg.inv(C[:k, :k])
    est = mod.unpack(th)
    phi = est["phi"]
    comp: Dict[str, float] = {"sigma_e": float(np.sqrt(s2))}
    comp["se_sigma_e"] = float(np.sqrt(V[-1, -1]) / (2 * np.sqrt(s2)))
    if re != "none":
        j = k + mod.names.index("phi")
        su = float(np.sqrt(phi * s2))
        comp.update(sigma_u=su, phi=phi, se_phi=float(np.sqrt(V[j, j])))
        if phi > 0:
            g = np.array([s2, phi]) / (2 * su)  # d sigma_u / d(phi, s2)
            cov = V[np.ix_([j, -1], [j, -1])]
            comp["se_sigma_u"] = float(np.sqrt(g @ cov @ g))
        else:
            comp["se_sigma_u"] = float("nan")
    shown = [nm for nm in mod.names if nm != "phi"]
    idx = list(range(k)) + [k + mod.names.index(nm) for nm in shown]
    R = np.einsum("itk,k->it", mod.Z, np.concatenate([-b, [1.0, -est["rho"]]]))
    _, grad, _, _ = mod.profile(th)
    return {
        "names": labels + shown,
        "params": par[idx],
        "se": np.sqrt(np.diag(V))[idx],
        "vcov": V[np.ix_(idx, idx)],
        "components": comp,
        "loglik": ll,
        "residuals": R,
        "sigma2": s2,
        "score": (
            float(np.max(np.abs(grad[[nm not in edge for nm in mod.names]])))
            if q > len(edge)
            else 0.0
        ),
        "boundary": edge,
    }
