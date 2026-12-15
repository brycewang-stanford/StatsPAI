"""Estimation kernel of the smooth-transition models (``sp.star``,
``sp.stvar``).

``Y_t = B_1' x_{1t} (1 - G_t) + B_2' x_{2t} G_t + e_t`` with ``G_t =
G(z_t; gamma, c)``. Given ``(gamma, c)`` the model is linear, so the
criterion (the sum of squares, or the log determinant of the residual
covariance for several equations) is profiled on two parameters. Its
gradient follows from the envelope theorem.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

#: search range of the smoothness times the scale of z
GAMMA_RANGE = (0.1, 1000.0)


def scale_of(kind: str, z: np.ndarray) -> float:
    """Factor that makes ``gamma`` free of the units of ``z``: the
    standard deviation for the logistic, the variance for the exponential."""
    s = float(np.std(z, ddof=1))
    return s if kind == "logistic" else s * s


def transition(
    kind: str, z: np.ndarray, gamma: float, c: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``G`` and its derivatives with respect to ``gamma`` and ``c``."""
    u = z - c
    if kind == "logistic":
        G = expit(gamma * u)
        g = G * expit(-gamma * u)
        return G, g * u, -gamma * g
    w = np.exp(-gamma * u * u)
    return -np.expm1(-gamma * u * u), u * u * w, -2.0 * gamma * u * w


class Profile:
    """The profiled criterion and the pieces of the fit at ``(gamma, c)``."""

    def __init__(
        self,
        Y: np.ndarray,
        X1: np.ndarray,
        X2: np.ndarray,
        z: np.ndarray,
        kind: str,
    ) -> None:
        self.Y, self.X1, self.X2, self.z, self.kind = Y, X1, X2, z, kind
        self.T, self.k = Y.shape
        self.scale = scale_of(kind, z)

    def parts(self, gamma: float, c: float) -> Dict[str, Any]:
        G, dg, dc = transition(self.kind, self.z, gamma, c)
        W = np.hstack([self.X1 * (1.0 - G)[:, None], self.X2 * G[:, None]])
        Q, R = np.linalg.qr(W)
        d = np.abs(np.diag(R))
        if not d.min() > 1e-9 * d.max():
            return {"value": np.inf}
        B = np.linalg.solve(R, Q.T @ self.Y)
        E = self.Y - W @ B
        S = E.T @ E / self.T
        if self.k == 1:
            value = float(np.log(S[0, 0])) if S[0, 0] > 0 else -np.inf
        else:
            sign, value = np.linalg.slogdet(S)
            value = float(value) if sign > 0 else np.inf
        q1 = self.X1.shape[1]
        D = self.X2 @ B[q1:] - self.X1 @ B[:q1]
        return {
            "value": value,
            "G": G,
            "dg": dg,
            "dc": dc,
            "W": W,
            "B": B,
            "E": E,
            "S": S,
            "D": D,
        }

    def objective(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        """Log determinant of the residual covariance and its gradient in
        ``u = (log(gamma * scale), c)``."""
        gamma = float(np.exp(u[0])) / self.scale
        p = self.parts(gamma, float(u[1]))
        if not np.isfinite(p["value"]):
            return 1e10, np.zeros(2)
        sinv = np.linalg.inv(p["S"])
        w = np.sum((p["E"] @ sinv) * p["D"], axis=1)
        grad = np.array(
            [
                -2.0 / self.T * float(w @ p["dg"]) * gamma,
                -2.0 / self.T * float(w @ p["dc"]),
            ]
        )
        return p["value"], grad


def _newton(
    f: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    u: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Newton steps on differences of the gradient, until the decrement is
    at rounding level."""
    val, g = f(u)
    for _ in range(25):
        H: np.ndarray = np.empty((2, 2))
        for i in range(2):
            e = np.zeros(2)
            e[i] = 1e-5 * scale[i]
            H[:, i] = (f(u + e)[1] - f(u - e)[1]) / (2.0 * e[i])
        H = (H + H.T) / 2.0
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not float(g @ step) > 0:
            break
        t = 1.0
        while t > 1e-6:
            cand = u - t * step
            v, gc = f(cand)
            if v <= val + 1e-13 * max(1.0, abs(val)):
                break
            t *= 0.5
        else:
            break
        u, val, g = cand, v, gc
        if float(g @ np.linalg.solve(H, g)) < 1e-20:
            break
    return u


def step_cuts(profile: Profile, lo: float, hi: float) -> np.ndarray:
    """Locations between ``lo`` and ``hi`` ordered by the criterion of the
    model whose transition is a step there, the limit of the logistic as
    ``gamma`` grows. Every gap between two observed values is tried: the
    transitions near the limit are narrower than any grid for ``c``."""
    order = np.argsort(profile.z, kind="stable")
    z = profile.z[order]
    Y = profile.Y[order]
    cut = np.flatnonzero(z[1:] > z[:-1]) + 1
    mid = (z[cut - 1] + z[cut]) / 2.0
    keep = (mid >= lo) & (mid <= hi)
    keep &= (cut > profile.X1.shape[1]) & (profile.T - cut > profile.X2.shape[1])
    cut, mid = cut[keep], mid[keep]
    if cut.size == 0:
        return np.asarray(cut.astype(float))
    S = np.broadcast_to(Y.T @ Y, (cut.size, profile.k, profile.k)).copy()
    for X, low in ((profile.X1, True), (profile.X2, False)):
        Q = np.linalg.qr(X)[0][order]  # orthonormal columns, same fit
        xx = np.cumsum(np.einsum("ti,tj->tij", Q, Q), axis=0)
        xy = np.cumsum(np.einsum("ti,tj->tij", Q, Y), axis=0)
        A, b = xx[cut - 1], xy[cut - 1]
        if not low:
            A, b = xx[-1] - A, xy[-1] - b
        ridge = 1e-12 * np.eye(Q.shape[1])
        S -= np.swapaxes(b, 1, 2) @ np.linalg.solve(A + ridge, b)
    sign, value = np.linalg.slogdet(S)
    value = np.where(sign > 0, value, np.inf)
    return np.asarray(mid[np.argsort(value, kind="stable")])


def search(
    profile: Profile,
    trim: Tuple[float, float],
    n_gamma: int = 25,
    n_c: int = 40,
    start: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Global search over ``(gamma, c)``: a grid and, for the logistic, the
    best steps; then bounded quasi-Newton from the best of them, then
    Newton. When the minimum is a step, ``interior`` holds the best local
    minimum with a gradual transition (``gamma`` below 50 in units of the
    scale)."""
    z = profile.z
    lo, hi = np.quantile(z, trim)
    gam = np.linspace(np.log(0.5), np.log(100.0), n_gamma)
    cs = np.linspace(lo, hi, n_c)
    starts: List[Tuple[float, np.ndarray]] = []
    if start is not None:
        u = np.array([np.log(start[0] * profile.scale), start[1]])
        starts.append((profile.objective(u)[0], u))
    else:
        val = np.full((n_gamma, n_c), np.inf)
        for i, a in enumerate(gam):
            for j, c in enumerate(cs):
                val[i, j] = profile.parts(np.exp(a) / profile.scale, c)["value"]
        pad = np.pad(val, 1, constant_values=np.inf)
        around = np.min(
            [
                pad[1 + di : 1 + di + n_gamma, 1 + dj : 1 + dj + n_c]
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                if (di, dj) != (0, 0)
            ],
            axis=0,
        )
        for i, j in np.argwhere((val <= around) & np.isfinite(val)):
            starts.append((float(val[i, j]), np.array([gam[i], cs[j]])))
        starts.sort(key=lambda s: s[0])
        starts = starts[:6]
        if profile.kind == "logistic":
            steep = []
            for rank, c in enumerate(step_cuts(profile, lo, hi)[:20]):
                for a in (GAMMA_RANGE[1], 300.0, 100.0, 30.0)[: 4 if rank < 5 else 1]:
                    v = profile.parts(a / profile.scale, float(c))["value"]
                    if np.isfinite(v):
                        steep.append((float(v), np.array([np.log(a), float(c)])))
            steep.sort(key=lambda s: s[0])
            starts += steep[:4]
    if not starts:
        return {"ok": False}
    bounds = [
        (np.log(GAMMA_RANGE[0]), np.log(GAMMA_RANGE[1])),
        (float(z.min()), float(z.max())),
    ]
    best_u, best_f = starts[0][1], np.inf
    inner_u, inner_f = None, np.inf
    for _, u0 in starts:
        res = minimize(
            profile.objective,
            u0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-10},
        )
        if res.fun < best_f - 1e-12:
            best_f, best_u = float(res.fun), np.asarray(res.x)
        inside = all(a + 1e-6 < v < b - 1e-6 for v, (a, b) in zip(res.x, bounds))
        inside = inside and res.x[0] < np.log(50.0)
        if inside and res.fun < inner_f and np.max(np.abs(res.jac)) < 1e-5:
            inner_f, inner_u = float(res.fun), np.asarray(res.x)
    at_edge = [
        bool(abs(best_u[i] - b) < 1e-6 * max(1.0, abs(b)))
        for i, pair in enumerate(bounds)
        for b in pair
    ]
    if not any(at_edge):
        polished = _newton(
            profile.objective, best_u, np.array([1.0, float(np.std(z, ddof=1))])
        )
        # a valley that falls towards the outside of the box: the minimum
        # inside it is on the edge, although the gradient there is small
        for i, (a, b) in enumerate(bounds):
            at_edge[2 * i] |= bool(polished[i] <= a)
            at_edge[2 * i + 1] |= bool(polished[i] >= b)
        if not any(at_edge):
            best_u = polished
    value, grad = profile.objective(best_u)
    return {
        "ok": True,
        "gamma": float(np.exp(best_u[0])) / profile.scale,
        "c": float(best_u[1]),
        "value": value,
        "gradient": float(
            np.max(np.abs(grad * np.array([1.0, float(np.std(z, ddof=1))])))
        ),
        "gamma_scaled": float(np.exp(best_u[0])),
        "edge_gamma_high": at_edge[1],
        "edge_gamma_low": at_edge[0],
        "edge_c": at_edge[2] or at_edge[3],
        "starts": len(starts),
        "interior": (
            None
            if inner_u is None
            else (
                float(np.exp(inner_u[0])) / profile.scale,
                float(inner_u[1]),
                inner_f - value,
            )
        ),
    }


def interior_hint(opt: Dict[str, Any]) -> str:
    """Text naming the best gradual fit when the minimum is a step."""
    if opt.get("interior") is None:
        return ""
    gamma, c, loss = opt["interior"]
    return (
        f" The best gradual fit is at gamma={gamma:.4g}, c={c:.4g}; it raises "
        f"the log (determinant) of the error variance by {loss:.2g}. Keep it "
        f"with start=({gamma:.4g}, {c:.4g})."
    )


def jacobian(p: Dict[str, Any]) -> np.ndarray:
    """(T, k, n_par) derivatives of the conditional means with respect to
    ``(vec of B by equation, gamma, c)``."""
    T, q = p["W"].shape
    k = p["E"].shape[1]
    J = np.zeros((T, k, k * q + 2))
    for i in range(k):
        J[:, i, i * q : (i + 1) * q] = p["W"]
        J[:, i, -2] = p["D"][:, i] * p["dg"]
        J[:, i, -1] = p["D"][:, i] * p["dc"]
    return J
