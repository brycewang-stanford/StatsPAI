"""Likelihood of the smooth-transition VAR with a covariance matrix in
each regime: ``y_t ~ N(mu_1t (1 - G_t) + mu_2t G_t, (1 - G_t) S_1 + G_t
S_2)``.

Given ``(gamma, c, S_1, S_2)`` the coefficients are a generalised least
squares fit, so the search runs over the transition and the Cholesky
factors only; the gradient is analytic. The covariance of the estimates
comes from differences of the analytic score of the full likelihood.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from . import _st_core as core


def vech_index(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Row and column of the lower triangle, column by column."""
    cols, rows = np.triu_indices(k)
    return rows, cols


def _unpack_chol(v: np.ndarray, k: int) -> np.ndarray:
    rows, cols = vech_index(k)
    L = np.zeros((k, k))
    L[rows, cols] = v
    d = np.arange(k)
    L[d, d] = np.exp(L[d, d])
    return L


def _pack_chol(S: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(S)
    d = np.arange(S.shape[0])
    L[d, d] = np.log(L[d, d])
    rows, cols = vech_index(S.shape[0])
    return np.asarray(L[rows, cols])


class RegimeCovLikelihood:
    """Pieces of the likelihood for a given sample and transition."""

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
        self.scale = core.scale_of(kind, z)

    def _gls(self, P: np.ndarray, W: np.ndarray) -> np.ndarray:
        k, q = self.k, W.shape[1]
        H = np.empty((k * q, k * q))
        r = np.empty(k * q)
        PY = np.einsum("tij,tj->ti", P, self.Y)
        for i in range(k):
            r[i * q : (i + 1) * q] = W.T @ PY[:, i]
            for j in range(i, k):
                block = W.T @ (W * P[:, i, j][:, None])
                H[i * q : (i + 1) * q, j * q : (j + 1) * q] = block
                H[j * q : (j + 1) * q, i * q : (i + 1) * q] = block.T
        return np.asarray(np.linalg.solve(H, r).reshape(k, q).T)

    def evaluate(
        self,
        gamma: float,
        c: float,
        S1: np.ndarray,
        S2: np.ndarray,
        B: Any = None,
    ) -> Dict[str, Any]:
        """Log-likelihood terms, score pieces and (when ``B`` is not given)
        the GLS coefficients."""
        G, dg, dc = core.transition(self.kind, self.z, gamma, c)
        Om = (1.0 - G)[:, None, None] * S1 + G[:, None, None] * S2
        P = np.linalg.inv(Om)
        W = np.hstack([self.X1 * (1.0 - G)[:, None], self.X2 * G[:, None]])
        if B is None:
            B = self._gls(P, W)
        E = self.Y - W @ B
        Pe = np.einsum("tij,tj->ti", P, E)
        ld = np.linalg.slogdet(Om)[1]
        terms = -0.5 * (
            self.k * np.log(2.0 * np.pi) + ld + np.einsum("ti,ti->t", E, Pe)
        )
        M = P - Pe[:, :, None] * Pe[:, None, :]
        q1 = self.X1.shape[1]
        D = self.X2 @ B[q1:] - self.X1 @ B[:q1]
        dG = np.einsum("ti,ti->t", Pe, D) - 0.5 * np.einsum("tij,ij->t", M, S2 - S1)
        return {
            "terms": terms,
            "G": G,
            "W": W,
            "B": B,
            "E": E,
            "Pe": Pe,
            "M": M,
            "s_gamma": dG * dg,
            "s_c": dG * dc,
        }

    def objective(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        """Minus the mean log-likelihood with the coefficients profiled,
        and its gradient in ``(log(gamma * scale), c, chol S_1, chol
        S_2)``."""
        k = self.k
        h = k * (k + 1) // 2
        gamma = float(np.exp(u[0])) / self.scale
        L1, L2 = _unpack_chol(u[2 : 2 + h], k), _unpack_chol(u[2 + h :], k)
        try:
            p = self.evaluate(gamma, float(u[1]), L1 @ L1.T, L2 @ L2.T)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros(u.size)
        val = float(p["terms"].mean())
        if not np.isfinite(val):
            return 1e10, np.zeros(u.size)
        grad = [p["s_gamma"].mean() * gamma, p["s_c"].mean()]
        rows, cols = vech_index(k)
        for weight, L in ((1.0 - p["G"], L1), (p["G"], L2)):
            A = -0.5 * np.einsum("t,tij->ij", weight, p["M"]) / self.T
            dL = 2.0 * A @ L
            g = dL[rows, cols]
            diag = rows == cols
            g[diag] *= np.diag(L)
            grad.extend(g.tolist())
        return -val, -np.asarray(grad)

    def score_terms(self, theta: np.ndarray, q: int) -> np.ndarray:
        """Per-observation scores in ``(B by equation, gamma, c, vech S_1,
        vech S_2)``."""
        k = self.k
        h = k * (k + 1) // 2
        B = theta[: k * q].reshape(k, q).T
        gamma, c = theta[k * q], theta[k * q + 1]
        rows, cols = vech_index(k)
        S = []
        for part in (theta[k * q + 2 : k * q + 2 + h], theta[k * q + 2 + h :]):
            m = np.zeros((k, k))
            m[rows, cols] = part
            m[cols, rows] = part
            S.append(m)
        p = self.evaluate(float(gamma), float(c), S[0], S[1], B)
        out = [p["W"] * p["Pe"][:, i][:, None] for i in range(k)]
        out.append(np.column_stack([p["s_gamma"], p["s_c"]]))
        twice = np.where(rows == cols, 1.0, 2.0)
        for weight in (1.0 - p["G"], p["G"]):
            out.append(-0.5 * weight[:, None] * p["M"][:, rows, cols] * twice[None, :])
        return np.hstack(out)


def fit_regime_covariance(
    lik: RegimeCovLikelihood, starts: List[Tuple[float, float]], profile: core.Profile
) -> Dict[str, Any]:
    """Maximise from several ``(gamma, c)``, each with the regime-weighted
    residual covariances of the constant-covariance fit."""
    k = lik.k
    sd = float(np.std(lik.z, ddof=1))
    h = k * (k + 1) // 2
    bounds = [
        (np.log(core.GAMMA_RANGE[0]), np.log(core.GAMMA_RANGE[1])),
        (float(lik.z.min()), float(lik.z.max())),
    ] + [(None, None)] * (2 * h)
    best = None
    for gamma, c in starts:
        p = profile.parts(gamma, c)
        if not np.isfinite(p["value"]):
            continue
        covs = []
        for w in (1.0 - p["G"], p["G"]):
            S = (p["E"] * w[:, None]).T @ p["E"] / max(w.sum(), 1e-12)
            covs.append(0.9 * S + 0.1 * p["S"])
        u0 = np.concatenate(
            [[np.log(gamma * lik.scale), c], _pack_chol(covs[0]), _pack_chol(covs[1])]
        )
        res = minimize(
            lik.objective,
            u0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-9, "maxcor": 30},
        )
        if best is None or res.fun < best.fun - 1e-12:
            best = res
    if best is None:
        return {"ok": False}
    u = np.asarray(best.x, float)
    _, grad = lik.objective(u)
    scaled = np.abs(grad * np.r_[1.0, sd, np.ones(2 * h)])
    L1, L2 = _unpack_chol(u[2 : 2 + h], k), _unpack_chol(u[2 + h :], k)
    return {
        "ok": True,
        "gamma": float(np.exp(u[0])) / lik.scale,
        "gamma_scaled": float(np.exp(u[0])),
        "c": float(u[1]),
        "S1": L1 @ L1.T,
        "S2": L2 @ L2.T,
        "gradient": float(scaled.max()),
        "edge_gamma_high": u[0] > bounds[0][1] - 1e-6,
        "edge_gamma_low": u[0] < bounds[0][0] + 1e-6,
        "edge_c": min(u[1] - bounds[1][0], bounds[1][1] - u[1]) < 1e-6 * sd,
    }


def score_hessian(
    lik: RegimeCovLikelihood, theta: np.ndarray, q: int, scale: np.ndarray
) -> np.ndarray:
    """Minus the Hessian of the log-likelihood from central differences of
    the analytic score."""
    n = theta.size
    H = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1e-5 * max(abs(theta[i]), 1e-2 * scale[i])
        up = lik.score_terms(theta + e, q).sum(axis=0)
        dn = lik.score_terms(theta - e, q).sum(axis=0)
        H[:, i] = -(up - dn) / (2.0 * e[i])
    return (H + H.T) / 2.0
