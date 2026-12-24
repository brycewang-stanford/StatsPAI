"""Parametrisation, likelihood maximisation and rank-adjusted scores of the
copula estimators."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from . import _archimedean as arch
from . import _elliptical as ell
from .model import CopulaModel

_DF_RANGE = (0.2, 1000.0)


class _Spec:
    """Natural parameters of one (unmixed) copula and their transforms."""

    def __init__(self, family: str, dim: int, corr: str, df: Optional[float]) -> None:
        self.family, self.dim, self.corr = family, dim, corr
        self.df_fixed = df
        self.elliptical = family in ("gaussian", "t")
        self.free_df = family == "t" and df is None
        if not self.elliptical:
            self.names = ["theta"]
        elif dim == 2 or corr == "exchangeable":
            self.names = ["rho"]
        else:
            self.names = [
                f"rho_{i + 1}{j + 1}" if dim < 10 else f"rho_{i + 1}_{j + 1}"
                for i in range(dim)
                for j in range(i + 1, dim)
            ]
        self.n_dep = len(self.names)
        if self.free_df:
            self.names = [*self.names, "df"]

    def matrix(self, dep: np.ndarray) -> np.ndarray:
        if self.n_dep == 1:
            return ell.exchangeable(float(dep[0]), self.dim)
        R = np.eye(self.dim)
        iu = np.triu_indices(self.dim, 1)
        R[iu] = dep
        R[(iu[1], iu[0])] = dep
        return R

    def model(self, par: np.ndarray, survival: bool) -> CopulaModel:
        if not self.elliptical:
            return CopulaModel(
                self.family, self.dim, theta=float(par[0]), survival=survival
            )
        df = float(par[-1]) if self.free_df else self.df_fixed
        return CopulaModel(
            self.family,
            self.dim,
            corr=self.matrix(par[: self.n_dep]),
            dof=df if self.family == "t" else None,
            survival=survival,
        )

    def logpdf(self, U: np.ndarray, par: np.ndarray) -> np.ndarray:
        if not self.elliptical:
            return arch.logpdf(self.family, U, float(par[0]))
        df = np.inf
        if self.family == "t":
            df = float(par[-1]) if self.free_df else float(self.df_fixed or 0)
        return ell.logpdf(U, self.matrix(par[: self.n_dep]), df)

    # unconstrained <-> natural -------------------------------------------
    def to_free(self, par: np.ndarray) -> np.ndarray:
        if not self.elliptical:
            t = float(par[0])
            if self.family == "clayton":
                return np.array([np.log(t)])
            if self.family in ("gumbel", "joe"):
                return np.array([np.log(max(t - 1.0, 1e-6))])
            return np.array([t])
        if self.n_dep == 1:
            lo = -1.0 / (self.dim - 1)
            z = (float(par[0]) - lo) / (1.0 - lo)
            out = np.array([np.log(z / (1.0 - z))])
        else:
            out = ell.pack(self.matrix(par[: self.n_dep]))
        if self.free_df:
            out = np.append(out, np.log(par[-1]))
        return out

    def to_natural(self, v: np.ndarray) -> np.ndarray:
        if not self.elliptical:
            if self.family == "clayton":
                return np.array([np.exp(min(v[0], 12.0))])
            if self.family in ("gumbel", "joe"):
                return np.array([1.0 + np.exp(min(v[0], 12.0))])
            return np.array([v[0]])
        if self.n_dep == 1:
            lo = -1.0 / (self.dim - 1)
            dep = np.array([lo + (1.0 - lo) / (1.0 + np.exp(-np.clip(v[0], -36, 36)))])
        else:
            dep = ell.unpack(v[: self.n_dep], self.dim)[np.triu_indices(self.dim, 1)]
        if self.free_df:
            dep = np.append(dep, np.exp(np.clip(v[-1], *np.log(_DF_RANGE))))
        return np.asarray(dep)

    def start(self, U: np.ndarray) -> np.ndarray:
        T = _tau_matrix(U)
        mean_tau = float(T[np.triu_indices(self.dim, 1)].mean())
        if self.elliptical:
            R, _ = ell.nearest_correlation(np.sin(np.pi / 2.0 * T))
            if self.n_dep == 1:
                dep = np.array([np.sin(np.pi / 2.0 * mean_tau)])
                dep = np.clip(dep, -0.95 / (self.dim - 1), 0.98)
            else:
                dep = np.clip(R[np.triu_indices(self.dim, 1)], -0.99, 0.99)
            return np.append(dep, 6.0) if self.free_df else dep
        if self.family == "frank" and self.dim == 2:
            return np.array(
                [arch.theta_from_tau("frank", np.clip(mean_tau, -0.95, 0.95))]
            )
        return np.array(
            [arch.theta_from_tau(self.family, float(np.clip(mean_tau, 0.03, 0.95)))]
        )


def _tau_matrix(U: np.ndarray) -> np.ndarray:
    from scipy.stats import kendalltau

    d = U.shape[1]
    T = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            T[i, j] = T[j, i] = float(kendalltau(U[:, i], U[:, j])[0])
    return T


def _concordance(U: np.ndarray, i: int, j: int) -> np.ndarray:
    """For each row the mean sign of concordance with the other rows."""
    n = U.shape[0]
    out = np.empty(n)
    for start in range(0, n, 512):
        rows = slice(start, start + 512)
        s = np.sign(U[rows, i][:, None] - U[:, i]) * np.sign(
            U[rows, j][:, None] - U[:, j]
        )
        out[rows] = s.sum(axis=1) / (n - 1)
    return out


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------


def _numeric_scores(
    f: Callable[[np.ndarray], np.ndarray], par: np.ndarray, lower: np.ndarray
) -> np.ndarray:
    """Per-observation scores by fourth-order central differences."""
    cols = []
    for k in range(par.size):
        h = 1e-3 * max(abs(par[k]), 0.1)
        room = abs(par[k] - lower[k])
        h = min(h, 0.2 * room) if room > 0 else h
        if abs(par[k]) < 1 and np.isfinite(lower[k]) and lower[k] == -1.0:
            h = min(h, 0.2 * (1.0 - abs(par[k])))
        e = np.zeros(par.size)
        e[k] = h
        cols.append(
            (8 * (f(par + e) - f(par - e)) - (f(par + 2 * e) - f(par - 2 * e)))
            / (12 * h)
        )
    return np.column_stack(cols)


def _lower_bounds(spec: _Spec) -> np.ndarray:
    if not spec.elliptical:
        return np.array(
            [{"clayton": 0.0, "gumbel": 1.0, "joe": 1.0, "frank": -np.inf}[spec.family]]
        )
    out = np.full(spec.n_dep, -1.0)
    return np.append(out, 0.0) if spec.free_df else out


def _hessian(
    f: Callable[[np.ndarray], np.ndarray], par: np.ndarray, lower: np.ndarray
) -> np.ndarray:
    """Second derivatives of the summed log density."""
    p = par.size
    H = np.empty((p, p))
    for k in range(p):
        h = 1e-3 * max(abs(par[k]), 0.1)
        room = abs(par[k] - lower[k])
        h = min(h, 0.2 * room) if room > 0 else h
        e = np.zeros(p)
        e[k] = h
        H[k] = (
            8
            * (
                _numeric_scores(f, par + e, lower).sum(axis=0)
                - _numeric_scores(f, par - e, lower).sum(axis=0)
            )
            - (
                _numeric_scores(f, par + 2 * e, lower).sum(axis=0)
                - _numeric_scores(f, par - 2 * e, lower).sum(axis=0)
            )
        ) / (12 * h)
    return np.asarray(0.5 * (H + H.T))


def _maximise(spec: _Spec, U: np.ndarray, start: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Maximum of the summed log density over the parameters of ``spec``."""
    from scipy.optimize import minimize

    n = U.shape[0]

    def nll(v: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            val = float(np.mean(spec.logpdf(U, spec.to_natural(v))))
        return -val if np.isfinite(val) else 1e10

    def gradient(v: np.ndarray) -> np.ndarray:
        g = np.empty(v.size)
        numeric = range(v.size)
        if spec.elliptical and spec.n_dep > 1:
            par = spec.to_natural(v)
            df = np.inf
            if spec.family == "t":
                df = float(par[-1]) if spec.free_df else float(spec.df_fixed or 0)
            Z = ell.scores_normal(U) if np.isinf(df) else ell.scores_t(U, df)
            G = ell.corr_gradient(Z, spec.matrix(par[: spec.n_dep]), df)
            g_dep = G[np.triu_indices(spec.dim, 1)] / n
            J = np.empty((spec.n_dep, spec.n_dep))
            for k in range(spec.n_dep):
                e = np.zeros(spec.n_dep)
                e[k] = 1e-6
                iu = np.triu_indices(spec.dim, 1)
                J[:, k] = (
                    ell.unpack(v[: spec.n_dep] + e, spec.dim)[iu]
                    - ell.unpack(v[: spec.n_dep] - e, spec.dim)[iu]
                ) / 2e-6
            g[: spec.n_dep] = -(g_dep @ J)
            numeric = range(spec.n_dep, v.size)
        for k in numeric:
            e = np.zeros(v.size)
            e[k] = 1e-4
            g[k] = (
                8 * (nll(v + e) - nll(v - e)) - (nll(v + 2 * e) - nll(v - 2 * e))
            ) / (12e-4)
        return g

    v0 = spec.to_free(start)
    starts = [v0]
    if spec.free_df:
        for d0 in (2.5, 30.0):
            v1 = v0.copy()
            v1[-1] = np.log(d0)
            starts.append(v1)
    best = None
    for s in starts:
        res = minimize(
            nll,
            s,
            jac=gradient,
            method="BFGS",
            options={"gtol": 1e-10, "maxiter": 500},
        )
        if best is None or res.fun < best.fun - 1e-12:
            best = res
    assert best is not None
    v = np.asarray(best.x, dtype=float)
    g = gradient(v)
    return spec.to_natural(v), bool(float(np.abs(g).max()) < 1e-5)


def _margin_step(u: np.ndarray) -> np.ndarray:
    """Difference step in a margin, small next to the distance to 0 and 1."""
    return np.asarray(0.02 * np.minimum(np.minimum(u, 1.0 - u), 5e-2))


def _fourth_order(shifted: Callable[[float], np.ndarray], h: np.ndarray) -> np.ndarray:
    """Central difference of ``shifted(m)``, the function ``m`` steps away."""
    return np.asarray(
        (8 * (shifted(1) - shifted(-1)) - (shifted(2) - shifted(-2))) / (12 * h)
    )


def _rank_adjusted(
    f_model: Callable[[np.ndarray, np.ndarray], np.ndarray],
    U: np.ndarray,
    par: np.ndarray,
    lower: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Scores plus the effect of estimating the margins by ranks (Genest,
    Ghoudi and Rivest 1995): for margin ``j`` and row ``i`` the mean over ``k``
    of ``d score_k / d u_kj * 1{U_ij <= U_kj}``."""
    n, d = U.shape
    out = scores.copy()
    for j in range(d):
        h = _margin_step(U[:, j])

        def shifted(m: float) -> np.ndarray:
            W = U.copy()
            W[:, j] += m * h
            return _numeric_scores(lambda q: f_model(W, q), par, lower)

        cross = _fourth_order(shifted, h[:, None])
        order = np.argsort(U[:, j], kind="stable")
        tail = np.cumsum(cross[order][::-1], axis=0)[::-1]
        first = np.searchsorted(U[order, j], U[:, j], side="left")
        out += tail[first] / n
    return np.asarray(out - out.mean(axis=0))


def _rank_adjusted_model(
    f_model: Callable[[np.ndarray, np.ndarray], np.ndarray],
    U: np.ndarray,
    par: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """The same effect with the model taken as true. Integration by parts
    turns ``d score / d u_j`` into minus the score times ``d log c / d u_j``;
    R ``copula`` sums over ``U_ij < U_kj``."""
    n, d = U.shape
    out = scores.copy()
    for j in range(d):
        h = _margin_step(U[:, j])

        def shifted(m: float) -> np.ndarray:
            W = U.copy()
            W[:, j] += m * h
            return f_model(W, par)

        slope = _fourth_order(shifted, h)
        cross = scores * slope[:, None]
        order = np.argsort(U[:, j], kind="stable")
        tail = np.vstack([np.cumsum(cross[order][::-1], axis=0)[::-1], 0 * cross[:1]])
        out -= tail[np.searchsorted(U[order, j], U[:, j], side="right")] / n
    return np.asarray(out - out.mean(axis=0))


def _empirical_copula(U: np.ndarray, i: int, j: int) -> np.ndarray:
    """Share of the rows that are no larger in both margins, at each row."""
    n = U.shape[0]
    out = np.empty(n)
    for start in range(0, n, 512):
        rows = slice(start, start + 512)
        below = (U[:, i] <= U[rows, i][:, None]) & (U[:, j] <= U[rows, j][:, None])
        out[rows] = below.mean(axis=1)
    return out
