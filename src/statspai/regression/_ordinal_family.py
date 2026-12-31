"""Likelihoods of the ordinal regression families behind ``sp.ordinal_model``.

With cutpoints ``k_1, ..., k_{J-1}``, ``u_ij = k_j - x_i'b`` and ``F`` the
inverse link:

* cumulative:   ``Pr(y <= j) = F(u_ij / exp(z_i'g))``
* stopping:     ``Pr(y = j | y >= j) = F(u_ij)``
* continuation: ``Pr(y > j | y >= j) = F(-u_ij)``
* adjacent:     ``log Pr(y = j + 1) - log Pr(y = j) = -u_ij``

In the last three the slopes of some regressors may differ by cut. Every
function returns closed-form per-observation scores and the Hessian.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
from scipy import special

from .._deferred import stats
from ._ml_engine import Derivatives, restricted_derivatives
from ._ml_newton import mlogit_derivatives

LINKS = ("logit", "probit", "cloglog", "loglog", "cauchit")
FAMILIES = ("cumulative", "continuation", "stopping", "adjacent")

Array3 = Tuple[np.ndarray, np.ndarray, np.ndarray]


class Link(NamedTuple):
    """Inverse link: cdf, survival, density, its derivative, quantile."""

    cdf: Callable[[np.ndarray], np.ndarray]
    sf: Callable[[np.ndarray], np.ndarray]
    pdf: Callable[[np.ndarray], np.ndarray]
    dpdf: Callable[[np.ndarray], np.ndarray]
    ppf: Callable[[np.ndarray], np.ndarray]


def _logistic() -> Link:
    def pdf(z: np.ndarray) -> np.ndarray:
        return np.asarray(special.expit(z) * special.expit(-z))

    def dpdf(z: np.ndarray) -> np.ndarray:
        return np.asarray(pdf(z) * (special.expit(-z) - special.expit(z)))

    return Link(special.expit, lambda z: special.expit(-z), pdf, dpdf, special.logit)


def _normal() -> Link:
    pdf = stats.norm.pdf
    return Link(
        special.ndtr,
        lambda z: special.ndtr(-z),
        pdf,
        lambda z: np.asarray(-z * pdf(z)),
        special.ndtri,
    )


def _exp(z: np.ndarray) -> np.ndarray:
    return np.asarray(np.exp(np.minimum(z, 700.0)))


def _cloglog() -> Link:
    # F(z) = 1 - exp(-exp(z)), the minimum extreme value distribution
    def pdf(z: np.ndarray) -> np.ndarray:
        e = _exp(z)
        return np.asarray(np.where(e > 700.0, 0.0, e * np.exp(-np.minimum(e, 700.0))))

    return Link(
        lambda z: np.asarray(-np.expm1(-_exp(z))),
        lambda z: np.asarray(np.exp(-_exp(z))),
        pdf,
        lambda z: np.asarray(pdf(z) * (1.0 - _exp(z))),
        lambda p: np.asarray(np.log(-np.log1p(-p))),
    )


def _loglog() -> Link:
    # F(z) = exp(-exp(-z)), the mirror image of cloglog
    c = _cloglog()
    return Link(
        lambda z: c.sf(-z),
        lambda z: c.cdf(-z),
        lambda z: c.pdf(-z),
        lambda z: np.asarray(-c.dpdf(-z)),
        lambda p: np.asarray(-np.log(-np.log(p))),
    )


def _cauchy() -> Link:
    # arctan2(1, -z) / pi is 1/2 + arctan(z) / pi without cancellation
    return Link(
        lambda z: np.asarray(np.arctan2(1.0, -z) / np.pi),
        lambda z: np.asarray(np.arctan2(1.0, z) / np.pi),
        lambda z: np.asarray(1.0 / (np.pi * (1.0 + z * z))),
        lambda z: np.asarray(-2.0 * z / (np.pi * (1.0 + z * z) ** 2)),
        lambda p: np.asarray(np.tan(np.pi * (p - 0.5))),
    )


@functools.lru_cache(maxsize=None)
def get_link(name: str) -> Link:
    return {
        "logit": _logistic,
        "probit": _normal,
        "cloglog": _cloglog,
        "loglog": _loglog,
        "cauchit": _cauchy,
    }[name]()


def _log_prob(
    P: np.ndarray, f: np.ndarray, df: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """log P and its first two derivatives from P, P', P''."""
    P = np.maximum(P, 1e-300)
    d1 = f / P
    return np.log(P), d1, df / P - d1 * d1


def _log_cdf(link: Link, name: str, z: np.ndarray) -> Array3:
    if name == "probit":
        v = special.log_ndtr(z)
        r = np.exp(stats.norm.logpdf(z) - v)
        return v, r, -r * (z + r)
    if name == "loglog":
        e = _exp(-z)
        return -e, e, -e
    return _log_prob(link.cdf(z), link.pdf(z), link.dpdf(z))


def _log_sf(link: Link, name: str, z: np.ndarray) -> Array3:
    if name == "probit":
        v, d, h = _log_cdf(link, name, -z)
        return v, -d, h
    if name == "cloglog":
        e = _exp(z)
        return -e, -e, -e
    return _log_prob(link.sf(z), -link.pdf(z), -link.dpdf(z))


class OrdinalProblem:
    """Design, parameter layout and likelihood of one ordinal model.

    The parameter vector is ``[b_common, b_free (cut 1), ..., b_free (cut
    J-1), k_1 ... k_{J-1}, g]``.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        J: int,
        family: str,
        link: str,
        free: Sequence[int] = (),
        Z: Any = None,
    ) -> None:
        self.X, self.y, self.J = np.asarray(X, float), np.asarray(y, int), int(J)
        self.family, self.link_name = family, link
        self.n, self.k = self.X.shape
        self.free = list(free)
        self.common = [j for j in range(self.k) if j not in self.free]
        self.Z = np.zeros((self.n, 0)) if Z is None else np.asarray(Z, float)
        self.m = self.J - 1
        self.n_slopes = len(self.common) + self.m * len(self.free)
        self.p = self.n_slopes + self.m + self.Z.shape[1]

    @property
    def link(self) -> Link:
        # looked up, not stored: results that hold the problem stay picklable
        return get_link(self.link_name)

    # -- layout ---------------------------------------------------------
    def slopes(self, theta: np.ndarray) -> np.ndarray:
        """``(J - 1, k)`` slopes, one row per cut."""
        B = np.zeros((self.m, self.k))
        B[:, self.common] = theta[: len(self.common)]
        f = len(self.free)
        if f:
            B[:, self.free] = theta[len(self.common) : self.n_slopes].reshape(self.m, f)
        return B

    def cuts(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(theta[self.n_slopes : self.n_slopes + self.m])

    def scale_coef(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(theta[self.n_slopes + self.m :])

    def _index_design(self, j: int) -> np.ndarray:
        """``d u_j / d theta``, one row per observation."""
        D = np.zeros((self.n, self.p))
        D[:, : len(self.common)] = -self.X[:, self.common]
        f = len(self.free)
        if f:
            at = len(self.common) + j * f
            D[:, at : at + f] = -self.X[:, self.free]
        D[:, self.n_slopes + j] = 1.0
        return D

    # -- probabilities --------------------------------------------------
    def probabilities(self, theta: np.ndarray, X: Any = None, Z: Any = None) -> Any:
        """``(n, J)`` category probabilities, on new data when given."""
        X = self.X if X is None else X
        Z = self.Z if Z is None else Z
        n = len(X)
        u = self.cuts(theta)[None, :] - X @ self.slopes(theta).T
        if self.family == "cumulative":
            u = u / np.exp(Z @ self.scale_coef(theta))[:, None]
            cum = np.column_stack([np.zeros(n), self.link.cdf(u), np.ones(n)])
            sf = np.column_stack([np.ones(n), self.link.sf(u), np.zeros(n)])
            lower = np.diff(cum, axis=1)
            upper = -np.diff(sf, axis=1)
            mid = np.column_stack([np.full(n, -1.0), u])
            return np.where(mid > 0, upper, lower)
        if self.family == "adjacent":
            eta = np.column_stack([np.zeros(n), np.cumsum(-u, axis=1)])
            eta -= eta.max(axis=1, keepdims=True)
            e = np.exp(eta)
            return e / e.sum(axis=1, keepdims=True)
        if self.family == "stopping":
            stop, go = self.link.cdf(u), self.link.sf(u)
        else:
            stop, go = self.link.sf(-u), self.link.cdf(-u)
        reach = np.column_stack([np.ones(n), np.cumprod(go, axis=1)])
        return np.column_stack([reach[:, :-1] * stop, reach[:, -1]])

    # -- starting values ------------------------------------------------
    def start(self) -> np.ndarray:
        """Zero slopes and the cutpoints of the model without regressors."""
        counts = np.bincount(self.y, minlength=self.J).astype(float)
        theta = np.zeros(self.p)
        if self.family == "cumulative":
            c = self.link.ppf(np.cumsum(counts)[:-1] / self.n)
        elif self.family == "adjacent":
            c = np.log(counts[:-1] / counts[1:])
        else:
            at_risk = np.cumsum(counts[::-1])[::-1][:-1]
            stop = counts[:-1] / at_risk
            c = (
                self.link.ppf(stop)
                if self.family == "stopping"
                else -self.link.ppf(1.0 - stop)
            )
        theta[self.n_slopes : self.n_slopes + self.m] = c
        return theta

    # -- derivatives ----------------------------------------------------
    def derivatives(self) -> Derivatives:
        if self.family == "cumulative":
            return self._cumulative
        if self.family == "adjacent":
            return self._adjacent()
        return self._sequential

    def _sequential(self, theta: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        S = np.zeros((self.n, self.p))
        H = np.zeros((self.p, self.p))
        ll = 0.0
        U = self.cuts(theta)[None, :] - self.X @ self.slopes(theta).T
        for j in range(self.m):
            rows = np.flatnonzero(self.y >= j)
            stopped = self.y[rows] == j
            u = U[rows, j]
            if self.family == "stopping":
                a = _log_cdf(self.link, self.link_name, u)
                b = _log_sf(self.link, self.link_name, u)
            else:
                v, d, h = _log_sf(self.link, self.link_name, -u)
                a = (v, -d, h)
                v, d, h = _log_cdf(self.link, self.link_name, -u)
                b = (v, -d, h)
            val, d1, d2 = (np.where(stopped, p, q) for p, q in zip(a, b))
            D = self._index_design(j)[rows]
            ll += float(val.sum())
            S[rows] += d1[:, None] * D
            H += (D * d2[:, None]).T @ D
        return ll, S, H

    def _cumulative(self, theta: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        cuts = self.cuts(theta)
        n, p, y, m = self.n, self.p, self.y, self.m
        bad = (-np.inf, np.zeros((n, p)), np.zeros((p, p)))
        if m > 1 and np.any(np.diff(cuts) <= 0):
            return bad
        xb = self.X @ theta[: self.n_slopes]
        s = self.Z @ self.scale_coef(theta)
        inv = np.exp(-s)
        up, lo = y < m, y > 0
        a = np.where(up, (cuts[np.minimum(y, m - 1)] - xb) * inv, np.inf)
        b = np.where(lo, (cuts[np.maximum(y - 1, 0)] - xb) * inv, -np.inf)
        link = self.link
        with np.errstate(all="ignore"):
            P = np.where(b > 0, link.sf(b) - link.sf(a), link.cdf(a) - link.cdf(b))
        if not np.all(P > 0):
            return bad
        a0, b0 = np.where(up, a, 0.0), np.where(lo, b, 0.0)
        la = np.where(up, link.pdf(a0), 0.0) / P
        lb = -np.where(lo, link.pdf(b0), 0.0) / P
        laa = np.where(up, link.dpdf(a0), 0.0) / P - la * la
        lbb = -np.where(lo, link.dpdf(b0), 0.0) / P - lb * lb
        lab = -la * lb
        rows = np.arange(n)
        base = np.zeros((n, p))
        base[:, : self.n_slopes] = -self.X
        z_at = self.n_slopes + m

        def jac(has: np.ndarray, cut: np.ndarray, value: np.ndarray) -> np.ndarray:
            D = base.copy()
            D[rows, self.n_slopes + cut] = 1.0
            D *= inv[:, None]
            D[:, z_at:] = -value[:, None] * self.Z
            return np.asarray(D * has[:, None])

        Da = jac(up, np.minimum(y, m - 1), a0)
        Db = jac(lo, np.maximum(y - 1, 0), b0)
        S = la[:, None] * Da + lb[:, None] * Db
        H = (Da * laa[:, None]).T @ Da + (Db * lbb[:, None]).T @ Db
        cross = (Da * lab[:, None]).T @ Db
        H += cross + cross.T
        if self.Z.shape[1]:
            # second derivatives of a and b: they are (cut - xb) exp(-z'g)
            T = np.zeros((n, p))
            T[:, z_at:] = self.Z
            for d1, D, v in ((la, Da, a0), (lb, Db, b0)):
                D0 = D.copy()
                D0[:, z_at:] = 0.0
                mix = (D0 * d1[:, None]).T @ T
                H += -(mix + mix.T) + (T * (d1 * v)[:, None]).T @ T
        return float(np.log(P).sum()), S, H

    def _adjacent(self) -> Derivatives:
        # a multinomial logit with base 1 whose coefficients are linear in
        # the parameters: equation j sums the first j indices
        k1 = self.k + 1
        A = np.zeros((self.m * k1, self.p))
        f = len(self.free)
        for eq in range(self.m):
            for j in range(eq + 1):
                for q, c in enumerate(self.common):
                    A[eq * k1 + 1 + c, q] += 1.0
                for q, c in enumerate(self.free):
                    A[eq * k1 + 1 + c, len(self.common) + j * f + q] += 1.0
                A[eq * k1, self.n_slopes + j] -= 1.0
        Xc = np.column_stack([np.ones(self.n), self.X])
        _, derivs = mlogit_derivatives(Xc, self.y, self.J, 0)
        return restricted_derivatives(derivs, np.zeros(self.m * k1), A)


def parameter_names(
    problem: OrdinalProblem, names: Sequence[str], scale_names: Sequence[str]
) -> List[str]:
    out = [names[c] for c in problem.common]
    for j in range(problem.m):
        out += [f"cut{j + 1}:{names[c]}" for c in problem.free]
    out += [f"/cut{j + 1}" for j in range(problem.m)]
    return out + [f"lnsigma:{v}" for v in scale_names]


def average_effects(
    problem: OrdinalProblem,
    theta: np.ndarray,
    names: Sequence[str],
    scale_names: Sequence[str],
    categories: Sequence[Any],
) -> Dict[Any, Dict[str, float]]:
    """Average marginal effect of every regressor on every probability."""
    out: Dict[Any, Dict[str, float]] = {c: {} for c in categories}
    for v in dict.fromkeys(list(names) + list(scale_names)):
        X1, X2 = problem.X.copy(), problem.X.copy()
        Z1, Z2 = problem.Z.copy(), problem.Z.copy()
        sd = 0.0
        for M1, M2, labels in ((X1, X2, names), (Z1, Z2, scale_names)):
            if v in labels:
                c = list(labels).index(v)
                sd = float(M1[:, c].std()) or 1.0
                M1[:, c] += 1e-5 * sd
                M2[:, c] -= 1e-5 * sd
        d = problem.probabilities(theta, X1, Z1) - problem.probabilities(theta, X2, Z2)
        for j, c in enumerate(categories):
            out[c][v] = float(d[:, j].mean() / (2e-5 * sd))
    return out
