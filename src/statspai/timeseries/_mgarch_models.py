"""Parameter layouts and likelihoods of the models of :func:`statspai.mgarch`
that are fitted by joint maximum likelihood: constant, dynamic and
varying conditional correlations, diagonal VECH and BEKK.

Each model is a small object with ``names``, ``scale``, ``bounds``,
``starts()``, ``feasible(theta)`` and ``evaluate(theta)``;
:mod:`statspai.timeseries._mgarch_fit` maximises ``terms(theta)`` without
knowing which model it has.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from ..core._linalg import lstsq as _lstsq
from . import _mgarch_core as _mc

Bound = Tuple[Optional[float], Optional[float]]


class Design:
    """The data of a fit: the series, the regressors of each mean and
    variance equation, and the orders."""

    def __init__(
        self,
        Y: np.ndarray,
        series: Sequence[str],
        X: List[np.ndarray],
        x_names: List[List[str]],
        Z: List[np.ndarray],
        z_names: List[List[str]],
        p: int,
        q: int,
        dist: str,
        presample: str,
        stationary: bool,
    ) -> None:
        self.Y = np.ascontiguousarray(Y, dtype=float)
        self.T, self.k = self.Y.shape
        self.series = [str(s) for s in series]
        self.X, self.x_names = X, x_names
        self.Z, self.z_names = Z, z_names
        self.het = any(z.shape[1] for z in Z)
        self.p, self.q = p, q
        self.dist, self.presample = dist, presample
        self.stationary = stationary
        self.n_mean = [x.shape[1] for x in X]
        #: dates whose covariance is the pre-sample value itself
        self.r0 = max(p, q) if presample == "rugarch" else 0

    def ols(self) -> Tuple[List[np.ndarray], np.ndarray]:
        """Least-squares coefficients and residuals, equation by equation."""
        coefs, resid = [], self.Y.copy()
        for i, x in enumerate(self.X):
            if x.shape[1] == 0:
                coefs.append(np.zeros(0))
                continue
            b = _lstsq(x, self.Y[:, i], rcond=None)[0]
            coefs.append(b)
            resid[:, i] -= x @ b
        return coefs, resid


def ll_terms(
    logdet: np.ndarray, quad: np.ndarray, k: int, nu: Optional[float]
) -> np.ndarray:
    """Gaussian, or unit-variance multivariate Student t, log density."""
    if nu is None:
        out: np.ndarray = -0.5 * (k * np.log(2.0 * np.pi) + logdet + quad)
        return out
    const = float(
        gammaln((nu + k) / 2.0)
        - gammaln(nu / 2.0)
        - 0.5 * k * np.log((nu - 2.0) * np.pi)
    )
    out = const - 0.5 * logdet - 0.5 * (nu + k) * np.log1p(quad / (nu - 2.0))
    return out


def univariate_start(
    e: np.ndarray, p: int, q: int
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Rough Gaussian GARCH(p, q) estimates of one residual series: the
    best of a small grid, improved by a short quasi-Newton run."""
    run = _mc.kernel(_mc._variance_loop)
    s2 = float(np.mean(e * e))
    E = np.ascontiguousarray(e[:, None])
    ones = np.ones((e.size, 1))
    e2 = e * e

    def split(r: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        return float(r[0]) * s2, r[1 : 1 + q], r[1 + q :]

    def nll(r: np.ndarray) -> float:
        om, a, b = split(r)
        if om <= 0 or np.any(r[1:] < 0) or r[1:].sum() >= 0.9999:
            return 1e15
        h = run(E, om * ones, a[:, None].copy(), b[:, None].copy(), np.array([s2]), 0)
        h = h[:, 0]
        return float(0.5 * np.sum(np.log(h) + e2 / h))

    grid = []
    for a_tot, b_tot in ((0.05, 0.9), (0.1, 0.8), (0.2, 0.6), (0.1, 0.3)):
        if p == 0:
            b_tot = 0.0
        r = np.concatenate(
            [
                [1.0 - a_tot - b_tot],
                np.full(q, a_tot / max(q, 1)),
                np.full(p, b_tot / max(p, 1)),
            ]
        )
        grid.append((nll(r), tuple(r)))
    r0 = np.array(min(grid)[1])
    res = minimize(
        nll,
        r0,
        method="L-BFGS-B",
        bounds=[(1e-4, None)] + [(1e-4, 0.999)] * (p + q),
        options={"maxiter": 60},
    )
    best = res.x if res.fun <= nll(r0) else r0
    om, a, b = split(np.asarray(best, float))
    return om, np.asarray(a, float), np.asarray(b, float)


class _JointModel:
    """Shared parts: the mean block, the distribution and the bookkeeping."""

    #: prefix shown in ``summary()``
    title = ""

    def __init__(self, d: Design) -> None:
        self.d = d
        self.names: List[str] = []
        self.scale: np.ndarray = np.zeros(0)
        self.bounds: List[Bound] = []
        self._sl: Dict[str, slice] = {}
        self.coef0, self.resid0 = d.ols()
        self.S0 = self.resid0.T @ self.resid0 / d.T
        self.sd0 = np.sqrt(np.diag(self.S0))
        self._uni: Optional[List[Any]] = None

    # -- layout -----------------------------------------------------------
    def _add(
        self,
        key: str,
        names: Sequence[str],
        scale: Any = 1.0,
        bound: Bound = (None, None),
    ) -> None:
        start = len(self.names)
        self.names += list(names)
        self._sl[key] = slice(start, start + len(names))
        self.scale = np.concatenate(
            [self.scale, np.broadcast_to(np.asarray(scale, float), (len(names),))]
        )
        self.bounds += [bound] * len(names)

    def block(self, theta: np.ndarray, key: str) -> np.ndarray:
        return np.asarray(theta, float)[self._sl[key]]

    def index(self, key: str) -> List[int]:
        sl = self._sl[key]
        return list(range(sl.start, sl.stop))

    def _add_mean(self, i: int) -> None:
        d = self.d
        x = d.X[i]
        size = np.sqrt(np.mean(x * x, axis=0)) if x.shape[1] else np.zeros(0)
        size = np.where(size > 0, size, 1.0)
        self._add(
            f"mean{i}",
            [f"{d.series[i]}:{nm}" for nm in d.x_names[i]],
            self.sd0[i] / size,
        )

    def _add_dist(self) -> None:
        if self.d.dist == "t":
            self._add("nu", ["nu"], 1.0, (2.01, 1e4))

    def residuals(self, theta: np.ndarray) -> np.ndarray:
        d = self.d
        e = d.Y.copy()
        for i in range(d.k):
            if d.n_mean[i]:
                e[:, i] -= d.X[i] @ self.block(theta, f"mean{i}")
        return np.ascontiguousarray(e)

    def nu_of(self, theta: np.ndarray) -> Optional[float]:
        return float(self.block(theta, "nu")[0]) if self.d.dist == "t" else None

    def uni(self) -> List[Any]:
        if self._uni is None:
            self._uni = [
                univariate_start(self.resid0[:, i], self.d.p, self.d.q)
                for i in range(self.d.k)
            ]
        return self._uni

    def _finish(self, parts: Dict[str, np.ndarray]) -> np.ndarray:
        theta = np.empty(len(self.names))
        for i in range(self.d.k):
            theta[self._sl[f"mean{i}"]] = self.coef0[i]
        for key, val in parts.items():
            theta[self._sl[key]] = val
        if self.d.dist == "t":
            theta[self._sl["nu"]] = 8.0
        return theta

    # -- likelihood -------------------------------------------------------
    def evaluate(self, theta: np.ndarray) -> Dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def _eval_safe(self, theta: np.ndarray) -> Dict[str, Any]:
        # an explosive trial point overflows; the caller rejects it
        with np.errstate(all="ignore"):
            return self.evaluate(np.asarray(theta, float))

    def terms(self, theta: np.ndarray) -> np.ndarray:
        out: np.ndarray = self._eval_safe(theta)["ll"]
        return out

    def feasible(self, theta: np.ndarray) -> bool:  # pragma: no cover
        raise NotImplementedError

    def starts(self) -> List[np.ndarray]:  # pragma: no cover
        raise NotImplementedError

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        """Resolve sign indeterminacies (BEKK); the identity elsewhere."""
        return theta


def corr_names(series: Sequence[str]) -> List[str]:
    k = len(series)
    return [f"rho[{series[i]},{series[j]}]" for j in range(k) for i in range(j + 1, k)]


def corr_matrix(rho: np.ndarray, k: int) -> np.ndarray:
    R = np.eye(k)
    pos = 0
    for j in range(k):
        for i in range(j + 1, k):
            R[i, j] = R[j, i] = rho[pos]
            pos += 1
    return R


def corr_vector(R: np.ndarray) -> np.ndarray:
    k = R.shape[0]
    return np.array([R[i, j] for j in range(k) for i in range(j + 1, k)])


def dcc_path(
    z: np.ndarray,
    target: np.ndarray,
    a: float,
    b: float,
    presample: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Correlations of Engle's recursion (see :mod:`._mgarch_core` for the
    ways of starting it) and ``Q`` one date ahead."""
    k = z.shape[1]
    zz0 = np.zeros((k, k)) if presample == "cgarch" else np.ones((k, k))
    if presample == "stata":
        Q0 = ((1.0 - a - b) * target + a * (z.T @ z)) / (1.0 - b)
    else:
        Q0 = target
    out: Tuple[np.ndarray, np.ndarray] = _mc.kernel(_mc._dcc_loop)(
        z, np.ascontiguousarray(target), a, b, zz0, np.ascontiguousarray(Q0)
    )
    return out


def vcc_path(
    z: np.ndarray,
    target: np.ndarray,
    a: float,
    b: float,
    presample: str,
    window: int,
) -> np.ndarray:
    """Correlations of Tse and Tsui's recursion, T + 1 dates."""
    k = z.shape[1]
    if presample == "stata":
        start = np.ascontiguousarray(np.corrcoef(z, rowvar=False).reshape(k, k))
        first = window + 1
    else:
        start = np.ascontiguousarray(target)
        first = window
    Psi = _mc.kernel(_mc._local_corr_loop)(z, window, first, start)
    out: np.ndarray = _mc.kernel(_mc._vcc_loop)(
        Psi, np.ascontiguousarray(target), a, b, start
    )
    return out


class CorrelationModel(_JointModel):
    """CCC, DCC and VCC: univariate GARCH variances and a constant
    (``'ccc'``) or time-varying correlation matrix."""

    def __init__(self, d: Design, kind: str, window: Optional[int] = None) -> None:
        super().__init__(d)
        self.kind = kind
        self.window = int(window) if window else d.k + 1
        for i, s in enumerate(d.series):
            self._add_mean(i)
            v0 = self.sd0[i] ** 2
            if d.het:
                size = np.sqrt(np.mean(d.Z[i] ** 2, axis=0))
                size = np.where(size > 0, size, 1.0)
                self._add(f"omega{i}", [f"{s}:ln_omega"], 1.0)
                self._add(f"het{i}", [f"{s}:het:{nm}" for nm in d.z_names[i]], 1 / size)
            else:
                low = 1e-10 * v0 if d.stationary else None
                self._add(f"omega{i}", [f"{s}:omega"], v0, (low, None))
            box: Bound = (0.0, 0.9999) if d.stationary else (None, None)
            self._add(
                f"alpha{i}", [f"{s}:alpha[{j + 1}]" for j in range(d.q)], 1.0, box
            )
            self._add(f"beta{i}", [f"{s}:beta[{j + 1}]" for j in range(d.p)], 1.0, box)
        self._add("rho", corr_names(d.series), 1.0, (-0.9999, 0.9999))
        if kind != "ccc":
            self._add("a", ["a"], 1.0, (1e-8, 0.9999))
            self._add("b", ["b"], 1.0, (1e-8, 0.9999))
        self._add_dist()

    def variances(self, theta: np.ndarray, e: np.ndarray) -> np.ndarray:
        d = self.d
        W = np.empty((d.T, d.k))
        for i in range(d.k):
            om = self.block(theta, f"omega{i}")[0]
            if d.het:
                W[:, i] = np.exp(om + d.Z[i] @ self.block(theta, f"het{i}"))
            else:
                W[:, i] = om
        al = np.column_stack([self.block(theta, f"alpha{i}") for i in range(d.k)])
        be = np.column_stack([self.block(theta, f"beta{i}") for i in range(d.k)])
        s0 = np.mean(e * e, axis=0)
        out: np.ndarray = _mc.kernel(_mc._variance_loop)(
            e,
            W,
            np.ascontiguousarray(al).reshape(d.q, d.k),
            np.ascontiguousarray(be).reshape(d.p, d.k),
            s0,
            d.r0,
        )
        return out

    def evaluate(self, theta: np.ndarray) -> Dict[str, Any]:
        d = self.d
        e = self.residuals(theta)
        h = self.variances(theta, e)
        nan = np.full(d.T, np.nan)
        if not (np.all(np.isfinite(h)) and np.min(h) > 0.0):
            return {"ll": nan, "e": e, "h": h}
        sd = np.sqrt(h)
        z = np.ascontiguousarray(e / sd)
        target = corr_matrix(self.block(theta, "rho"), d.k)
        Q_next: Optional[np.ndarray] = None
        if self.kind == "ccc":
            R = np.ascontiguousarray(np.broadcast_to(target, (d.T, d.k, d.k)))
        else:
            a = float(self.block(theta, "a")[0])
            b = float(self.block(theta, "b")[0])
            if self.kind == "dcc":
                R, Q_next = dcc_path(z, target, a, b, d.presample)
            else:
                full = vcc_path(z, target, a, b, d.presample, self.window)
                R, Q_next = np.ascontiguousarray(full[:-1]), full[-1]
        logdet, quad = _mc.kernel(_mc._quad_terms_loop)(z, R)
        ll = ll_terms(logdet + np.log(h).sum(axis=1), quad, d.k, self.nu_of(theta))
        return {
            "ll": ll,
            "e": e,
            "h": h,
            "z": z,
            "R": R,
            "Q_next": Q_next,
            "target": target,
        }

    def covariance(self, ev: Dict[str, Any]) -> np.ndarray:
        sd = np.sqrt(ev["h"])
        out: np.ndarray = ev["R"] * sd[:, :, None] * sd[:, None, :]
        return out

    def feasible(self, theta: np.ndarray) -> bool:
        d = self.d
        if d.dist == "t" and not theta[-1] > 2.0:
            return False
        for i in range(d.k):
            al = self.block(theta, f"alpha{i}")
            be = self.block(theta, f"beta{i}")
            if d.stationary and not (
                np.all(al >= 0)
                and np.all(be >= 0)
                and al.sum() + be.sum() < 1.0
                and (d.het or self.block(theta, f"omega{i}")[0] > 0)
            ):
                return False
        if self.kind != "ccc":
            a, b = self.block(theta, "a")[0], self.block(theta, "b")[0]
            if not (a >= 0 and b >= 0 and a + b < 1.0):
                return False
        R = corr_matrix(self.block(theta, "rho"), d.k)
        return bool(np.linalg.eigvalsh(R)[0] > 1e-10)

    def starts(self) -> List[np.ndarray]:
        d = self.d
        parts: Dict[str, np.ndarray] = {}
        for i, (om, al, be) in enumerate(self.uni()):
            parts[f"omega{i}"] = np.array([np.log(om) if d.het else om])
            if d.het:
                parts[f"het{i}"] = np.zeros(d.Z[i].shape[1])
            parts[f"alpha{i}"], parts[f"beta{i}"] = al, be
        parts["rho"] = np.zeros(d.k * (d.k - 1) // 2)
        if self.kind != "ccc":
            parts["a"], parts["b"] = np.array([0.05]), np.array([0.9])
        theta = self._finish(parts)
        z = self._eval_safe(theta)["z"]
        theta[self._sl["rho"]] = corr_vector(np.corrcoef(z, rowvar=False))
        if self.kind == "ccc":
            return [theta]
        out = []
        for a, b in ((0.02, 0.96), (0.05, 0.9), (0.1, 0.7), (0.05, 0.5)):
            th = theta.copy()
            th[self._sl["a"]], th[self._sl["b"]] = a, b
            out.append(th)
        return out


def tri_names(prefix: str, series: Sequence[str]) -> List[str]:
    """Names of the lower triangle, column by column (Stata's order)."""
    k = len(series)
    return [f"{prefix}[{series[i]},{series[j]}]" for j in range(k) for i in range(j, k)]


def tri_index(k: int) -> Tuple[np.ndarray, np.ndarray]:
    ii = np.array([i for j in range(k) for i in range(j, k)])
    jj = np.array([j for j in range(k) for i in range(j, k)])
    return ii, jj


def _symmetric(v: np.ndarray, k: int) -> np.ndarray:
    ii, jj = tri_index(k)
    M = np.zeros((k, k))
    M[ii, jj] = v
    M[jj, ii] = v
    return M


def _lag_tag(letter: str, j: int, n: int) -> str:
    return letter if n == 1 else f"{letter}{j + 1}"


class DiagonalVech(_JointModel):
    """Diagonal VECH of Bollerslev, Engle and Wooldridge: every variance
    and covariance has its own GARCH(p, q) equation."""

    def __init__(self, d: Design, targeting: bool = False) -> None:
        super().__init__(d)
        self.targeting = targeting
        for i in range(d.k):
            self._add_mean(i)
        ii, jj = tri_index(d.k)
        if not targeting:
            self._add("S", tri_names("S", d.series), self.sd0[ii] * self.sd0[jj])
        for j in range(d.q):
            self._add(f"A{j}", tri_names(_lag_tag("A", j, d.q), d.series))
        for j in range(d.p):
            self._add(f"B{j}", tri_names(_lag_tag("B", j, d.p), d.series))
        self._add_dist()

    def matrices(self, theta: np.ndarray, S0: np.ndarray) -> Tuple[np.ndarray, ...]:
        k, d = self.d.k, self.d
        A = np.array([_symmetric(self.block(theta, f"A{j}"), k) for j in range(d.q)])
        B = np.array([_symmetric(self.block(theta, f"B{j}"), k) for j in range(d.p)])
        A, B = A.reshape(d.q, k, k), B.reshape(d.p, k, k)
        if self.targeting:
            S = (1.0 - A.sum(axis=0) - B.sum(axis=0)) * S0
        else:
            S = _symmetric(self.block(theta, "S"), k)
        return np.ascontiguousarray(S), A, B

    def evaluate(self, theta: np.ndarray) -> Dict[str, Any]:
        e = self.residuals(theta)
        S0 = np.ascontiguousarray(e.T @ e / self.d.T)
        S, A, B = self.matrices(theta, S0)
        H = _mc.kernel(_mc._dvech_loop)(e, S, A, B, S0, self.d.r0)
        logdet, quad = _mc.kernel(_mc._quad_terms_loop)(e, H[:-1])
        return {
            "ll": ll_terms(logdet, quad, self.d.k, self.nu_of(theta)),
            "e": e,
            "H": H,
            "const": S,
            "A": A,
            "B": B,
        }

    def covariance(self, ev: Dict[str, Any]) -> np.ndarray:
        out: np.ndarray = ev["H"][:-1]
        return out

    def feasible(self, theta: np.ndarray) -> bool:
        if self.d.dist == "t" and not theta[-1] > 2.0:
            return False
        if not self.d.stationary:
            return True
        _, A, B = self.matrices(theta, self.S0)
        return bool(np.max(np.abs(A.sum(axis=0) + B.sum(axis=0))) < 1.0)

    def starts(self) -> List[np.ndarray]:
        d = self.d
        ii, jj = tri_index(d.k)
        uni = self.uni()
        out = []
        for shrink in (1.0, 0.8):
            parts: Dict[str, np.ndarray] = {}
            tot = np.zeros((d.k, d.k))
            for j in range(d.q):
                r = np.sqrt(np.array([u[1][j] for u in uni]) * shrink)
                M = np.outer(r, r)
                parts[f"A{j}"] = M[ii, jj]
                tot += M
            for j in range(d.p):
                r = np.sqrt(np.array([u[2][j] for u in uni]))
                M = np.outer(r, r)
                parts[f"B{j}"] = M[ii, jj]
                tot += M
            if not self.targeting:
                parts["S"] = ((1.0 - tot) * self.S0)[ii, jj]
            out.append(self._finish(parts))
        return out


class Bekk(_JointModel):
    """BEKK(p, q) of Engle and Kroner with one term per lag:
    ``H_t = C C' + sum_j A_j' e e' A_j + sum_j B_j' H B_j``."""

    def __init__(self, d: Design, structure: str, targeting: bool = False) -> None:
        super().__init__(d)
        self.structure = structure
        self.targeting = targeting
        for i in range(d.k):
            self._add_mean(i)
        ii, _ = tri_index(d.k)
        if not targeting:
            self._add("C", tri_names("C", d.series), self.sd0[ii])
        for letter, n in (("A", d.q), ("B", d.p)):
            for j in range(n):
                tag = _lag_tag(letter, j, n)
                if structure == "full":
                    nm = [f"{tag}[{s},{r}]" for s in d.series for r in d.series]
                    ratio = np.outer(1.0 / self.sd0, self.sd0).ravel()
                    self._add(f"{letter}{j}", nm, ratio)
                elif structure == "diagonal":
                    nm = [f"{tag}[{s},{s}]" for s in d.series]
                    self._add(f"{letter}{j}", nm)
                else:
                    self._add(f"{letter}{j}", [tag.lower()])
        self._add_dist()

    def _square(self, v: np.ndarray) -> np.ndarray:
        k = self.d.k
        if self.structure == "full":
            return np.ascontiguousarray(v.reshape(k, k))
        if self.structure == "diagonal":
            return np.diag(v)
        return float(v[0]) * np.eye(k)

    def matrices(self, theta: np.ndarray, S0: np.ndarray) -> Tuple[np.ndarray, ...]:
        k, d = self.d.k, self.d
        A = np.array([self._square(self.block(theta, f"A{j}")) for j in range(d.q)])
        B = np.array([self._square(self.block(theta, f"B{j}")) for j in range(d.p)])
        A, B = A.reshape(d.q, k, k), B.reshape(d.p, k, k)
        if self.targeting:
            CC = S0.copy()
            for G in list(A) + list(B):
                CC = CC - G.T @ S0 @ G
        else:
            C = np.zeros((k, k))
            C[tri_index(k)] = self.block(theta, "C")
            CC = C @ C.T
        return np.ascontiguousarray(CC), A, B

    def evaluate(self, theta: np.ndarray) -> Dict[str, Any]:
        e = self.residuals(theta)
        S0 = np.ascontiguousarray(e.T @ e / self.d.T)
        CC, A, B = self.matrices(theta, S0)
        H = _mc.kernel(_mc._bekk_loop)(e, CC, A, B, S0, self.d.r0)
        logdet, quad = _mc.kernel(_mc._quad_terms_loop)(e, H[:-1])
        return {
            "ll": ll_terms(logdet, quad, self.d.k, self.nu_of(theta)),
            "e": e,
            "H": H,
            "const": CC,
            "A": A,
            "B": B,
        }

    def covariance(self, ev: Dict[str, Any]) -> np.ndarray:
        out: np.ndarray = ev["H"][:-1]
        return out

    def feasible(self, theta: np.ndarray) -> bool:
        if self.d.dist == "t" and not theta[-1] > 2.0:
            return False
        CC, A, B = self.matrices(theta, self.S0)
        if self.targeting and not np.linalg.eigvalsh(CC)[0] >= 0.0:
            return False
        if not self.d.stationary:
            return True
        return persistence_bekk(A, B) < 1.0

    def starts(self) -> List[np.ndarray]:
        d = self.d
        uni = self.uni()
        out = []
        grid = [None, (0.05, 0.9), (0.1, 0.8)]
        for g in grid:
            a = [
                np.sqrt([u[1][j] for u in uni]) if g is None else
                np.full(d.k, np.sqrt(g[0] / d.q))
                for j in range(d.q)
            ]  # fmt: skip
            b = [
                np.sqrt([u[2][j] for u in uni]) if g is None else
                np.full(d.k, np.sqrt(g[1] / d.p))
                for j in range(d.p)
            ]  # fmt: skip
            tot = sum((np.outer(v, v) for v in a + b), np.zeros((d.k, d.k)))
            parts: Dict[str, np.ndarray] = {}
            for letter, vs in (("A", a), ("B", b)):
                for j, v in enumerate(vs):
                    if self.structure == "full":
                        parts[f"{letter}{j}"] = np.diag(v).ravel()
                    elif self.structure == "diagonal":
                        parts[f"{letter}{j}"] = v
                    else:
                        parts[f"{letter}{j}"] = np.array([float(np.mean(v))])
            if self.structure == "scalar":
                m = sum(float(np.mean(v)) ** 2 for v in a + b)
                tot = np.full((d.k, d.k), m)
            if not self.targeting:
                parts["C"] = _safe_chol((1.0 - tot) * self.S0)[tri_index(d.k)]
            out.append(self._finish(parts))
        return out

    def edge(self, theta: np.ndarray) -> List[int]:
        """Columns of ``C`` whose diagonal element is zero: ``C C'`` is
        singular there, the edge of the positive semidefinite matrices. The
        likelihood is an even function of that element, so it has no
        curvature to invert (a thousandth of the standard deviation of the
        series counts as zero)."""
        out: List[int] = []
        if self.targeting:
            return out
        ii, jj = tri_index(self.d.k)
        start = self._sl["C"].start
        c = self.block(theta, "C")
        for j in range(self.d.k):
            diag = int(np.flatnonzero((ii == j) & (jj == j))[0])
            if abs(c[diag]) <= 1e-3 * self.sd0[j]:
                out += [start + int(m) for m in np.flatnonzero(jj == j)]
        return out

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        """``C``, ``A_j`` and ``B_j`` enter as quadratic forms: make the
        diagonal of ``C`` and the (1, 1) elements of ``A_j`` and ``B_j``
        non-negative."""
        theta = np.asarray(theta, float).copy()
        k = self.d.k
        if not self.targeting:
            C = np.zeros((k, k))
            C[tri_index(k)] = self.block(theta, "C")
            C *= np.where(np.diag(C) < 0.0, -1.0, 1.0)
            theta[self._sl["C"]] = C[tri_index(k)]
        for letter, n in (("A", self.d.q), ("B", self.d.p)):
            for j in range(n):
                sl = self._sl[f"{letter}{j}"]
                if theta[sl.start] < 0.0:
                    theta[sl] = -theta[sl]
        return theta


def _safe_chol(M: np.ndarray) -> np.ndarray:
    """Cholesky factor of ``M``, or of ``M`` with its eigenvalues floored
    when it is not positive definite (starting values only)."""
    w, V = np.linalg.eigh((M + M.T) / 2.0)
    if w[0] <= 1e-8 * w[-1]:
        M = V @ np.diag(np.maximum(w, 1e-3 * w[-1])) @ V.T
    return np.linalg.cholesky((M + M.T) / 2.0)


def persistence_bekk(A: np.ndarray, B: np.ndarray) -> float:
    """Spectral radius of the companion matrix of ``vec H``: below one the
    BEKK process is covariance stationary. With one lag of each it is the
    largest modulus of ``A' (x) A' + B' (x) B'``."""
    q, p = A.shape[0], B.shape[0]
    k = A.shape[1]
    n = max(q, p)
    blocks = [np.zeros((k * k, k * k)) for _ in range(n)]
    for j in range(q):
        blocks[j] = blocks[j] + np.kron(A[j].T, A[j].T)
    for j in range(p):
        blocks[j] = blocks[j] + np.kron(B[j].T, B[j].T)
    if n == 1:
        M = blocks[0]
    else:
        m = k * k
        M = np.zeros((n * m, n * m))
        M[:m] = np.hstack(blocks)
        M[m:, :-m] = np.eye((n - 1) * m)
    return float(np.max(np.abs(np.linalg.eigvals(M))))
