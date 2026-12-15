"""Models of :func:`statspai.mgarch` that rewrite the series as
components with univariate GARCH variances: Cholesky volatility (Tsay) and
GO-GARCH (van der Weide); and the exponentially weighted moving average.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Tuple

import numpy as np

from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _mgarch_core as _mc
from ._mgarch_models import ll_terms


class Ewma:
    """``H_t = (1 - lam) x_{t-1} x_{t-1}' + lam H_{t-1}`` with ``H_1`` the
    sample covariance matrix; the likelihood starts at the second date
    (``MTS::EWMAvol``)."""

    def __init__(self, e: np.ndarray, dist: str) -> None:
        self.e, self.dist = np.ascontiguousarray(e), dist
        self.T, self.k = e.shape
        c = e - e.mean(axis=0)
        self.H1 = np.ascontiguousarray(c.T @ c / (self.T - 1.0))
        self.names = ["lam"]
        self.bounds: List[Any] = [(1e-4, 1.0 - 1e-6)]
        if dist == "t":
            self.names.append("nu")
            self.bounds.append((2.01, 1e4))
        self.scale = np.ones(len(self.names))

    def path(self, lam: float) -> np.ndarray:
        out: np.ndarray = _mc.kernel(_mc._ewma_loop)(self.e, float(lam), self.H1)
        return out

    def terms(self, theta: np.ndarray) -> np.ndarray:
        H = self.path(theta[0])
        logdet, quad = _mc.kernel(_mc._quad_terms_loop)(self.e, H[:-1])
        nu = float(theta[1]) if self.dist == "t" else None
        ll = ll_terms(logdet, quad, self.k, nu)
        ll[0] = 0.0
        return ll

    def feasible(self, theta: np.ndarray) -> bool:
        return bool(0.0 < theta[0] < 1.0)

    def starts(self) -> List[np.ndarray]:
        tail = [8.0] if self.dist == "t" else []
        return [np.array([v] + tail) for v in (0.98, 0.94, 0.85, 0.6)]

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        return theta


# -- Cholesky volatility ----------------------------------------------------
def recursive_betas(y: np.ndarray, X: np.ndarray, size: int) -> np.ndarray:
    """Least-squares coefficients of ``y`` on ``X`` (no constant) over the
    dates up to ``t``, for ``t = size + 1 .. T``."""
    xx = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)[size:]
    xy = np.cumsum(X * y[:, None], axis=0)[size:]
    out: np.ndarray = np.linalg.solve(xx, xy[:, :, None])[:, :, 0]
    return out


def smooth_betas(b: np.ndarray, lam: float) -> np.ndarray:
    """Exponential smoothing of the recursive coefficients around their
    mean: ``B_t = lam B_{t-1} + (1 - lam) b_{t-1}``, ``B_1 = b_1`` (both as
    deviations), so that ``B_t`` uses the data before ``t``."""
    from scipy.signal import lfilter

    m = b.mean(axis=0)
    d = b - m
    driver = np.vstack([d[:1], (1.0 - lam) * d[:-1]])
    out: np.ndarray = lfilter([1.0], [1.0, -lam], driver, axis=0) + m
    return out


def cholesky_components(
    e: np.ndarray, size: int, lam: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Orthogonal components ``b_t`` (T - size, k) and the unit lower
    triangular matrices ``L_t`` with ``e_t = L_t b_t``."""
    T, k = e.shape
    if T - size < 30:
        raise DataInsufficient(
            f"mgarch: model='cholesky' starts after window={size} dates and "
            f"leaves {T - size} observations.",
            recovery_hint="Lower window, or use a longer sample.",
        )
    n = T - size
    Li = np.broadcast_to(np.eye(k), (n, k, k)).copy()
    for i in range(1, k):
        beta = smooth_betas(recursive_betas(e[:, i], e[:, :i], size), lam)
        Li[:, i, :i] = -beta
    b = np.einsum("tij,tj->ti", Li, e[size:])
    return b, np.linalg.inv(Li)


# -- GO-GARCH ---------------------------------------------------------------
def sym_roots(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric square root of ``S`` and its inverse."""
    w, V = np.linalg.eigh((S + S.T) / 2.0)
    root = np.sqrt(w)
    return (V * root) @ V.T, (V / root) @ V.T


def givens(angles: np.ndarray, k: int) -> np.ndarray:
    """Product of the plane rotations ``G_12 G_13 ... G_{k-1,k}``."""
    U = np.eye(k)
    pos = 0
    for i in range(k):
        for j in range(i + 1, k):
            c, s = np.cos(angles[pos]), np.sin(angles[pos])
            ui, uj = U[:, i].copy(), U[:, j].copy()
            U[:, i] = c * ui + s * uj
            U[:, j] = -s * ui + c * uj
            pos += 1
    return U


def givens_angles(U: np.ndarray) -> np.ndarray:
    """Angles with ``givens(angles) = U`` for a rotation ``U`` (the last
    plane rotation is undone first)."""
    from scipy.optimize import least_squares

    k = U.shape[0]
    n = k * (k - 1) // 2
    best = None
    rng = np.random.default_rng(0)
    for trial in range(50):
        x0 = np.zeros(n) if trial == 0 else rng.uniform(-np.pi, np.pi, n)
        fit = least_squares(lambda a: (givens(a, k) - U).ravel(), x0, xtol=1e-15)
        if best is None or fit.cost < best.cost:
            best = fit
        if best.cost < 1e-20:
            break
    out: np.ndarray = np.arctan2(np.sin(best.x), np.cos(best.x))  # type: ignore
    return out


def ica_rotation(z: np.ndarray, seed: Optional[int]) -> np.ndarray:
    """Orthogonal ``U`` with independent columns of ``z U``: symmetric
    FastICA with the log-cosh contrast (scikit-learn)."""
    from sklearn.decomposition import FastICA

    from ..exceptions import ConvergenceWarning

    ica = FastICA(
        algorithm="parallel",
        whiten=False,
        fun="logcosh",
        tol=1e-14,
        max_iter=5000,
        random_state=0 if seed is None else seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica.fit(z)
    if ica.n_iter_ >= 5000:
        warnings.warn(
            "mgarch: FastICA did not converge, so the rotation of the "
            "GO-GARCH model is not determined; try rotation='ml' or another "
            "seed.",
            ConvergenceWarning,
            stacklevel=4,
        )
    U, _, Vt = np.linalg.svd(np.asarray(ica.components_, float).T)
    out: np.ndarray = U @ Vt
    return out


def order_factors(U: np.ndarray, root: np.ndarray) -> np.ndarray:
    """Columns of ``U`` by decreasing share of the total variance, signed
    so that the largest loading of each factor is positive."""
    A = root @ U
    order = np.argsort(-np.sum(A * A, axis=0), kind="stable")
    U, A = U[:, order], A[:, order]
    top = A[np.argmax(np.abs(A), axis=0), np.arange(A.shape[1])]
    out: np.ndarray = U * np.where(top < 0.0, -1.0, 1.0)
    return out


def user_rotation(U: Any, k: int) -> np.ndarray:
    try:
        M = np.asarray(U, dtype=float)
    except (TypeError, ValueError):
        M = np.zeros(0)
    if M.shape != (k, k) or not np.allclose(M.T @ M, np.eye(k), atol=1e-6):
        raise MethodIncompatibility(
            f"mgarch: rotation must be 'ica', 'ml' or a {k} x {k} orthogonal matrix.",
            recovery_hint="Pass U with U'U = I, where e_t = S^{1/2} U f_t and "
            "S^{1/2} is the symmetric root of the residual covariance matrix.",
        )
    return M


class GoGarchLikelihood:
    """Joint likelihood of the rotation angles and the factor variances
    (van der Weide's estimator): ``sum_i ll(f_i) - T log |det S^{1/2}|``
    with ``f_t = givens(angles)' S^{-1/2} e_t``."""

    def __init__(
        self, z: np.ndarray, logdet_root: float, p: int, q: int, r0: int, U0: np.ndarray
    ) -> None:
        self.z, self.logdet_root = z, logdet_root
        self.T, self.k = z.shape
        self.p, self.q, self.r0, self.U0 = p, q, r0, U0
        k = self.k
        self.n_ang = k * (k - 1) // 2
        self.names = [
            f"angle[{i + 1},{j + 1}]" for i in range(k) for j in range(i + 1, k)
        ]
        self.bounds: List[Any] = [(None, None)] * self.n_ang
        for i in range(k):
            self.names += [f"f{i + 1}:omega"]
            self.names += [f"f{i + 1}:alpha[{j + 1}]" for j in range(q)]
            self.names += [f"f{i + 1}:beta[{j + 1}]" for j in range(p)]
            self.bounds += [(1e-8, None)] + [(0.0, 0.9999)] * (q + p)
        self.scale = np.ones(len(self.names))

    def unpack(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        U = givens(theta[: self.n_ang], self.k)
        return U, theta[self.n_ang :].reshape(self.k, 1 + self.q + self.p)

    def factors(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        U, g = self.unpack(theta)
        f = np.ascontiguousarray(self.z @ U)
        W = np.ascontiguousarray(np.broadcast_to(g[:, 0], (self.T, self.k)))
        h = _mc.kernel(_mc._variance_loop)(
            f,
            W,
            np.ascontiguousarray(g[:, 1 : 1 + self.q].T),
            np.ascontiguousarray(g[:, 1 + self.q :].T),
            np.mean(f * f, axis=0),
            self.r0,
        )
        return f, h

    def terms(self, theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            f, h = self.factors(np.asarray(theta, float))
            ll = -0.5 * (np.log(2.0 * np.pi) + np.log(h) + f * f / h)
        out: np.ndarray = ll.sum(axis=1) - self.logdet_root
        return out

    def feasible(self, theta: np.ndarray) -> bool:
        g = self.unpack(theta)[1]
        return bool(np.all(g >= 0.0) and np.all(g[:, 1:].sum(axis=1) < 1.0))

    def starts(self) -> List[np.ndarray]:
        from ._mgarch_models import univariate_start

        out = []
        rng = np.random.default_rng(0)
        trials = [givens_angles(_proper(self.U0)), np.zeros(self.n_ang)]
        trials += [rng.uniform(-np.pi / 4, np.pi / 4, self.n_ang) for _ in range(4)]
        for ang in trials:
            f = self.z @ givens(ang, self.k)
            rows = []
            for i in range(self.k):
                om, a, b = univariate_start(f[:, i], self.p, self.q)
                rows.append(np.concatenate([[om], a, b]))
            out.append(np.concatenate([ang, np.concatenate(rows)]))
        return out

    def normalize(self, theta: np.ndarray) -> np.ndarray:
        return theta


def _proper(U: np.ndarray) -> np.ndarray:
    """``U`` with determinant one (a factor's sign is free)."""
    if np.linalg.det(U) < 0:
        U = U.copy()
        U[:, -1] = -U[:, -1]
    return U
