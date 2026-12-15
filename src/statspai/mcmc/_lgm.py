"""Latent Gaussian models: the part ``sp.inla``, ``sp.bayes_gam``,
``sp.bayes_apc`` and ``sp.bayes_recurrent`` share.

``y_i`` is independent given the linear predictor ``eta = offset + A x``; the
latent field ``x = (beta, u_1, ..., u_K)`` is Gaussian with a precision
matrix that depends on a few hyperparameters ``theta`` (log precisions, an
autoregressive parameter, a likelihood shape), possibly under linear
constraints ``C x = 0``. For a given ``theta`` the field is approximated by
the Gaussian that matches the mode and the curvature of its full conditional
(Rue and Held 2005, section 4.4); that approximation is exact for normal
outcomes, it is the proposal of the Markov chain and the starting point of
the nested Laplace approximation.

Density bookkeeping. A field under ``C x = 0`` (rows of ``C`` orthonormal)
has the density of its unconstrained version divided by that of ``C x`` at
zero, so with precision ``H`` its log normalising constant is
``(log|H| + log|C H^{-1} C'| - (p - c) log 2 pi) / 2``. Adding
``kappa C'C`` to ``H`` leaves both the constrained density and that number
unchanged, which is how the dense code keeps ``H`` well conditioned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, sparse, special

from ..exceptions import ConvergenceFailure, MethodIncompatibility
from ._lgm_likelihoods import (  # noqa: F401  (re-exported)
    _LOG_2PI,
    BinomialLik,
    GaussianLik,
    Hyper,
    Likelihood,
    NegBinLik,
    PoissonLik,
    WeibullLik,
    log_precision,
    precision_prior,
)
from ._sparse_chol import SparsePattern

#: above this many latent variables the factor is sparse
_DENSE_MAX = 400


# ------------------------------------------------------------ latent effects


def random_walk(m: int, order: int) -> sparse.csr_matrix:
    d = sparse.eye(m, format="csr")
    for _ in range(order):
        d = d[1:] - d[:-1]
    return sparse.csr_matrix(d.T @ d)


def _null_space(m: int, order: int) -> np.ndarray:
    """Orthonormal polynomials of degree below ``order`` (rows)."""
    t = np.arange(m) - (m - 1) / 2.0
    q, _ = np.linalg.qr(np.vander(t / max(t[-1], 1.0), order, increasing=True))
    return np.asarray(q.T)


@dataclass
class Effect:
    """One block ``u`` of the latent field with precision
    ``sum_j c_j(theta) M_j``."""

    label: str
    levels: List[Any]
    parts: List[Any]  # sparse symmetric matrices M_j
    coefs: Callable[[np.ndarray], np.ndarray]
    half_logdet: Callable[[np.ndarray], float]  # of the precision, its rank part
    rank: int
    hypers: List[Hyper]
    C: Optional[np.ndarray] = None  # orthonormal rows
    model: str = "iid"
    cols: slice = field(default_factory=lambda: slice(0, 0))

    @property
    def size(self) -> int:
        return int(self.parts[0].shape[0])


def intrinsic_effect(
    label: str,
    levels: Sequence[Any],
    R: Any,
    null_dim: int,
    prior: Any,
    C: Optional[np.ndarray],
    model: str,
    scale: bool = False,
) -> Effect:
    """``u ~ N(0, (tau R)^-)`` with ``R`` of known rank deficiency."""
    R = sparse.csr_matrix(R)
    m = R.shape[0]
    ev = linalg.eigvalsh(R.toarray()) if m <= 2500 else None
    if ev is not None:
        pos = ev[null_dim:]
        if null_dim and abs(ev[null_dim - 1]) > 1e-8 * max(ev[-1], 1e-300):
            raise MethodIncompatibility(
                f"{label}: the structure matrix has fewer null directions than "
                f"its model '{model}' says."
            )
        if pos.size == 0 or pos[0] <= 1e-10 * ev[-1]:
            raise MethodIncompatibility(
                f"{label}: the structure matrix is singular beyond its "
                f"{null_dim} known direction(s); a precision matrix must be "
                "positive semi-definite.",
                recovery_hint="Check the graph or the supplied matrix.",
            )
        gdet = float(np.log(pos).sum())
    else:
        gdet = 0.0  # a constant: it only shifts the marginal likelihood
    if scale:
        if m > 2500:
            raise MethodIncompatibility(
                f"{label}: scale=True needs the generalised inverse of a "
                f"{m} x {m} matrix; it is limited to 2500 levels."
            )
        ginv = np.diag(linalg.pinvh(R.toarray()))
        c = float(np.exp(np.log(ginv).mean()))
        R = R * c
        gdet += (m - null_dim) * np.log(c)
    rank = m - null_dim
    return Effect(
        label=label,
        levels=list(levels),
        parts=[R],
        coefs=lambda t: np.exp(t[:1]),
        half_logdet=lambda t: 0.5 * (rank * float(t[0]) + gdet),
        rank=rank,
        hypers=[log_precision(f"precision:{label}", prior, label)],
        C=C,
        model=model,
    )


def ar1_effect(
    label: str, levels: Sequence[Any], prior: Any, rho_sd: float = 1.0 / np.sqrt(0.15)
) -> Effect:
    """Stationary AR(1): the first hyperparameter is the marginal precision,
    the second ``log((1 + rho) / (1 - rho)) ~ N(0, rho_sd^2)``."""
    m = len(levels)
    if m < 3:
        raise MethodIncompatibility(f"{label}: an AR(1) effect needs 3 levels.")
    inner = np.ones(m)
    inner[[0, -1]] = 0.0
    off = sparse.diags([np.ones(m - 1), np.ones(m - 1)], [-1, 1])

    def coefs(t: np.ndarray) -> np.ndarray:
        rho = np.tanh(0.5 * t[1])
        tau = np.exp(t[0]) * np.cosh(0.5 * t[1]) ** 2  # marginal / (1 - rho^2)
        return np.asarray([tau, tau * rho * rho, -tau * rho])

    def half(t: np.ndarray) -> float:
        log_one = -2.0 * np.log(np.cosh(0.5 * t[1]))  # log(1 - rho^2)
        return 0.5 * float(m * (t[0] - log_one) + log_one)

    return Effect(
        label=label,
        levels=list(levels),
        parts=[sparse.eye(m, format="csr"), sparse.diags(inner), off],
        coefs=coefs,
        half_logdet=half,
        rank=m,
        hypers=[
            log_precision(f"precision:{label}", prior, label),
            Hyper(
                f"rho:{label}",
                lambda t: float(
                    -0.5 * (t / rho_sd) ** 2 - np.log(rho_sd) - 0.5 * _LOG_2PI
                ),
                lambda t: np.tanh(0.5 * np.asarray(t, dtype=float)),
                1.0,
                f"log((1 + rho) / (1 - rho)) ~ N(0, {rho_sd:.3g}^2)",
            ),
        ],
        model="ar1",
    )


def leroux_effect(label: str, levels: Sequence[Any], R: Any, prior: Any) -> Effect:
    """Conditional autoregression with precision
    ``tau ((1 - lam) I + lam R)``; ``lam = 0`` is exchangeable and
    ``lam -> 1`` the intrinsic model. ``lam`` is uniform on (0, 1)."""
    R = sparse.csr_matrix(R)
    m = R.shape[0]
    if m > 2500:
        raise MethodIncompatibility(
            f"{label}: model='leroux' needs the eigenvalues of the graph and "
            "is limited to 2500 areas."
        )
    ev = np.maximum(linalg.eigvalsh(R.toarray()), 0.0)

    def coefs(t: np.ndarray) -> np.ndarray:
        lam = special.expit(t[1])
        return np.asarray(np.exp(t[0]) * np.array([1.0 - lam, lam]))

    def half(t: np.ndarray) -> float:
        lam = special.expit(t[1])
        return 0.5 * float(m * t[0] + np.log((1.0 - lam) + lam * ev).sum())

    return Effect(
        label=label,
        levels=list(levels),
        parts=[sparse.eye(m, format="csr"), R],
        coefs=coefs,
        half_logdet=half,
        rank=m,
        hypers=[
            log_precision(f"precision:{label}", prior, label),
            Hyper(
                f"lambda:{label}",
                lambda t: float(special.log_expit(t) + special.log_expit(-t)),
                lambda t: special.expit(np.asarray(t, dtype=float)),
                0.0,
                "lambda ~ Uniform(0, 1)",
            ),
        ],
        model="leroux",
    )


# ------------------------------------------------------------------- factors


class DenseFactor:
    """Cholesky factor of a dense precision matrix."""

    def __init__(self, H: np.ndarray) -> None:
        self.L = linalg.cholesky(H, lower=True, check_finite=False)
        self._cov: Optional[np.ndarray] = None

    @property
    def logdet(self) -> float:
        return float(2.0 * np.log(np.diag(self.L)).sum())

    def solve(self, b: np.ndarray) -> np.ndarray:
        return np.asarray(linalg.cho_solve((self.L, True), b, check_finite=False))

    def scale_normal(self, z: np.ndarray) -> np.ndarray:
        out = linalg.solve_triangular(
            self.L, np.asarray(z).T, lower=True, trans="T", check_finite=False
        )
        return np.asarray(out.T)

    def variances(self) -> np.ndarray:
        if self._cov is None:
            self._cov = self.solve(np.eye(self.L.shape[0]))
        return np.diag(self._cov).copy()


@dataclass
class Approximation:
    """Gaussian approximation of the field at one ``theta``."""

    theta: np.ndarray
    mean: np.ndarray
    eta: np.ndarray
    factor: Any
    log_norm: float  # log density of the approximation at its mean
    log_joint: float  # log p(y, x | theta) at the mean
    log_theta: float  # log prior of theta
    HC: Optional[np.ndarray] = None  # H^{-1} C'
    S: Optional[np.ndarray] = None  # inverse of C H^{-1} C'

    @property
    def log_post(self) -> float:
        """Laplace approximation of ``log p(theta, y)``."""
        return self.log_theta + self.log_joint - self.log_norm

    def constrain(self, e: np.ndarray) -> np.ndarray:
        """Project draws of ``N(0, H^{-1})`` (rows) onto ``C x = 0``."""
        if self.HC is None:
            return e
        return np.asarray(e - ((e @ self._C.T) @ self.S) @ self.HC.T)

    _C: Any = None

    def cov_times(self, b: np.ndarray) -> np.ndarray:
        """``Cov(x) b`` under the constraints."""
        out = self.factor.solve(b)
        if self.HC is not None:
            out = out - self.HC @ (self.S @ (self.HC.T @ b))
        return np.asarray(out)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """A centred draw (add ``mean`` for a draw of the field)."""
        z = rng.standard_normal(self.mean.size)
        return np.asarray(self.constrain(self.factor.scale_normal(z)[None, :])[0])

    def variances(self) -> np.ndarray:
        v = self.factor.variances()
        if self.HC is not None:
            assert self.S is not None
            v = v - np.einsum("ij,jk,ik->i", self.HC, self.S, self.HC)
        return np.asarray(np.maximum(v, 0.0))


# --------------------------------------------------------------------- model


class LatentGaussian:
    """The assembled model."""

    def __init__(
        self,
        lik: Likelihood,
        X: np.ndarray,
        xnames: Sequence[str],
        effects: Sequence[Tuple[Effect, Any]],
        offset: Optional[np.ndarray] = None,
        prior_mean: Any = 0.0,
        prior_prec: Any = 1e-3,
    ) -> None:
        self.lik = lik
        self.n, self.k = X.shape
        self.xnames = [str(c) for c in xnames]
        self.offset = np.zeros(self.n) if offset is None else np.asarray(offset, float)
        self.effects = [e for e, _ in effects]
        at = self.k
        for e in self.effects:
            e.cols = slice(at, at + e.size)
            at += e.size
        self.p = at
        self.m0 = np.zeros(self.p)
        self.m0[: self.k] = np.asarray(prior_mean, dtype=float)
        prec = np.asarray(prior_prec, dtype=float)
        if prec.ndim < 2:
            prec = np.diag(np.full(self.k, prec) if prec.ndim == 0 else prec)
        self.P0 = prec
        self._proper = bool(self.k) and bool(linalg.eigvalsh(prec)[0] > 0)
        self._beta_const = (
            0.5 * np.linalg.slogdet(prec)[1] - 0.5 * self.k * _LOG_2PI
            if self._proper
            else 0.0
        )
        constrained = any(e.C is not None for e in self.effects)
        # constraints are exact and well conditioned in the dense form only,
        # so it is kept for larger fields when there are some
        self.dense = self.p <= (4 * _DENSE_MAX if constrained else _DENSE_MAX)
        if constrained and not self.dense and not self._proper and self.k:
            # a flat constant next to a constrained effect leaves the
            # unconstrained sparse precision singular
            flat = np.diag(self.P0) == 0.0
            self.P0 = self.P0 + np.diag(np.where(flat, 1e-6, 0.0))
        if self.dense:
            blocks = [X] + [
                Z.toarray() if sparse.issparse(Z) else np.asarray(Z) for _, Z in effects
            ]
            A = np.column_stack(blocks)
            # mostly zero columns (many small groups) are cheaper in sparse form
            lean = np.count_nonzero(A) < 0.15 * A.size
            self.A: Any = sparse.csr_matrix(A) if lean else A
        else:
            self.A = sparse.csr_matrix(
                sparse.hstack([sparse.csr_matrix(X)] + [Z for _, Z in effects])
            )
        self.At = self.A.T.tocsr() if sparse.issparse(self.A) else self.A.T
        rows = []
        for e in self.effects:
            if e.C is not None:
                row = np.zeros((e.C.shape[0], self.p))
                row[:, e.cols] = e.C
                rows.append(row)
        self.C = np.vstack(rows) if rows else None
        self._CC = None if self.C is None or not self.dense else self.C.T @ self.C
        self._parts = [
            [
                (
                    (M.toarray() if sparse.issparse(M) else np.asarray(M))
                    if self.dense
                    else sparse.csr_matrix(M)
                )
                for M in e.parts
            ]
            for e in self.effects
        ]
        self.hypers: List[Hyper] = list(lik.hypers)
        self._at: List[slice] = []
        for e in self.effects:
            self._at.append(slice(len(self.hypers), len(self.hypers) + len(e.hypers)))
            self.hypers.extend(e.hypers)
        self.d = len(self.hypers)
        self._pattern: Optional[SparsePattern] = None
        self._gram: Optional[np.ndarray] = None

    # -- prior of the field ------------------------------------------------
    def log_prior_theta(self, theta: np.ndarray) -> float:
        return float(sum(h.log_prior(float(t)) for h, t in zip(self.hypers, theta)))

    def precision(self, theta: np.ndarray) -> Any:
        if self.dense:
            Q = np.zeros((self.p, self.p))
            Q[: self.k, : self.k] = self.P0
            for e, at, parts in zip(self.effects, self._at, self._parts):
                sub = Q[e.cols, e.cols]
                for c, M in zip(e.coefs(theta[at]), parts):
                    sub += c * M
            return Q
        blocks: List[Any] = [sparse.csr_matrix(self.P0)] if self.k else []
        for e, at, parts in zip(self.effects, self._at, self._parts):
            cs = e.coefs(theta[at])
            blocks.append(sum(c * M for c, M in zip(cs, parts)))
        return sparse.block_diag(blocks, format="csr")

    def prior_const(self, theta: np.ndarray) -> float:
        out = self._beta_const
        for e, at in zip(self.effects, self._at):
            out += e.half_logdet(theta[at]) - 0.5 * e.rank * _LOG_2PI
        return float(out)

    def log_field(self, x: np.ndarray, theta: np.ndarray) -> float:
        """Log prior density of the field at ``x``."""
        r = x[: self.k] - self.m0[: self.k]
        q = float(r @ self.P0 @ r)
        for e, at, parts in zip(self.effects, self._at, self._parts):
            u = x[e.cols]
            for c, M in zip(e.coefs(theta[at]), parts):
                q += float(c) * float(u @ (M @ u))
        return self.prior_const(theta) - 0.5 * q

    def log_lik(self, eta: np.ndarray, theta: np.ndarray) -> float:
        return float(self.lik.logp(eta, theta).sum())

    # -- Gaussian approximation ---------------------------------------------
    def _factor(self, Q: Any, W: np.ndarray, theta: np.ndarray) -> Any:
        if self.dense:
            if self.lik.gaussian:
                # the curvature is the precision times fixed weights
                if self._gram is None:
                    w = W * np.exp(-theta[0])
                    half = self.At.multiply(w) if sparse.issparse(self.A) else None
                    self._gram = (
                        (half @ self.A).toarray()
                        if half is not None
                        else (self.A * w[:, None]).T @ self.A
                    )
                G = np.exp(theta[0]) * self._gram
            elif sparse.issparse(self.A):
                G = (self.At.multiply(W) @ self.A).toarray()
            else:
                R = self.A * np.sqrt(W)[:, None]
                G = R.T @ R
            H = Q + G
            if self._CC is not None:
                H = H + (np.trace(H) / self.p) * self._CC
            try:
                return DenseFactor(H)
            except linalg.LinAlgError as exc:
                raise ConvergenceFailure(
                    "The posterior precision of the latent field is not "
                    "positive definite.",
                    recovery_hint="Give the fixed effects a proper prior "
                    "(prior_var=) or drop a collinear term.",
                ) from exc
        G = self.At.multiply(W) @ self.A
        H = sparse.csc_matrix(Q + G)
        if self._pattern is None:
            # ones in place of values that happen to vanish at this point
            full = sparse.csc_matrix(abs(Q) + abs(self.At) @ abs(self.A))
            self._pattern = SparsePattern(full)
        return self._pattern.factor(H)

    def approximate(
        self,
        theta: np.ndarray,
        start: Optional[np.ndarray] = None,
        extra: Optional[Tuple[np.ndarray, float]] = None,
        tol: float = 1e-7,
        maxiter: int = 100,
    ) -> Approximation:
        """Mode and curvature of ``p(x | theta, y)``, by Newton steps with
        halving. ``extra = (a, c)`` adds the constraint ``a'x = c``."""
        theta = np.asarray(theta, dtype=float)
        Q = self.precision(theta)
        rhs: np.ndarray
        C, rhs = self.C, np.zeros(0 if self.C is None else self.C.shape[0])
        if extra is not None:
            a = extra[0][None, :]
            C = a if C is None else np.vstack([C, a])
            rhs = np.append(rhs, extra[1])
        b0 = Q @ self.m0
        prior0 = self.prior_const(theta)
        cold = start is None
        if cold:
            eta = np.asarray(self.lik.start_eta(), dtype=float)
            x, f = np.zeros(self.p), -np.inf
        else:
            x = np.asarray(start, dtype=float)
            eta = self.offset + self.A @ x
            f = -np.inf if extra is not None else self._objective(x, eta, Q, theta)
        HC = S = None
        fac: Any = None
        for it in range(maxiter):
            d1, d2, _ = self.lik.derivs(eta, theta)
            W = np.maximum(-d2, 0.0)
            fac = self._factor(Q, W, theta)
            new = fac.solve(b0 + self.At @ (W * (eta - self.offset) + d1))
            if C is not None:
                HC = fac.solve(C.T)
                S = linalg.inv(C @ HC)
                new = new - HC @ (S @ (C @ new - rhs))
            eta_new = self.offset + self.A @ new
            if self.lik.gaussian:
                x, eta = new, eta_new
                f = self._objective(x, eta, Q, theta)
                break
            f_new = self._objective(new, eta_new, Q, theta)
            t = 1.0
            # halve towards the previous point (which satisfies the
            # constraints from the first full step on)
            while np.isfinite(f) and not f_new >= f - 1e-9 * (abs(f) + 1.0):
                t *= 0.5
                if t < 1e-8:
                    break
                trial = x + t * (new - x)
                eta_new = self.offset + self.A @ trial
                f_new = self._objective(trial, eta_new, Q, theta)
            if t < 1.0:
                new = x + t * (new - x)
            move = float(np.max(np.abs(eta_new - eta))) if self.n else 0.0
            first = (cold or extra is not None) and it == 0
            x, eta, f = new, eta_new, f_new
            if move < tol and not first:
                break
        else:
            raise ConvergenceFailure(
                "The mode of the latent field was not found in "
                f"{maxiter} Newton steps.",
                recovery_hint="Check the outcome for separation, or tighten "
                "the prior of the fixed effects (prior_var=).",
            )
        c = 0 if C is None else C.shape[0]
        log_norm = 0.5 * (fac.logdet - (self.p - c) * _LOG_2PI)
        if C is not None:
            # with extra the row a is not orthonormal to the others; that
            # constant does not depend on theta or on the value c
            assert S is not None
            log_norm -= 0.5 * float(np.linalg.slogdet(S)[1])
        out = Approximation(
            theta=theta,
            mean=x,
            eta=eta,
            factor=fac,
            log_norm=log_norm,
            log_joint=f + prior0,
            log_theta=self.log_prior_theta(theta),
            HC=HC,
            S=S,
        )
        out._C = C
        return out

    def _objective(
        self, x: np.ndarray, eta: np.ndarray, Q: Any, theta: np.ndarray
    ) -> float:
        r = x - self.m0
        with np.errstate(over="ignore", invalid="ignore"):
            val = self.log_lik(eta, theta) - 0.5 * float(r @ (Q @ r))
        return val if np.isfinite(val) else -np.inf

    def log_ratio(self, ap: Approximation, x: np.ndarray, e: np.ndarray) -> float:
        """``log p(y, x | theta) - log q(x | theta)`` for ``x = mean + e``."""
        eta = self.offset + self.A @ x
        with np.errstate(over="ignore", invalid="ignore"):
            lj = self.log_lik(eta, ap.theta) + self.log_field(x, ap.theta)
        d2 = self.lik.derivs(ap.eta, ap.theta)[1]
        g = self.A @ e
        quad = -float((d2 * g) @ g) + 2.0 * (
            self.prior_const(ap.theta) - self.log_field(e + self.m0, ap.theta)
        )
        val = lj - (ap.log_norm - 0.5 * quad)
        return val if np.isfinite(val) else -np.inf

    def start_theta(self) -> np.ndarray:
        return np.array([h.start for h in self.hypers], dtype=float)

    def natural(self, thetas: np.ndarray) -> np.ndarray:
        thetas = np.atleast_2d(thetas)
        return np.column_stack(
            [h.natural(thetas[:, j]) for j, h in enumerate(self.hypers)]
        )


def field_names(model: LatentGaussian) -> List[str]:
    out = list(model.xnames)
    for e in model.effects:
        out += [f"{e.label}[{lv}]" for lv in e.levels]
    return out


__all__ = [
    "Approximation",
    "BinomialLik",
    "DenseFactor",
    "Effect",
    "GaussianLik",
    "Hyper",
    "LatentGaussian",
    "Likelihood",
    "NegBinLik",
    "PoissonLik",
    "WeibullLik",
    "ar1_effect",
    "field_names",
    "intrinsic_effect",
    "leroux_effect",
    "log_precision",
    "precision_prior",
    "random_walk",
]
