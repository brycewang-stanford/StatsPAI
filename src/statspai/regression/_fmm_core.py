"""Likelihood, EM start values and Newton-Raphson for ``sp.fmm``.

The model is a finite mixture of ``K`` regressions that share one design
``X``,

    f(y_i | x_i, z_i) = sum_k pi_k(z_i) f_k(y_i | x_i' b_k),

with class probabilities from a multinomial logit in ``z_i`` (class 1 is
the base, its coefficients are zero). The class density is Gaussian, logit
or Poisson here, or one of :mod:`._fmm_families`. This is Stata's ``fmm k,
lcprob(z): <command> y x``.

The parameter vector stacks the class-membership coefficients of classes
``2..K`` (``q`` each), the outcome coefficients of every class (``p`` for
each of the family's ``m`` linear predictors; ``m > 1`` only for the
multinomial logit), and the ancillary parameters, each for every class (the
log standard deviation in the Gaussian family). The per-observation scores
are analytic; every operation is
complex-safe, so the Hessian is the complex-step derivative of the total
score, exact to rounding. EM supplies the start; Newton-Raphson on the full
likelihood takes it to the maximum.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
from scipy import special

from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceFailure, MethodIncompatibility, NumericalInstability
from ._fmm_families import FAMILY_NAMES, Family

#: families whose density is written out in this module
_BUILTIN = ("gaussian", "logit", "poisson")
FAMILIES = FAMILY_NAMES
_LOG_2PI = float(np.log(2.0 * np.pi))


def _lse(a: np.ndarray) -> np.ndarray:
    """Row-wise log-sum-exp, complex-safe (the shift uses the real part)."""
    m = np.max(np.real(a), axis=1, keepdims=True)
    return cast(
        np.ndarray, (m + np.log(np.sum(np.exp(a - m), axis=1, keepdims=True)))[:, 0]
    )


def _softplus(eta: np.ndarray) -> np.ndarray:
    """``log(1 + exp(eta))``, stable and complex-safe."""
    if np.isrealobj(eta):
        return cast(np.ndarray, np.logaddexp(0.0, eta))
    pos = np.real(eta) > 0
    with np.errstate(over="ignore", invalid="ignore"):
        a = eta + np.log1p(np.exp(-eta))
        b = np.log1p(np.exp(eta))
    return np.where(pos, a, b)


class MixtureModel:
    """Data and parameter layout of one finite mixture regression."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        K: int,
        family: str,
        w: np.ndarray,
        density: Optional[Family] = None,
        extra: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.y = np.asarray(y, dtype=float)
        self.X = np.asarray(X, dtype=float)
        self.Z = np.asarray(Z, dtype=float)
        self.w = np.asarray(w, dtype=float)
        self.K = int(K)
        self.family = family
        self.n, self.p = self.X.shape
        self.q = self.Z.shape[1]
        self.density = density
        self.extra = extra or {}
        if density is None and family not in _BUILTIN:
            raise MethodIncompatibility(f"family {family!r} needs its density object")
        self.m = density.m if density is not None else 1
        self.n_aux = (
            len(density.aux) if density is not None else int(family == "gaussian")
        )
        self.n_gamma = (self.K - 1) * self.q
        self.pm = self.p * self.m
        self.n_beta = self.K * self.pm
        self.n_scale = self.K * self.n_aux
        #: a class variance can collapse onto a few points (the likelihood
        #: is then unbounded)
        self.variances: List[int] = (
            [0]
            if family in ("gaussian", "tobit")
            else list(getattr(density, "variances", []))
        )
        self.has_variance = bool(self.variances)
        self.size = self.n_gamma + self.n_beta + self.n_scale
        if family == "poisson":
            self._lgy = special.gammaln(self.y + 1.0)
        self.y_scale = 1.0
        if self.has_variance:
            ys = self.extra.get("ys")
            self.y_scale = float(
                np.var(self.y)
                if ys is None
                else min(v for v in np.var(ys, axis=0) if v > 0)
            )

    # -- layout ---------------------------------------------------------
    def min_variance(self, theta: np.ndarray) -> np.ndarray:
        """Smallest error variance of each class."""
        lns = self.unpack(theta)[2][self.variances]
        return np.asarray(np.exp(2.0 * lns).min(axis=0))

    def unpack(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(G, B, aux)``: ``G`` is ``q x K`` with a zero base column, ``B``
        ``p m x K`` (``p`` rows per linear predictor) and ``aux``
        ``n_aux x K`` (log standard deviations in the Gaussian family)."""
        G = np.zeros((self.q, self.K), dtype=theta.dtype)
        if self.K > 1:
            G[:, 1:] = theta[: self.n_gamma].reshape(self.K - 1, self.q).T
        B = theta[self.n_gamma : self.n_gamma + self.n_beta].reshape(self.K, self.pm).T
        aux = theta[self.n_gamma + self.n_beta :].reshape(self.n_aux, self.K)
        return G, B, aux

    def pack(
        self, G: np.ndarray, B: np.ndarray, lns: Optional[np.ndarray]
    ) -> np.ndarray:
        G = np.asarray(G, dtype=float)
        G = G - G[:, [0]]
        parts = [G[:, 1:].T.ravel(), np.asarray(B, dtype=float).T.ravel()]
        if self.n_scale:
            parts.append(np.asarray(lns, dtype=float).ravel())
        return np.concatenate(parts)

    def permute(self, theta: np.ndarray, order: np.ndarray) -> np.ndarray:
        """The same point with classes relabelled: new class ``j`` is old
        class ``order[j]``; the new class 1 becomes the base."""
        G, B, aux = self.unpack(theta)
        return self.pack(G[:, order], B[:, order], aux[:, order])

    # -- likelihood pieces ---------------------------------------------
    def class_log_prior(
        self, theta: np.ndarray, Z: Optional[np.ndarray] = None
    ) -> np.ndarray:
        G, _, _ = self.unpack(theta)
        eta = (self.Z if Z is None else Z) @ G
        return cast(np.ndarray, eta - _lse(eta)[:, None])

    def linear_predictor(
        self, theta: np.ndarray, X: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """``n x K``, or ``n x K x m`` for a family with several equations."""
        _, B, _ = self.unpack(theta)
        X = self.X if X is None else X
        if self.m == 1:
            return cast(np.ndarray, X @ B)
        return np.stack(
            [X @ B[j * self.p : (j + 1) * self.p] for j in range(self.m)], axis=2
        )

    def class_mean(
        self, theta: np.ndarray, X: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """``n x K`` class-specific mean of the outcome; ``n x K x J`` class
        probabilities of the ``J`` outcomes for a categorical family."""
        eta = self.linear_predictor(theta, X)
        if self.density is not None:
            return self.density.mean(eta, self.unpack(theta)[2])
        if self.family == "gaussian":
            return cast(np.ndarray, eta)
        if self.family == "logit":
            return cast(np.ndarray, np.exp(eta - _softplus(eta)))
        return cast(np.ndarray, np.exp(eta))

    def class_location(self, theta: np.ndarray) -> np.ndarray:
        """Sample average of the class means, ``K`` numbers: the mean
        category position for a categorical outcome, the first of several
        responses."""
        mu = np.real(self.class_mean(theta))
        if self.family == "joint":
            mu = mu[:, :, 0]
        elif mu.ndim == 3:
            mu = mu @ np.arange(mu.shape[2], dtype=float)
        return cast(np.ndarray, (self.w / self.w.sum()) @ mu)

    def _log_density(
        self,
        theta: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        extra: Optional[Dict[str, np.ndarray]] = None,
        grad: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """``log f_ik``, its derivatives in the linear predictors (``n x K x
        m``) and in each ancillary parameter (a list of ``n x K``)."""
        eta = self.linear_predictor(theta, X)
        aux = self.unpack(theta)[2]
        if self.density is not None:
            return self.density.parts(
                eta, aux, y, self.extra if extra is None else extra, grad
            )
        yc = y[:, None]
        if self.family == "gaussian":
            lns = aux[0]
            s2 = np.exp(2.0 * lns)[None, :]
            r = yc - eta
            q2 = r * r / s2
            logf = -0.5 * _LOG_2PI - lns[None, :] - 0.5 * q2
            return logf, (r / s2)[:, :, None], [q2 - 1.0]
        if self.family == "logit":
            sp_ = _softplus(eta)
            return yc * eta - sp_, (yc - np.exp(eta - sp_))[:, :, None], []
        mu = np.exp(eta)
        lgy = self._lgy if y is self.y else special.gammaln(y + 1.0)
        return yc * eta - mu - lgy[:, None], (yc - mu)[:, :, None], []

    def joint(
        self,
        theta: np.ndarray,
        X: Optional[np.ndarray] = None,
        Z: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        extra: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
        """``(l_i, log prior, posterior, d log f / d eta, [d log f / d aux])``."""
        X = self.X if X is None else X
        y = self.y if y is None else y
        log_pi = self.class_log_prior(theta, Z)
        logf, u, v = self._log_density(theta, X, y, extra)
        a = log_pi + logf
        ll = _lse(a)
        post = np.exp(a - ll[:, None])
        return ll, log_pi, post, u, v

    def obs_loglik(self, theta: np.ndarray) -> np.ndarray:
        log_pi = self.class_log_prior(theta)
        return _lse(log_pi + self._log_density(theta, self.X, self.y, grad=False)[0])

    def loglik(self, theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            v = float(np.real(np.sum(self.w * self.obs_loglik(theta))))
        return v if np.isfinite(v) else -np.inf

    def scores(self, theta: np.ndarray) -> np.ndarray:
        """``n x size`` per-observation (unweighted) scores."""
        _, log_pi, post, u, v = self.joint(theta)
        cols = []
        if self.K > 1:
            d = post - np.exp(log_pi)
            for k in range(1, self.K):
                cols.append(d[:, [k]] * self.Z)
        for k in range(self.K):
            for j in range(self.m):
                cols.append((post[:, k] * u[:, k, j])[:, None] * self.X)
        for v_a in v:
            cols.append(post * v_a)
        return np.hstack(cols)

    def total_score(self, theta: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, self.w @ self.scores(theta))

    def hessian(self, theta: np.ndarray, h: float = 1e-30) -> np.ndarray:
        """Hessian of the weighted log-likelihood by the complex step of the
        analytic total score (no subtractive cancellation)."""
        theta = np.asarray(theta, dtype=float)
        H = np.empty((self.size, self.size))
        for j in range(self.size):
            tc = theta.astype(complex)
            tc[j] += 1j * h
            H[:, j] = np.imag(self.total_score(tc)) / h
        return 0.5 * (H + H.T)


# ---------------------------------------------------------------------------
# EM for start values
# ---------------------------------------------------------------------------


def _weighted_mlogit_step(
    Z: np.ndarray, R: np.ndarray, w: np.ndarray, G: np.ndarray, steps: int = 3
) -> np.ndarray:
    """A few Newton steps of the multinomial logit with fractional outcomes
    ``R`` (rows sum to one) and weights ``w``; class 1 is the base."""
    n, q = Z.shape
    K = R.shape[1]
    G = G.copy()
    for _ in range(steps):
        eta = Z @ G
        P = np.exp(eta - _lse(eta)[:, None])
        g = ((w[:, None] * (R - P))[:, 1:].T @ Z).ravel()
        m = (K - 1) * q
        H = np.zeros((m, m))
        for a in range(1, K):
            for b in range(a, K):
                c = w * P[:, a] * ((1.0 if a == b else 0.0) - P[:, b])
                blk = -((Z * c[:, None]).T @ Z)
                H[(a - 1) * q : a * q, (b - 1) * q : b * q] = blk
                H[(b - 1) * q : b * q, (a - 1) * q : a * q] = blk.T
        try:
            step = np.linalg.solve(-H + 1e-8 * np.eye(m), g)
        except np.linalg.LinAlgError:
            break
        big = float(np.max(np.abs(step)))
        if big > 5.0:
            step *= 5.0 / big
        G[:, 1:] += step.reshape(K - 1, q).T
        if big < 1e-10:
            break
    return G


def _class_newton(
    model: MixtureModel, Wk: np.ndarray, par: np.ndarray, steps: int
) -> np.ndarray:
    """Newton steps on one class's weighted log-likelihood in its own
    coefficients and ancillary parameters, for a family of
    :mod:`._fmm_families`. Steps that lower the likelihood are halved."""
    one = MixtureModel(
        model.y,
        model.X,
        np.ones((model.n, 1)),
        1,
        model.family,
        Wk,
        model.density,
        model.extra,
    )
    ll = one.loglik(par)
    for _ in range(steps):
        with np.errstate(all="ignore"):
            g = one.total_score(par)
            A = -one.hessian(par)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(A))):
            break
        d = _unit_diagonal_scale(A)
        ev, U = np.linalg.eigh(A * np.outer(d, d))
        lam = np.maximum(np.abs(ev), 1e-6 * max(1.0, float(np.abs(ev).max())))
        step = d * (U @ ((U.T @ (d * g)) / lam))
        big = float(np.max(np.abs(step))) if step.size else 0.0
        if big > 3.0:
            step *= 3.0 / big
        t = 1.0
        for _half in range(12):
            cand = par + t * step
            ll_c = one.loglik(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-12 * abs(ll):
                par, ll = cand, ll_c
                break
            t *= 0.5
        else:
            break
        if big < 1e-8:
            break
    return par


def pooled_start(model: MixtureModel) -> np.ndarray:
    """One-class estimate ``(b, aux)``: where every class starts."""
    assert model.density is not None
    if model.family == "joint":
        par = model.density.start(  # type: ignore[attr-defined]
            model.X, model.w, model.extra
        )
        return _class_newton(model, model.w, par, 50)
    par = np.concatenate(
        [np.zeros(model.pm), model.density.start_aux(model.y, model.extra)]
    )
    if model.density.name not in ("mlogit", "ologit", "oprobit", "probit", "cloglog"):
        target = (
            model.y
            if model.family == "tobit"
            else model.density.split_variable(model.y)
        )
        if getattr(model.density, "metric", "") == "ph":
            target = -target
        Xw = model.X.T * model.w
        par[: model.p] = _lstsq(Xw @ model.X, Xw @ target, rcond=None)[0]
    return _class_newton(model, model.w, par, 50)


def _m_step_outcome(
    model: MixtureModel, Wk: np.ndarray, b: np.ndarray
) -> Tuple[np.ndarray, Optional[float]]:
    """Weighted M-step of one class: WLS (Gaussian) or IRLS steps."""
    X, y = model.X, model.y
    if model.family == "gaussian":
        XtW = X.T * Wk
        b_new = np.linalg.solve(XtW @ X + 1e-12 * np.eye(model.p), XtW @ y)
        r = y - X @ b_new
        s2 = float(np.sum(Wk * r * r) / np.sum(Wk))
        return b_new, s2
    b = b.copy()
    for _ in range(3):
        eta = X @ b
        if model.family == "logit":
            mu = special.expit(eta)
            v = mu * (1.0 - mu)
        else:
            mu = np.exp(np.minimum(eta, 50.0))
            v = mu
        g = X.T @ (Wk * (y - mu))
        info = (X.T * (Wk * v)) @ X + 1e-8 * np.eye(model.p)
        step = np.linalg.solve(info, g)
        big = float(np.max(np.abs(step)))
        if big > 3.0:
            step *= 3.0 / big
        b = b + step
        if big < 1e-10:
            break
    return b, None


def em(
    model: MixtureModel,
    R: np.ndarray,
    max_iter: int,
    tol: float,
    start: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """EM (one or a few Newton steps in the non-Gaussian M-steps, i.e. a
    generalised EM) from the posterior matrix ``R``. ``start`` is the
    one-class estimate (:func:`pooled_start`), computed when omitted.
    Returns the point and the number of iterations."""
    K, w = model.K, model.w
    G = np.zeros((model.q, K))
    B = np.zeros((model.pm, K))
    lns = np.zeros((model.n_aux, K))
    if model.density is not None:
        pooled = pooled_start(model) if start is None else start
        B[:] = pooled[: model.pm, None]
        lns[:] = pooled[model.pm :, None]
    floor = 1e-10 * model.y_scale
    ll_old = -np.inf
    theta = None
    it = 0
    for it in range(1, max_iter + 1):
        Wr = w[:, None] * R
        nk = Wr.sum(axis=0)
        if np.any(nk <= 1e-8 * w.sum()):
            raise NumericalInstability(
                "fmm: a class lost all of its observations during EM.",
                recovery_hint="Use fewer classes or more starts.",
                diagnostics={"class_counts": nk.tolist()},
            )
        if model.q == 1:
            share = nk / nk.sum()
            G[0, :] = np.log(share) - np.log(share[0])
        else:
            G = _weighted_mlogit_step(model.Z, R, w, G)
        for k in range(K):
            if model.density is not None:
                par = np.concatenate([B[:, k], lns[:, k]])
                par = _class_newton(model, Wr[:, k], par, 6 if it == 1 else 2)
                B[:, k], lns[:, k] = par[: model.pm], par[model.pm :]
                continue
            B[:, k], s2 = _m_step_outcome(model, Wr[:, k], B[:, k])
            if s2 is not None:
                if not np.isfinite(s2) or s2 <= floor:
                    raise NumericalInstability(
                        f"fmm: the variance of class {k + 1} collapsed to zero "
                        "during EM.",
                        recovery_hint="Use fewer classes or more starts.",
                        diagnostics={"class": k + 1, "variance": s2},
                    )
                lns[0, k] = 0.5 * np.log(s2)
        theta = model.pack(G, B, lns if model.n_scale else None)
        with np.errstate(all="ignore"):
            ll_i, _, R, _, _ = model.joint(theta)
        ll = float(np.sum(w * ll_i))
        if not np.isfinite(ll):
            raise NumericalInstability(
                "fmm: the log-likelihood is not finite during EM.",
                recovery_hint="Check the outcome for the family, or use fewer classes.",
            )
        if abs(ll - ll_old) <= tol * (1.0 + abs(ll)):
            break
        ll_old = ll
    assert theta is not None
    return theta, it


# ---------------------------------------------------------------------------
# Newton-Raphson on the full likelihood
# ---------------------------------------------------------------------------


def _unit_diagonal_scale(A: np.ndarray) -> np.ndarray:
    """``d`` with ``diag(d) A diag(d)`` of unit diagonal; 1 where the
    diagonal of ``A`` is not positive (the matrix is then not positive
    definite and the caller's eigenvalue test says so)."""
    diag = np.diag(A)
    d = np.ones(diag.size)
    ok = np.isfinite(diag) & (diag > 0)
    d[ok] = 1.0 / np.sqrt(diag[ok])
    return d


def newton(
    model: MixtureModel, theta: np.ndarray, max_iter: int, tol: float
) -> Tuple[np.ndarray, float, np.ndarray, int, Dict[str, Any]]:
    """Maximise the weighted log-likelihood from ``theta``.

    Each step solves ``(-H) d = g``; where ``-H`` is not positive definite
    its eigenvalues are floored (a Levenberg-Marquardt-type modification),
    and the step is halved until the log-likelihood does not fall. The
    iteration stops after a step below ``tol * (1 + max|theta|)`` taken
    with a positive definite ``-H``. Returns ``(theta, ll, H, iterations,
    info)`` with ``info['nr']`` the scaled gradient ``g'(-H)^{-1}g`` (Stata's
    ``nrtolerance`` statistic) at the returned point.
    """
    theta = np.asarray(theta, dtype=float).copy()
    ll = model.loglik(theta)
    if not np.isfinite(ll):
        raise NumericalInstability("fmm: the start value has a non-finite likelihood.")
    floor = 1e-10 * model.y_scale
    it = 0
    for it in range(1, max_iter + 1):
        g = model.total_score(theta)
        H = model.hessian(theta)
        # Whether the information matrix is positive definite must not
        # depend on the units of the regressors. With an age-squared
        # column in the thousands next to a constant its eigenvalues
        # spread over more than twelve decades: a positive definite
        # matrix failed the relative test, and the floor below then
        # removed the directions the constant and age move in. The
        # iteration crept (200 steps without reaching Stata's nrtolerance)
        # where a plain Newton step converges in a handful. A matrix that
        # fails the test is therefore tested again scaled to a unit
        # diagonal; only one that fails both is treated as indefinite.
        A = -H
        evals, evecs = np.linalg.eigh(A)
        pd_ = bool(evals.min() > 1e-12 * max(1.0, float(np.abs(evals).max())))
        rescued = False
        if not pd_:
            d = _unit_diagonal_scale(A)
            As = A * np.outer(d, d)
            ev_s = np.linalg.eigvalsh(As)
            rescued = pd_ = bool(
                ev_s.min() > 1e-12 * max(1.0, float(np.abs(ev_s).max()))
            )
        if rescued:
            step = d * np.linalg.solve(As, d * g)
        elif pd_:
            step = np.linalg.solve(A, g)
        else:
            lam = np.maximum(np.abs(evals), 1e-6 * max(1.0, float(np.abs(evals).max())))
            step = evecs @ ((evecs.T @ g) / lam)
        big = float(np.max(np.abs(step)))
        if big > 10.0:
            step *= 10.0 / big
        t = 1.0
        for _ in range(50):
            cand = theta + t * step
            ll_c = model.loglik(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-13 * abs(ll):
                break
            t *= 0.5
        else:
            break
        theta, ll = cand, ll_c
        if model.has_variance:
            s2 = model.min_variance(theta)
            if np.any(s2 <= floor):
                k = int(np.argmin(s2))
                raise NumericalInstability(
                    f"fmm: the variance of class {k + 1} collapses to zero; "
                    "the likelihood is unbounded there.",
                    recovery_hint="Use fewer classes or more starts.",
                    diagnostics={"class": k + 1, "variance": float(s2[k])},
                )
        if pd_ and t * big < tol * (1.0 + float(np.max(np.abs(theta)))):
            break
    g = model.total_score(theta)
    H = model.hessian(theta)
    try:
        nr = float(g @ np.linalg.solve(-H, g))
    except np.linalg.LinAlgError:
        nr = float("inf")
    return theta, ll, H, it, {"nr": nr}


def initial_posterior(
    model: MixtureModel, rng: Optional[np.random.Generator]
) -> np.ndarray:
    """Start posterior from a quantile split into ``K`` groups, softened so
    that no class is empty.

    The split variable is the pooled residual (Gaussian), ``log(1 + y)``
    (Poisson) or ``y`` (logit). With ``rng`` it is a random mixture of
    that variable and a random direction in the standardised covariates,
    so different starts split the sample along different directions.
    """
    n, K = model.n, model.K
    if model.family == "gaussian":
        Xw = model.X.T * model.w
        b = _lstsq(Xw @ model.X, Xw @ model.y, rcond=None)[0]
        base = model.y - model.X @ b
    elif model.family == "poisson":
        base = np.log1p(model.y)
    elif model.family == "joint":
        S = model.density.split_matrix(model.extra)  # type: ignore[union-attr]
        a = np.ones(S.shape[1]) if rng is None else rng.normal(size=S.shape[1])
        base = S @ a
    elif model.density is not None:
        base = np.asarray(model.density.split_variable(model.y), dtype=float).copy()
    else:
        base = model.y.copy()
    sd = float(np.std(base))
    base = (base - base.mean()) / (sd if sd > 0 else 1.0)
    Xs = model.X.std(axis=0)
    live = Xs > 0
    Xstd = (model.X[:, live] - model.X[:, live].mean(axis=0)) / Xs[live]
    if rng is None:
        score = base + 1e-3 * Xstd.sum(axis=1) if Xstd.size else base
    else:
        a = rng.normal(size=Xstd.shape[1]) if Xstd.size else np.zeros(0)
        c = rng.uniform(0.0, 2.0)
        score = c * base + (Xstd @ a if Xstd.size else 0.0) + 0.1 * rng.normal(size=n)
    ranks = np.argsort(np.argsort(score, kind="stable"), kind="stable")
    lab = np.minimum((ranks * K) // n, K - 1)
    R = np.full((n, K), 0.25 / K)
    R[np.arange(n), lab] += 0.75
    return R


def bfgs(
    model: MixtureModel, theta: np.ndarray, max_iter: int
) -> Tuple[np.ndarray, float]:
    """Quasi-Newton ascent with the analytic score (cheap per start)."""
    from scipy.optimize import minimize

    scale = max(1.0, float(model.w.sum()))

    def f(t: np.ndarray) -> float:
        v = model.loglik(t)
        return -v / scale if np.isfinite(v) else np.inf

    def g(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            out = -model.total_score(t) / scale
        return np.where(np.isfinite(out), out, 0.0)

    with np.errstate(all="ignore"):
        res = minimize(
            f, theta, jac=g, method="BFGS", options={"maxiter": max_iter, "gtol": 1e-9}
        )
    x = np.asarray(res.x, dtype=float)

    # BFGS starts from the identity as its inverse Hessian. With regressors
    # on very different scales (a constant next to an age squared) its
    # first line searches fail and it returns the EM point with a large
    # gradient: every start then reports a log-likelihood short of its own
    # maximum, and "only one start reached the best value" is a false
    # alarm. When the score is not small in its own units, search again
    # from there in parameters scaled by the outer product of the scores.
    with np.errstate(all="ignore"):
        d = _score_scale(model, x)
        left = float(np.max(np.abs(model.total_score(x)) * d)) if d is not None else 0.0
    if d is None or not np.isfinite(left) or left <= 1e-5:
        return x, model.loglik(x)

    def f_scaled(u: np.ndarray) -> float:
        return f(x + d * u)

    def g_scaled(u: np.ndarray) -> np.ndarray:
        out: np.ndarray = d * g(x + d * u)
        return out

    with np.errstate(all="ignore"):
        res = minimize(
            f_scaled,
            np.zeros(x.size),
            jac=g_scaled,
            method="BFGS",
            options={"maxiter": max_iter, "gtol": 1e-9},
        )
    x2 = x + d * np.asarray(res.x, dtype=float)
    ll, ll2 = model.loglik(x), model.loglik(x2)
    if np.isfinite(ll2) and ll2 >= ll:
        return x2, ll2
    return x, ll


def _score_scale(model: MixtureModel, theta: np.ndarray) -> Optional[np.ndarray]:
    """``1 / sqrt(sum_i w_i s_ij^2)``: the scale of each parameter implied by
    the outer product of the scores, or ``None`` where it is not defined."""
    S = model.scores(theta)
    info = np.einsum("i,ij,ij->j", model.w, S, S)
    if not np.all(np.isfinite(info)) or not np.all(info > 0):
        return None
    out: np.ndarray = 1.0 / np.sqrt(info)
    return out


def require_converged(nr: float, function: str = "fmm") -> None:
    if not np.isfinite(nr) or nr > 1e-5:
        raise ConvergenceFailure(
            f"{function}: Newton-Raphson stopped with g'(-H)^-1 g = {nr:.3g} "
            "(Stata's nrtolerance criterion is 1e-5).",
            recovery_hint="Raise max_iter, use more starts, or fewer classes.",
            diagnostics={"nr": nr},
        )
