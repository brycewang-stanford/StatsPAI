"""
Marginal-likelihood estimators that work from the draws of any model with
a ``log_kernel``: bridge sampling, Chib and Jeliazkov's estimator for
Metropolis output, and Chib's estimator with a reduced run for the
Student-t and tobit regressions.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy import linalg, special

from ..exceptions import ConvergenceFailure, DataInsufficient, MethodIncompatibility
from ._core import log_invgamma, rinvgamma, rtruncnorm
from .diagnostics import _spectrum0_ar

_LOG_2PI = float(np.log(2.0 * np.pi))
#: seed of the auxiliary draws: the estimate is a function of the fit
_SEED = 20261214


def _moments(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if u.shape[0] < 10 * u.shape[1]:
        raise DataInsufficient(
            f"A marginal likelihood needs many more draws ({u.shape[0]}) than "
            f"parameters ({u.shape[1]}).",
            recovery_hint="Raise draws=.",
        )
    cov = np.atleast_2d(np.cov(u, rowvar=False))
    try:
        return u.mean(axis=0), linalg.cholesky(cov, lower=True)
    except linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "The posterior draws have a singular covariance matrix; the marginal "
            "likelihood cannot be estimated from them.",
            recovery_hint="Raise draws=, or look for collinear regressors.",
        ) from exc


def region_share(mdl: Any, center: np.ndarray, chol: np.ndarray, radius2: float) -> Any:
    """Probability that the truncated normal weighting density of the
    Gelfand-Dey estimator falls where the posterior kernel is positive."""
    prior = getattr(mdl, "coef_prior", None) or getattr(mdl, "prior", None)
    if prior is None or getattr(prior, "con", None) is None:
        return 1.0
    rng = np.random.default_rng(_SEED)
    d = center.size
    z = rng.standard_normal((200_000, d))
    z = z[(z * z).sum(axis=1) <= radius2]
    u = center + z @ chol.T
    at = int(getattr(mdl, "_prior_at", 0))
    return float(np.mean(prior.con.holds(u[:, at : at + prior.k])))


def bridge(mdl: Any, draws: np.ndarray) -> Dict[str, Any]:
    """Bridge sampling (Gronau et al. 2017) with the optimal bridge
    function and a normal proposal fitted to half of the draws.

    Works on the model's unconstrained scale. The relative error is the
    approximate mean squared error of Fruehwirth-Schnatter (2004).
    """
    u = np.atleast_2d(mdl.to_u(draws))
    fit, use = u[::2], u[1::2]
    center, chol = _moments(fit)
    n1 = use.shape[0]
    n2 = n1
    d = center.size
    rng = np.random.default_rng(_SEED)
    prop = center + rng.standard_normal((n2, d)) @ chol.T

    def log_q(v: np.ndarray) -> np.ndarray:
        z = linalg.solve_triangular(chol, (v - center).T, lower=True).T
        return np.asarray(
            -0.5 * d * _LOG_2PI
            - np.log(np.diag(chol)).sum()
            - 0.5 * (z * z).sum(axis=1)
        )

    l1 = np.array([mdl.log_kernel(v) for v in use]) - log_q(use)
    l2 = np.array([mdl.log_kernel(v) for v in prop]) - log_q(prop)
    ess = n1 * np.var(l1) / max(_spectrum0_ar(l1), 1e-300) if np.var(l1) > 0 else n1
    neff = float(np.clip(ess, 1.0, n1))
    s1, s2 = neff / (neff + n2), n2 / (neff + n2)
    shift = float(np.median(l1))
    a, b = l1 - shift, l2 - shift
    log_r = 0.0
    for _ in range(1000):
        num = special.logsumexp(b - np.logaddexp(np.log(s1) + b, np.log(s2) + log_r))
        den = special.logsumexp(-np.logaddexp(np.log(s1) + a, np.log(s2) + log_r))
        new = float(num - np.log(n2) - den + np.log(n1))
        if not np.isfinite(new):
            raise ConvergenceFailure(
                "bridge sampling did not converge.",
                recovery_hint="Raise draws= or use method='gelfand-dey'.",
            )
        if abs(new - log_r) < 1e-10:
            log_r = new
            break
        log_r = new
    else:
        raise ConvergenceFailure(
            "bridge sampling did not converge.",
            recovery_hint="Raise draws= or use method='gelfand-dey'.",
        )
    # relative mean squared error of the ratio
    f2 = np.exp(b - log_r - np.logaddexp(np.log(s1) + b - log_r, np.log(s2)))
    f1 = np.exp(-np.logaddexp(np.log(s1) + a - log_r, np.log(s2)))
    rho = max(float(_spectrum0_ar(f1) / np.var(f1)), 1.0) if np.var(f1) > 0 else 1.0
    re2 = np.var(f2) / f2.mean() ** 2 / n2 + rho * np.var(f1) / f1.mean() ** 2 / n1
    return {
        "log_marginal_likelihood": float(log_r + shift),
        "method": "bridge",
        "mcse": float(np.sqrt(re2)),
    }


def chib_jeliazkov(mdl: Any, draws: np.ndarray) -> Dict[str, Any]:
    """Chib and Jeliazkov (2001) posterior ordinate, one block.

    The identity holds for any Metropolis kernel with the posterior as its
    target; the kernel used is the independence proposal, a Student-t with
    five degrees of freedom fitted to the draws.
    """
    u = np.atleast_2d(mdl.to_u(draws))
    center, chol = _moments(u)
    d, nu = center.size, 5.0

    def log_q(v: np.ndarray) -> np.ndarray:
        z = linalg.solve_triangular(chol, (v - center).T, lower=True).T
        return np.asarray(
            special.gammaln(0.5 * (nu + d))
            - special.gammaln(0.5 * nu)
            - 0.5 * d * np.log(nu * np.pi)
            - np.log(np.diag(chol)).sum()
            - 0.5 * (nu + d) * np.log1p((z * z).sum(axis=1) / nu)
        )

    star = center
    k_star = mdl.log_kernel(star)
    if not np.isfinite(k_star):  # outside a constraint region
        kern = np.array([mdl.log_kernel(v) for v in u[:: max(len(u) // 500, 1)]])
        star = u[:: max(len(u) // 500, 1)][int(np.argmax(kern))]
        k_star = float(kern.max())
    w_star = k_star - float(log_q(star[None, :])[0])
    w_post = np.array([mdl.log_kernel(v) for v in u]) - log_q(u)
    rng = np.random.default_rng(_SEED)
    m = u.shape[0]
    z = rng.standard_normal((m, d)) / np.sqrt(rng.chisquare(nu, m) / nu)[:, None]
    prop = center + z @ chol.T
    w_prop = np.array([mdl.log_kernel(v) for v in prop]) - log_q(prop)
    a1 = np.exp(np.minimum(w_star - w_post, 0.0))  # alpha(theta, theta*)
    a2 = np.exp(np.minimum(w_prop - w_star, 0.0))  # alpha(theta*, theta)
    log_ord = float(
        np.log(a1.mean()) + log_q(star[None, :])[0] - np.log(max(a2.mean(), 1e-300))
    )
    var = _spectrum0_ar(a1) / m / a1.mean() ** 2 + np.var(a2) / m / a2.mean() ** 2
    return {
        "log_marginal_likelihood": float(k_star - log_ord),
        "method": "chib-jeliazkov",
        "mcse": float(np.sqrt(var)),
        "log_posterior_ordinate": log_ord,
    }


def chib_reduced(mdl: Any, draws: np.ndarray) -> Dict[str, Any]:
    """Chib (1995) for the Student-t and tobit regressions: the latent data
    are redrawn given each posterior draw, and the ordinate of ``sigma2``
    comes from a reduced run with the coefficients fixed."""
    rng = np.random.default_rng(_SEED)
    k, X, y = mdl.k, mdl.X, mdl.y
    student = mdl.name == "t"
    an = mdl.a0 + mdl.n
    beta_s = draws[:, :k].mean(axis=0)

    def latent(beta: np.ndarray, s2: float) -> Tuple[np.ndarray, Any]:
        mu = X @ beta
        if student:
            e = y - mu
            return y, rng.gamma(0.5 * (mdl.df + 1.0), 2.0 / (mdl.df + e * e / s2))
        z = y.copy()
        s = np.sqrt(s2)
        if mdl.left.any():
            z[mdl.left] = rtruncnorm(rng, mu[mdl.left], s, -np.inf, mdl.lower)
        if mdl.right.any():
            z[mdl.right] = rtruncnorm(rng, mu[mdl.right], s, mdl.upper, np.inf)
        return z, 1.0

    logs = np.empty(draws.shape[0])
    for g, row in enumerate(draws):
        s2 = float(row[-1])
        z, lam = latent(row[:k], s2)
        Xw = X * lam[:, None] if student else X
        prec = mdl.B0inv + Xw.T @ X / s2
        chol = linalg.cholesky(prec, lower=True, check_finite=False)
        mean = linalg.cho_solve((chol, True), mdl.B0inv_b0 + Xw.T @ z / s2)
        dev = chol.T @ (beta_s - mean)
        logs[g] = -0.5 * k * _LOG_2PI + np.log(np.diag(chol)).sum() - 0.5 * dev @ dev
    log_beta = float(special.logsumexp(logs) - np.log(logs.size))
    s2 = float(draws[:, -1].mean())
    n_run = max(draws.shape[0], 2000)
    rates = np.empty(n_run)
    for g in range(-200, n_run):
        z, lam = latent(beta_s, s2)
        e = z - X @ beta_s
        rate = 0.5 * (mdl.d0 + float((lam * e * e).sum()))
        s2 = rinvgamma(rng, 0.5 * an, rate)
        if g >= 0:
            rates[g] = rate
    s2_s = float(np.mean(rates) / (0.5 * an + 1.0))
    ords = np.array([log_invgamma(s2_s, 0.5 * an, r) for r in rates])
    log_s2 = float(special.logsumexp(ords) - np.log(n_run))
    theta = np.append(beta_s, s2_s)
    lml = mdl.log_lik(theta) + mdl.log_prior(theta) - log_beta - log_s2
    w1, w2 = np.exp(logs - logs.max()), np.exp(ords - ords.max())
    var = _spectrum0_ar(w1) / w1.size / w1.mean() ** 2
    var += _spectrum0_ar(w2) / w2.size / w2.mean() ** 2
    return {
        "log_marginal_likelihood": float(lml),
        "method": "chib",
        "mcse": float(np.sqrt(var)),
        "log_posterior_ordinate": log_beta + log_s2,
    }
