"""
Fast inference for the single-index models (logit, probit, Poisson):
Gaussian variational Bayes and subsampling MCMC.

Variational Bayes: the normal density ``q = N(m, S)`` that minimises the
Kullback-Leibler divergence to the posterior. The expectations of the
log-likelihood are one-dimensional (the index of a row is normal under
``q``), so the evidence lower bound is computed by quadrature without a
further bound (Opper and Archambeau 2009).

Subsampling MCMC: each iteration evaluates the likelihood on ``m`` rows.
The estimator of the log-likelihood subtracts a second-order expansion of
every row's contribution around the mode, whose sum over all rows is known,
so only the small remainders are sampled (Quiroz, Kohn, Villani and Tran
2019).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, special

from ..exceptions import ConvergenceFailure, MethodIncompatibility
from . import _models as M
from ._models_ext import LogitExt, PoissonExt, _SurrogateMode, _VectorPrior

#: models with a single linear index and a known pointwise likelihood
INDEX_MODELS = ("logit", "probit", "poisson")


class ProbitExt(_VectorPrior, M.ProbitModel):
    """Probit under a ``CoefPrior``, for the samplers of this module."""

    has_chib = False

    def to_u(self, draws: np.ndarray) -> np.ndarray:
        return np.asarray(draws, dtype=float)


# --------------------------------------------------------------------------
# derivatives of the pointwise log-likelihood in the index
# --------------------------------------------------------------------------


def index_derivatives(
    name: str, y: Any, eta: np.ndarray, trials: Any = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-likelihood, first and second derivative in the index, up to
    terms free of the index."""
    if name == "logit":
        m = 1.0 if trials is None else trials
        p = special.expit(eta)
        return y * eta - m * np.logaddexp(0.0, eta), y - m * p, -m * p * (1.0 - p)
    if name == "poisson":
        with np.errstate(over="ignore"):
            mu = np.exp(eta)
        return y * eta - mu, y - mu, -mu
    q = np.where(np.asarray(y) > 0.5, 1.0, -1.0)
    z = q * eta
    ll = special.log_ndtr(z)
    ratio = np.exp(-0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - ll)
    return ll, q * ratio, -ratio * (z + ratio)


def _expectations(
    name: str, y: np.ndarray, mean: np.ndarray, var: np.ndarray, trials: Any
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Expected log-likelihood and expected derivatives under a normal
    index; closed form for the Poisson, 61-point Gauss-Hermite otherwise."""
    if name == "poisson":
        mu = np.exp(mean + 0.5 * var)
        return float(y @ mean - mu.sum()), y - mu, -mu
    x, w = np.polynomial.hermite_e.hermegauss(61)
    w = w / w.sum()
    eta = mean[:, None] + np.sqrt(var)[:, None] * x
    t = None if trials is None else np.asarray(trials)[:, None]
    ll, d1, d2 = index_derivatives(name, y[:, None], eta, t)
    return float((ll @ w).sum()), d1 @ w, d2 @ w


def gaussian_vb(mdl: Any, max_iter: int = 500, tol: float = 1e-10) -> Dict[str, Any]:
    """Maximise the evidence lower bound over ``N(m, S)``.

    At the optimum ``S^{-1} = P0 + X' diag(-E[l'']) X`` and
    ``X' E[l'] = P0 (m - b0)``; the iteration is a natural-gradient step
    with halving, so the bound increases monotonically.
    """
    name, X, y, k = mdl.name, mdl.X, mdl.y, mdl.k
    trials = getattr(mdl, "trials", None)
    off = mdl.offset
    P0, b0 = mdl.B0inv, mdl.b0
    logdet_p = np.linalg.slogdet(P0)[1]
    const = -float(getattr(mdl, "_lgam", 0.0)) + float(getattr(mdl, "_lchoose", 0.0))

    def bound(m: np.ndarray, S: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        var = np.einsum("ij,jk,ik->i", X, S, X)
        ell, d1, d2 = _expectations(name, y, X @ m + off, var, trials)
        sign, ld = np.linalg.slogdet(S)
        dev = m - b0
        val = (
            ell
            + const
            + 0.5 * (logdet_p + ld + k)
            - 0.5 * float(dev @ P0 @ dev)
            - 0.5 * float(np.trace(P0 @ S))
        )
        return (val if sign > 0 else -np.inf), d1, d2

    m, S = (np.array(v, dtype=float) for v in mdl.mode())
    cur, d1, d2 = bound(m, S)
    for it in range(1, max_iter + 1):
        prec_new = P0 - (X * d2[:, None]).T @ X
        grad = X.T @ d1 - P0 @ (m - b0)
        prec_old = linalg.inv(S)
        step = 1.0
        for _ in range(40):
            prec = (1.0 - step) * prec_old + step * 0.5 * (prec_new + prec_new.T)
            S_c = linalg.inv(prec)
            S_c = 0.5 * (S_c + S_c.T)
            m_c = m + step * (S_c @ grad)
            new, n1, n2 = bound(m_c, S_c)
            if np.isfinite(new) and new >= cur - 1e-12 * (1.0 + abs(cur)):
                break
            step *= 0.5
        else:
            raise ConvergenceFailure(
                "sp.bayes_regress: the variational bound cannot be increased further "
                "from a point that is not its maximum.",
                recovery_hint="Rescale the regressors, or use inference='mcmc'.",
            )
        moved = float(np.max(np.abs(m_c - m) / np.sqrt(np.diag(S_c))))
        m, S, cur, d1, d2 = m_c, S_c, new, n1, n2
        if moved < tol:
            return {"mean": m, "cov": S, "elbo": cur, "iterations": it}
    raise ConvergenceFailure(
        f"sp.bayes_regress: variational Bayes did not converge in {max_iter} steps.",
        recovery_hint="Rescale the regressors, or use inference='mcmc'.",
    )


# --------------------------------------------------------------------------
# Subsampling MCMC
# --------------------------------------------------------------------------


class _Subsample(_SurrogateMode):
    """Pseudo-marginal Metropolis on a subsample of ``m`` rows.

    The subsample is split into ``blocks`` groups and one group is redrawn
    per iteration, so that the estimation errors of consecutive
    likelihood estimates are highly correlated. The bias correction
    ``-var / 2`` leaves a slightly perturbed posterior as the target
    (Quiroz et al. 2019); the perturbation vanishes with the variance of
    the estimator, which the fit reports.
    """

    subsample = 100
    blocks = 20
    sampler = "Subsampling MCMC (difference estimator, block pseudo-marginal)"

    def sample(
        self,
        rng: np.random.Generator,
        n_iter: int,
        jitter: bool,
        start: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        self._in_sampler = True
        try:
            mode, cov = self.mode()
        finally:
            self._in_sampler = False
        X, y, n = self.X, self.y, self.n  # type: ignore[attr-defined]
        name = self.name  # type: ignore[attr-defined]
        trials = getattr(self, "trials", None)
        off = np.broadcast_to(self.offset, (n,))  # type: ignore[attr-defined]
        k, m = mode.size, int(self.subsample)
        l0, g0, h0 = index_derivatives(name, y, X @ mode + off, trials)
        eta0 = X @ mode
        sum0, grad = float(l0.sum()), X.T @ g0
        hess = (X * h0[:, None]).T @ X
        groups = np.array_split(np.arange(m), min(self.blocks, m))

        def remainders(theta: np.ndarray, rows: np.ndarray) -> np.ndarray:
            Xr = X[rows]
            idx = Xr @ theta
            t = None if trials is None else trials[rows]
            ll = index_derivatives(name, y[rows], idx + off[rows], t)[0]
            d = idx - eta0[rows]
            return np.asarray(ll - l0[rows] - g0[rows] * d - 0.5 * h0[rows] * d * d)

        def estimate(theta: np.ndarray, rows: np.ndarray) -> Tuple[float, float]:
            d = remainders(theta, rows)
            dev = theta - mode
            val = sum0 + float(grad @ dev) + 0.5 * float(dev @ hess @ dev)
            var = float(n) ** 2 * float(np.var(d, ddof=1)) / m
            return val + n * float(d.mean()) - 0.5 * var, var

        rows = rng.integers(0, n, m)
        cur = mode.copy()
        if start is not None:
            cur = np.array(start[:k], dtype=float)
            if start.size == k + m:
                rows = np.asarray(start[k:], dtype=int)
        elif jitter:
            cur = rng.multivariate_normal(mode, 4.0 * cov, method="svd")
        con = self.coef_prior.con
        if con is not None and not bool(con.holds(cur)):
            cur = con.interior(cur)
        first = cur.copy()
        prior = self.coef_prior.log_density
        chol = linalg.cholesky(0.5 * (cov + cov.T), lower=True)
        tune = getattr(self, "tune", None)
        scale = 2.38 / np.sqrt(k) if tune is None else float(tune)
        ll, var = estimate(cur, rows)
        lp = prior(cur)
        out = np.empty((n_iter, k))
        hits, tried, total_var = [0, 0], [0, 0], 0.0

        def log_q(v: np.ndarray) -> float:
            z = linalg.solve_triangular(chol, v - mode, lower=True, check_finite=False)
            return float(-0.5 * (5.0 + k) * np.log1p(z @ z / (5.0 * 1.15**2)))

        for it in range(n_iter):
            ind = int(rng.random() < 0.8)
            tried[ind] += 1
            z = rng.standard_normal(k)
            if ind:
                cand = mode + 1.15 * (chol @ z) / np.sqrt(rng.chisquare(5.0) / 5.0)
                extra = log_q(cur) - log_q(cand)
            else:
                cand, extra = cur + scale * (chol @ z), 0.0
            g = groups[int(rng.integers(len(groups)))]
            new_rows = rows.copy()
            new_rows[g] = rng.integers(0, n, g.size)
            lp_c = prior(cand)
            if np.isfinite(lp_c):
                ll_c, var_c = estimate(cand, new_rows)
                if np.log(rng.random()) < ll_c + lp_c - ll - lp + extra:
                    cur, rows, ll, lp, var = cand, new_rows, ll_c, lp_c, var_c
                    hits[ind] += 1
            out[it] = cur
            total_var += var
        return {
            "draws": out,
            "accept": hits[0] / max(tried[0], 1),
            "extras": {
                "tune": scale,
                "independence_accept": hits[1] / max(tried[1], 1),
                "loglik_variance": total_var / n_iter,
            },
            "start": first,
            "state": np.concatenate([cur, rows.astype(float)]),
        }


class LogitSub(_Subsample, LogitExt):
    """Logit by subsampling MCMC."""


class ProbitSub(_Subsample, ProbitExt):
    """Probit by subsampling MCMC."""


class PoissonSub(_Subsample, PoissonExt):
    """Poisson by subsampling MCMC."""


SUBSAMPLE_MODELS: Dict[str, Callable[..., Any]] = {
    "logit": LogitSub,
    "probit": ProbitSub,
    "poisson": PoissonSub,
}


def check_subsample(m: Any, n: int) -> int:
    """The subsample size, at least 10 and below the number of rows."""
    if m is None:
        m = int(min(max(100, round(n**0.5 * 5)), max(n // 2, 10)))
    if not isinstance(m, (int, np.integer)) or not 10 <= m < n:
        raise MethodIncompatibility(
            "sp.bayes_regress: subsample must be a whole number of rows between 10 "
            f"and the sample size ({n}); got {m!r}.",
            recovery_hint="A few hundred rows usually suffice; or use "
            "inference='mcmc'.",
        )
    return int(m)


def vb_fit(
    mdl: Any, draws: int, rng: np.random.Generator, level: float
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Draws, coefficient table and model record of the Gaussian variational
    approximation; the table holds its exact moments and quantiles."""
    fit = gaussian_vb(mdl)
    m, S = fit["mean"], fit["cov"]
    sd = np.sqrt(np.diag(S))
    z = float(special.ndtri(0.5 + 0.5 * level))
    table = pd.DataFrame(
        {
            "mean": m,
            "sd": sd,
            "mcse": 0.0,
            "ess": float(draws),
            "lower": m - z * sd,
            "median": m,
            "upper": m + z * sd,
            "prob_positive": special.ndtr(m / sd),
        },
        index=mdl.names,
    )
    arr = m + rng.standard_normal((draws, m.size)) @ linalg.cholesky(S, lower=True).T
    info = {
        "inference": "vb",
        "elbo": float(fit["elbo"]),
        "iterations": int(fit["iterations"]),
        "q_mean": m,
        "q_cov": S,
    }
    return pd.DataFrame(arr, columns=mdl.names), table, info
