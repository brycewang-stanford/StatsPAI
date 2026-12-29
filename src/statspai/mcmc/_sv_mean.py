"""Stochastic volatility in mean: ``sp.stochvol(in_mean=True)``.

    y_t = x_t' beta + alpha exp(h_t) + exp(h_t / 2) eps_t
    h_t = mu + phi (h_{t-1} - mu) + sigma eta_t

The variance enters the mean, so ``log y_t^2`` is no longer ``h_t`` plus a
log chi-square error and the normal-mixture sampler of
:mod:`statspai.mcmc.sv` does not apply. The path is drawn in random blocks
from a Gaussian built at the mode of each block, with a Metropolis step that
makes the draw exact (:mod:`statspai.timeseries._bayes_kernels`).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..exceptions import MethodIncompatibility
from ._assemble import assemble
from ._core import rtruncnorm, spawn_rngs
from .regress import BayesRegressResult

#: dates per block of the volatility move
BLOCK = 25


def draw_ar_parameters(
    rng: np.random.Generator,
    h: np.ndarray,
    theta: Sequence[float],
    prior: Tuple[float, float, float, float, float],
) -> Tuple[float, float, float]:
    """``(mu, phi, sigma^2)`` of a stationary AR(1) path ``h``, one at a time.

    Priors: ``mu ~ N(b, B)``, ``(phi + 1) / 2 ~ Beta(a0, b0)`` and
    ``+-sigma ~ N(0, B_sig)``.
    """
    b_mu, B_mu, a0, b0, B_sig = prior
    mu, phi, sig2 = theta
    n = h.size
    prec = 1.0 / B_mu + ((1.0 - phi * phi) + (n - 1) * (1.0 - phi) ** 2) / sig2
    num = (
        b_mu / B_mu
        + ((1.0 - phi * phi) * h[0] + (1.0 - phi) * (h[1:] - phi * h[:-1]).sum()) / sig2
    )
    mu = num / prec + rng.standard_normal() / np.sqrt(prec)
    x = h[:-1] - mu
    sxx = float(x @ x)
    centre = np.array([float(x @ (h[1:] - mu)) / sxx])
    cand = float(rtruncnorm(rng, centre, np.sqrt(sig2 / sxx), -1.0, 1.0)[0])

    def g(ph: float) -> float:
        return float(
            (a0 - 1.0) * np.log1p(ph)
            + (b0 - 1.0) * np.log1p(-ph)
            + 0.5 * np.log1p(-ph * ph)
            - (1.0 - ph * ph) * (h[0] - mu) ** 2 / (2.0 * sig2)
        )

    if np.log(rng.random()) < g(cand) - g(phi):
        phi = cand
    e = h[1:] - mu - phi * (h[:-1] - mu)
    ss = (1.0 - phi * phi) * (h[0] - mu) ** 2 + float(e @ e)
    cand = (ss / 2.0) / rng.gamma((n - 1) / 2.0)
    if np.log(rng.random()) < -(cand - sig2) / (2.0 * B_sig):
        sig2 = cand
    return float(mu), float(phi), float(sig2)


def in_mean_sweep(
    rng: np.random.Generator,
    y: np.ndarray,
    X: np.ndarray,
    h: np.ndarray,
    theta: np.ndarray,
    prior: Tuple[float, float, float, float, float],
    gamma_prior: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One sweep: mean coefficients, path, AR parameters, level and scale.

    ``gamma_prior`` holds the prior means and variances of ``beta`` and then
    ``alpha``. Returns the path, ``(mu, phi, sigma^2)`` and the mean
    coefficients, ``alpha`` last.
    """
    from ..timeseries._bayes_kernels import kernels

    K = kernels()
    g0, G0 = gamma_prior
    Z = np.column_stack([X, np.exp(h)])
    W = Z * np.exp(-h)[:, None]
    prec = W.T @ Z + np.diag(1.0 / G0)
    chol = np.linalg.cholesky(prec)
    half = np.linalg.solve(chol, W.T @ y + g0 / G0) + rng.standard_normal(g0.size)
    gam = np.linalg.solve(chol.T, half)
    alpha = float(gam[-1])
    r2 = np.ascontiguousarray((y - X @ gam[:-1]) ** 2)
    mu, phi, sig2 = (float(v) for v in theta)
    h = h.copy()
    K["logvol_blocks"](
        rng,
        r2,
        alpha * alpha,
        h,
        mu * (1.0 - phi),
        phi,
        sig2,
        mu,
        sig2 / (1.0 - phi * phi),
        BLOCK,
    )
    mu, phi, sig2 = draw_ar_parameters(rng, h, (mu, phi, sig2), prior)
    sig = np.sqrt(sig2)
    z = (h - mu) / sig
    start = float(np.log(r2.mean() + 1e-300))
    mu, sig, _ = K["logvol_scale"](
        rng,
        r2,
        alpha * alpha,
        z,
        prior[0],
        prior[1],
        prior[4],
        mu,
        sig,
        0.0,
        0.0,
        start,
    )
    return mu + sig * z, np.array([mu, phi, sig * sig]), gam


def stochvol_in_mean(
    y: np.ndarray,
    X: Optional[np.ndarray],
    xnames: Sequence[str],
    index: Any,
    prior: Tuple[float, float, float, float, float],
    beta_prior: Tuple[float, float],
    in_mean_prior: Tuple[float, float],
    ctl: Any,
    *,
    draws: int,
    burnin: int,
    thin: int,
    chains: int,
    seed: Any,
    level: float,
) -> BayesRegressResult:
    """The result of ``sp.stochvol(in_mean=True)``."""
    n = y.size
    if X is None:
        X = np.empty((n, 0))
    k = X.shape[1]
    (bb, BB), (ab, AB) = (tuple(map(float, p)) for p in (beta_prior, in_mean_prior))
    if not BB > 0 or not AB > 0:
        raise MethodIncompatibility(
            "sp.stochvol: the variances in beta_prior and in_mean_prior must be "
            "positive.",
            recovery_hint="Pass (mean, variance) with variance > 0.",
        )
    gamma_prior = (np.r_[np.full(k, bb), ab], np.r_[np.full(k, BB), AB])
    names: List[str] = ["mu", "phi", "sigma", *xnames, "in_mean"]
    beta0 = _lstsq(X, y, rcond=None)[0] if k else np.empty(0)
    var0 = float(np.mean((y - X @ beta0) ** 2))
    ctl.setup(
        {"y": y, "X": X, "prior": prior, "gamma_prior": gamma_prior, "in_mean": True},
        chains=chains,
        thin=thin,
        burnin=burnin,
        draws=draws,
        seed=seed,
        default_burnin=2000,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
        init_names=["mu", "phi", "sigma"],
        drawn_first=[*xnames, "in_mean"],
        support=lambda row: bool(abs(row[1]) < 1 and row[2] > 0),
        support_text="phi must lie in (-1, 1) and sigma be positive",
        to_state=lambda row: (
            np.full(n, row[0]),
            np.array([row[0], row[1], row[2] ** 2]),
        ),
    )
    pieces, store = [], []

    def row_of(th: np.ndarray, gam: np.ndarray) -> np.ndarray:
        return np.concatenate([[th[0], th[1], np.sqrt(th[2])], gam])

    for ch in range(ctl.chains):
        ctl.begin(ch)
        rng = ctl.rngs[ch]
        if ctl.starts[ch] is not None:
            h, theta = (np.array(a, dtype=float) for a in ctl.starts[ch])
        else:
            theta = np.array([np.log(var0), 0.9, 0.05])
            if ctl.chains > 1:
                theta[0] += rng.normal()
                theta[1] = rng.uniform(0.5, 0.97)
            h = np.full(n, theta[0])
        first = row_of(theta, np.full(k + 1, np.nan))
        out = np.empty((draws, len(names)))
        burn = np.empty((ctl.burnin if ctl.keep_burnin else 0, len(names)))
        hs = np.empty((draws, n), dtype=np.float32)
        kept = 0
        for it in range(ctl.n_iter):
            h, theta, gam = in_mean_sweep(rng, y, X, h, theta, prior, gamma_prior)
            if it >= ctl.burnin and (it - ctl.burnin) % ctl.thin == 0:
                out[kept], hs[kept] = row_of(theta, gam), h
                kept += 1
            elif it < len(burn):
                burn[it] = row_of(theta, gam)
        pieces.append(out)
        store.append(hs)
        ctl.end(ch, (h.copy(), theta.copy()), start=first, burn=burn)
    prev = ctl.prev
    paths = ctl.stack(
        store,
        None if prev is None else prev._extras["log_vol"],
        None if prev is None else prev.chain,
    )
    sd = np.exp(0.5 * paths)
    lo = (1.0 - level) / 2.0
    vol = pd.DataFrame(
        {
            "mean": sd.mean(axis=0),
            "lower": np.quantile(sd, lo, axis=0),
            "upper": np.quantile(sd, 1.0 - lo, axis=0),
        },
        index=index,
    )
    b_mu, B_mu, a0, b0, B_sig = prior
    stated = {
        "mu": f"N({b_mu:g}, {B_mu:g})",
        "phi": f"(phi + 1) / 2 ~ Beta({a0:g}, {b0:g})",
        "sigma2": f"Gamma(0.5, rate {1 / (2 * B_sig):g})",
        "in_mean": f"N({ab:g}, {AB:g})",
    }
    if k:
        stated["beta"] = f"N({bb:g}, {BB:g}) each"
    return assemble(  # type: ignore[no-any-return]
        BayesRegressResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info={
            "volatility": vol,
            "offset": 0.0,
            "demean": False,
            "covariates": list(xnames),
            "in_mean": True,
        },
        stacklevel=4,
        model="stochvol",
        formula="y_t = x_t' beta + in_mean * exp(h_t) + exp(h_t / 2) eps_t",
        n_obs=n,
        sampler=(
            "Gibbs with interweaving; volatility path by block Metropolis "
            "(exact likelihood)"
        ),
        acceptance_rate=None,
        prior=stated,
        _model=None,
        _extras={"log_vol": paths},
    )


__all__ = ["stochvol_in_mean", "in_mean_sweep", "draw_ar_parameters"]
