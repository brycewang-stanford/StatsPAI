"""``sp.bayes_mixed`` families added in December 2026 against exact posteriors.

Same construction as ``test_bayes_mixed_exact_posterior.py``: each group's
random intercept is integrated out by Gauss-Hermite quadrature and a grid
over the remaining parameters does the rest. The integrands are written
from ``scipy.stats`` and share no code with the sampler.

* Grouped binomial (``family='logit'``, ``trials=``): grid over
  ``(intercept, slope, log D)``.
* An observation-level random effect in a Poisson model (one group per
  row, Stata ``mepoisson y x || obs:``): grid over
  ``(intercept, slope, log D)``.
* Negative binomial (``family='negbin'``), intercept only: grid over
  ``(intercept, log D, log r)`` with ``alpha = 1 / r``.

Acceptance: posterior means within four Monte Carlo standard errors,
posterior standard deviations within 5 percent.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import special, stats

import statspai as sp

V = 10.0  # prior variance of the fixed effects
R0 = 3.0  # D ~ InvWishart(3, 3 * 1), i.e. InvGamma(3 / 2, 3 / 2)
SIZE = (2.0, 1.0)  # r = 1 / alpha ~ Gamma(shape 2, rate 1)
NODES, WTS = np.polynomial.hermite_e.hermegauss(32)
LOG_W = np.log(WTS / np.sqrt(2 * np.pi))


def log_prior_d(log_d: np.ndarray) -> np.ndarray:
    # density of D times the Jacobian of the log coordinate
    return stats.invgamma.logpdf(np.exp(log_d), R0 / 2, scale=R0 / 2) + log_d


def check(fit, exact_mean, exact_sd, names) -> None:
    t = fit.table.loc[names]
    z = (t["mean"].to_numpy() - exact_mean) / t["mcse"].to_numpy()
    assert np.abs(z).max() < 4.0, f"posterior means off by {z} Monte Carlo SEs"
    ratio = t["sd"].to_numpy() / exact_sd
    assert np.abs(ratio - 1.0).max() < 0.05, f"posterior sd ratio {ratio}"


def grid_moments(lk: np.ndarray, th: np.ndarray):
    w = np.exp(lk - lk.max())
    w /= w.sum()
    mean = w @ th
    return mean, np.sqrt(w @ (th - mean) ** 2)


def two_coef_grid(fit, coords_names):
    d = fit.draws
    coords = np.column_stack(
        [d[coords_names[0]], d[coords_names[1]], np.log(d[coords_names[2]])]
    )
    c, s = coords.mean(axis=0), coords.std(axis=0)
    ax = [np.linspace(ci - 7 * si, ci + 7 * si, 37) for ci, si in zip(c, s)]
    return np.array(list(itertools.product(*ax)))


def test_grouped_binomial_random_intercept():
    rng = np.random.default_rng(21)
    G, T = 12, 4
    g = np.repeat(np.arange(G), T)
    df = pd.DataFrame({"id": g, "x": rng.normal(size=G * T)})
    df["n"] = rng.integers(1, 7, size=G * T)
    eta = -0.3 + 0.7 * df["x"] + rng.normal(scale=0.8, size=G)[g]
    df["s"] = rng.binomial(df["n"], special.expit(eta))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_mixed(
            "s ~ x",
            df,
            group="id",
            family="logit",
            trials="n",
            prior_var=V,
            re_prior=(R0, 1.0),
            draws=30000,
            burnin=3000,
            seed=5,
        )
    grid = two_coef_grid(fit, ["Intercept", "x", "var(Intercept)"])
    y, n, x = df["s"].to_numpy(), df["n"].to_numpy(), df["x"].to_numpy()
    sd_d = np.exp(0.5 * grid[:, 2])
    lk = np.zeros(len(grid))
    for j in range(G):
        rows = g == j
        eta = (
            grid[:, 0][:, None, None]
            + grid[:, 1][:, None, None] * x[rows][None, None, :]
            + (sd_d[:, None] * NODES[None, :])[:, :, None]
        )
        ll = stats.binom.logpmf(y[rows], n[rows], special.expit(eta)).sum(axis=2)
        lk += special.logsumexp(ll + LOG_W[None, :], axis=1)
    lk += stats.norm.logpdf(grid[:, :2], 0.0, np.sqrt(V)).sum(axis=1)
    lk += log_prior_d(grid[:, 2])
    th = np.column_stack([grid[:, 0], grid[:, 1], np.exp(grid[:, 2])])
    mean, sd = grid_moments(lk, th)
    check(fit, mean, sd, ["Intercept", "x", "var(Intercept)"])


def test_poisson_observation_level_random_effect():
    # one group per row: a lognormal-Poisson model for overdispersed counts
    rng = np.random.default_rng(4)
    n = 24
    df = pd.DataFrame({"obs": np.arange(n), "x": rng.normal(size=n)})
    df["y"] = rng.poisson(np.exp(1.0 + 0.4 * df["x"] + rng.normal(scale=0.4, size=n)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_mixed(
            "y ~ x",
            df,
            group="obs",
            family="poisson",
            prior_var=V,
            re_prior=(R0, 1.0),
            draws=30000,
            burnin=3000,
            seed=3,
        )
    grid = two_coef_grid(fit, ["Intercept", "x", "var(Intercept)"])
    y, x = df["y"].to_numpy(), df["x"].to_numpy()
    sd_d = np.exp(0.5 * grid[:, 2])
    # each observation is its own group: [grid point, quadrature node]
    eta = (
        grid[:, 0][:, None, None]
        + grid[:, 1][:, None, None] * x[None, None, :]
        + (sd_d[:, None] * NODES[None, :])[:, :, None]
    )
    ll = stats.poisson.logpmf(y[None, None, :], np.exp(eta))
    lk = special.logsumexp(ll + LOG_W[None, :, None], axis=1).sum(axis=1)
    lk += stats.norm.logpdf(grid[:, :2], 0.0, np.sqrt(V)).sum(axis=1)
    lk += log_prior_d(grid[:, 2])
    th = np.column_stack([grid[:, 0], grid[:, 1], np.exp(grid[:, 2])])
    mean, sd = grid_moments(lk, th)
    check(fit, mean, sd, ["Intercept", "x", "var(Intercept)"])


def test_negative_binomial_random_intercept():
    rng = np.random.default_rng(8)
    G, T = 10, 6
    g = np.repeat(np.arange(G), T)
    df = pd.DataFrame({"id": g})
    mu = np.exp(0.8 + rng.normal(scale=0.7, size=G)[g])
    r_true = 2.0
    df["y"] = rng.negative_binomial(r_true, r_true / (r_true + mu))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_mixed(
            "y ~ 1",
            df,
            group="id",
            family="negbin",
            prior_var=V,
            re_prior=(R0, 1.0),
            size_prior=SIZE,
            draws=40000,
            burnin=4000,
            seed=11,
        )
    d = fit.draws
    coords = np.column_stack(
        [d["Intercept"], np.log(d["var(Intercept)"]), -np.log(d["alpha"])]
    )
    c, s = coords.mean(axis=0), coords.std(axis=0)
    ax = [np.linspace(ci - 7 * si, ci + 7 * si, 41) for ci, si in zip(c, s)]
    grid = np.array(list(itertools.product(*ax)))
    y = df["y"].to_numpy()
    sd_d = np.exp(0.5 * grid[:, 1])
    r = np.exp(grid[:, 2])
    lk = np.zeros(len(grid))
    for j in range(G):
        yj = y[g == j]
        mu_j = np.exp(grid[:, 0][:, None] + sd_d[:, None] * NODES[None, :])
        # scipy's nbinom(n=r, p=r / (r + mu)) has mean mu, var mu + mu^2 / r
        p = (r[:, None] / (r[:, None] + mu_j))[:, :, None]
        ll = stats.nbinom.logpmf(yj[None, None, :], r[:, None, None], p).sum(axis=2)
        lk += special.logsumexp(ll + LOG_W[None, :], axis=1)
    lk += stats.norm.logpdf(grid[:, 0], 0.0, np.sqrt(V))
    lk += log_prior_d(grid[:, 1])
    # Gamma(shape, rate) prior on r, times the Jacobian of log r
    lk += stats.gamma.logpdf(r, SIZE[0], scale=1.0 / SIZE[1]) + grid[:, 2]
    th = np.column_stack([grid[:, 0], 1.0 / r, np.exp(grid[:, 1])])
    mean, sd = grid_moments(lk, th)
    check(fit, mean, sd, ["Intercept", "alpha", "var(Intercept)"])
