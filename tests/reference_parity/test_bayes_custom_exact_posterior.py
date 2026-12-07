"""``sp.bayes_custom`` against the exact posterior of a small model.

A logistic regression with two coefficients and independent normal
priors, written by hand as a log posterior. The exact posterior moments
come from a two-dimensional grid of the same density written from
``scipy.stats`` (no shared code with the sampler). Acceptance, as for the
other samplers of ``statspai.mcmc``: posterior means within four Monte
Carlo standard errors, posterior standard deviations within 5 percent.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import special, stats

import statspai as sp

V = 4.0  # prior variance of both coefficients


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    x = rng.normal(size=60)
    y = (rng.uniform(size=60) < special.expit(-0.4 + 1.1 * x)).astype(float)
    return pd.DataFrame({"y": y, "x": x})


def logpost(theta, d):
    eta = theta[0] + theta[1] * d["x"].to_numpy()
    y = d["y"].to_numpy()
    return float(
        np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * float(theta @ theta) / V
    )


def test_logit_posterior_matches_grid():
    df = _data()
    fit = sp.bayes_custom(
        logpost,
        {"a": 0.0, "b": 0.0},
        data=df,
        draws=40000,
        burnin=2000,
        chains=2,
        seed=4,
    )
    c = fit.draws.mean().to_numpy()
    s = fit.draws.std().to_numpy()
    ax = [np.linspace(ci - 8 * si, ci + 8 * si, 161) for ci, si in zip(c, s)]
    grid = np.array(list(itertools.product(*ax)))
    eta = grid[:, :1] + grid[:, 1:] * df["x"].to_numpy()[None, :]
    lk = stats.bernoulli.logpmf(df["y"].to_numpy()[None, :], special.expit(eta)).sum(
        axis=1
    ) + stats.norm.logpdf(grid, 0.0, np.sqrt(V)).sum(axis=1)
    w = np.exp(lk - lk.max())
    w /= w.sum()
    mean = w @ grid
    sd = np.sqrt(w @ (grid - mean) ** 2)
    t = fit.table.loc[["a", "b"]]
    z = (t["mean"].to_numpy() - mean) / t["mcse"].to_numpy()
    assert np.abs(z).max() < 4.0, z
    ratio = t["sd"].to_numpy() / sd
    assert np.abs(ratio - 1.0).max() < 0.05, ratio
    # model_info['mode'] is a stationary point of the log posterior
    # (central-difference gradient; 1e-4 is far above its rounding error)
    mode = fit.model_info["mode"].to_numpy()
    h = 1e-5
    grad = [
        (logpost(mode + h * e, df) - logpost(mode - h * e, df)) / (2 * h)
        for e in np.eye(2)
    ]
    assert np.abs(grad).max() < 1e-4, grad
