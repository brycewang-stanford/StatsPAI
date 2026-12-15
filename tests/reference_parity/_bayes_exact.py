"""Exact posterior moments by importance sampling from an independently
written density, shared by the Bayesian exact-posterior tests.

``moments`` draws from a multivariate t shaped like the chain under test and
reweights to the density the test writes out; nothing of the package enters
the weights. The importance sample has its own standard error, which enters
the comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import statspai as sp


def moments(log_density, u, n=40_000, seed=1, dof=7.0):
    center, cov = u.mean(axis=0), np.atleast_2d(np.cov(u.T))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, center.size))
    z /= np.sqrt(rng.chisquare(dof, n) / dof)[:, None]
    x = center + 1.3 * z @ np.linalg.cholesky(cov).T
    lw = log_density(x) - stats.multivariate_t(center, 1.69 * cov, dof).logpdf(x)
    top = lw.max()
    w = np.exp(lw - top)
    ess = w.sum() ** 2 / (w**2).sum()
    lml = top + np.log(w.mean())
    w /= w.sum()
    mean = w @ x
    return mean, np.sqrt(w @ (x - mean) ** 2), lml, ess


def check(fit, log_density, to_u=None, sd_tol=0.05, lml=True, n=40_000, least=2000):
    """Means within four standard errors, standard deviations within
    ``sd_tol``, log marginal likelihood by bridge sampling within 0.05."""
    d = fit.draws
    u = d.to_numpy() if to_u is None else to_u(d.to_numpy())
    mean, sd, want, ess = moments(log_density, u, n=n)
    assert ess > least, f"the importance sample of the test is too thin: {ess:.0f}"
    mcse = sp.mcmc_summary(pd.DataFrame(u), quantiles=())["ts_se"].to_numpy()
    z = (u.mean(axis=0) - mean) / np.hypot(mcse, sd / np.sqrt(ess))
    assert np.abs(z).max() < 4.0, z.round(2)
    ratio = u.std(axis=0, ddof=1) / sd
    assert np.abs(ratio - 1.0).max() < sd_tol, ratio.round(3)
    if lml:
        got = fit.log_marginal_likelihood(method="bridge")
        assert abs(got - want) < 0.05


def log_columns(*idx):
    """Take logs of the given columns (scales) before comparing."""

    def f(d):
        d = np.array(d, dtype=float)
        d[:, list(idx)] = np.log(d[:, list(idx)])
        return d

    return f
