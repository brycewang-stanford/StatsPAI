"""Bayesian time-series models against exact posteriors and known truth.

``sp.bayes_tar``, ``sp.bayes_mswitch`` and ``sp.bayes_ucm`` have no R or
Stata counterpart that samples the same posterior (Stata 18 ``bayes:``
refuses ``mswitch``, ``ucm`` and ``threshold`` with r(198); see
``scripts/parity_ceiling/dec20_ts1.json``), so nothing here is a parity.
The checks are:

* ``bayes_tar``: the marginal likelihood and the posterior of the delay
  against a direct enumeration of every admissible threshold, each regime
  integrated out in closed form (a multivariate t density). Both sides are
  closed forms: 1e-8 absolute on a log density of about -90.
* ``bayes_mswitch``: posterior means against the exact posterior of a
  ten-observation series, obtained by summing over all 1024 state paths
  with the intercepts integrated analytically and the variance and the
  staying probabilities by 40-point Gauss-Legendre quadrature. Monte Carlo
  tolerance: 4 Monte Carlo standard errors.
* ``bayes_ucm``: recovery of the two standard deviations and of the level
  of a simulated local-level model.

The longer versions (every trend and cycle, the simulation smoother, the
stochastic-volatility sweep) are in ``tests/test_bayes_ts_exact.py``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import special, stats

import statspai as sp


def _mvt(Y, X, b0, v, a, b):
    """Marginal log density of y under b ~ N(b0, v s2 I), s2 ~ IG(a, b)."""
    S = np.eye(len(Y)) + v * X @ X.T
    return stats.multivariate_t(
        X @ np.full(X.shape[1], b0), b / a * S, df=2 * a
    ).logpdf(Y)


def test_bayes_tar_marginal_likelihood_equals_enumeration():
    rng = np.random.default_rng(0)
    n = 60
    y = np.zeros(n)
    for t in range(1, n):
        lag = y[t - 1]
        y[t] = (-1 + 0.6 * lag if lag <= 0 else 1 + 0.3 * lag) + rng.normal()
    fit = sp.bayes_tar(
        y,
        ar_order=[1, 2],
        delay=[1, 2],
        coef_prior=(0.1, 2),
        sigma2_prior=(3, 2),
        trim=0.2,
        seed=1,
        draws=2000,
    )
    Y, X = y[2:], np.column_stack([np.ones(n - 2), y[1:-1], y[:-2]])
    total, lo_cut = [], int(np.ceil(0.2 * 58))
    for d in (1, 2):
        z = y[2 - d : n - d]
        s = np.sort(z)
        logs = []
        for i in range(lo_cut, 58 - lo_cut + 1):
            low = z <= s[i - 1]
            logs.append(
                _mvt(Y[low], X[low][:, :2], 0.1, 2, 3, 2)
                + _mvt(Y[~low], X[~low], 0.1, 2, 3, 2)
            )
        total.append(special.logsumexp(logs) - np.log(len(logs)))
    exact = special.logsumexp(total) - np.log(2)
    info = fit.model_info
    assert info["log_marginal_likelihood"] == pytest.approx(exact, abs=1e-8)
    assert info["log_ml_linear"] == pytest.approx(_mvt(Y, X, 0.1, 2, 3, 2), abs=1e-8)
    p1 = float(np.exp(total[0] - special.logsumexp(total)))
    tab = info["threshold_posterior"]
    assert tab.loc[tab.delay == 1, "probability"].sum() == pytest.approx(p1, abs=1e-10)
    # the draws are independent: the share with delay 1 is binomial
    share = float((fit.draws["delay"] == 1).mean())
    assert abs(share - p1) < 4 * np.sqrt(p1 * (1 - p1) / 2000)


def test_bayes_mswitch_posterior_means_equal_enumeration_of_all_paths():
    y = np.array([0.3, -0.2, 1.6, 1.9, 0.1, -0.5, 1.4, 1.7, -0.1, 0.2])
    T, ip, vp = y.size, (0.2, 1.5), (3.0, 1.0)
    tp = np.array([[2.0, 1.0], [1.0, 2.0]])
    gl, wl = np.polynomial.legendre.leggauss(40)
    u, w = (gl + 1) / 2, wl / 2
    v = stats.invgamma.ppf(u, vp[0], scale=vp[1])  # common variance
    p = stats.beta.ppf(u, 2, 1)  # probability of staying
    P11, P22, Wt = p[:, None], p[None, :], np.outer(w, w)

    def segment(yy):
        m = len(yy)
        prec = 1 / ip[1] + m / v
        r = ip[0] / ip[1] + yy.sum() / v
        ll = (
            -0.5 * m * np.log(2 * np.pi * v)
            - 0.5 * (yy**2).sum() / v
            - 0.5 * ip[0] ** 2 / ip[1]
            + 0.5 * r * r / prec
            - 0.5 * np.log(ip[1] * prec)
        )
        return np.exp(ll), r / prec, 1 / prec

    Z, acc = 0.0, np.zeros(4)
    for path in itertools.product([0, 1], repeat=T):
        s = np.array(path)
        nn = np.zeros((2, 2))
        np.add.at(nn, (s[:-1], s[1:]), 1)
        lk = (
            0.5  # initial="uniform"
            * P11 ** nn[0, 0]
            * (1 - P11) ** nn[0, 1]
            * P22 ** nn[1, 1]
            * (1 - P22) ** nn[1, 0]
            * Wt
        )
        ps, e11, e22 = lk.sum(), (lk * P11).sum(), (lk * P22).sum()
        a, ma, va = segment(y[s == 0])
        b, mb, vb = segment(y[s == 1])
        G = np.diag(a * b * w)  # one variance for both regimes
        M0 = np.broadcast_to(ma[:, None], G.shape)
        M1 = np.broadcast_to(mb[None, :], G.shape)
        sd = np.sqrt(va[:, None] + vb[None, :])
        up = special.ndtr((M1 - M0) / sd)  # P(intercept 2 > intercept 1)
        Emax = M0 * (1 - up) + M1 * up + sd * stats.norm.pdf((M1 - M0) / sd)
        Z += G.sum() * ps
        lo, hi = (G * up).sum(), (G * (1 - up)).sum()
        acc += np.array(
            [
                (G * (M0 + M1 - Emax)).sum() * ps,
                (G * Emax).sum() * ps,
                lo * e11 + hi * e22,
                lo * e22 + hi * e11,
            ]
        )
    exact = acc / Z
    fit = sp.bayes_mswitch(
        y,
        intercept_prior=ip,
        sigma2_prior=vp,
        transition_prior=tp,
        initial="uniform",
        draws=4000,
        burnin=500,
        seed=2,
    )
    tab = fit.table.loc[["Intercept[1]", "Intercept[2]", "p[1,1]", "p[2,2]"]]
    assert np.all(np.abs(tab["mean"].to_numpy() - exact) < 4 * tab["mcse"].to_numpy())


def test_bayes_ucm_recovers_a_simulated_local_level_model():
    rng = np.random.default_rng(0)
    level = np.cumsum(0.4 * rng.normal(size=200))
    y = level + rng.normal(size=200)
    fit = sp.bayes_ucm(y, draws=600, burnin=300, seed=1)
    # the true standard deviations are 1 and 0.4; with 200 dates their
    # posterior standard deviations are about 0.07 and 0.09, so 0.2 is
    # more than two of either
    assert fit.params["sigma_irregular"] == pytest.approx(1.0, abs=0.2)
    assert fit.params["sigma_trend"] == pytest.approx(0.4, abs=0.2)
    # the smoothed level follows the simulated one (signal-to-noise 0.16)
    assert np.corrcoef(fit.states["trend"], level)[0, 1] > 0.9
