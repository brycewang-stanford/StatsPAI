"""Joint distribution tests (Geweke 2004) of the hierarchical samplers.

Parameters and data are drawn jointly in two ways: from the prior and the
likelihood, and by alternating one sweep of the sampler with a fresh data
set from the current parameters. The second chain has the prior as its
stationary distribution if and only if the sweep leaves the posterior
invariant, so every mean must agree. The bound of 4.5 standard errors is
wide for a single mean (p = 7e-6) because about twenty are looked at; the
errors this test is for move means by more: a wrong degree of freedom in
the joint moves of the hierarchical logit gave 5 to 15 standard errors when
tried. Weakly informative blocks can hide an error (a missing Jacobian in the
curvature step of the scale-usage model did), so that step is also checked
against its exact conditional in tests/test_bayes_choice.py.
"""

import numpy as np
import pandas as pd
import pytest

from statspai.mcmc._core import rinvwishart
from statspai.mcmc._iv_dp import iv_dp_sweep
from statspai.mcmc._mixed_gibbs import ScaledBlock, sample_mixed
from statspai.mcmc._mixlogit_core import ChoicePanel, HBSampler, transform
from statspai.mcmc._mvn_core import HyperGrid, NormalMixture, rniw
from statspai.mcmc._scale_core import (
    ScalePrior,
    ScaleSampler,
    curvature_range,
    cutpoints,
)
from statspai.mcmc.diagnostics import mcmc_summary

BOUND = 4.5


def _agree(prior, chain):
    prior, chain = np.asarray(prior), pd.DataFrame(np.asarray(chain))
    s = mcmc_summary(chain, quantiles=())
    se = np.sqrt(prior.var(axis=0) / len(prior) + (s["sd"] ** 2 / s["ess"]).to_numpy())
    z = (prior.mean(axis=0) - chain.mean().to_numpy()) / se
    assert np.abs(z).max() < BOUND, np.round(z, 1)


def _crp(rng, n, alpha):
    z = [0]
    for _ in range(1, n):
        w = np.r_[np.bincount(z), alpha]
        z.append(rng.choice(len(w), p=w / w.sum()))
    return np.array(z, np.int64)


def _components(rng, mix):
    """Component parameters from the prior, given the allocations."""
    mu = np.full((mix.cap, mix.p), np.nan)
    Sigma = np.full((mix.cap, mix.p, mix.p), np.nan)
    for k in range(mix.cap):
        if not mix.dp or mix.cnt[k] > 0:
            mu[k], Sigma[k] = rniw(rng, mix.m0, mix.a, mix.nu, mix.V)
    return mu, Sigma


def _allocate(rng, mix, n):
    if mix.dp:
        mix.z = _crp(rng, n, mix.alpha)
    else:
        w = rng.dirichlet(np.full(mix.cap, mix.alpha))
        mix.z = rng.choice(mix.cap, size=n, p=w).astype(np.int64)
    mix.cnt = np.bincount(mix.z, minlength=mix.cap).astype(float)


def _normal(rng, mix, mu, Sigma):
    L = np.linalg.cholesky(Sigma[mix.z])
    e = rng.standard_normal((len(mix.z), mix.p))
    return mu[mix.z] + np.einsum("nab,nb->na", L, e)


def test_dirichlet_process_mixture_with_all_hyperparameters():
    rng = np.random.default_rng(11)
    n, p, grid, ap = 8, 2, HyperGrid(), (2.0, 2.0)

    def stats(mix, x):
        v = mix.V[0, 0] / mix.nu
        return [
            mix.occupied,
            mix.alpha,
            mix.a,
            v,
            np.log(mix.nu),
            mix.a * v,
            np.tanh(x[0, 0]),
            np.tanh(x[0] @ x[1]),
            np.log1p(np.abs(x)).mean(),
        ]

    def emit(mix, mu, Sigma):
        return _normal(rng, mix, mu, Sigma)

    prior = []
    for _ in range(1500):
        a, v = rng.choice(grid.grid(grid.a_lim)), rng.choice(grid.grid(grid.v_lim))
        nu = p - 1 + np.exp(rng.choice(grid.grid(grid.nu_lim)))
        mix = NormalMixture(
            p,
            n + 1,
            True,
            rng.gamma(ap[0]) / ap[1],
            np.zeros(p),
            a,
            nu,
            nu * v * np.eye(p),
            ap,
            grid,
        )
        _allocate(rng, mix, n)
        x = emit(mix, *_components(rng, mix))
        prior.append(stats(mix, x))
    chain = []
    for _ in range(4000):
        mix.sweep(rng, x)
        mu, Sigma = mix.components(rng, x)
        mix.update_hyper(rng, mu, Sigma)
        x = emit(mix, mu, Sigma)
        chain.append(stats(mix, x))
    _agree(prior, chain)


@pytest.mark.parametrize(
    "kind, dist",
    [("normal", (0, 0)), ("mixture", (1, 3)), ("dp", (0, 0)), ("dp", (2, 0))],
)
def test_hierarchical_logit(kind, dist):
    rng = np.random.default_rng(12)
    N, K, T, J = 5, 2, 3, 3
    n = N * T * J
    X, W = rng.normal(size=(n, K)) * 1.5, rng.normal(size=(n, 1))
    Z = rng.normal(size=(N, 1))
    Z -= Z.mean()
    case_ptr = np.arange(0, n + 1, J).astype(np.int64)
    unit_ptr = np.arange(0, N * T + 1, T).astype(np.int64)
    data = ChoicePanel(
        X, W, case_ptr, unit_ptr, case_ptr[:-1].copy(), Z, np.array(dist)
    )
    cap = {"normal": 1, "mixture": 2, "dp": N + 1}[kind]
    m0, V = np.array([0.3, -0.2]), 4.0 * np.eye(K)
    D0, DP = np.array([[0.2, -0.1]]), 2.0 * np.eye(K)
    f0, FP = np.array([0.1]), 1.5 * np.eye(1)

    def mixture():
        return NormalMixture(K, cap, kind == "dp", 0.8, m0, 0.5, 7.0, V)

    def choose(beta, alpha):
        v = (X * np.repeat(transform(beta, data.dist), T * J, axis=0)).sum(axis=1)
        u = v + W @ alpha + rng.gumbel(size=n)
        return case_ptr[:-1] + u.reshape(-1, J).argmax(axis=1)

    def stats(beta, alpha, Delta, chosen, mix):
        return np.r_[
            beta.mean(axis=0),
            np.log(beta.var(axis=0)),
            np.tanh(beta[0]),
            np.tanh(beta[1, 0] * beta[2, 0]),
            alpha,
            alpha**2,
            Delta[0],
            Delta[0] ** 2,
            X[chosen, 0].mean(),
            Z[:, 0] @ beta,
        ]

    prior = []
    for _ in range(1500):
        mix = mixture()
        _allocate(rng, mix, N)
        Delta = D0 + rng.normal(size=(1, K)) / np.sqrt(2.0)
        alpha = f0 + rng.normal(size=1) / np.sqrt(1.5)
        beta = _normal(rng, mix, *_components(rng, mix)) + Z @ Delta
        chosen = choose(beta, alpha)
        prior.append(stats(beta, alpha, Delta, chosen, mix))
    data.chosen[:] = chosen
    hb = HBSampler(data, mix, D0, DP, f0, FP, 0.3 * np.eye(1))
    hb.start(rng, np.zeros(K), alpha)
    hb.steps["scale"][:], hb.steps["shift"][:], hb.steps["unit"][:] = 0.6, 1.5, 2.0
    chain = []
    for it in range(3500):
        hb.sweep(rng)
        data.chosen[:] = choose(hb.beta, hb.alpha)
        hb.ll = data.ll(hb.beta, hb.offset)
        if it >= 200:
            chain.append(stats(hb.beta, hb.alpha, hb.Delta, data.chosen, mix))
    _agree(prior, chain)


def test_iv_with_dirichlet_process_errors():
    rng = np.random.default_rng(13)
    n, al = 8, 0.8
    X = rng.normal(size=(n, 1))
    Z = np.column_stack([X, rng.normal(size=n)])
    unit = np.array([1.5, 0.7])
    t0, d0 = np.array([0.3, -0.2]), np.array([0.5, 0.5])
    prior_par = (2.0 * np.eye(2), 2.0 * t0, 1.5 * np.eye(2), 1.5 * d0)

    def emit(mix, mu, Sigma, theta, delta):
        e = _normal(rng, mix, mu, Sigma) * unit
        d = Z @ delta + e[:, 0]
        return d, np.column_stack([X, d]) @ theta + e[:, 1]

    def stats(theta, delta, d, y, mix):
        return np.r_[
            theta,
            theta**2,
            delta,
            delta**2,
            np.tanh(d[0]),
            np.tanh(y[0]),
            np.tanh(d[0] * y[0]),
            mix.occupied,
        ]

    prior = []
    for _ in range(1500):
        mix = NormalMixture(2, n + 1, True, al, np.zeros(2), 0.6, 6.0, 3.0 * np.eye(2))
        _allocate(rng, mix, n)
        theta = t0 + rng.normal(size=2) / np.sqrt(2.0)
        delta = d0 + rng.normal(size=2) / np.sqrt(1.5)
        d, y = emit(mix, *_components(rng, mix), theta, delta)
        prior.append(stats(theta, delta, d, y, mix))
    chain = []
    for _ in range(3500):
        W = np.column_stack([X, d])
        theta, delta, mu, Sigma = iv_dp_sweep(
            rng, mix, theta, delta, y, d, W, Z, prior_par, unit
        )
        d, y = emit(mix, mu, Sigma, theta, delta)
        chain.append(stats(theta, delta, d, y, mix))
    _agree(prior, chain)


def test_scale_usage():
    rng = np.random.default_rng(14)
    n, p, k = 4, 3, 6
    par = ScalePrior(
        np.array([3.0, 3.5, 2.5]),
        0.5 * np.eye(p),
        p + 4.0,
        4.0 * np.eye(p),
        9.0,
        np.diag([4.0, 1.5]),
        curvature_range(k, 0.1),
    )

    def latent(mu, Sigma, tau, ls):
        z = rng.normal(size=(n, p)) @ np.linalg.cholesky(Sigma).T
        return mu + tau[:, None] + np.exp(ls)[:, None] * z

    def rate(y, e):
        return (y[..., None] > cutpoints(k, e)[1:-1]).sum(axis=-1) + 1

    def stats(mu, Sigma, tau, ls, Lam, e, x):
        return np.r_[
            mu,
            np.log(np.diag(Sigma)),
            Sigma[0, 1] / np.sqrt(Sigma[0, 0] * Sigma[1, 1]),
            tau[0],
            tau[0] ** 2,
            ls[0],
            tau[0] * ls[0],
            np.log(Lam[0, 0]),
            np.log(Lam[1, 1]),
            Lam[0, 1] / np.sqrt(Lam[0, 0] * Lam[1, 1]),
            50 * e,
            (50 * e) ** 2,
            x.mean(),
            x[0].std(),
        ]

    prior = []
    for _ in range(1500):
        mu = par.mu0 + rng.normal(size=p) / np.sqrt(0.5)
        Sigma = rinvwishart(rng, par.nu, par.V)
        Lam = rinvwishart(rng, par.l_nu, par.l_V)
        v = rng.normal(size=(n, 2)) @ np.linalg.cholesky(Lam).T
        tau, ls = v[:, 0], v[:, 1] + Lam[1, 1]
        e = rng.uniform(*par.e_range)
        y = latent(mu, Sigma, tau, ls)
        x = rate(y, e)
        prior.append(stats(mu, Sigma, tau, ls, Lam, e, x))
    s = ScaleSampler(x, k, par)
    s.start()
    s.y, s.mu, s.Sigma, s.tau, s.ls, s.Lam, s.e = y, mu, Sigma, tau, ls, Lam, e
    s.cut = cutpoints(k, e)
    s.steps = {"ls": 0.6, "lam": 0.5, "e": 0.05, "scale": 0.3}
    chain = []
    for _ in range(2500):
        s.sweep(rng)
        s.y = latent(s.mu, s.Sigma, s.tau, s.ls)
        s.x = rate(s.y, s.e)
        chain.append(stats(s.mu, s.Sigma, s.tau, s.ls, s.Lam, s.e, s.x))
    _agree(prior, chain)


@pytest.mark.parametrize(
    "family, errors, trials, block",
    [
        ("normal", "common", None, True),
        ("t", "t", None, False),
        ("normal", "group", None, True),
        ("logit", "common", 3, False),
        ("poisson", "index", None, False),
    ],
)
def test_bayes_mixed_gibbs(family, errors, trials, block):
    from scipy import special

    rng = np.random.default_rng(15)
    G, T, R = 6, 4, 1500
    n, g = G * T, np.repeat(np.arange(G), T)
    x, z = rng.normal(size=n), np.repeat(rng.normal(size=G), T)
    W = np.column_stack([np.ones(n), x])
    if block:
        X, B0inv, b0 = np.column_stack([W, z, x * z]), np.zeros((4, 4)), np.zeros(4)
        blk = ScaledBlock(
            np.array([[0, 1], [2, 3]]),
            np.array([[0.3, -0.2], [0.1, 0.0]]),
            np.array([[4.0, 0.5], [0.5, 3.0]]),
        )
    else:
        X, B0inv, b0, blk = W.copy(), 4.0 * np.eye(2), np.array([0.2, -0.1]), None
    R0 = np.array([[0.5, 0.1], [0.1, 0.4]])
    prior = dict(
        b0=b0,
        B0inv=B0inv,
        r0=12.0,
        R0=R0,
        a0=20.0,
        d0=12.0,
        block=blk,
        dof=5.0,
        group_nu=20.0,
        group_ssq=np.linspace(0.5, 1.2, G),
    )
    size = None if trials is None else np.full(n, float(trials))

    def redraw(st):
        beta, b, _, tau, _, s2 = st[:6]
        m = X @ beta + np.einsum("nq,nq->n", W, b[g])
        if errors == "t":
            y = m + np.sqrt(s2) * rng.standard_t(5, size=n)
        elif errors == "group":
            y = m + np.sqrt(tau[g]) * rng.normal(size=n)
        elif family == "normal":
            y = m + np.sqrt(s2) * rng.normal(size=n)
        elif errors == "index":
            t = m + np.sqrt(s2) * rng.normal(size=n)
            return rng.poisson(np.exp(t)).astype(float), t
        else:
            y = rng.binomial(trials, special.expit(m)).astype(float)
        return y, y

    start = {"poisson": rng.poisson(1.0, n), "logit": rng.binomial(1, 0.5, n)}
    y = np.asarray(start.get(family, rng.normal(size=n)), float)
    kw = dict(family=family, errors=errors, trials=size)
    st = sample_mixed(rng, y, X, W, g, G, prior, 201, 200, 1, False, **kw)["state"]
    chain = []
    for _ in range(R):
        y, t = redraw(st)
        st = (*st[:4], t, *st[5:])
        got = sample_mixed(rng, y, X, W, g, G, prior, 1, 0, 1, False, start=st, **kw)
        st = got["state"]
        chain.append(np.r_[got["out"][0], st[2][0, 1] * st[0][0]])
    truth = []
    for _ in range(1500):
        D = rinvwishart(rng, 12.0, 12.0 * R0)
        if blk is None:
            beta = b0 + rng.normal(size=2) / 2.0
        else:
            LA = np.linalg.cholesky(np.linalg.inv(blk.A))
            E = rng.normal(size=(2, 2))
            beta = (blk.mean + LA @ E @ np.linalg.cholesky(D).T).ravel()
        s2 = (
            []
            if errors == "group" or (family, errors) == ("logit", "common")
            else [6.0 / rng.gamma(10.0)]
        )
        truth.append(np.r_[beta, s2, D[0, 0], D[1, 1], D[0, 1], D[0, 1] * beta[0]])
    _agree(truth, chain)
