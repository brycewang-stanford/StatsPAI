"""Samplers of the P20 Bayesian time-series models.

Invariance tests: draw parameters and latent states from the prior and data
from the model, run a few sweeps from there; the result has the prior
distribution again if and only if every block draws from its conditional.
Independent replications, so the z-scores need no autocorrelation
correction. Quadrature and known-truth checks for the rest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
import statspai.timeseries._bvar_ssvs_sv as ssvs_mod
from statspai.mcmc._core import rinvwishart
from statspai.timeseries._bayes_kernels import kernels
from statspai.timeseries._bayes_vecm_core import LinearBeta, kls_sweep, sqrt_sym
from statspai.timeseries.bayes_factor_model import FactorSampler


def _check(D: np.ndarray) -> None:
    n = D.shape[0]
    with np.errstate(all="ignore"):
        z = D.mean(0) / D.std(0) * np.sqrt(n)
    z = z[np.isfinite(z)]
    # each |z| < 3.6 (0.03% two-sided, ~0.5% over 20 statistics); the mean
    # square of the z-scores is about 1 (the statistics are correlated)
    assert np.abs(z).max() < 3.6, np.round(z, 2)
    assert np.mean(z**2) < 2.5, np.round(z, 2)


def test_logvol_block_kernel_matches_quadrature() -> None:
    K = kernels()
    rng = np.random.default_rng(1)
    r, m1, v1, a, phi, c, s2 = np.array([1.3, -0.4]), 0.2, 0.6, 0.7, 0.8, 0.0, 0.5
    g = np.linspace(-8, 8, 801)
    H1, H2 = np.meshgrid(g, g, indexing="ij")
    f = -0.5 * (H1 - m1) ** 2 / v1 - 0.5 * (H2 - c - phi * H1) ** 2 / s2
    for H, ri in ((H1, r[0]), (H2, r[1])):
        f += -H / 2 - 0.5 * (ri - a * np.exp(H)) ** 2 * np.exp(-H)
    w = np.exp(f - f.max())
    w /= w.sum()
    exact = np.array([(w * H1).sum(), (w * H2).sum(), (w * H1 * H2).sum()])
    h, out = np.zeros(2), np.empty((40000, 3))
    for i in range(40000):
        K["logvol_blocks"](rng, r * r, a * a, h, c, phi, s2, m1, v1, 2)
        out[i] = h[0], h[1], h[0] * h[1]
    se = out.reshape(100, -1, 3).mean(1).std(0) / 10
    # 4 batch-means standard errors
    assert np.all(np.abs(out.mean(0) - exact) < 4 * se)


@pytest.mark.parametrize("k1", [3, 4])
def test_cointegration_space_sweep_is_invariant(k1) -> None:
    """With k1 = 4 (a restricted constant) the change of variables has a
    Jacobian that a plain Gibbs step would miss; it shows up here."""
    rng = np.random.default_rng(5)
    T, K, kz, r, n = 12, 3, 2, 1, 5000
    L, Z = rng.normal(size=(T, k1)), rng.normal(size=(T, kz))
    H, _ = np.linalg.qr(rng.normal(size=(k1, r)))
    P = H @ H.T + 0.4 * (np.eye(k1) - H @ H.T)
    Pi = np.linalg.inv(P)
    pr = dict(P_inv=Pi, nu=0.8, g_prec=2.0, df=9.0, S0=np.eye(K) * 4 + 0.5)

    def prior():
        z = np.linalg.cholesky(P) @ rng.standard_normal((k1, r))
        b = z @ np.linalg.inv(sqrt_sym(z.T @ z))
        S = rinvwishart(rng, pr["df"], pr["S0"])
        V = 0.8 * np.linalg.inv(b.T @ Pi @ b)
        a = (
            np.linalg.cholesky(S)
            @ rng.standard_normal((K, r))
            @ np.linalg.cholesky(V).T
        )
        return b, a, rng.standard_normal((kz, K)) * np.sqrt(0.5), S

    def g(b, a, G, S):
        Pb, pi = b @ b.T, a @ b.T
        return np.array([Pb[0, 0], Pb[0, 1], *pi[0, :2], *(pi[1] ** 2),
                         *np.log(np.diag(S)), G[0, 0]])  # fmt: skip

    D = []
    for _ in range(n):
        b, a, G, S = prior()
        start = g(b, a, G, S)
        y = L @ b @ a.T + Z @ G + rng.standard_normal((T, K)) @ np.linalg.cholesky(S).T
        for _ in range(2):
            b, a, G, S = kls_sweep(rng, y, L, Z, b, S, pr)
        D.append(g(b, a, G, S) - start)
    _check(np.array(D))


def test_linear_beta_kernel_against_quadrature() -> None:
    rng = np.random.default_rng(3)
    w = np.cumsum(rng.normal(size=80))
    lv = pd.DataFrame(
        {"y": w + rng.normal(size=80), "x": 0.5 * w + rng.normal(size=80)}
    )
    fit = sp.bayes_vecm(lv, prior="linear", beta_pattern=[1.0, np.nan],
                        beta_bounds={"beta[x,_ce1]": (-4.0, 0.0)}, draws=8000,
                        seed=1)  # fmt: skip
    from statspai.timeseries.bayes_cointegration import _blocks

    dY, L, Z, _, _ = _blocks(lv, ["y", "x"], 1, "c", None, None)
    mdl = LinearBeta(dY, L, Z, np.array([[1.0], [np.nan]]), ["b"], {}, {},
                     np.array([-2.0]), np.ones(1))  # fmt: skip
    g = np.linspace(-4, 0, 4001)
    lp = np.array([mdl.log_posterior(np.array([v])) for v in g])
    p = np.exp(lp - lp.max())
    exact = (p * g).sum() / p.sum()
    row = fit.table.loc["beta[x,_ce1]"]
    assert abs(row["mean"] - exact) < 4 * row["mcse"]


def test_bvar_blocks_are_invariant() -> None:
    ssvs_mod._GAMMA = (3.0, 3.0)  # a proper prior to draw from
    try:
        rng = np.random.default_rng(31)
        n, K, m, N = 10, 2, 3, 3000
        X = np.column_stack([rng.normal(size=(n, 2)), np.ones(n)])
        b0 = np.zeros((m, K))
        s0, s1 = np.full((m, K), 0.15), np.full((m, K), 1.0)
        pb = np.full((m, K), 0.4)
        pb[2] = 1
        ss = dict(s0=s0, s1=s1, prob=pb)
        vol = dict(initial_mean=np.array([0.0, -0.5]), initial_var=0.5, shape=4.0,
                   scale=0.6, covariance_var=0.5)  # fmt: skip
        iw = (7.0, np.eye(2) * 3 + 0.5)
        for mode in ("iw", "cov", "sv"):
            D = []
            for _ in range(N):
                g = rng.random((m, K)) < pb
                B = b0 + np.where(g, s1, s0) * rng.standard_normal((m, K))
                st = dict(gamma=g, cov_gamma=np.ones((K, K), bool), L=np.eye(K),
                          h=np.zeros((n, K)), sig2=np.ones(K),
                          Sigma=np.eye(K))  # fmt: skip
                if mode == "iw":
                    st["Sigma"] = rinvwishart(rng, *iw)
                if mode == "cov":
                    Pm = np.diag(np.sqrt(rng.gamma(3.0, size=K) / 3.0))
                    c = rng.random() < 0.5
                    Pm[0, 1] = (6.0 if c else 0.1) * rng.standard_normal()
                    st["cov_gamma"][0, 1] = c
                    st["Sigma"] = np.linalg.inv(Pm @ Pm.T)
                if mode == "sv":
                    st["L"][1, 0] = np.sqrt(0.5) * rng.standard_normal()
                    st["sig2"] = 0.6 / rng.gamma(4.0, size=K)
                    h0 = vol["initial_mean"] + np.sqrt(0.5) * rng.standard_normal(K)
                    st["h"] = h0 + np.cumsum(
                        np.sqrt(st["sig2"]) * rng.standard_normal((n, K)), 0
                    )  # noqa: E501
                    E = np.linalg.solve(
                        st["L"], (np.exp(st["h"] / 2) * rng.standard_normal((n, K))).T
                    ).T  # noqa: E501
                else:
                    E = rng.standard_normal((n, K)) @ np.linalg.cholesky(st["Sigma"]).T
                Y = X @ B + E
                a = _stat(B, st, mode)
                kw = {
                    "iw": dict(iw=iw),
                    "cov": dict(cov_prob=0.5),
                    "sv": dict(vol=vol),
                }[mode]
                r = ssvs_mod.sample(Y, X, b0, s1**2, rng=rng, draws=3, burnin=0,
                                    ssvs=ss, start=st, **kw)  # fmt: skip
                D.append(_stat(r["coef"][-1], r["state"], mode) - a)
            _check(np.array(D))
    finally:
        ssvs_mod._GAMMA = (0.01, 0.01)


def _stat(B, st, mode):
    out = [*B.ravel(), *(B[:2] ** 2).ravel(), *st["gamma"][:2].ravel()]
    if mode == "sv":
        out += [*st["h"][0], *st["h"][-1], *np.log(st["sig2"]), st["L"][1, 0]]
    else:
        Q = np.linalg.inv(st["Sigma"])
        out += [*np.log(np.diag(Q)), np.tanh(Q[0, 1] / 3), float(st["cov_gamma"][0, 1])]
    return np.array(out, dtype=float)


def test_factor_sweep_is_invariant_with_missing_values() -> None:
    rng = np.random.default_rng(44)
    T, n, k, p, N = 8, 5, 2, 2, 2500
    kw = dict(loading_prior=(0.2, 0.5), coef_prior=(0.1, 0.05), idio_prior=(4.0, 2.0),
              factor_prior=(4.0, 2.0))  # fmt: skip
    miss = rng.random((T, n)) < 0.15

    def g(f, L, P, s, q):
        return np.array([*f[0], *f[-1], *(f[3] ** 2), *L[1:, 0], *L[2:, 1],
                         *P.ravel(), *np.log(s), *np.log(q)])  # fmt: skip

    for iv in (None, 1.5):
        D = []
        for _ in range(N):
            L = np.zeros((n, k))
            L[0, 0] = L[1, 1] = 1
            e = 0.2 + np.sqrt(0.5) * rng.standard_normal((n, k))
            L[1, 0], L[2:] = e[1, 0], e[2:]
            P = 0.1 + np.sqrt(0.05) * rng.standard_normal((p, k, k))
            s, q = 2 / rng.gamma(4.0, size=n), 2 / rng.gamma(4.0, size=k)
            f = np.zeros((T + p, k))
            for t in range(p, T + p):
                if iv and t < 2 * p:
                    f[t] = np.sqrt(iv) * rng.standard_normal(k)
                else:
                    f[t] = (
                        P[0] @ f[t - 1]
                        + P[1] @ f[t - 2]
                        + np.sqrt(q) * rng.standard_normal(k)
                    )  # noqa: E501
            f = f[p:]
            Y = f @ L.T + rng.standard_normal((T, n)) * np.sqrt(s)
            Y[miss] = np.nan
            a = g(f, L, P, s, q)
            smp, st = FactorSampler(Y, k, p, initial_var=iv, **kw), (L, P, s, q)
            for _ in range(2):
                f, *st = smp.sweep(rng, *st)
            D.append(g(f, *st) - a)
        _check(np.array(D))


def test_stochvol_in_mean_recovers_the_truth_and_continues_exactly() -> None:
    rng = np.random.default_rng(1)
    T = 1500
    h = np.zeros(T)
    h[0] = -0.5
    for t in range(1, T):
        h[t] = -0.5 + 0.95 * (h[t - 1] + 0.5) + 0.25 * rng.normal()
    y = 0.1 + 0.3 * np.exp(h) + np.exp(h / 2) * rng.normal(size=T)
    fit = sp.stochvol(y, in_mean=True, draws=1500, burnin=500, seed=1)
    tab = fit.table
    # truth inside the 95% intervals
    for name, val in (("phi", 0.95), ("in_mean", 0.3), ("Intercept", 0.1)):
        assert tab.loc[name, "lower"] < val < tab.loc[name, "upper"], name
    a = sp.stochvol(y[:40], in_mean=True, draws=40, burnin=30, seed=1)
    b = sp.stochvol(y[:40], in_mean=True, draws=20, burnin=30, seed=1)
    c = sp.stochvol(y[:40], in_mean=True, draws=20, continue_from=b)
    assert np.array_equal(a.draws.to_numpy(), c.draws.to_numpy())


def test_bayes_garch_likelihood_equals_sp_garch() -> None:
    rng = np.random.default_rng(0)
    e, v = np.zeros(600), 1.0
    for t in range(600):
        v = 0.2 + 0.15 * (e[t - 1] ** 2 if t else 1.0) + 0.7 * v
        e[t] = np.sqrt(v) * rng.normal()
    fit = sp.bayes_garch(e, p=1, q=1, mean=False, draws=300, burnin=300, seed=1)
    mdl = fit._model
    th = fit.params.to_numpy()
    path = mdl.path(th)[1]
    direct = -0.5 * np.sum(np.log(2 * np.pi * path) + e**2 / path)
    assert mdl.log_likelihood(th) == pytest.approx(direct, rel=1e-12)
    assert fit.params["beta[1]"] == pytest.approx(0.7, abs=0.15)


@pytest.mark.filterwarnings("ignore::statspai.exceptions.ConvergenceWarning")
def test_bayes_frontier_likelihood_equals_sp_frontier() -> None:
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = (
        1
        + 0.5 * df.x1
        + 0.3 * df.x2
        + 0.2 * rng.normal(size=n)
        - rng.exponential(0.3, n)
    )  # noqa: E501
    for dist in ("exponential", "half-normal"):
        fit = sp.bayes_frontier(df, "y", ["x1", "x2"], dist=dist, draws=300,
                                burnin=300, seed=1)  # fmt: skip
        ml = sp.frontier(df, "y", ["x1", "x2"], dist=dist)
        p = ml.params
        th = np.array([p["Intercept"], p["x1"], p["x2"], np.exp(p["ln_sigma_v"]),
                       np.exp(p["ln_sigma_u"])])  # fmt: skip
        # the same density: equal to rounding
        assert fit._model.log_likelihood(th) == pytest.approx(
            ml.log_likelihood, abs=1e-6
        )


def test_bayes_garch_griddy_gibbs_matches_quadrature() -> None:
    # ARCH(1) with both parameters bounded: the target lives on a box, so a
    # 2-D quadrature of the same log posterior gives the exact moments. The
    # griddy proposal is Metropolis-corrected, so only Monte Carlo error is
    # allowed (4 MCSE) plus 2e-4 for the 121-point grid (3e-5 from 401).
    rng = np.random.default_rng(3)
    e = np.zeros(300)
    for t in range(1, 300):
        e[t] = np.sqrt(0.4 + 0.4 * e[t - 1] ** 2) * rng.normal()
    box = {"omega": (0.15, 0.8), "alpha[1]": (0.05, 0.9)}
    fit = sp.bayes_garch(
        e, p=0, q=1, mean=False, bounds=box, sampler="griddy",
        grid_points=11, draws=1000, burnin=200, seed=2,
    )  # fmt: skip
    mdl = fit._model
    w = np.linspace(*box["omega"], 121)
    a = np.linspace(*box["alpha[1]"], 121)
    lp = np.array([[mdl.log_posterior(np.array([x, y])) for y in a] for x in w])
    p = np.exp(lp - lp.max())
    p /= p.sum()
    exact = {"omega": (p.sum(1) * w).sum(), "alpha[1]": (p.sum(0) * a).sum()}
    for name, mean in exact.items():
        tol = 4 * fit.table.loc[name, "mcse"] + 2e-4
        assert abs(fit.params[name] - mean) < tol, (name, mean)
