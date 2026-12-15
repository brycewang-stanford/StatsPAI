"""``sp.bayes_ivqr`` and ``sp.betel``: posteriors by direct integration of
criteria written out here, sampling properties and input checks."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def iv():
    rng = np.random.default_rng(14)
    n = 160
    z1, z2, u, v = rng.normal(size=(4, n))
    d = 0.9 * z1 + 0.4 * z2 + 0.6 * u + 0.7 * v
    y = 1 + 0.5 * d + u * (1 + 0.2 * np.abs(z1))
    return pd.DataFrame({"y": y, "d": d, "z1": z1, "z2": z2})


# ------------------------------------------------------------------ quantile


@pytest.mark.parametrize("tau", [0.5, 0.2])
def test_quantile_quasi_posterior_by_integration(iv, tau):
    y, d = iv["y"].to_numpy(), iv["d"].to_numpy()
    Z = np.column_stack([np.ones(len(y)), iv["z1"], iv["z2"]])
    n = len(y)
    W = np.linalg.inv(Z.T @ Z / n) / (tau * (1 - tau))
    c = 1 + np.quantile(y - 0.5 * d - 1, tau)
    A, B = np.linspace(c - 0.9, c + 0.9, 181), np.linspace(-0.4, 1.4, 181)
    lp = np.empty((181, 181))
    for j, b in enumerate(B):
        below = (y - b * d)[None, :] <= A[:, None]
        g = (tau - below) @ Z / n
        lp[:, j] = -0.5 * n * np.einsum("ij,jk,ik->i", g, W, g)
    lp -= 0.5 * (A[:, None] ** 2 + B**2) / 4.0
    w = np.exp(lp - lp.max())
    w /= w.sum()
    fit = sp.bayes_ivqr(
        "y ~ (d ~ z1 + z2)",
        iv,
        tau=tau,
        prior_var=4.0,
        draws=12000,
        burnin=1500,
        seed=3,
    )
    for nm, p, g in (("Intercept", w.sum(axis=1), A), ("d", w.sum(axis=0), B)):
        row = fit.table.loc[nm]
        assert abs(row["mean"] - p @ g) < 4 * row["mcse"]
        sd = np.sqrt(p @ (g - p @ g) ** 2)
        assert row["sd"] == pytest.approx(sd, rel=0.06)
    t = fit.params.to_numpy()
    g = ((tau - (y <= t[0] + t[1] * d))[:, None] * Z).mean(axis=0)
    assert fit.objective(t) == pytest.approx(n * g @ W @ g)


def test_exogenous_quantile_regression_near_the_usual_estimate(iv):
    fit = sp.bayes_ivqr("y ~ z1 + z2", iv, tau=0.3, draws=3000, seed=1)
    qr = sp.qreg(iv, "y ~ z1 + z2", quantile=0.3)
    gap = (fit.params.to_numpy() - qr.params.to_numpy()) / fit.std_errors.to_numpy()
    assert np.abs(gap).max() < 0.6


def test_quantile_coverage():
    """Location-scale model with endogenous d: the 90% intervals of the
    slope at tau = 0.25 hold it in about 90% of the samples."""
    rng = np.random.default_rng(5)
    truth, hit, R = 1 + 0.3 * stats.norm.ppf(0.25), 0, 60
    for r in range(R):
        z, u, v = rng.normal(size=(3, 300))
        d = np.exp(0.4 * (z + 0.6 * u + 0.5 * v))
        df = pd.DataFrame({"y": 1 + d * (1 + 0.3 * u) + u, "d": d, "z": z})
        f = sp.bayes_ivqr(
            "y ~ (d ~ z)", df, tau=0.25, draws=500, burnin=500, seed=r, level=0.9
        )
        hit += f.table.loc["d", "lower"] <= truth <= f.table.loc["d", "upper"]
    lo, hi = stats.binom.ppf([0.0005, 0.9995], R, 0.9)
    assert lo <= hit <= hi


def test_quantile_input(iv):
    with pytest.raises(MethodIncompatibility, match="tau"):
        sp.bayes_ivqr("y ~ (d ~ z1)", iv, tau=1.0)
    with pytest.raises(MethodIncompatibility, match="at least as many"):
        sp.bayes_ivqr("y ~ z1 + (d ~ z1)", iv)
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.bayes_ivqr("y ~ (d ~ z1 + w)", iv.assign(w=2 * iv["z1"]))
    out = iv.copy()
    out.loc[3, "z1"] = np.nan
    out.index = [f"r{i}" for i in range(len(out))]
    f = sp.bayes_ivqr("y ~ (d ~ z1)", out, draws=100, burnin=250, seed=1)
    assert f.n_obs == 159


# --------------------------------------------------------------------- betel


def _etel(G):
    """The definition, solved by a general optimiser."""
    s = np.sqrt((G**2).mean(axis=0))
    H = G / s

    def f(v):
        e = H @ v
        m = e.max()
        w = np.exp(e - m)
        return m + np.log(w.mean()), (w @ H) / w.sum()

    v = optimize.minimize(f, np.zeros(G.shape[1]), jac=True, method="BFGS", tol=1e-11).x
    e = H @ v
    return float((e - e.max() - np.log(np.exp(e - e.max()).sum())).sum())


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(21)
    return pd.DataFrame({"y": rng.gamma(4.0, 0.5, 60)})


def test_mean_with_known_variance_by_integration(sample):
    """One parameter and two conditions, E[y] = m and var(y) = 1."""
    y = sample["y"].to_numpy()
    fit = sp.betel(
        lambda t, d: np.column_stack([d["y"] - t["m"], (d["y"] - t["m"]) ** 2 - 1]),
        sample,
        start={"m": float(y.mean())},
        prior_mean=1.0,
        prior_var=1.0,
        draws=5000,
        burnin=500,
        seed=2,
    )
    grid = np.linspace(y.mean() - 0.7, y.mean() + 0.7, 141)
    lp = np.array([_etel(np.column_stack([y - m, (y - m) ** 2 - 1])) for m in grid])
    lp += stats.norm.logpdf(grid, 1.0, 1.0)
    w = np.exp(lp - lp.max())
    ml = lp.max() + np.log(w.sum() * (grid[1] - grid[0]))
    w /= w.sum()
    row = fit.table.loc["m"]
    assert abs(row["mean"] - w @ grid) < 4 * row["mcse"]
    got = fit.log_marginal_likelihood()
    assert abs(got - ml) < 4 * fit.model_info["log_marginal_likelihood_se"] + 1e-3


def test_slack_parameter_by_integration(sample):
    """The second condition is false (variance five) and freed: the posterior
    of (m, v) on a grid, with v in units of the sd of the condition."""
    y = sample["y"].to_numpy()
    fit = sp.betel(
        lambda t, d: np.column_stack([d["y"] - t["m"], (d["y"] - t["m"]) ** 2 - 5]),
        sample,
        start={"m": float(y.mean())},
        moment_names=["mean", "var"],
        slack=["var"],
        slack_prior_var=4.0,
        prior_var=4.0,
        draws=4000,
        burnin=600,
        seed=4,
    )
    unit = np.std((y - y.mean()) ** 2, ddof=1)
    centre = (y.var() - 5) / unit
    M = np.linspace(y.mean() - 0.5, y.mean() + 0.65, 33)
    V = np.linspace(centre - 0.45, centre + 0.9, 33)
    lp = np.empty((33, 33))
    for i, m in enumerate(M):
        for j, v in enumerate(V):
            g = np.column_stack([y - m, (y - m) ** 2 - 5 - v * unit])
            lp[i, j] = _etel(g) - 0.5 * (m**2 + v**2) / 4.0
    w = np.exp(lp - lp.max())
    w /= w.sum()
    for nm, p, g in (("m", w.sum(axis=1), M), ("slack:var", w.sum(axis=0), V)):
        assert max(p[0], p[-1]) < 1e-3 * p.max()
        row = fit.table.loc[nm]
        assert abs(row["mean"] - p @ g) < 4 * row["mcse"]
        sd = np.sqrt(p @ (g - p @ g) ** 2)
        assert row["sd"] == pytest.approx(sd, rel=0.08)


def test_marginal_likelihood_finds_an_invalid_instrument():
    rng = np.random.default_rng(3)
    z1, z2, u, v = rng.normal(size=(4, 400))
    d = z1 + z2 + 0.5 * u + v
    good = pd.DataFrame({"y": 1 + 0.5 * d + u, "d": d, "z1": z1, "z2": z2})
    bad = good.assign(y=good["y"] + 0.5 * z2)
    gap = {}
    for nm, df in (("good", good), ("bad", bad)):
        kw = dict(draws=1000, burnin=500, seed=1)
        imposed = sp.betel("y ~ (d ~ z1 + z2)", df, **kw)
        freed = sp.betel("y ~ (d ~ z1 + z2)", df, slack=["z2"], **kw)
        gap[nm] = imposed.log_marginal_likelihood() - freed.log_marginal_likelihood()
    assert gap["good"] > 0 > gap["bad"]


def test_posterior_sd_is_the_efficient_gmm_one():
    rng = np.random.default_rng(6)
    n = 3000
    z1, z2, u = rng.normal(size=(3, n))
    d = z1 + 0.5 * z2 + 0.5 * u + rng.normal(size=n)
    e = u * np.sqrt(0.5 + z1**2)
    df = pd.DataFrame({"y": 0.5 * d + e, "d": d, "z1": z1, "z2": z2})
    fit = sp.betel("y ~ (d ~ z1 + z2)", df, draws=2500, burnin=500, seed=1)
    Z = np.column_stack([np.ones(n), z1, z2])
    W = np.column_stack([np.ones(n), d])
    r = df["y"].to_numpy() - W @ fit.mode.to_numpy()
    S = (Z * r[:, None]).T @ (Z * r[:, None])
    V = np.linalg.inv(W.T @ Z @ np.linalg.solve(S, Z.T @ W))
    # Bernstein-von Mises (Chib, Shin and Simoni 2018, Theorem 1), n = 3000
    assert fit.std_errors.to_numpy() == pytest.approx(np.sqrt(np.diag(V)), rel=0.08)


def test_probabilities_satisfy_the_conditions(iv):
    fit = sp.betel("y ~ (d ~ z1 + z2)", iv, draws=100, burnin=250, seed=1)
    p = fit.probabilities()
    r = iv["y"] - fit.mode["Intercept"] - fit.mode["d"] * iv["d"]
    assert p.sum() == pytest.approx(1.0)
    for z in (1.0, iv["z1"], iv["z2"]):
        assert float((p * r * z).sum()) == pytest.approx(0.0, abs=1e-7)
    with pytest.raises(MethodIncompatibility, match="no reweighting"):
        fit.probabilities([100.0, 0.5])


def test_betel_input(sample, iv):
    with pytest.raises(MethodIncompatibility, match="start= must map"):
        sp.betel(lambda t, d: d["y"], sample)
    with pytest.raises(MethodIncompatibility, match="do not identify"):
        sp.betel(lambda t, d: d["y"] - t["a"], sample, start={"a": 1.0, "b": 0.0})
    with pytest.raises(MethodIncompatibility, match="slack"):
        sp.betel("y ~ (d ~ z1 + z2)", iv, slack=["z9"])
    with pytest.raises(MethodIncompatibility, match="leave fewer than"):
        sp.betel("y ~ (d ~ z1 + z2)", iv, slack=["z1", "z2"])
    with pytest.raises(MethodIncompatibility, match="starting value"):
        sp.betel(lambda t, d: d["y"] - t["a"], sample, start={"a": 99.0})
