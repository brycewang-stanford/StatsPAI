"""``sp.bayes_sdid``: the posterior on a grid of the simplex, and behaviour."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def panel(N, T, T0, N1, seed, effect=1.5):
    rng = np.random.default_rng(seed)
    f = np.cumsum(rng.normal(0, 0.5, T))
    lam = rng.normal(1, 0.4, N)
    i, t = (v.ravel() for v in np.meshgrid(np.arange(N), np.arange(T), indexing="ij"))
    d = pd.DataFrame({"i": i, "t": t, "w": ((i < N1) & (t >= T0)).astype(int)})
    d["y"] = lam[i] * f[t] + effect * d["w"] + rng.normal(0, 0.3, N * T)
    return d


def simplex_posterior(y, X, ridge, nu, s0, grid):
    """Weights of ``grid`` and the posterior mean of the residual variance at
    each, after integrating the constant and the variance."""
    y, X = y - y.mean(), X - X.mean(axis=0)
    ss = nu * s0**2 + ((y - grid @ X.T) ** 2).sum(axis=1)
    ss += ridge * (grid**2).sum(axis=1)
    df = nu + len(y) - 1
    lp = -0.5 * df * np.log(ss)
    q = np.exp(lp - lp.max())
    return q / q.sum(), 0.5 * ss / (0.5 * df - 1)


def test_posterior_on_a_grid():
    """Three controls, three pre-treatment periods and a prior worth six
    observations: both weight vectors live on a triangle."""
    N1, T0, T1, nu = 2, 3, 2, 6.0
    d = panel(5, T0 + T1, T0, N1, seed=3)
    fit = sp.bayes_sdid(
        d, "y", "i", "t", "w", noise_prior=nu, draws=12000, burnin=200, seed=1
    )
    Y = d.pivot(index="i", columns="t", values="y").to_numpy()
    co, tr = Y[N1:], Y[:N1].mean(axis=0)
    s0 = np.diff(co[:, :T0], axis=1).std(ddof=1)
    zeta2 = np.sqrt(N1 * T1) * s0**2
    # midpoints of a fine triangular grid
    m = 70
    a, b = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    a, b = (v[a + b < m] for v in (a, b))
    G = np.column_stack([a + 1 / 3, b + 1 / 3, m - a - b - 2 / 3]) / m
    qw, vw = simplex_posterior(tr[:T0], co[:, :T0].T, zeta2 * T0, nu, s0, G)
    post = co[:, T0:].mean(axis=1)
    ridge = (1e-6 * s0) ** 2 * 3
    ql, vl = simplex_posterior(post, co[:, :T0], ridge, nu, s0, G)
    # att = double difference + noise
    Dtr = tr[T0:].mean() - G @ tr[:T0]
    Dco = post[:, None] - co[:, :T0] @ G.T
    A = Dtr[None, :] - G @ Dco
    mean = qw @ A @ ql
    noise = (ql @ vl) * (1 / N1 + qw @ (G**2).sum(axis=1))
    sd = np.sqrt(qw @ (A - mean) ** 2 @ ql + noise)
    row = fit.table.loc["att"]
    assert abs(row["mean"] - mean) < 4 * row["mcse"]
    assert row["sd"] == pytest.approx(sd, rel=0.05)
    for tab, q in ((fit.unit_weights, qw), (fit.time_weights, ql)):
        sds = np.sqrt(q @ (G - q @ G) ** 2)
        # 0.05 sd: four Monte Carlo errors at an effective sample of 6,400
        assert tab["mean"].to_numpy() == pytest.approx(q @ G, abs=0.05 * sds.max())
        assert tab["sd"].to_numpy() == pytest.approx(sds, rel=0.06)
    row = fit.table.loc["concentration"]
    assert abs(row["mean"] - qw @ (G**2).sum(axis=1)) < 4 * row["mcse"]


def test_recovers_the_effect_and_agrees_with_sdid():
    d = panel(40, 24, 18, 3, seed=5)
    fit = sp.bayes_sdid(d, "y", "i", "t", "w", draws=1500, burnin=300, seed=2)
    row = fit.table.loc["att"]
    assert row["lower"] < 1.5 < row["upper"]
    ref = sp.sdid(d, "y", "i", "t", treat="w", se_method="placebo", n_reps=20, seed=1)
    # the point estimate is the mode of the weights; the posterior mean
    # averages over them, so they agree up to posterior noise
    assert abs(row["mean"] - ref.estimate) < row["sd"]
    assert fit.prob_effect(0.0) > 0.99
    assert fit.unit_weights["mean"].sum() == pytest.approx(1.0)
    assert fit.time_weights["mean"].sum() == pytest.approx(1.0)


def test_location_scale_and_labels():
    d = panel(12, 10, 7, 2, seed=8)
    kw = dict(draws=300, burnin=50, seed=4)
    a = sp.bayes_sdid(d, "y", "i", "t", "w", **kw)
    e = d.assign(y=100 + 50 * d["y"], i=[f"s{v:02d}" for v in d["i"]], t=d["t"] + 1990)
    b = sp.bayes_sdid(e.sample(frac=1, random_state=1), "y", "i", "t", "w", **kw)
    assert b.params["att"] == pytest.approx(50 * a.params["att"], rel=1e-6)
    assert b.unit_weights["mean"].to_numpy() == pytest.approx(
        a.unit_weights["mean"].to_numpy(), abs=1e-7
    )
    assert list(b.unit_weights.index[:2]) == ["s02", "s03"]
    assert list(b.time_weights.index) == list(range(1990, 1997))


def test_continuation_equals_one_long_run():
    d = panel(10, 9, 6, 1, seed=9)
    kw = dict(y="y", id="i", time="t", treat="w")
    whole = sp.bayes_sdid(d, **kw, draws=90, burnin=20, seed=5)
    part = sp.bayes_sdid(d, **kw, draws=50, burnin=20, seed=5)
    more = sp.bayes_sdid(d, **kw, draws=40, continue_from=part)
    assert more.draws.to_numpy() == pytest.approx(whole.draws.to_numpy())


def test_bad_input():
    d = panel(8, 8, 5, 2, seed=1)
    kw = dict(y="y", id="i", time="t", treat="w", draws=20, burnin=5)
    with pytest.raises(MethodIncompatibility, match="not balanced"):
        sp.bayes_sdid(d.iloc[1:], **kw)
    with pytest.raises(MethodIncompatibility, match="do not identify the rows"):
        sp.bayes_sdid(pd.concat([d, d.iloc[:2]]), **kw)
    with pytest.raises(MethodIncompatibility, match="same period"):
        e = d.copy()
        e.loc[(e["i"] == 1) & (e["t"] == 5), "w"] = 0
        sp.bayes_sdid(e, **kw)
    with pytest.raises(MethodIncompatibility, match="0 or 1"):
        sp.bayes_sdid(d.assign(w=2 * d["w"]), **kw)
    with pytest.raises(DataInsufficient, match="controls"):
        sp.bayes_sdid(d[d["i"] < 3], **kw)
    with pytest.raises(DataInsufficient, match="do not vary"):
        sp.bayes_sdid(d.assign(y=d["w"] * 1.0), **kw)
    with pytest.raises(MethodIncompatibility, match="noise_prior"):
        sp.bayes_sdid(d, **kw, noise_prior=0)
