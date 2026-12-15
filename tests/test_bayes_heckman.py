"""``sp.bayes_heckman`` against importance sampling from the likelihood with
the latent variables integrated out, and its interface."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(31)
    n = 250
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    e = rng.multivariate_normal([0, 0], [[1.0, 0.6], [0.6, 1.0]], size=n)
    d["s"] = (0.2 + 0.3 * d["x"] + 0.8 * d["z"] + e[:, 1] > 0).astype(int)
    d["y"] = np.where(d["s"] == 1, 1 + 0.7 * d["x"] + e[:, 0], np.nan)
    return d


KW = dict(prior_var=25.0, select_prior_var=25.0, sigma_prior=(2.0, 1.0))


@pytest.fixture(scope="module")
def fit(data):
    return sp.bayes_heckman(
        "y ~ x", data, select="s ~ x + z", draws=6000, burnin=500, seed=3, **KW
    )


def _log_post(th, data):
    """Written from the docstring, with no code of the sampler."""
    b, g, ls, z = th[:2], th[2:5], th[5], th[6]
    sig, rho = np.exp(ls), np.tanh(z)
    s = data["s"].to_numpy() == 1
    x, zz, y = (data[c].to_numpy() for c in ("x", "z", "y"))
    mu, zg = b[0] + b[1] * x, g[0] + g[1] * x + g[2] * zz
    r = (y[s] - mu[s]) / sig
    ll = stats.norm.logpdf(r).sum() - s.sum() * ls
    ll += special.log_ndtr((zg[s] + rho * r) / np.sqrt(1 - rho**2)).sum()
    ll += special.log_ndtr(-zg[~s]).sum()
    c, lw = np.sinh(z), 2 * ls - 2 * np.log(np.cosh(z))
    lp = -0.5 * (th[:5] @ th[:5]) / 25.0 - 0.5 * c * c + np.log(np.cosh(z))
    return ll + lp - 2 * lw - np.exp(-lw)


def test_posterior_by_importance_sampling(data, fit):
    start = np.array([1, 0.7, 0.2, 0.3, 0.8, 0.0, 0.5])
    opt = optimize.minimize(lambda t: -_log_post(t, data), start, method="BFGS")
    rng = np.random.default_rng(8)
    L = np.linalg.cholesky(1.3 * opt.hess_inv)
    nu, m = 8, 12000
    z = rng.standard_normal((m, 7)) / np.sqrt(rng.chisquare(nu, m) / nu)[:, None]
    th = opt.x + z @ L.T
    lq = -0.5 * (nu + 7) * np.log1p((z**2).sum(axis=1) / nu)
    lw = np.array([_log_post(t, data) for t in th]) - lq
    w = np.exp(lw - lw.max())
    w /= w.sum()
    assert 1 / (w @ w) > 4000  # effective size of the weighted sample
    own = np.column_stack([th[:, :5], np.exp(th[:, 5]), np.tanh(th[:, 6])])
    own = np.column_stack([own, own[:, 5] * own[:, 6]])
    mean = w @ own
    sd = np.sqrt(w @ (own - mean) ** 2)
    se = np.hypot(fit.table["mcse"].to_numpy(), sd * np.sqrt(w @ w))
    # eight comparisons, the long tail of rho mixes slowest
    assert np.abs((fit.table["mean"].to_numpy() - mean) / se).max() < 4
    assert fit.table["sd"].to_numpy() == pytest.approx(sd, rel=0.1)


def test_log_lik_matches_the_bivariate_normal(data, fit):
    ll = fit.log_lik(index=np.array([100]))[0]
    r = fit.draws.iloc[100]
    i = int(np.flatnonzero(data["s"] == 1)[0])
    j = int(np.flatnonzero(data["s"] == 0)[0])
    mu = r["Intercept"] + r["x"] * data["x"][i]
    zg = r["select:Intercept"] + r["select:x"] * data["x"] + r["select:z"] * data["z"]
    v = np.linspace(-zg[i], 9, 20001)
    S = [[r["sigma"] ** 2, r["lambda"]], [r["lambda"], 1.0]]
    pts = np.column_stack([np.full_like(v, data["y"][i] - mu), v])
    dens = np.trapezoid(stats.multivariate_normal([0, 0], S).pdf(pts), v)
    assert ll[i] == pytest.approx(np.log(dens), abs=1e-6)
    assert ll[j] == pytest.approx(stats.norm.logcdf(-zg[j]))


def test_near_the_maximum_likelihood_estimate(data, fit):
    ml = sp.heckman(data, "y", ["x"], "s", ["x", "z"], method="ml")
    assert fit.params["x"] == pytest.approx(float(ml.params["x"]), abs=0.05)


def test_conditional_mean(data, fit):
    """Monte Carlo average of the selected outcomes at one covariate value."""
    new = pd.DataFrame({"x": [0.5], "z": [-0.5]})
    rng = np.random.default_rng(1)
    d = fit.draws.iloc[rng.integers(0, len(fit.draws), 200000)]
    v = rng.standard_normal(200000)
    e = d["lambda"] * v + d["sigma"] * np.sqrt(1 - d["rho"] ** 2) * rng.normal(
        size=200000
    )
    zg = d["select:Intercept"] + 0.5 * d["select:x"] - 0.5 * d["select:z"]
    keep = (zg + v > 0).to_numpy()
    y = (d["Intercept"] + 0.5 * d["x"] + e).to_numpy()
    p = float(fit.predict(new, what="selection")[0])
    assert p == pytest.approx(keep.mean(), abs=0.01)
    # E[E(y | s=1)] over the draws differs from the pooled average only by the
    # (small) covariance of the probability with the mean
    c = float(fit.predict(new, what="conditional")[0])
    assert c == pytest.approx(y[keep].mean(), abs=0.03)


def test_selection_from_missing_outcomes_and_labels(data):
    kw = dict(draws=200, burnin=50, seed=1)
    a = sp.bayes_heckman("y ~ x", data, select="s ~ x + z", **kw)
    b = sp.bayes_heckman(
        "y ~ x", data.set_index(data.index.map(str)), select="~ x + z", **kw
    )
    # the outcome of an unselected row is not used, whatever it holds
    c = sp.bayes_heckman("y ~ x", data.fillna(99.0), select="s ~ x + z", **kw)
    assert a.draws.equals(b.draws)
    assert a.draws.equals(c.draws)
    assert a.n_obs == 250


def test_warns_without_an_exclusion(data):
    with pytest.warns(AssumptionWarning, match="normality of the errors alone"):
        sp.bayes_heckman("y ~ x", data, select="s ~ x", draws=50, burnin=20, seed=1)


def test_bad_input(data):
    with pytest.raises(DataInsufficient, match="both kinds"):
        sp.bayes_heckman("x ~ z", data.assign(s=1), select="s ~ z")
    with pytest.raises(MethodIncompatibility, match="have no outcome"):
        sp.bayes_heckman("y ~ x", data.assign(s=1), select="s ~ z")
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.bayes_heckman("y ~ x + w", data.assign(w=2 * data["x"]), select="s ~ z")
    with pytest.raises(MethodIncompatibility, match="0 or 1"):
        sp.bayes_heckman("y ~ x", data.assign(s=data["s"] * 2), select="s ~ z")
    with pytest.raises(MethodIncompatibility, match="sigma_prior"):
        sp.bayes_heckman("y ~ x", data, select="s ~ z", sigma_prior=(0, 1))
