"""``sp.bayes_mvn`` against posteriors obtained by integration."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _data(n=14, seed=5):
    rng = np.random.default_rng(seed)
    S = np.array([[1.0, 0.6, 0.3], [0.6, 1.4, 0.8], [0.3, 0.8, 1.9]])
    e = rng.multivariate_normal(np.zeros(3), S, size=n)
    d = pd.DataFrame({"id": np.repeat(np.arange(n), 3), "t": np.tile([0, 1, 2], n)})
    d["y"] = 1 + 0.5 * d["t"] + e.ravel()
    return d


R0 = np.array([[1.0, 0.2, 0.0], [0.2, 1.5, 0.3], [0.0, 0.3, 2.0]])


def _grid_posterior(Y, nu0, S0, var):
    """Sigma integrated out in closed form: the posterior of the two
    coefficients is proportional to |S0 + E'E|^{-(nu0+n)/2} times the prior."""
    n, T = Y.shape
    t = np.arange(T)
    b0, b1 = np.linspace(-1.5, 3.5, 161), np.linspace(-1.0, 2.0, 161)
    lp = np.empty((161, 161))
    post_S = np.empty((161, 161, T, T))
    for i, a in enumerate(b0):
        mu = a + b1[:, None] * t
        E = Y[None] - mu[:, None, :]
        A = S0 + np.einsum("bsi,bsj->bij", E, E)
        lp[i] = -0.5 * (nu0 + n) * np.linalg.slogdet(A)[1]
        lp[i] -= 0.5 * (a**2 + b1**2) / var
        post_S[i] = A / (nu0 + n - T - 1)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    return (
        w.sum(axis=1) @ b0,
        w.sum(axis=0) @ b1,
        np.einsum("ij,ijkl->kl", w, post_S),
        np.sqrt(w.sum(axis=0) @ b1**2 - (w.sum(axis=0) @ b1) ** 2),
    )


def test_posterior_by_integration():
    d = _data()
    a, b, S, sd = _grid_posterior(d["y"].to_numpy().reshape(-1, 3), 5, R0, 4.0)
    fit = sp.bayes_mvn(
        "y ~ t",
        d,
        id="id",
        time="t",
        prior_var=4.0,
        sigma_prior=(5, R0),
        draws=5000,
        burnin=200,
        seed=1,
    )
    exact = np.array([a, b, S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2]])
    z = (fit.table["mean"].to_numpy() - exact) / fit.table["mcse"].to_numpy()
    assert np.abs(z).max() < 4
    assert fit.std_errors["t"] == pytest.approx(sd, rel=0.04)
    assert fit.covariance.to_numpy() == pytest.approx(S, abs=0.08)


def test_missing_occasions_by_integration():
    """Two occasions, some subjects seen only once. With the mean known to be
    (almost) zero, integrate over the covariance by importance sampling from
    the posterior of the complete pairs."""
    rng = np.random.default_rng(2)
    Y = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 2]], size=24)
    d = pd.DataFrame({"id": np.repeat(np.arange(24), 2), "t": np.tile([1, 2], 24)})
    d["y"] = Y.ravel()
    d = d[~((d["t"] == 2) & (d["id"] >= 14))]
    nu, S0 = 4.0, np.eye(2)
    draws = stats.invwishart(nu + 14, S0 + Y[:14].T @ Y[:14]).rvs(
        40_000, random_state=3
    )
    lw = -0.5 * (10 * np.log(draws[:, 0, 0]) + (Y[14:, 0] ** 2).sum() / draws[:, 0, 0])
    w = np.exp(lw - lw.max())
    w /= w.sum()
    exact = np.einsum("d,dij->ij", w, draws)
    fit = sp.bayes_mvn(
        "y ~ 1",
        d,
        id="id",
        time="t",
        prior_var=1e-8,
        sigma_prior=(nu, S0),
        draws=5000,
        burnin=200,
        seed=4,
    )
    assert fit.model_info["missing_occasions"] == 10
    for nm, v in zip(fit.params.index[1:], exact[np.triu_indices(2)]):
        row = fit.table.loc[nm]
        se = np.hypot(row["mcse"], row["sd"] * np.sqrt(w @ w))
        assert abs(row["mean"] - v) < 4 * se


def test_missing_outcome_and_absent_row_are_the_same():
    d = _data(20)
    gone = d.drop(index=[5, 17])
    nan = d.copy()
    nan.loc[[5, 17], "y"] = np.nan
    kw = dict(id="id", time="t", draws=200, burnin=50, seed=3)
    a = sp.bayes_mvn("y ~ t", gone, **kw)
    b = sp.bayes_mvn("y ~ t", nan, **kw)
    assert a.draws.to_numpy() == pytest.approx(b.draws.to_numpy(), rel=1e-8)


def test_log_lik_is_the_density_of_the_observed_vector():
    d = _data(8).drop(index=[4])
    fit = sp.bayes_mvn("y ~ t", d, id="id", time="t", draws=20, burnin=20, seed=1)
    ll = fit.log_lik()
    r = fit.draws.iloc[7]
    S = fit._sigmas()[7]
    mu = r["Intercept"] + r["t"] * np.arange(3)
    y0 = d.loc[d["id"] == 0, "y"].to_numpy()
    assert ll[7, 0] == pytest.approx(stats.multivariate_normal(mu, S).logpdf(y0))
    y1 = d.loc[d["id"] == 1, "y"].to_numpy()
    k = [0, 2]
    part = stats.multivariate_normal(mu[k], S[np.ix_(k, k)]).logpdf(y1)
    assert ll[7, 1] == pytest.approx(part)


def test_string_index_and_predict():
    d = _data(12)
    d2 = d.set_index(pd.Index([f"r{i}" for i in range(36)]))
    kw = dict(id="id", time="t", draws=100, burnin=50, seed=3)
    a, b = sp.bayes_mvn("y ~ t", d, **kw), sp.bayes_mvn("y ~ t", d2, **kw)
    assert a.draws.equals(b.draws)
    assert list(b.predict(what="interval").index) == list(d2.index)
    new = pd.DataFrame({"t": [5.0]})
    expect = a.params["Intercept"] + 5 * a.params["t"]
    assert a.predict(new)[0] == pytest.approx(expect)


def test_continued_chain_is_one_long_chain():
    d = _data(12)
    kw = dict(id="id", time="t", seed=3, chains=2)
    whole = sp.bayes_mvn("y ~ t", d, draws=150, burnin=50, **kw)
    part = sp.bayes_mvn("y ~ t", d, draws=100, burnin=50, **kw)
    more = sp.bayes_mvn("y ~ t", d, id="id", time="t", draws=50, continue_from=part)
    assert more.draws.to_numpy() == pytest.approx(whole.draws.to_numpy())


def test_bad_input():
    d = _data(10)
    with pytest.raises(MethodIncompatibility, match="repeated pairs"):
        sp.bayes_mvn("y ~ t", pd.concat([d, d]), id="id", time="t")
    with pytest.raises(DataInsufficient, match="distinct value"):
        sp.bayes_mvn("y ~ 1", d[d["t"] == 0], id="id", time="t")
    with pytest.raises(DataInsufficient, match="no subject is observed at both"):
        half = d[((d["id"] < 5) & (d["t"] < 2)) | ((d["id"] >= 5) & (d["t"] == 2))]
        sp.bayes_mvn("y ~ 1", half, id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.bayes_mvn("y ~ t + t2", d.assign(t2=2 * d["t"]), id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="sigma_prior"):
        sp.bayes_mvn("y ~ t", d, id="id", time="t", sigma_prior=(1, np.eye(3)))


def test_wishart_prior_of_the_precision():
    """With one nearly uninformative subject pair the prior is returned:
    E[Sigma] = scale / (df - T - 1)."""
    d = pd.DataFrame({"id": [0, 0, 1, 1], "t": [0, 1, 0, 1], "y": [0.1, -0.1, 0, 0.1]})
    S0 = np.array([[400.0, 100.0], [100.0, 900.0]])
    fit = sp.bayes_mvn(
        "y ~ 1",
        d,
        id="id",
        time="t",
        prior_var=1e-6,
        sigma_prior=(20, S0),
        draws=6000,
        burnin=50,
        seed=2,
    )
    Y = d["y"].to_numpy().reshape(2, 2)
    exact = (S0 + Y.T @ Y) / (20 + 2 - 2 - 1)
    z = fit.params.to_numpy()[1:] - exact[np.triu_indices(2)]
    assert np.abs(z / fit.table["mcse"].to_numpy()[1:]).max() < 4
