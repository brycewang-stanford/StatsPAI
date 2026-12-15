"""``sp.bayes_gam``: posteriors known by integration, and its interface."""

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, special

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _within_mc(fit, name, exact, sds=4.0):
    row = fit.table.loc[name]
    assert abs(row["mean"] - exact) < sds * row["mcse"]


@pytest.fixture(scope="module")
def curve():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 1, 60))
    d = pd.DataFrame({"x": x, "z": rng.normal(size=60)})
    d["y"] = 1 + 0.4 * d["z"] + np.sin(6 * x) + rng.normal(0, 0.4, 60)
    return d


@pytest.fixture(scope="module")
def fitted(curve):
    return sp.bayes_gam("y ~ z + s(x, k=8)", curve, draws=2500, burnin=300, seed=2)


def test_gaussian_smooth_against_integration(curve, fitted):
    """Given (sigma, sd) the model is linear and normal, so the posterior is
    a two-dimensional integral. The prior covariance of the curve is written
    out here from the documentation, not taken from the sampler."""
    base = sp.gam("y ~ z + s(x, k=8)", curve, lambda_=1.0)
    sm = base._smooths[0]
    B = sm.term_design(curve)
    S = sm.root.T @ sm.root
    ev, U = np.linalg.eigh(S)
    G = U[:, 1:] @ np.diag(1 / ev[1:]) @ U[:, 1:].T
    K = B @ G @ B.T
    K /= np.mean(np.diag(K))
    line = B @ U[:, 0]
    line /= np.sqrt(np.mean(line**2))
    y, z = curve["y"].to_numpy(), curve["z"].to_numpy()
    n, sy = len(y), y.std(ddof=1)
    fixed = (2.5 * sy) ** 2 * (
        np.outer(line, line) + np.outer(z, z) / z.var(ddof=1)
    ) + 1e6 * np.ones((n, n))
    ls, lf = np.linspace(-1.35, -0.3, 22), np.linspace(-3.0, 2.2, 32)
    lp, bz, cur = (np.empty((22, 32)) for _ in range(3))
    for i, a in enumerate(ls):
        for j, b in enumerate(lf):
            F = fixed + np.exp(2 * b) * K
            c = linalg.cho_factor(F + np.exp(2 * a) * np.eye(n), lower=True)
            r = linalg.cho_solve(c, y)
            lp[i, j] = (
                -0.5 * y @ r
                - np.log(np.diag(c[0])).sum()
                - (np.exp(a) + np.exp(b)) / sy
                + a
                + b
            )
            bz[i, j] = (2.5 * sy) ** 2 / z.var(ddof=1) * (z @ r)
            cur[i, j] = F[10] @ r
    w = np.exp(lp - lp.max())
    w /= w.sum()
    _within_mc(fitted, "z", (w * bz).sum())
    _within_mc(fitted, "sigma", (w * np.exp(ls)[:, None]).sum())
    _within_mc(fitted, "sd:s(x)", (w * np.exp(lf)).sum())
    eta = fitted.posterior_linpred()[:, 10]
    se = eta.std(ddof=1) / np.sqrt(len(eta) / 4)
    assert abs(eta.mean() - (w * cur).sum()) < 4 * se


def test_random_intercepts_by_quadrature():
    """bs='re' with binary outcomes: each group is a one-dimensional
    integral given the constant and the sd."""
    rng = np.random.default_rng(8)
    g = np.repeat(np.arange(10), 6)
    p = special.expit(0.3 + rng.normal(0, 1, 10)[g])
    d = pd.DataFrame({"g": [f"g{i}" for i in g], "y": rng.binomial(1, p)})
    fit = sp.bayes_gam(
        "y ~ s(g, bs='re')", d, family="binomial", draws=3000, burnin=300, seed=5
    )
    k = np.bincount(g, d["y"])
    nodes, w = np.polynomial.hermite_e.hermegauss(40)
    lw = np.log(w / w.sum())
    a, t = np.linspace(-3, 3.5, 45), np.linspace(-4, 1.6, 50)
    lp = np.empty((45, 50))
    for j, s in enumerate(np.exp(t)):
        eta = a[:, None] + s * nodes
        ll = k[:, None, None] * eta - 6 * np.logaddexp(0, eta)
        lp[:, j] = special.logsumexp(ll + lw, axis=2).sum(axis=0) - s + t[j]
    q = np.exp(lp - lp.max())
    q /= q.sum()
    _within_mc(fit, "Intercept", (q.sum(axis=1) @ a))
    _within_mc(fit, "sd:s(g)", (q.sum(axis=0) @ np.exp(t)))


def test_partial_and_predict_agree(curve, fitted):
    part = fitted.partial("s(x)", grid=curve["x"].to_numpy())
    mean = fitted.predict(curve, what="linear")
    whole = part["fit"] + fitted.params["Intercept"] + fitted.params["z"] * curve["z"]
    assert mean == pytest.approx(whole.to_numpy(), abs=1e-8)
    band = fitted.predict(what="interval")
    assert (band["lower"] < band["mean"]).all() and (band["mean"] < band["upper"]).all()
    assert band["mean"].to_numpy() == pytest.approx(mean, abs=1e-10)


def test_curve_is_recovered(curve, fitted):
    part = fitted.partial("s(x)", grid=np.linspace(0.05, 0.95, 40))
    truth = np.sin(6 * part["x"])
    truth -= np.sin(6 * curve["x"]).mean()
    inside = (part["lower"] < truth) & (truth < part["upper"])
    assert inside.mean() > 0.8
    assert np.corrcoef(part["fit"], truth)[0, 1] > 0.97


def test_continuing_a_run(curve):
    a = sp.bayes_gam("y ~ s(x, k=6)", curve, draws=200, burnin=100, seed=1)
    b = sp.bayes_gam("y ~ s(x, k=6)", curve, draws=100, continue_from=a)
    whole = sp.bayes_gam("y ~ s(x, k=6)", curve, draws=300, burnin=100, seed=1)
    assert len(b.draws) == 300
    assert b.draws.iloc[:200].to_numpy() == pytest.approx(a.draws.to_numpy())
    assert b.draws.to_numpy() == pytest.approx(whole.draws.to_numpy(), rel=1e-6)


def test_missing_rows_labels_and_units(curve):
    d = curve.copy()
    d.loc[5, "z"] = np.nan
    d.index = [f"i{k}" for k in range(60)]
    fit = sp.bayes_gam("y ~ z + s(x, k=6)", d, draws=300, burnin=100, seed=1)
    assert fit.n_obs == 59
    assert list(fit.predict(what="interval").index) == [i for i in d.index if i != "i5"]
    # the priors are in units of the outcome: rescaling it rescales the draws
    # (1e-4: the proposal is tuned to a mode found by an iterative search)
    big = sp.bayes_gam(
        "y ~ z + s(x, k=6)", d.assign(y=d["y"] * 1000), draws=300, burnin=100, seed=1
    )
    assert big.draws["sigma"].to_numpy() == pytest.approx(
        1000 * fit.draws["sigma"].to_numpy(), rel=1e-4
    )
    assert big.draws["z"].to_numpy() == pytest.approx(
        1000 * fit.draws["z"].to_numpy(), rel=1e-4, abs=1e-2
    )


def test_bad_input(curve):
    with pytest.raises(MethodIncompatibility, match="family"):
        sp.bayes_gam("y ~ s(x)", curve, family="gamma")
    with pytest.raises(MethodIncompatibility, match="no smooth"):
        sp.bayes_gam("y ~ x", curve)
    with pytest.raises(DataInsufficient, match="does not vary"):
        sp.bayes_gam("y ~ s(x)", curve.assign(y=1.0))
    with pytest.raises(MethodIncompatibility, match="no smooth term"):
        sp.bayes_gam("y ~ s(x, k=6)", curve, draws=50, burnin=20, seed=1).partial("q")
