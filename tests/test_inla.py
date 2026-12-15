"""``sp.inla``: gaussian models in closed form, identities between models and
the checks on its input."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIError


@pytest.fixture(scope="module")
def groups():
    rng = np.random.default_rng(4)
    g = np.repeat(np.arange(12), 8)
    d = pd.DataFrame({"g": g, "x": rng.normal(size=96), "e": rng.uniform(1, 5, 96)})
    u = rng.normal(0, 0.6, 12)[g]
    d["y"] = 1.0 + 0.5 * d["x"] + u + rng.normal(0, 0.8, 96)
    d["n"] = rng.poisson(d["e"] * np.exp(0.2 + 0.3 * d["x"] + u))
    return d


IID = {"g": {"model": "iid", "prior": ("pc", 1, 0.05)}}


def test_gaussian_groups_against_exact_integration(groups):
    """y ~ N(X b, I/a + Z Z'/t + prior), integrated over (a, t)."""
    y = groups["y"].to_numpy()
    X = np.column_stack([np.ones(96), groups["x"]])
    Z = (groups["g"].to_numpy()[:, None] == np.arange(12)).astype(float)
    lam = -np.log(0.05)
    A, T = np.linspace(-0.8, 1.6, 25), np.linspace(-1.8, 6.0, 40)
    lp = np.empty((25, 40))
    post = np.empty((25, 40, 2, 2))
    for j, t in enumerate(T):
        for i, a in enumerate(A):
            V = np.eye(96) * np.exp(-a) + Z @ Z.T * np.exp(-t)
            Vi = np.linalg.inv(V)
            P = X.T @ Vi @ X + np.eye(2) / 1000.0
            b = np.linalg.solve(P, X.T @ Vi @ y)
            lp[i, j] = (
                -0.5 * np.linalg.slogdet(V)[1]
                - 0.5 * np.linalg.slogdet(P)[1]
                - 0.5 * (y @ Vi @ y - b @ P @ b)
                - 48 * np.log(2 * np.pi)
                - np.log(1000.0)
                + np.log(0.5)
                + a
                - 0.5 * np.exp(a)
                + np.log(lam / 2)
                - t / 2
                - lam * np.exp(-t / 2)
            )
            post[i, j, 0] = b
            post[i, j, 1] = np.diag(np.linalg.inv(P))
    w = np.exp(lp - lp.max())
    exact = lp.max() + np.log(w.sum() * (A[1] - A[0]) * (T[1] - T[0]))
    w /= w.sum()
    mean = np.einsum("ij,ijk->k", w, post[:, :, 0])
    var = np.einsum("ij,ijk->k", w, post[:, :, 1] + (post[:, :, 0] - mean) ** 2)
    f = sp.inla(
        "y ~ x",
        groups,
        effects=IID,
        family_prior=("gamma", 1, 0.5),
        intercept_prior_var=1000.0,
    )
    # the gaussian likelihood leaves only the grid over (a, t)
    assert f.log_marginal_likelihood == pytest.approx(exact, abs=0.005)
    assert np.abs((f.params.to_numpy() - mean) / np.sqrt(var)).max() < 2e-3
    assert f.std_errors.to_numpy() == pytest.approx(np.sqrt(var), rel=0.005)


def test_exposure_is_a_log_offset(groups):
    d = groups.assign(le=np.log(groups["e"]))
    a = sp.inla("n ~ x", d, effects=IID, family="poisson", exposure="e")
    b = sp.inla("n ~ x", d, effects=IID, family="poisson", offset="le")
    assert a.params.to_numpy() == pytest.approx(b.params.to_numpy(), abs=1e-6)
    assert a.std_errors.to_numpy() == pytest.approx(b.std_errors.to_numpy(), rel=1e-6)


def test_generic_precision_reproduces_iid(groups):
    gen = {
        "g": {
            "model": "generic",
            "precision": pd.DataFrame(np.eye(12)),
            "prior": IID["g"]["prior"],
        }
    }
    a = sp.inla("y ~ x", groups, effects=IID)
    b = sp.inla("y ~ x", groups, effects=gen)
    assert a.params.to_numpy() == pytest.approx(b.params.to_numpy(), abs=1e-8)
    assert a.log_marginal_likelihood == pytest.approx(
        b.log_marginal_likelihood, abs=1e-6
    )


def test_row_with_a_missing_outcome_is_predicted(groups):
    """A missing outcome leaves the fit of the others unchanged and gets the
    fitted value of its covariates."""
    d = groups.copy()
    extra = pd.DataFrame({"g": [3], "x": [0.7], "e": [1.0], "y": [np.nan], "n": [0]})
    d2 = pd.concat([d, extra], ignore_index=True)
    a = sp.inla("y ~ x", d, effects=IID)
    b = sp.inla("y ~ x", d2, effects=IID)
    assert b.params.to_numpy() == pytest.approx(a.params.to_numpy(), abs=1e-7)
    u = b.effects["g"].set_index("level").loc[3, "mean"]
    expect = b.params["Intercept"] + 0.7 * b.params["x"] + u
    assert b.fitted["mean"].iloc[-1] == pytest.approx(expect, abs=1e-6)


def test_row_labels_do_not_matter(groups):
    d = groups.set_index(pd.Index([f"r{i % 50}" for i in range(96)]))
    a = sp.inla("y ~ x", groups, effects=IID)
    b = sp.inla("y ~ x", d, effects=IID)
    assert b.params.to_numpy() == pytest.approx(a.params.to_numpy(), abs=1e-10)
    assert list(b.fitted.index) == list(d.index)


def test_sparse_and_dense_paths_agree():
    """450 groups take the sparse factorisation; the gaussian model with the
    variances held by tight priors has a closed form."""
    rng = np.random.default_rng(6)
    g = np.repeat(np.arange(450), 3)
    d = pd.DataFrame({"g": g, "x": rng.normal(size=1350)})
    d["y"] = 0.5 * d["x"] + rng.normal(0, 1, 450)[g] + rng.normal(0, 1, 1350)
    big = 1e7  # a gamma prior of mean one and relative sd 3e-4
    f = sp.inla(
        "y ~ x",
        d,
        effects={"g": {"model": "iid", "prior": ("gamma", big, big)}},
        family_prior=("gamma", big, big),
        intercept_prior_var=1000.0,
        integration="eb",
        strategy="gaussian",
    )
    X = np.column_stack([np.ones(1350), d["x"]])
    Zt = np.add.reduceat(X, np.arange(0, 1350, 3), axis=0)
    yt = np.add.reduceat(d["y"].to_numpy(), np.arange(0, 1350, 3))
    P = X.T @ X - Zt.T @ Zt / 4.0 + np.eye(2) / 1000.0
    b = np.linalg.solve(P, X.T @ d["y"].to_numpy() - Zt.T @ yt / 4.0)
    sd = np.sqrt(np.diag(np.linalg.inv(P)))
    assert f.params.to_numpy() == pytest.approx(b, abs=1e-4 * sd.min())
    assert f.std_errors.to_numpy() == pytest.approx(sd, rel=1e-3)
    u = (yt - Zt @ b) / 4.0
    assert f.effects["g"]["mean"].to_numpy() == pytest.approx(u, abs=1e-4)


def test_marginal_integrates_to_one_and_gives_the_interval(groups):
    f = sp.inla("n ~ x", groups, effects=IID, family="poisson", exposure="e")
    m = f.marginal("x")
    v, p = m.iloc[:, 0].to_numpy(), m.iloc[:, 1].to_numpy()
    assert np.trapezoid(p, v) == pytest.approx(1.0, abs=2e-3)
    inside = (v >= f.table.loc["x", "lower"]) & (v <= f.table.loc["x", "upper"])
    assert np.trapezoid(p[inside], v[inside]) == pytest.approx(0.95, abs=0.02)


def test_coverage_of_the_intervals():
    """Parameters drawn from the prior: 90% intervals of the slope cover it
    in 90% of the replications."""
    rng = np.random.default_rng(12)
    hit = 0
    R = 60
    for _ in range(R):
        g = np.repeat(np.arange(8), 5)
        x = rng.normal(size=40)
        b = rng.normal(size=2)
        tau = rng.gamma(4.0, 1 / 2.0)
        u = rng.normal(0, 1 / np.sqrt(tau), 8)[g]
        y = rng.poisson(np.exp(np.minimum(b[0] + b[1] * x + u, 12)))
        f = sp.inla(
            "y ~ x",
            pd.DataFrame({"g": g, "x": x, "y": y}),
            effects={"g": {"model": "iid", "prior": ("gamma", 4, 2)}},
            family="poisson",
            prior_var=1.0,
            intercept_prior_var=1.0,
            alpha=0.1,
            step=1.0,
        )
        hit += f.table.loc["x", "lower"] <= b[1] <= f.table.loc["x", "upper"]
    lo, hi = stats.binom.ppf([0.0005, 0.9995], R, 0.9)
    assert lo <= hit <= hi


@pytest.mark.parametrize(
    "change, text",
    [
        (dict(family="gamma"), "family"),
        (dict(strategy="exact"), "strategy"),
        (dict(effects={"g": {"model": "rw3"}}), "model"),
        (dict(effects={"g": {"model": "iid", "prior": ("uniform", 1)}}), "prior"),
        (dict(effects={"h": {"model": "iid"}}), "h"),
        (dict(prior_var=-1.0), "prior variances"),
    ],
)
def test_bad_options(groups, change, text):
    kw = {"effects": IID, **change}
    with pytest.raises(StatsPAIError, match=text):
        sp.inla("y ~ x", groups, **kw)


def test_graph_checks(groups):
    bad = {i: [i + 1] for i in range(12)}
    with pytest.raises(MethodIncompatibility):
        sp.inla("y ~ x", groups, effects={"g": {"model": "besag", "graph": bad}})
