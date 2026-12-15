"""Extensions of ``sp.bayes_mixed``: group effects in predictions, MRP, group
error variances, unit regressors, observation-level and t errors, samplers."""

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)


@pytest.fixture(scope="module")
def d():
    rng = np.random.default_rng(11)
    n = 240
    d = pd.DataFrame({"g": np.repeat(np.arange(24), 10), "x": rng.normal(size=n)})
    u = 0.8 * rng.normal(size=24)[d.g]
    d["y"] = 1 + 0.5 * d.x + u + rng.normal(size=n)
    d["b"] = (d.x * 0.7 + u + rng.logistic(size=n) > 0).astype(int)
    d["c"] = rng.poisson(np.exp(0.3 + 0.3 * d.x + 0.5 * u))
    d["z"] = stats.norm.ppf((d.g + 1) / 25)
    return d


def fit(d, y="b", family="logit", draws=400, burnin=300, **kw):
    kw.setdefault("seed", 3)
    return sp.bayes_mixed(
        f"{y} ~ x", d, group="g", family=family, draws=draws, burnin=burnin, **kw
    )


@pytest.fixture(scope="module")
def logit(d):
    return fit(d, random=["x"])


# ------------------------------------------------------------- old samplers

# last of 200 draws of release 1.52.0 for the same call
OLD = {
    ("b", "logit"): [0.12174091833316543, 0.9804684637704458, 0.04266712988531522],
    ("y", "normal"): [1.2351767980058257, 0.6896103822668324, 1.1204706913118925],
    ("c", "poisson"): [0.2225483277175904, 0.4131893944772511, 0.16985781158012436],
    ("c", "negbin"): [0.5163427003527176, 0.4045326823146304, 0.07509441947842334],
}


@pytest.mark.parametrize("y, family", OLD)
def test_earlier_samplers_reproduce_earlier_draws(d, y, family):
    kw = {"sampler": "metropolis"} if family == "logit" else {}
    got = fit(d, y, family, draws=200, burnin=200, random=["x"], **kw).draws.iloc[-1]
    np.testing.assert_allclose(got.iloc[:3], OLD[y, family], rtol=1e-6)


def _z(a, b, names):
    ta, tb = a.table.loc[names], b.table.loc[names]
    se = np.sqrt(ta["sd"] ** 2 / ta["ess"] + tb["sd"] ** 2 / tb["ess"])
    return ((ta["mean"] - tb["mean"]) / se).abs().max()


def test_polya_gamma_and_metropolis_share_the_posterior(d):
    new = fit(d, draws=4000, burnin=500)
    old = fit(d, draws=6000, burnin=1000, sampler="metropolis")
    assert "Polya-Gamma" in new.sampler and "Metropolis" in old.sampler
    assert _z(new, old, ["Intercept", "x", "var(Intercept)"]) < 4
    # what the new sampler is for
    v = "var(Intercept)"
    assert new.table.loc[v, "ess"] / 4000 > 2 * old.table.loc[v, "ess"] / 6000


def test_collapsed_normal_sampler_shares_the_posterior(d):
    a = fit(d, "y", "normal", draws=4000, random=["x"], re_prior=(4, 0.2))
    b = fit(
        d,
        "y",
        "normal",
        draws=4000,
        random=["x"],
        re_prior=(4, 0.2),
        sampler="collapsed",
    )
    names = ["Intercept", "x", "sigma2", "var(Intercept)", "var(x)"]
    assert _z(a, b, names) < 4


# ---------------------------------------------- group effects in predictions


def test_posterior_epred_adds_the_group_effects(d, logit):
    f = logit
    assert f.random_draws.shape == (400, 24, 2)
    b = f.random_draws
    X = np.column_stack([np.ones(len(d)), d.x])
    beta = f.draws[["Intercept", "x"]].to_numpy()
    fixed = beta @ X.T
    whole = fixed + np.einsum("snk,nk->sn", b[:, d.g], X)
    np.testing.assert_allclose(f.posterior_epred(d), special.expit(whole), rtol=1e-10)
    np.testing.assert_allclose(
        f.posterior_epred(d, include_random=False), special.expit(fixed), rtol=1e-10
    )
    np.testing.assert_allclose(f.posterior_linpred(d), whole, rtol=1e-9, atol=1e-12)
    # random_effects is the posterior mean of the same draws
    np.testing.assert_allclose(
        f.random_effects[["Intercept", "x"]], b.mean(axis=0), atol=1e-10
    )
    # rows in another order and a subset of the groups
    part = d.iloc[[200, 3, 57]]
    np.testing.assert_allclose(
        f.posterior_epred(part), special.expit(whole[:, [200, 3, 57]]), rtol=1e-10
    )


def test_groups_outside_the_sample(d, logit):
    new = pd.DataFrame({"g": [99] * 2, "x": [0.0, 1.0]})
    with pytest.raises(MethodIncompatibility, match="not in the estimation"):
        logit.posterior_epred(new)
    zero = logit.posterior_linpred(new, new_groups="zero")
    np.testing.assert_allclose(
        zero, logit.posterior_linpred(new, include_random=False), rtol=1e-12
    )
    many = pd.DataFrame({"g": np.arange(1000, 1400), "x": 0.0})
    u = logit.posterior_linpred(many, new_groups="sample") - (
        logit.draws["Intercept"].to_numpy()[:, None]
    )
    # N(0, D) draw by draw: 400 groups give each variance to 7 percent
    ratio = u.var(axis=1) / logit.draws["var(Intercept)"].to_numpy()
    assert ratio.mean() == pytest.approx(1.0, abs=0.02)
    # one group keeps one effect over its rows
    two = logit.posterior_linpred(new.assign(x=0.0), new_groups="sample")
    np.testing.assert_allclose(two[:, 0], two[:, 1])


def test_average_predictions_include_the_groups(d, logit):
    got = sp.avg_predictions(logit, newdata=d)
    draws = logit.posterior_epred(d).mean(axis=1)
    assert float(got["estimate"].iloc[0]) == pytest.approx(draws.mean(), rel=1e-12)
    assert float(got["conf_low"].iloc[0]) == pytest.approx(
        np.quantile(draws, 0.025), rel=1e-10
    )


def test_mrp_by_hand(d, logit):
    """Poststratified shares are population-weighted cell probabilities with
    the group effects, draw by draw."""
    cells = pd.DataFrame(
        {"g": np.repeat(np.arange(24), 2), "x": np.tile([-1.0, 1.0], 24)}
    )
    cells["N"] = np.arange(1, 49)
    res = sp.poststratify(logit, cells, by="g")
    p = logit.posterior_epred(cells)
    N = cells["N"].to_numpy().reshape(24, 2)
    share = (p.reshape(len(p), 24, 2) * N).sum(axis=2) / N.sum(axis=1)
    np.testing.assert_allclose(
        res.table.loc[[f"g={i}" for i in range(24)], "estimate"],
        share.mean(axis=0),
        rtol=1e-10,
    )
    total = p @ (cells["N"] / cells["N"].sum())
    assert res.table.loc["overall", "estimate"] == pytest.approx(total.mean())
    extra = pd.concat([cells, pd.DataFrame({"g": [77], "x": [0.0], "N": [1]})])
    with pytest.raises(MethodIncompatibility):
        sp.poststratify(logit, extra)
    sp.poststratify(logit, extra, new_groups="sample")


# ------------------------------------------------------------ new components


def test_group_error_variances_are_recovered():
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(12), 60)
    sigma2 = np.linspace(0.3, 6.0, 12)
    d = pd.DataFrame({"g": g, "x": rng.normal(size=720)})
    d["y"] = (
        1 + d.x + rng.normal(size=12)[g] + np.sqrt(sigma2[g]) * rng.normal(size=720)
    )
    f = fit(d, "y", "normal", error_variance="group", draws=800)
    got = f.group_sigma2["sigma2"].to_numpy()
    assert "sigma2" not in f.params.index
    # 60 rows a group: a relative standard error of sqrt(2 / 59) = 0.18
    np.testing.assert_allclose(np.log(got / sigma2), 0, atol=3.5 * 0.18)


def test_unit_regressors_are_interactions(d):
    """Delta holds the coefficients of the interactions with z. Its prior
    N(0, D / a) has the factor |D|^(-1) for the two columns (1, z), so with
    a -> 0 the model equals the one with a flat prior on the interactions and
    two more degrees of freedom for D at the same scale matrix."""
    a = fit(
        d,
        "y",
        "normal",
        random=["x"],
        unit_regressors=["z"],
        delta_prior=(0, 1e-4),
        re_prior=(4, 0.2),
        draws=4000,
    )
    b = sp.bayes_mixed(
        "y ~ x + z + x:z",
        d,
        group="g",
        random=["x"],
        re_prior=(6, 4 * 0.2 / 6),
        prior_var=1e4,
        draws=4000,
        burnin=300,
        seed=4,
    )
    assert list(a.params.index[:4]) == ["Intercept", "x", "z", "x:z"]
    assert _z(a, b, ["Intercept", "x", "z", "x:z", "var(Intercept)", "var(x)"]) < 4


def test_t_errors_approach_normal_errors_and_resist_outliers(d):
    many = fit(d, "y", "t", dof=1e6, draws=3000, re_prior=(3, 0.2))
    normal = fit(d, "y", "normal", draws=3000, re_prior=(3, 0.2))
    assert _z(many, normal, ["Intercept", "x", "sigma2", "var(Intercept)"]) < 4
    bad = d.copy()
    bad.loc[[5, 50, 150], "y"] += 40
    bad.loc[[5, 50, 150], "x"] += 4
    clean = normal.params["x"]
    robust = fit(bad, "y", "t", dof=4, draws=1000).params["x"]
    plain = fit(bad, "y", "normal", draws=1000).params["x"]
    assert abs(robust - clean) < 0.2 * abs(plain - clean)


def test_observation_errors_take_up_overdispersion():
    """Poisson-lognormal data: the variance of the row effect is recovered,
    and the mean count is the marginal one, exp(eta + sigma2 / 2)."""
    rng = np.random.default_rng(6)
    g = np.repeat(np.arange(30), 20)
    d = pd.DataFrame({"g": g, "x": rng.normal(size=600)})
    eta = 1 + 0.4 * d.x + 0.4 * rng.normal(size=30)[g]
    d["c"] = rng.poisson(np.exp(eta + 0.7 * rng.normal(size=600)))
    f = fit(d, "c", "poisson", obs_error=True, sigma2_prior=(2, 0.5), draws=1500)
    row = f.table.loc["sigma2"]
    assert abs(row["mean"] - 0.49) < 3 * row["sd"]
    idx = [0, 700, 1499]
    want = np.exp(
        f.posterior_linpred(d, idx) + 0.5 * f.draws["sigma2"].to_numpy()[idx][:, None]
    )
    np.testing.assert_allclose(f.posterior_epred(d, idx), want, rtol=1e-10)
    assert f.posterior_epred(d).mean() == pytest.approx(d.c.mean(), rel=0.05)


@pytest.mark.parametrize(
    "y, family, kw",
    [
        ("b", "logit", {}),
        ("y", "t", {}),
        ("y", "normal", {"error_variance": "group"}),
        ("y", "normal", {"unit_regressors": ["z"]}),
        ("c", "poisson", {"obs_error": True, "sigma2_prior": (4, 1.0)}),
    ],
    ids=["polya-gamma", "t", "group-variance", "unit-regressors", "obs-error"],
)
def test_new_samplers_continue_exactly(d, y, family, kw):
    kw = {**kw, "random": ["x"]}
    whole = fit(d, y, family, draws=60, burnin=30, **kw).draws
    part = fit(d, y, family, draws=20, burnin=30, **kw)
    more = sp.bayes_mixed(
        f"{y} ~ x", d, group="g", family=family, draws=40, continue_from=part, **kw
    )
    np.testing.assert_allclose(more.draws, whole, rtol=1e-8)


@pytest.mark.parametrize(
    "y, family, kw, text",
    [
        ("y", "normal", {"obs_error": True}, "obs_error"),
        ("b", "logit", {"error_variance": "group"}, "error_variance"),
        ("y", "normal", {"sampler": "metropolis"}, "sampler"),
        ("b", "logit", {"obs_error": True}, "sigma2_prior"),
        ("y", "normal", {"unit_regressors": ["x"]}, "vary within"),
    ],
)
def test_combinations_that_are_refused(d, y, family, kw, text):
    with pytest.raises(MethodIncompatibility, match=text):
        fit(d, y, family, draws=20, burnin=10, **kw)
