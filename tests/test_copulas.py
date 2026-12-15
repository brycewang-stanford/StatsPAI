"""Copulas: defining identities, simulation and errors."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from statspai.copulas import copula, copula_fit, pseudo_observations, tail_dependence
from statspai.exceptions import DataInsufficient, MethodIncompatibility

LAWS = {
    "gaussian": dict(corr=0.6),
    "t": dict(corr=0.4, dof=3),
    "clayton": dict(theta=2.0),
    "gumbel": dict(theta=1.8),
    "frank": dict(theta=5.0),
    "joe": dict(theta=2.0),
}


def law(name, **extra):
    return copula(name, **LAWS[name], **extra)


@pytest.mark.parametrize("name", list(LAWS))
@pytest.mark.parametrize("survival", [False, True])
def test_density_is_the_derivative_of_the_distribution(name, survival):
    c = law(name, survival=survival)
    h = 1e-4
    for u, v in ((0.3, 0.6), (0.85, 0.7), (0.15, 0.1)):
        corners = [[u + a, v + b] for a in (h, -h) for b in (h, -h)]
        f = c.cdf(corners)
        mixed = (f[0] - f[1] - f[2] + f[3]) / (4 * h**2)
        assert c.pdf([u, v]) == pytest.approx(mixed, rel=2e-5)
    # margins are uniform
    np.testing.assert_allclose(c.cdf([[0.37, 1.0], [1.0, 0.81]]), [0.37, 0.81])


@pytest.mark.parametrize("name", list(LAWS))
def test_kendalls_tau_is_its_definition(name):
    c = law(name)
    # tau = 4 E[C(U, V)] - 1, by simulation: sd of C(U, V) is about 0.3
    u = c.rvs(20000, seed=3)
    by_simulation = 4 * np.mean(c.cdf(u[:1000])) - 1
    assert c.tau() == pytest.approx(by_simulation, abs=4 * 4 * 0.3 / np.sqrt(1000))
    sample = stats.kendalltau(u[:, 0], u[:, 1])[0]
    assert c.tau() == pytest.approx(sample, abs=0.02)
    assert stats.kstest(u[:, 0], "uniform").pvalue > 1e-3


@pytest.mark.parametrize("name", ["clayton", "gumbel", "joe", "frank"])
def test_closed_forms(name):
    t = LAWS[name]["theta"]
    u, v = 0.3, 0.6
    want = {
        "clayton": (u**-t + v**-t - 1) ** (-1 / t),
        "gumbel": np.exp(-(((-np.log(u)) ** t + (-np.log(v)) ** t) ** (1 / t))),
        "joe": 1 - ((1 - u) ** t + (1 - v) ** t - ((1 - u) * (1 - v)) ** t) ** (1 / t),
        "frank": -np.log1p(np.expm1(-t * u) * np.expm1(-t * v) / np.expm1(-t)) / t,
    }[name]
    assert law(name).cdf([u, v]) == pytest.approx(want, rel=1e-12)
    if name != "frank":
        tail = law(name).tail_dependence()
        limit = 2 ** (-1 / t) if name == "clayton" else 2 - 2 ** (1 / t)
        assert tail["lower" if name == "clayton" else "upper"] == pytest.approx(limit)
        turned = law(name, survival=True).tail_dependence()
        assert turned["upper" if name == "clayton" else "lower"] == pytest.approx(limit)


def test_trivariate_margins_and_mass():
    c = copula("clayton", 2.0, dim=3)
    pair = copula("clayton", 2.0)
    assert c.cdf([0.3, 0.6, 1.0]) == pytest.approx(pair.cdf([0.3, 0.6]))
    got = integrate.quad(lambda w: c.pdf([0.3, 0.6, w]).item(), 0, 1)[0]
    assert got == pytest.approx(pair.pdf([0.3, 0.6]), rel=1e-7)


def test_built_from_tau():
    for name in ("clayton", "gumbel", "frank", "joe", "gaussian"):
        assert copula(name, tau=0.4).tau() == pytest.approx(0.4, abs=1e-8)


def test_mixture_is_the_weighted_sum():
    mix = copula(["clayton", "gumbel"], [2.0, 1.8], weights=[0.3, 0.7])
    u = [[0.2, 0.5], [0.9, 0.7]]
    want = 0.3 * law("clayton").pdf(u) + 0.7 * law("gumbel").pdf(u)
    np.testing.assert_allclose(mix.pdf(u), want)
    tail = mix.tail_dependence()
    assert tail["lower"] == pytest.approx(0.3 * 2**-0.5)
    assert tail["upper"] == pytest.approx(0.7 * (2 - 2 ** (1 / 1.8)))


@pytest.mark.parametrize(
    "name, method", [("clayton", "mpl"), ("frank", "itau"), ("gaussian", "irho")]
)
def test_standard_errors_by_simulation(name, method):
    c = law(name)
    truth = LAWS[name].get("theta", 0.6)
    est, se = [], []
    for r in range(120):
        fit = copula_fit(stats.norm.ppf(c.rvs(200, seed=r)), name, method)
        est.append(fit.params.iloc[0])
        se.append(fit.se.iloc[0])
    est, se = np.array(est), np.array(se)
    # 120 replications: the sd is known to 6.5%, coverage to 2%
    assert se.mean() == pytest.approx(est.std(), rel=0.22)
    assert np.mean(np.abs(est - truth) < 1.96 * se) > 0.88


def test_inference_for_margins_uses_the_fitted_margins():
    z = copula("gumbel", 2.0).rvs(1500, seed=1)
    x = np.column_stack([stats.norm.ppf(z[:, 0], 2, 3), stats.norm.ppf(z[:, 1])])
    fit = copula_fit(x, "gumbel", "ifm", margins="normal")
    u = stats.norm.cdf((x - x.mean(axis=0)) / x.std(axis=0))
    direct = copula_fit(u, "gumbel", "ml")
    assert fit.params.iloc[0] == pytest.approx(direct.params.iloc[0], rel=1e-6)
    assert abs(fit.params.iloc[0] - 2.0) < 4 * fit.se.iloc[0]
    sim = fit.simulate(4000, seed=2)
    np.testing.assert_allclose(np.mean(sim, axis=0), x.mean(axis=0), atol=0.3)


def test_ranks_are_all_that_matters():
    x = pd.DataFrame(law("gumbel").rvs(300, seed=4), columns=["a", "b"])
    a = copula_fit(x, "gumbel")
    b = copula_fit(pd.DataFrame({"a": np.exp(5 * x.a), "b": x.b**3}), "gumbel")
    assert a.params.iloc[0] == pytest.approx(b.params.iloc[0], rel=1e-12)
    u = pseudo_observations(x)
    np.testing.assert_allclose(np.sort(u["a"]), np.arange(1, 301) / 301)
    assert list(u.columns) == ["a", "b"]


def test_survival_fit_is_the_fit_of_the_reflected_data():
    x = law("clayton").rvs(400, seed=5)
    a = copula_fit(1 - x, "clayton", survival=True)
    b = copula_fit(x, "clayton")
    assert a.params.iloc[0] == pytest.approx(b.params.iloc[0], rel=1e-6)
    assert a.copula.tail_dependence()["upper"] > 0.6


def test_empirical_tail_dependence():
    x = law("clayton").rvs(40000, seed=6)
    low = tail_dependence(x, "lower", k=400)
    assert low.iloc[0, 1] == pytest.approx(2**-0.5, abs=0.07)  # binomial sd 0.023
    assert tail_dependence(x, "upper", k=400).iloc[0, 1] < 0.1
    assert low.iloc[0, 0] == 1


def test_errors():
    x = law("clayton").rvs(100, seed=7)
    with pytest.raises(MethodIncompatibility):
        copula("clayton", -1.0)
    with pytest.raises(MethodIncompatibility):
        copula("plackett", 2.0)
    with pytest.raises(MethodIncompatibility):
        copula("gaussian", corr=[[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]])
    with pytest.raises(MethodIncompatibility):
        copula_fit(x, "clayton", "bayes")
    with pytest.raises(MethodIncompatibility):
        copula_fit(x * 3, "clayton", "ml")  # not uniform
    with pytest.raises((DataInsufficient, MethodIncompatibility)):
        copula_fit(x[:, :1], "clayton")
    x[3, 0] = np.nan
    with pytest.raises(DataInsufficient):
        copula_fit(x, "clayton")
