"""Families of sp.fit_distribution: closed forms, scores, frozen laws."""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

RNG = np.random.default_rng(7)
SAMPLES = {
    "gamma": RNG.gamma(2.0, 3.0, 400),
    "lognormal": RNG.lognormal(0.5, 0.8, 400),
    "exponential": RNG.exponential(2.0, 400),
    "weibull": 4 * RNG.weibull(1.7, 400),
    "pareto": 2 * (1 + RNG.pareto(3.0, 400)),
    "beta": RNG.beta(2.0, 5.0, 400),
    "chi2": RNG.chisquare(4.0, 400),
    "logistic": RNG.logistic(1.0, 2.0, 400),
    "cauchy": RNG.standard_cauchy(400),
    "poisson": RNG.poisson(3.0, 400),
    "negative binomial": RNG.negative_binomial(2, 0.4, 400),
    "geometric": RNG.geometric(0.3, 400) - 1,
}


def _loglik(dist, value, x):
    law = {
        "exponential": lambda v: stats.expon(scale=1 / v).logpdf,
        "chi2": lambda v: stats.chi2(v).logpdf,
        "poisson": lambda v: stats.poisson(v).logpmf,
        "geometric": lambda v: stats.geom(v, loc=-1).logpmf,
    }[dist](value)
    return float(law(x).sum())


@pytest.mark.parametrize("dist", sorted(SAMPLES))
def test_fit_maximises_the_likelihood_of_the_frozen_law(dist):
    """Sum of the frozen scipy log density is the reported likelihood, and
    no nearby parameter value does better."""
    x = SAMPLES[dist]
    m = sp.fit_distribution(x, dist=dist)
    law = m.distribution
    dens = law.logpmf if hasattr(law.dist, "pmf") else law.logpdf
    assert dens(x).sum() == pytest.approx(m.loglik, rel=1e-10)
    assert m.aic == pytest.approx(2 * len(m.params) - 2 * m.loglik, rel=1e-12)
    p = np.array([0.2, 0.7])
    assert (m.cdf(m.ppf(p)) >= p - 1e-12).all()
    if len(m.params) == 1:
        free = m.params.index[0]
        with pytest.raises(MethodIncompatibility, match="every parameter"):
            sp.fit_distribution(x, dist=dist, fixed={free: float(m.params[free])})
        eps = 1e-4 * float(m.params[free])
        up, down = (_loglik(dist, float(m.params[free]) + s * eps, x) for s in (1, -1))
        assert max(up, down) < m.loglik
        assert abs(up - down) / (2 * eps) * float(m.se[free]) < 1e-3
        return
    for name in m.params.index:
        if (dist, name) == ("pareto", "scale"):
            continue  # at the edge of the support
        for f in (0.97, 1.03):
            other = sp.fit_distribution(
                x, dist=dist, fixed={name: float(m.params[name]) * f}
            )
            assert other.loglik < m.loglik


def test_closed_forms():
    x = SAMPLES["exponential"]
    m = sp.fit_distribution(x, "exponential")
    assert m.params.iloc[0] == pytest.approx(1 / x.mean(), rel=1e-10)
    assert m.se.iloc[0] == pytest.approx(1 / x.mean() / np.sqrt(len(x)), rel=1e-8)
    x = SAMPLES["pareto"]
    m = sp.fit_distribution(x, "pareto", fixed={"scale": 2.0})
    shape = len(x) / np.log(x / 2.0).sum()
    assert m.params["shape"] == pytest.approx(shape, rel=1e-8)
    assert m.se["shape"] == pytest.approx(shape / np.sqrt(len(x)), rel=1e-6)
    x = SAMPLES["lognormal"]
    m = sp.fit_distribution(x, "lognormal")
    np.testing.assert_allclose(m.params, [np.log(x).mean(), np.log(x).std()])


def test_bootstrap_ks_allows_for_the_estimated_parameters():
    """For the normal law the bootstrap p-value is Lilliefors'; the tabulated
    Kolmogorov p-value, which takes the parameters as given, is too large."""
    x = np.random.default_rng(3).standard_t(4, 60)
    out = sp.fit_distribution(x, "normal").ks_test(x, n_boot=499)
    target = lilliefors(x, pvalmethod="table")[1]
    assert 0.01 < target < 0.15
    assert out["pvalue_bootstrap"] == pytest.approx(target, abs=0.04)
    assert out["pvalue"] > 2 * target
    g = SAMPLES["gamma"]
    bad = sp.fit_distribution(g, "exponential").ks_test(g, n_boot=39)
    assert bad["pvalue_bootstrap"] == pytest.approx(1 / 40)


def test_refusals():
    with pytest.raises(MethodIncompatibility, match="beta"):
        sp.fit_distribution([0.2, 0.5, 1.4], "beta")
    with pytest.raises(MethodIncompatibility, match="fixed"):
        sp.fit_distribution(SAMPLES["gamma"], "gamma", fixed={"df": 3})
    with pytest.raises(MethodIncompatibility, match="continuous"):
        sp.fit_distribution(SAMPLES["poisson"], "poisson").ks_test([1, 2])
    with pytest.raises(DataInsufficient, match="overdispersed"):
        sp.fit_distribution([2, 3, 2, 3, 2, 3, 3, 2], "negative binomial")
