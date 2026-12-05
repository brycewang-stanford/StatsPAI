"""``sp.dispersiontest`` against R ``AER::dispersiontest``.

The data are the simulated overdispersed counts of
``tests/_book_dec05_count_data.counts`` (300 rows, written with
``DataFrame.to_csv``). Reference, R 4 with AER:

    d <- read.csv("t_counts.csv")
    m <- glm(y ~ x1 + x2, data = d, family = poisson,
             control = glm.control(epsilon = 1e-14, maxit = 100))
    dispersiontest(m, trafo = NULL)   # and trafo = 1, trafo = 2,
    dispersiontest(m, trafo = 2, alternative = "two.sided")

Tolerance 1e-8 relative: both sides refit the Poisson model, and the
statistic inherits the rounding of the two fitted-mean vectors.
"""

from __future__ import annotations

import pytest

import statspai as sp

from .._book_dec05_count_data import counts

# trafo -> (z statistic, one-sided p-value, estimate)
AER = {
    None: (4.31026724454903, 8.15286859570185e-06, 2.1019799447813),
    1: (4.31026724454903, 8.15286859570188e-06, 1.1019799447813),
    2: (4.61954410386177, 1.92292064158908e-06, 0.700594179966809),
}


@pytest.fixture(scope="module")
def poisson_fit():
    return sp.poisson("y ~ x1 + x2", data=counts())


@pytest.mark.parametrize("trafo", [None, 1, 2])
def test_dispersiontest_forms(poisson_fit, trafo):
    stat, pval, est = AER[trafo]
    out = sp.dispersiontest(poisson_fit, trafo=trafo)
    assert out["statistic"] == pytest.approx(stat, rel=1e-8)
    assert out["pvalue"] == pytest.approx(pval, rel=1e-6)
    assert out["estimate"] == pytest.approx(est, rel=1e-8)
    assert out["estimate_name"] == ("dispersion" if trafo is None else "alpha")


def test_dispersiontest_two_sided(poisson_fit):
    out = sp.dispersiontest(poisson_fit, trafo=2, alternative="two.sided")
    assert out["pvalue"] == pytest.approx(3.84584128317816e-06, rel=1e-6)


def test_dispersiontest_callable_trafo_equals_numeric(poisson_fit):
    # identity: trafo = mu^2 written as a function is the trafo = 2 form
    a = sp.dispersiontest(poisson_fit, trafo=lambda mu: mu**2)
    b = sp.dispersiontest(poisson_fit, trafo=2)
    assert a["statistic"] == pytest.approx(b["statistic"], rel=1e-12)


def test_dispersiontest_glm_poisson_same_as_poisson(poisson_fit):
    g = sp.glm("y ~ x1 + x2", data=counts(), family="poisson")
    assert sp.dispersiontest(g)["statistic"] == pytest.approx(
        sp.dispersiontest(poisson_fit)["statistic"], rel=1e-7
    )
