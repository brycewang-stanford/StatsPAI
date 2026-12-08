"""The negative binomial log-likelihood near the Poisson boundary."""

import math

import numpy as np
import pytest

from statspai.regression.count import (
    _lgamma_ratio_excess,
    _nb1_loglik,
    _nb2_loglik,
    _poisson_loglik,
)


@pytest.mark.parametrize("r", [0.5, 3.0, 14.9, 15.0, 100.0, 1e4, 1e7, 1e10, 1e12])
@pytest.mark.parametrize("y", [0, 1, 5, 17, 300])
def test_lgamma_ratio_excess_matches_the_exact_sum(y, r):
    # for integer y, lgamma(y + r) - lgamma(r) - y log r = sum_{j<y} log1p(j/r)
    exact = math.fsum(math.log1p(j / r) for j in range(y))
    got = float(_lgamma_ratio_excess(np.array([float(y)]), r)[0])
    assert abs(got - exact) <= 1e-13 * max(1.0, abs(exact))


def _counts():
    rng = np.random.default_rng(7)
    y = rng.poisson(1.8, size=1200).astype(float)
    mu = np.full_like(y, y.mean())
    return y, mu


@pytest.mark.parametrize("a", [1e-6, 1e-7, 1e-8, 1e-10])
def test_nb2_minus_poisson_is_its_first_order_term(a):
    # at fixed mu, ll_NB2(alpha) - ll_Poisson = (alpha / 2) sum[(y - mu)^2 - y]
    # + O(alpha^2): the cancellation of the direct formula buried this
    # under 1e-5 of rounding at alpha 1e-7
    y, mu = _counts()
    first = 0.5 * a * float(np.sum((y - mu) ** 2 - y))
    diff = _nb2_loglik(y, mu, a) - _poisson_loglik(y, mu)
    assert diff == pytest.approx(first, rel=1e-4)


@pytest.mark.parametrize("d", [1e-6, 1e-8])
def test_nb1_minus_poisson_is_its_first_order_term(d):
    # NB1: ll(delta) - ll_Poisson = (delta / 2) sum[((y - mu)^2 - y) / mu]
    # + O(delta^2)
    y, mu = _counts()
    first = 0.5 * d * float(np.sum(((y - mu) ** 2 - y) / mu))
    diff = _nb1_loglik(y, mu, d) - _poisson_loglik(y, mu)
    assert diff == pytest.approx(first, rel=1e-4)
