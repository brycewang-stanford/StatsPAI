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


# --- the shared module used by _negbin (joint MLE) and the zero-inflated /
# hurdle likelihoods -------------------------------------------------------


@pytest.mark.parametrize("r", [0.7, 2.5, 14.0, 40.0, 1e3])
def test_nb_log_pmf_matches_scipy_away_from_the_boundary(r):
    from scipy import stats

    from statspai.regression._nb_loglik import nb_log_pmf

    y = np.arange(0.0, 40.0)
    mu = 3.2
    ref = stats.nbinom.logpmf(y, r, r / (r + mu))
    assert np.allclose(nb_log_pmf(y, mu, r), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("r", [1e6, 1e10, 1e12])
def test_nb_log_pmf_zero_is_its_series(r):
    # -r log1p(x) = -mu + mu x / 2 - mu x^2 / 3 + ..., x = mu / r
    from statspai.regression._nb_loglik import nb_log_pmf_zero

    mu = np.array([0.3, 2.0, 7.5])
    x = mu / r
    series = -mu + mu * x / 2.0 - mu * x * x / 3.0
    # four units in the last place; Windows' log1p is one unit off at 7.5
    assert np.allclose(nb_log_pmf_zero(mu, r), series, rtol=1e-15, atol=0)


def test_zinb_count_density_reaches_the_poisson_limit():
    # the zero-inflated / hurdle NB2 density at alpha = 1e-10 (its floor):
    # NB2 - Poisson = (alpha / 2) [(y - mu)^2 - y] + O(alpha^2); the direct
    # formula was off by up to 3e-5 per observation there (9e-3 in the sum)
    from scipy import stats

    from statspai.regression.zeroinflated import _log_nb2_pmf

    y, mu = _counts()
    a = 1e-10
    diff = float(np.sum(_log_nb2_pmf(y, mu, a) - stats.poisson.logpmf(y, mu)))
    first = 0.5 * a * float(np.sum((y - mu) ** 2 - y))
    assert diff == pytest.approx(first, rel=1e-4)


@pytest.mark.parametrize("a", [0.5, 1e-3, 1e-7, 1e-12])
def test_nb2_complex_step_matches_the_real_likelihood(a):
    # the joint-MLE polish and the zinb / hurdle Newton step differentiate
    # these likelihoods by complex step; numpy's complex log1p loses the
    # relative accuracy of a small argument, which put 2e-4 into the value
    # (and the ln alpha score) at alpha 1e-12
    from statspai.regression._negbin import _nb2_scores_hessian, nb2_obs_loglik
    from statspai.regression._optim_helpers import complex_step_scores

    rng = np.random.default_rng(3)
    n = 400
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.poisson(np.exp(0.4 + 0.3 * X[:, 1])).astype(float)
    off = np.zeros(n)
    theta = np.array([0.4, 0.3, np.log(a)])

    real = nb2_obs_loglik(theta, y, X, off)
    cplx = np.real(nb2_obs_loglik(theta.astype(complex), y, X, off))
    assert np.max(np.abs(cplx - real)) <= 1e-13 * np.max(np.abs(real))

    cs = complex_step_scores(lambda t: nb2_obs_loglik(t, y, X, off), theta)
    analytic, _ = _nb2_scores_hessian(theta, y, X, off, np.ones(n))
    # beta scores: analytic (y - mu) x / (1 + alpha mu) at any alpha
    assert np.allclose(cs[:, :2], analytic[:, :2], rtol=1e-12, atol=1e-13)
    # ln alpha score: alpha * dl/dalpha -> (alpha / 2) [(y - mu)^2 - y]
    if a <= 1e-7:
        mu = np.exp(X @ theta[:2])
        first = 0.5 * a * ((y - mu) ** 2 - y)
        scale = np.max(np.abs(first))
        assert np.max(np.abs(cs[:, 2] - first)) <= 1e-3 * scale
    else:
        assert np.allclose(cs[:, 2], analytic[:, 2], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("m", [1e8, 1e10, 1e12])
def test_nb2_size_derivatives_reach_their_leading_terms(m):
    # dl/dm = [y - (y - mu)^2] / (2 m^2) + O(m^-3), d2l/dm2 its m-derivative;
    # the digamma / trigamma differences lost eps * m^2 of relative accuracy
    from statspai.regression._nb_loglik import nb2_size_derivatives

    y = np.array([0.0, 1.0, 3.0, 7.0, 25.0])
    mu = np.array([0.4, 1.5, 3.0, 2.5, 18.0])  # y - (y - mu)^2 != 0
    lead = (y - (y - mu) ** 2) / (2.0 * m * m)
    d1, d2 = nb2_size_derivatives(y, mu, np.full_like(y, m))
    assert np.allclose(d1, lead, rtol=1e-6, atol=0)
    assert np.allclose(d2, -2.0 * lead / m, rtol=1e-6, atol=0)


@pytest.mark.parametrize("m", [14.0, 15.0, 16.0, 200.0])
def test_nb2_size_derivatives_agree_across_the_branch_point(m):
    # the direct digamma form is accurate at moderate m; the rearranged form
    # takes over at m = 15
    from scipy import special

    from statspai.regression._nb_loglik import nb2_size_derivatives

    y = np.arange(0.0, 30.0)
    mu = np.full_like(y, 4.5)
    d1, d2 = nb2_size_derivatives(y, mu, np.full_like(y, m))
    r1 = (
        special.digamma(y + m)
        - special.digamma(m)
        + np.log(m / (m + mu))
        + (mu - y) / (m + mu)
    )
    r2 = (
        special.polygamma(1, y + m)
        - special.polygamma(1, m)
        + 1.0 / m
        - 1.0 / (m + mu)
        - (mu - y) / (m + mu) ** 2
    )
    assert np.allclose(d1, r1, rtol=1e-10, atol=1e-15)
    assert np.allclose(d2, r2, rtol=1e-9, atol=1e-16)


@pytest.mark.parametrize("a", [1e-9, 1e-12])
def test_nb2_analytic_ln_alpha_score_and_hessian_near_the_boundary(a):
    # score_i = (alpha / 2)[(y - mu)^2 - y] + O(alpha^2), and the ln alpha
    # diagonal of the Hessian is the summed score to the same order
    from statspai.regression._negbin import _nb2_scores_hessian

    rng = np.random.default_rng(3)
    n = 400
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.poisson(np.exp(0.4 + 0.3 * X[:, 1])).astype(float)
    theta = np.array([0.4, 0.3, np.log(a)])
    mu = np.exp(X @ theta[:2])
    first = 0.5 * a * ((y - mu) ** 2 - y)
    S, H = _nb2_scores_hessian(theta, y, X, np.zeros(n), np.ones(n))
    assert np.max(np.abs(S[:, 2] - first)) <= 1e3 * a * np.max(np.abs(first))
    assert H[2, 2] == pytest.approx(first.sum(), rel=1e3 * a)
