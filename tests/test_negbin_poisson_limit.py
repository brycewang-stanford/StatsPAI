"""Negative binomial likelihoods stay accurate as the dispersion goes to 0.

``lgamma(y + r) - lgamma(r)`` loses every digit for a large size ``r``. The
search of ``sp.menbreg`` on data without overdispersion stopped at points that
depended on the order of the rows, with a log likelihood off by 0.1. Known
truth: at dispersion 0 the model is the Poisson model.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.mcmc._mixed_glmm import glm_loglik_obs
from statspai.multilevel._xtpoisson_re import _loglik_parts, _score
from statspai.multilevel.glmm import _FAMILIES
from statspai.regression.glm import NegativeBinomial

Y = np.array([0.0, 1.0, 3.0, 12.0])
MU = np.array([0.5, 1.5, 2.0, 9.0])
POISSON = stats.poisson.logpmf(Y, MU)


@pytest.mark.parametrize("alpha", [1e-8, 1e-10, 1e-11])
def test_each_likelihood_reaches_the_poisson_limit(alpha):
    one = np.ones(4)
    glmm = _FAMILIES["nbinomial"].log_lik_vec(Y, MU, one, alpha)
    np.testing.assert_allclose(glmm, POISSON, rtol=0, atol=100 * alpha + 1e-13)
    family = NegativeBinomial(alpha=alpha)
    assert family.log_likelihood(Y, MU, one, 1.0) == pytest.approx(
        POISSON.sum(), abs=200 * alpha + 1e-12
    )
    chain = glm_loglik_obs(Y, np.log(MU), "negbin", log_size=-np.log(alpha))
    want = Y * np.log(MU) - MU
    np.testing.assert_allclose(chain, want, rtol=0, atol=100 * alpha + 1e-12)


def test_menbreg_without_overdispersion_is_mepoisson_in_any_row_order():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 8)
    x = rng.normal(size=240)
    mu = np.exp(0.4 + 0.5 * x + rng.normal(0, 0.4, 30)[g])
    df = pd.DataFrame({"y": rng.binomial(40, mu / (40 + mu)), "x": x, "g": g})
    kw = dict(y="y", x_fixed=["x"], group="g")
    want = sp.mepoisson(df, **kw)
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(240)
        got = sp.menbreg(df.iloc[order].reset_index(drop=True), **kw)
        np.testing.assert_allclose(got.params, want.params, rtol=1e-5)
        assert got.log_likelihood == pytest.approx(want.log_likelihood, abs=1e-4)


@pytest.mark.parametrize("vce", ["oim", "robust"])
def test_menbreg_standard_errors_without_overdispersion(vce):
    """Poisson standard errors, whether the search ends at 1e-8 or 1e-99.

    Where it ended far out the Hessian was singular, and the fixed effects got
    the smaller conditional standard errors (0.4% off, one row order in 24).
    """
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 12)
    x = rng.normal(size=240)
    y = rng.poisson(np.exp(0.2 + 0.5 * x + rng.normal(0, 0.7, 20)[g]))
    df = pd.DataFrame({"y": y.astype(float), "x": x, "g": g})
    kw = dict(y="y", x_fixed=["x"], group="g", vce=vce)
    want = sp.mepoisson(df, **kw).std_errors
    orders = np.random.default_rng(2)
    for _ in range(10):
        got = sp.menbreg(df.iloc[orders.permutation(240)], **kw)
        np.testing.assert_allclose(got.std_errors, want, rtol=1e-6)
        assert np.isnan(got.variance_components_se["dispersion(alpha)"])


def test_the_xtpoisson_score_is_the_derivative_near_the_limit():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(20), 5)
    X = np.column_stack([np.ones(100), rng.normal(size=100)])
    y = rng.poisson(np.exp(0.3 + 0.4 * X[:, 1])).astype(float)
    args = (X, y, np.zeros(100), g, np.bincount(g, weights=y), 0.0)
    for log_alpha in (0.0, -6.0, -12.0):
        theta = np.array([0.3, 0.4, log_alpha])
        step = 1e-4
        up, down = theta.copy(), theta.copy()
        up[2] += step
        down[2] -= step
        slope = (_loglik_parts(up, *args)[0] - _loglik_parts(down, *args)[0]) / (
            2 * step
        )
        assert _score(theta, *args)[2] == pytest.approx(slope, rel=1e-5, abs=1e-8)
