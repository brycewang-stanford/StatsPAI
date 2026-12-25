"""Observed-information standard errors of ``sp.arima`` near a unit root.

Through 1.63.0 they came from statsmodels' complex-step Hessian, whose step
(about 1e-6 of the parameter) magnifies the rounding of the filter's
stationary start: with a seasonal autoregressive coefficient of 0.988 the
standard error of the AR(1) term was 2.4e-3 off.

The series is ``_fixtures/arima_oim_seasonal.csv``: 360 observations of a
simulated (1,0,0)(1,0,1)_12 model, rounded to six decimals. Two references:

* the Hessian of the exact likelihood written with the covariance matrix of the
  whole sample (no Kalman filter), and
* Stata 18 MP, ``arima y, ar(1) sarima(1,0,1,12) vce(oim | robust)``, run from
  its own estimates with ``technique(nr) nrtolerance(1e-9) nobracket
  depsilon(1e-12 1e-10 1e-9 1e-12 1e-10 1e-9)``. With its default difference
  steps Stata agrees to 3e-6.

Stata's last parameter is sigma; ``sp.arima`` reports sigma squared.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import cho_factor, cho_solve, toeplitz

import statspai as sp
from statspai.timeseries._arima_starts import observed_covariance

FIXTURE = Path(__file__).parent / "_fixtures" / "arima_oim_seasonal.csv"

STATA_LL = -514.8622620673
STATA_B = [0.5338461828, 0.3423262172, 0.9783139284, -0.8080714035, 0.9930738536]
STATA_SE = {
    "oim": [0.3647660195, 0.0497905857, 0.0126236805, 0.0484143410, 0.0373887316],
    "robust": [0.3457362926, 0.0482251115, 0.0130708618, 0.0527022649, 0.0353624408],
}


@pytest.fixture(scope="module")
def y():
    return pd.read_csv(FIXTURE)["y"].to_numpy()


def _fit(y, vce, scale=1.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.arima(
            scale * y, order=(1, 0, 0), seasonal_order=(1, 0, 1, 12), vce=vce
        )


def _exact_loglik(y, p):
    """Gaussian log-likelihood from the autocovariances of the model."""
    mu, ph, sph, sth, s2 = p
    n = len(y)
    k = np.arange(1, n // 12 + 1500)
    gs = np.r_[
        1 + (sph + sth) ** 2 / (1 - sph**2),
        (sph + sth) * (1 + sph * sth) / (1 - sph**2) * sph ** (k - 1),
    ]
    lag = np.arange(-len(gs) + 1, len(gs))
    away = np.abs(np.arange(n)[:, None] - 12 * lag)
    gamma = (gs[np.abs(lag)] * ph**away).sum(axis=1) / (1 - ph**2)
    c = cho_factor(toeplitz(gamma), lower=True)
    e = y - mu
    logdet = 2 * np.log(np.diag(c[0])).sum()
    return -0.5 * (n * np.log(2 * np.pi * s2) + logdet + e @ cho_solve(c, e) / s2)


@pytest.mark.parametrize("vce", ["oim", "robust"])
def test_standard_errors_match_stata(y, vce):
    res = _fit(y, vce)
    b, se = np.asarray(res.params, float), np.asarray(res.se, float)
    sigma = np.sqrt(b[-1])
    assert res.log_likelihood == pytest.approx(STATA_LL, abs=1e-8)
    np.testing.assert_allclose(np.r_[b[:-1], sigma], STATA_B, rtol=1e-6)
    # the scores of the sandwich still come from a complex step (constant: 1e-5)
    np.testing.assert_allclose(
        np.r_[se[:-1], se[-1] / (2 * sigma)],
        STATA_SE[vce],
        rtol=2e-6 if vce == "oim" else 2e-5,
    )


def test_oim_is_the_hessian_of_the_exact_likelihood(y):
    res = _fit(y, "oim")
    b = np.asarray(res.params, float)
    assert _exact_loglik(y, b) == pytest.approx(res.log_likelihood, abs=1e-8)
    cov = observed_covariance(lambda p: _exact_loglik(y, p), b)
    assert cov is not None
    np.testing.assert_allclose(
        np.asarray(res.se, float), np.sqrt(np.diag(cov)), rtol=2e-6
    )


def test_oim_follows_the_units_of_the_series(y):
    one, big = _fit(y, "oim"), _fit(y, "oim", scale=1000.0)
    ratio = np.asarray(big.se, float) / np.asarray(one.se, float)
    np.testing.assert_allclose(ratio, [1e3, 1, 1, 1, 1e6], rtol=2e-6)


def test_observed_covariance_of_a_quadratic_and_of_no_maximum():
    A = np.array([[4.0, 1.9, 0.0], [1.9, 1.0, 0.1], [0.0, 0.1, 1e-4 + 0.5]])
    A = A @ A.T
    x = np.array([1.0, -2.0, 300.0])
    cov = observed_covariance(lambda v: -0.5 * (v - x) @ A @ (v - x), x)
    np.testing.assert_allclose(cov, np.linalg.inv(A), rtol=1e-6)
    assert observed_covariance(lambda v: float(v @ v), np.ones(2)) is None
    assert observed_covariance(lambda v: float("nan"), np.ones(2)) is None
