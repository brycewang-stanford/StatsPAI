"""Estimates at the end of their interval: what is reported there is still right."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture(scope="module")
def panel():
    """Errors negatively correlated within units, so that sigma_u is estimated 0."""
    r = np.random.default_rng(5)
    unit = np.repeat(np.arange(40), 6)
    e = r.normal(size=240)
    e = e - 0.9 * pd.Series(e).groupby(unit).transform("mean").to_numpy()
    x = r.normal(size=240)
    return pd.DataFrame(
        {"id": unit, "t": np.tile(np.arange(6), 40), "x": x, "y": 1 + 0.5 * x + e}
    )


def test_random_effects_ml_without_a_random_effect(panel):
    """With sigma_u = 0 the model is least squares, and so is its covariance: the
    ML one, with the divisor n."""
    fit = sp.panel(panel, "y ~ x", entity="id", time="t", method="mle")
    ols = sp.regress("y ~ x", panel)
    assert fit.model_info["sigma_u"] == 0
    np.testing.assert_allclose(fit.params, ols.params, rtol=1e-10)
    want = ols.std_errors * np.sqrt(238 / 240)
    np.testing.assert_allclose(fit.std_errors, want, rtol=1e-10)
    mixed = sp.stata("mixed y x || id:", data=panel)
    np.testing.assert_allclose(fit.std_errors["x"], mixed.std_errors["x"], rtol=1e-6)


# seed 5 ends where the gradient is about 1e-6, on either side of the tolerance
# by platform; seed 7 stopped at rho = 0.9999963 and called it a maximum, where
# the likelihood of Stata 18 is higher (-206.488390 against -206.488412)
@pytest.mark.parametrize("seed", [5, 7, 8])
def test_biprobit_says_that_rho_reached_one(seed):
    r = np.random.default_rng(seed)
    x, z, u = r.normal(size=(3, 240))
    d = pd.DataFrame({"x": x, "z": z, "a": (0.5 * x + u > 0) * 1})
    d["b"] = (0.3 * x + 0.4 * z + u > 0) * 1
    with pytest.warns(sp.exceptions.ConvergenceWarning, match="end of its interval"):
        fit = sp.stata("biprobit a b x z", data=d)
    assert not fit.model_info["converged"]


def test_biprobit_with_a_large_interior_rho_converges():
    r = np.random.default_rng(1)
    x, z, u, v = r.normal(size=(4, 600))
    d = pd.DataFrame({"x": x, "z": z, "a": (0.5 * x + u > 0) * 1})
    d["b"] = (0.3 * x + 0.4 * z + 0.99 * u + np.sqrt(1 - 0.99**2) * v > 0) * 1
    fit = sp.stata("biprobit a b x z", data=d)
    assert fit.model_info["converged"]
    assert 0.95 < fit.model_info["rho"] < 0.9999


def test_biprobit_near_the_end_equals_stata():
    """Stata 18: the log likelihood is flat from athrho = 8 on, the slopes are set."""
    r = np.random.default_rng(7)
    x, z, u = r.normal(size=(3, 240))
    d = pd.DataFrame({"x": x, "z": z, "a": (0.5 * x + u > 0) * 1})
    d["b"] = (0.3 * x + 0.4 * z + u > 0) * 1
    with pytest.warns(sp.exceptions.ConvergenceWarning):
        fit = sp.stata("biprobit a b x z", data=d)
    ll = fit.diagnostics["log_likelihood"]
    assert ll == pytest.approx(-206.488389948778, rel=1e-10)
    # printed by Stata with seven digits
    want = [-0.0062547, 0.5117805, -0.0108949, -0.0841922, 0.425585, 0.4167278]
    np.testing.assert_allclose(fit.params.to_numpy()[:6], want, atol=2e-6)


# (h, k, rho, Pr(X <= h, Y <= k)) from 30-digit quadrature of the conditional form
BVN = [
    (0.3, 0.31, 0.995, 0.604541736768545623),
    (-1.0, -1.02, 0.9999, 0.15374384510952402),
    (0.5, 0.499, 0.999999, 0.691040003648064045),
    (1.2, 1.2, 0.9999999, 0.884895684576056262),
    (0.3, -0.31, -0.995, 0.0133696854204070105),
    (0.8, -0.7995, -0.999999, 0.000246023008678599662),
    (-0.2, 0.9, 0.9999, 0.420740290560896973),
    (-1.5, 1.4, -0.999, 0.0000274801343627823806),
    (6.0, -7.0, 0.9995, 1.279812543885835e-12),
]


@pytest.mark.parametrize("h, k, rho, want", BVN)
def test_bivariate_normal_cdf_near_one(h, k, rho, want):
    from statspai.regression._bivariate_normal import binormal_cdf

    one = np.ones(1)
    got = binormal_cdf(h * one, k * one, rho * one)[0]
    assert got == pytest.approx(want, rel=1e-11, abs=1e-15)
    # the derivative in rho is the density (Plackett), by a complex step
    step = 1e-20
    slope = binormal_cdf(h * one, k * one, (rho + 1j * step) * one)[0].imag / step
    q = 1 - rho**2
    density = np.exp(-(h * h + k * k - 2 * rho * h * k) / (2 * q))
    density /= 2 * np.pi * np.sqrt(q)
    assert slope == pytest.approx(density, rel=1e-7, abs=1e-12)


def test_bivariate_normal_cdf_is_continuous_where_the_formula_changes():
    from statspai.regression._bivariate_normal import _NEAR_ONE, binormal_cdf

    h, k = np.random.default_rng(0).normal(size=(2, 200))
    for sign in (1, -1):
        below = binormal_cdf(h, k, np.full(200, sign * _NEAR_ONE))
        above = binormal_cdf(h, k, np.full(200, sign * np.nextafter(_NEAR_ONE, 1)))
        np.testing.assert_allclose(below, above, rtol=0, atol=1e-14)
