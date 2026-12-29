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


def test_biprobit_says_that_rho_reached_one():
    r = np.random.default_rng(5)
    x, z, u = r.normal(size=(3, 240))
    d = pd.DataFrame({"x": x, "z": z, "a": (0.5 * x + u > 0) * 1})
    d["b"] = (0.3 * x + 0.4 * z + u > 0) * 1
    with pytest.warns(sp.exceptions.ConvergenceWarning, match="end of its interval"):
        fit = sp.stata("biprobit a b x z", data=d)
    assert not fit.model_info["converged"]
